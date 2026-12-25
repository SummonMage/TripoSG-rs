use std::{collections::HashMap, io, num::NonZeroU64, sync::mpsc};

use wgpu::util::DeviceExt;

use crate::gpu::Vulkan;

const MIB: u64 = 1024 * 1024;
const TILE: usize = 64;

pub(crate) struct Projections<'a> {
    gpu: &'a Vulkan,
    limit: u64,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    weights: HashMap<String, wgpu::Buffer>,
    resident: u64,
    scratch: Option<Scratch>,
}

struct Scratch {
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    shape: wgpu::Buffer,
}

impl<'a> Projections<'a> {
    pub(crate) fn new(gpu: &'a Vulkan, limit: Option<u64>) -> io::Result<Option<Self>> {
        // Leave at least half the local heap to the driver and other processes, and
        // room for attention and transient staging within an explicit caller limit.
        let limit =
            (gpu.local_heap_bytes() / 2).min(limit.unwrap_or(u64::MAX).saturating_sub(512 * MIB));
        if limit < 64 * MIB {
            return Ok(None);
        }
        let device = gpu.device();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("TripoSG F32 projections"),
            source: wgpu::ShaderSource::Wgsl(include_str!("f32_projection.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("TripoSG F32 projections"),
            layout: None,
            module: &module,
            entry_point: Some("project"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(io::Error::other(err));
        }
        Ok(Some(Self {
            gpu,
            limit,
            pipeline,
            layout,
            weights: HashMap::new(),
            resident: 0,
            scratch: None,
        }))
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.weights.contains_key(name)
    }

    fn capacities(&self, rows: usize, cols: usize, inner: usize) -> (u64, u64) {
        let input = (rows * inner * 4) as u64;
        let output = (rows * cols * 4) as u64;
        self.scratch.as_ref().map_or((input, output), |s| {
            (input.max(s.input.size()), output.max(s.output.size()))
        })
    }

    pub(crate) fn fits(&self, name: &str, rows: usize, cols: usize, inner: usize) -> bool {
        let (input, output) = self.capacities(rows, cols, inner);
        let weight = (cols * inner * 4) as u64;
        let limits = self.gpu.device().limits();
        let max = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size as u64);
        let dispatch = limits.max_compute_workgroups_per_dimension as usize;
        self.resident + if self.contains(name) { 0 } else { weight } + input + output * 2 + 12
            <= self.limit
            && [input, output, weight]
                .iter()
                .all(|&size| size != 0 && size <= max)
            && rows.div_ceil(TILE) <= dispatch
            && cols.div_ceil(TILE) <= dispatch
    }

    // The caller checks `fits` and supplies an immutable weight only on the first use.
    pub(crate) fn project(
        &mut self,
        name: &str,
        input: &[f32],
        weights: Option<&[f32]>,
        rows: usize,
        cols: usize,
        inner: usize,
    ) -> io::Result<Vec<f32>> {
        let gpu = self.gpu;
        let device = gpu.device();
        let (input_capacity, output_capacity) = self.capacities(rows, cols, inner);
        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        if self
            .scratch
            .as_ref()
            .is_none_or(|s| s.input.size() < input_capacity || s.output.size() < output_capacity)
        {
            self.scratch = None;
            let buffer = |size, usage| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("TripoSG projection scratch"),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            self.scratch = Some(Scratch {
                input: buffer(
                    input_capacity,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ),
                output: buffer(
                    output_capacity,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                ),
                readback: buffer(
                    output_capacity,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                ),
                shape: buffer(
                    12,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                ),
            });
        }
        if let Some(weights) = weights {
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents: bytemuck::cast_slice(weights),
                usage: wgpu::BufferUsages::STORAGE,
            });
            self.resident += buffer.size();
            self.weights.insert(name.to_owned(), buffer);
        }
        let scratch = self.scratch.as_ref().unwrap();
        let weight = &self.weights[name];
        let input_bytes = std::mem::size_of_val(input) as u64;
        let output_bytes = (rows * cols * 4) as u64;
        gpu.queue()
            .write_buffer(&scratch.input, 0, bytemuck::cast_slice(input));
        gpu.queue().write_buffer(
            &scratch.shape,
            0,
            bytemuck::cast_slice(&[rows as u32, cols as u32, inner as u32]),
        );
        let binding = |binding, buffer, size| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: NonZeroU64::new(size),
            }),
        };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                binding(0, weight, weight.size()),
                binding(1, &scratch.input, input_bytes),
                binding(2, &scratch.output, output_bytes),
                binding(3, &scratch.shape, 12),
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(cols.div_ceil(TILE) as u32, rows.div_ceil(TILE) as u32, 1);
        }
        encoder.copy_buffer_to_buffer(&scratch.output, 0, &scratch.readback, 0, Some(output_bytes));
        let submission = gpu.queue().submit([encoder.finish()]);
        let validation = validation.pop();
        let oom = oom.pop();
        if let Some(err) = pollster::block_on(validation).or_else(|| pollster::block_on(oom)) {
            return Err(io::Error::other(err));
        }
        let slice = scratch.readback.slice(..output_bytes);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |status| {
            let _ = tx.send(status);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(io::Error::other)?;
        rx.recv()
            .map_err(io::Error::other)?
            .map_err(io::Error::other)?;
        let output =
            bytemuck::cast_slice(&slice.get_mapped_range().map_err(io::Error::other)?).to_vec();
        scratch.readback.unmap();
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Vulkan adapter"]
    fn vulkan_projection_matches_f32_reference_and_reuses_weight() {
        let gpu = Vulkan::open(None, false).unwrap();
        assert!(Projections::new(&gpu, Some(512 * MIB)).unwrap().is_none());
        let mut projection = Projections::new(&gpu, None).unwrap().unwrap();
        let (rows, cols, inner) = (67, 71, 35);
        let input: Vec<_> = (0..rows * inner)
            .map(|i| ((i % 17) as f32 - 8.) / 16.)
            .collect();
        let weights: Vec<_> = (0..cols * inner)
            .map(|i| ((i % 11) as f32 - 5.) / 16.)
            .collect();
        assert!(projection.fits("w", rows, cols, inner));
        for weights_upload in [Some(weights.as_slice()), None] {
            let result = projection
                .project("w", &input, weights_upload, rows, cols, inner)
                .unwrap();
            for (r, row) in input.chunks_exact(inner).enumerate() {
                for (c, weight) in weights.chunks_exact(inner).enumerate() {
                    let expected: f32 = row.iter().zip(weight).map(|(x, w)| x * w).sum();
                    assert!((result[r * cols + c] - expected).abs() < 1e-5);
                }
            }
            assert_eq!(projection.resident, (weights.len() * 4) as u64);
        }
    }
}
