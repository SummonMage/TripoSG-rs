//! Vulkan denoising. Keep all transformer activations on the device, and
//! stream F32 weights at block boundaries when the entire model won't fit.

use std::{collections::HashMap, rc::Rc, sync::mpsc, time::Instant};

use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

use super::{CPU, EPS, Options, Result, Tensor, Weights, f32_slice};
use crate::gpu::Vulkan;

const MIB: u64 = 1 << 20;
const BLOCKS: usize = 21;
const WIDTH: usize = 2048;
const HEADS: usize = 16;
const CHANNELS: usize = WIDTH / HEADS;

type Data = Rc<Buffer>;
type ImageKeys = [Option<(Data, Data)>; BLOCKS];

struct Flow {
    x: Data,
    skip: Vec<Data>,
}

struct Resident<'a> {
    gpu: &'a Vulkan,
    weights: &'a Weights,
    limit: u64,
    cache_limit: u64,
    cache_bytes: u64,
    allocated: u64,
    staging: u64,
    peak: u64,
    cache: HashMap<String, Data>,
    streamed: HashMap<String, Data>,
    scratch: Vec<Data>,
    upload_bytes: Vec<u8>,
    dummy: Data,
    commands: Option<wgpu::CommandEncoder>,
    matmul: ComputePipeline,
    matrix: Option<(ComputePipeline, ComputePipeline, ComputePipeline)>,
    attention: ComputePipeline,
    ops: ComputePipeline,
}

impl<'a> Resident<'a> {
    fn new(
        gpu: &'a Vulkan,
        weights: &'a Weights,
        options: Options,
        image_rows: usize,
        limit: Option<u64>,
    ) -> Result<Self> {
        let limit = limit.unwrap_or_else(|| gpu.local_heap_bytes() / 2);
        let branches = if options.guidance == 1. { 1 } else { 2 };
        // Reserve live skips, conditioning KV, arena slots for projection/norm
        // outputs, and a block's transient weights plus its upload batch.
        let reserve = (branches * (10 * (options.tokens + 1)) * WIDTH * size_of::<f32>()) as u64
            + rows_bytes(2 * BLOCKS * image_rows, WIDTH)
            + 2 * rows_bytes(options.tokens + 1, WIDTH * 4)
            + 8 * rows_bytes(options.tokens + 1, WIDTH)
            + 768 * MIB;
        Self::with_budget(gpu, weights, limit, reserve, "denoising")
    }

    fn with_budget(
        gpu: &'a Vulkan,
        weights: &'a Weights,
        limit: u64,
        reserve: u64,
        stage: &str,
    ) -> Result<Self> {
        let device = gpu.device();
        let cache_limit = limit.saturating_sub(reserve);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = |label, source: &'static str, entry_point| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let matmul = pipeline(
            "TripoSG F32 resident projection",
            include_str!("f32_projection.wgsl"),
            "project",
        );
        let attention = pipeline(
            "TripoSG resident attention",
            include_str!("resident_attention.wgsl"),
            "attention",
        );
        let ops = pipeline(
            "TripoSG resident tensor ops",
            include_str!("resident_ops.wgsl"),
            "element",
        );
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error.into());
        }
        let matrix = if device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
            && std::env::var_os("TRIPOSG_VULKAN_F32").is_none()
        {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let project = pipeline(
                "TripoSG hardware matrix projection",
                include_str!("resident_matrix.wgsl"),
                "project",
            );
            let pack = pipeline(
                "TripoSG matrix weight packing",
                include_str!("resident_matrix_pack.wgsl"),
                "pack",
            );
            let pack_input = pipeline(
                "TripoSG hardware matrix activation packing",
                include_str!("resident_matrix_pack.wgsl"),
                "pack_input",
            );
            if let Some(error) = pollster::block_on(scope.pop()) {
                eprintln!("TripoSG hardware matrix unavailable: {error}; using tiled Vulkan F32");
                None
            } else {
                Some((project, pack, pack_input))
            }
        } else {
            None
        };
        let dummy = Rc::new(buffer(device, 4, Usage::STORAGE, false));
        eprintln!(
            "TripoSG Vulkan {stage} on {}: {}, {:.2} GiB buffer budget, up to {:.2} GiB cached weights",
            gpu.info().name,
            if matrix.is_some() {
                "F16 hardware matrix, F32 accumulation"
            } else {
                "tiled F32"
            },
            limit as f64 / (1024 * MIB) as f64,
            cache_limit as f64 / (1024 * MIB) as f64
        );
        Ok(Self {
            gpu,
            weights,
            limit,
            cache_limit,
            cache_bytes: 0,
            allocated: 4,
            staging: 0,
            peak: 4,
            cache: HashMap::new(),
            streamed: HashMap::new(),
            scratch: Vec::new(),
            upload_bytes: Vec::new(),
            dummy,
            commands: None,
            matmul,
            matrix,
            attention,
            ops,
        })
    }

    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.commands.get_or_insert_with(|| {
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("TripoSG transformer"),
                })
        })
    }

    fn submit(&mut self, finish: bool) -> Result<()> {
        if let Some(encoder) = self.commands.take() {
            let submission = self.gpu.queue().submit([encoder.finish()]);
            // Bound pending staging allocations. Once warm, a fully cached
            // model queues all blocks without any per-layer CPU/GPU sync.
            if finish || self.staging != 0 {
                self.gpu.device().poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: None,
                })?;
                self.staging = 0;
            }
        }
        Ok(())
    }

    fn charge(&mut self, size: u64) -> Result<()> {
        if self.allocated + self.staging + size > self.limit {
            self.submit(true)?;
            self.gpu
                .device()
                .poll(wgpu::PollType::wait_indefinitely())?;
            self.scratch.retain(|buf| {
                if Rc::strong_count(buf) == 1 {
                    self.allocated -= buf.size();
                    buf.destroy();
                    false
                } else {
                    true
                }
            });
            while self.allocated + size > self.limit {
                let Some(name) = self
                    .cache
                    .iter()
                    .filter(|(_, buf)| Rc::strong_count(buf) == 1)
                    .max_by_key(|(name, buf)| (buf.size(), *name))
                    .map(|(name, _)| name.clone())
                else {
                    break;
                };
                let buf = self.cache.remove(&name).expect("selected cached weight");
                self.allocated -= buf.size();
                self.cache_bytes -= buf.size();
                self.cache_limit = self.cache_bytes;
                buf.destroy();
            }
        }
        let total = self.allocated + self.staging + size;
        if total > self.limit {
            return Err(format!("TripoSG Vulkan needs more working VRAM than the {:.2} GiB job budget (requested at least {:.2} GiB). Increase the budget or select CPU only.",
                self.limit as f64 / (1024 * MIB) as f64, total as f64 / (1024 * MIB) as f64).into());
        }
        self.peak = self.peak.max(total);
        Ok(())
    }

    fn alloc(&mut self, size: u64, usage: Usage) -> Result<Data> {
        self.charge(size)?;
        self.allocated += size;
        Ok(Rc::new(buffer(self.gpu.device(), size, usage, false)))
    }

    fn scratch(&mut self, size: u64) -> Result<Data> {
        // Round by MiB above one MiB so that a slightly wider intermediate
        // doesn't litter the arena with buffers that differ by just one row.
        let size = if size > MIB {
            size.next_multiple_of(MIB)
        } else {
            size
        };
        if let Some(buf) = self
            .scratch
            .iter()
            .filter(|b| Rc::strong_count(b) == 1 && b.size() >= size && b.size() <= 2 * size)
            .min_by_key(|b| b.size())
        {
            return Ok(buf.clone());
        }
        let buf = self.alloc(size, Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC)?;
        self.scratch.push(buf.clone());
        Ok(buf)
    }

    fn upload(&mut self, dest: &Buffer, bytes: &[u8]) -> Result<()> {
        let size = bytes.len() as u64;
        if self.staging + size > 128 * MIB || self.allocated + self.staging + size > self.limit {
            self.submit(true)?;
        }
        self.charge(size)?;
        // Map the upload buffer itself. Without MAP_WRITE, wgpu maps a
        // second, internal staging buffer and copies it on unmap.
        let staging = buffer(
            self.gpu.device(),
            size,
            Usage::MAP_WRITE | Usage::COPY_SRC,
            true,
        );
        let mut mapped = staging.get_mapped_range_mut(..)?;
        mapped.copy_from_slice(bytes);
        drop(mapped);
        staging.unmap();
        self.encoder()
            .copy_buffer_to_buffer(&staging, 0, dest, 0, size);
        self.staging += size;
        Ok(())
    }

    fn data(&mut self, values: &[f32]) -> Result<Data> {
        let bytes = bytemuck::cast_slice(values);
        let out = self.scratch(bytes.len() as u64)?;
        self.upload(&out, bytes)?;
        Ok(out)
    }

    fn weight(&mut self, name: &str) -> Result<Data> {
        if let Some(buf) = self.cache.get(name).or_else(|| self.streamed.get(name)) {
            return Ok(buf.clone());
        }
        let shape = self.weights.f32_shape(name)?;
        let len = shape.iter().product::<usize>() as u64 * 4;
        let packing = match (shape, &self.matrix) {
            ([cols, inner], Some((_, pack, _))) if cols % 32 == 0 && inner % 32 == 0 => {
                Some((*cols, *inner, pack.clone()))
            }
            _ => None,
        };
        let stored = if packing.is_some() { len / 2 } else { len };
        // Image K/V matrices are used only on the first step. Reserve cache
        // space for weights the next timestep will actually need.
        let keep = !name.contains(".attn2.to_k.")
            && !name.contains(".attn2.to_v.")
            && self.cache_bytes + stored <= self.cache_limit;
        let out = if keep {
            self.alloc(stored, Usage::STORAGE | Usage::COPY_DST)?
        } else {
            self.scratch(stored)?
        };
        let mut bytes = std::mem::take(&mut self.upload_bytes);
        // Preserve the initialized tail between differently sized weights.
        // Otherwise streaming repeatedly zeroes it just before overwriting it.
        if bytes.len() < len as usize {
            bytes.resize(len as usize, 0);
        }
        let upload = &mut bytes[..len as usize];
        self.weights.read_f32_bytes(name, upload)?;
        if let Some((cols, inner, pack)) = packing {
            let raw = self.scratch(len)?;
            self.upload(&raw, upload)?;
            self.dispatch(
                &pack,
                &[&raw, &out],
                &[cols as u32, inner as u32],
                inner.div_ceil(16) as u32,
                cols.div_ceil(16) as u32,
            );
        } else {
            self.upload(&out, upload)?;
        }
        self.upload_bytes = bytes;
        if keep {
            self.cache_bytes += stored;
            self.cache.insert(name.to_owned(), out.clone());
        } else {
            self.streamed.insert(name.to_owned(), out.clone());
        }
        Ok(out)
    }

    fn dispatch(
        &mut self,
        pipeline: &ComputePipeline,
        args: &[&Buffer],
        params: &[u32],
        x: u32,
        y: u32,
    ) {
        use wgpu::util::DeviceExt;
        let device = self.gpu.device();
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("TripoSG kernel parameters"),
            contents: bytemuck::cast_slice(params),
            usage: Usage::UNIFORM,
        });
        let mut bindings: Vec<_> = args
            .iter()
            .chain(std::iter::once(&&uniform))
            .enumerate()
            .map(|(binding, buf)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buf.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &bindings,
        });
        bindings.clear();
        let mut pass = self
            .encoder()
            .begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }

    fn element(
        &mut self,
        op: Op,
        inputs: &[&Data],
        rows: usize,
        cols: usize,
        aux: usize,
        params: [f32; 2],
    ) -> Result<Data> {
        let out = self.scratch(rows_bytes(rows, cols))?;
        let dummy = self.dummy.clone();
        let mut args: [&Buffer; 5] = [&dummy, &dummy, &dummy, &dummy, &out];
        for (i, input) in inputs.iter().enumerate() {
            args[i] = input;
        }
        let groups = if matches!(op, Op::Norm | Op::Rms) {
            rows
        } else {
            (rows * cols).div_ceil(128)
        };
        let pipeline = self.ops.clone();
        // The largest flattened dispatch is 2049 * 8192 / 128, just
        // over Vulkan's minimum X limit. The shader flattens a 2D grid.
        let groups_x = groups.min(32768);
        self.dispatch(
            &pipeline,
            &args,
            &[
                op as u32,
                rows as u32,
                cols as u32,
                aux as u32,
                if matches!(op, Op::Unpack) {
                    params[0] as u32
                } else {
                    params[0].to_bits()
                },
                params[1].to_bits(),
                groups_x as u32,
                0,
            ],
            groups_x as u32,
            groups.div_ceil(groups_x) as u32,
        );
        Ok(out)
    }

    fn op(
        &mut self,
        op: Op,
        inputs: &[&Data],
        rows: usize,
        cols: usize,
        aux: usize,
    ) -> Result<Data> {
        self.element(op, inputs, rows, cols, aux, [0.; 2])
    }

    fn linear(&mut self, name: &str, x: &Data, rows: usize, inner: usize) -> Result<Data> {
        let key = format!("{name}.weight");
        let &[cols, inputs] = self.weights.f32_shape(&key)? else {
            return Err("invalid TripoSG matrix shape".into());
        };
        if inner != inputs {
            return Err("invalid TripoSG matrix input width".into());
        }
        let weight = self.weight(&key)?;
        let (pipeline, packed, padded_rows, tile) = match &self.matrix {
            Some((project, _, pack_input)) if cols % 32 == 0 && inner % 32 == 0 => {
                let (project, pack_input) = (project.clone(), pack_input.clone());
                let padded_rows = rows.next_multiple_of(16);
                let packed = self.scratch(rows_bytes(padded_rows, inner) / 2)?;
                self.dispatch(
                    &pack_input,
                    &[x, &packed],
                    &[rows as u32, inner as u32],
                    (inner / 16) as u32,
                    (padded_rows / 16) as u32,
                );
                (project, Some(packed), padded_rows, 16)
            }
            _ => (self.matmul.clone(), None, rows, 64),
        };
        let out = self.scratch(rows_bytes(padded_rows, cols))?;
        self.dispatch(
            &pipeline,
            &[&weight, packed.as_ref().unwrap_or(x), &out],
            &[rows as u32, cols as u32, inner as u32],
            cols.div_ceil(tile) as u32,
            padded_rows.div_ceil(tile) as u32,
        );
        let bias = format!("{name}.bias");
        if self.weights.tensors.contains_key(&bias) {
            let bias = self.weight(&bias)?;
            self.op(Op::Bias, &[&out, &bias], rows, cols, 0)
        } else {
            Ok(out)
        }
    }

    fn norm(&mut self, name: &str, x: &Data, rows: usize) -> Result<Data> {
        self.norm_width(name, x, rows, WIDTH)
    }

    fn norm_width(&mut self, name: &str, x: &Data, rows: usize, width: usize) -> Result<Data> {
        let scale = self.weight(&format!("{name}.weight"))?;
        let bias = self.weight(&format!("{name}.bias"))?;
        self.element(Op::Norm, &[x, &scale, &bias], rows, width, 0, [EPS, 0.])
    }

    fn head_norm(&mut self, name: &str, x: &Data, rows: usize) -> Result<Data> {
        let scale = self.weight(&format!("{name}.weight"))?;
        self.element(Op::Rms, &[x, &scale], rows * HEADS, CHANNELS, 0, [EPS, 0.])
    }

    fn unpack<const N: usize>(&mut self, inputs: [&Data; N], rows: usize) -> Result<[Data; N]> {
        self.unpack_width(inputs, rows, WIDTH)
    }

    fn unpack_width<const N: usize>(
        &mut self,
        inputs: [&Data; N],
        rows: usize,
        width: usize,
    ) -> Result<[Data; N]> {
        let result = (0..N)
            .map(|i| self.element(Op::Unpack, &inputs, rows, width, N, [i as f32, 0.]))
            .collect::<Result<Vec<_>>>()?;
        result.try_into().map_err(|_| "invalid QKV layout".into())
    }

    fn attention(&mut self, q: &Data, k: &Data, v: &Data, nq: usize, nk: usize) -> Result<Data> {
        self.attention_heads(q, k, v, [nq, nk], HEADS)
    }

    fn attention_heads(
        &mut self,
        q: &Data,
        k: &Data,
        v: &Data,
        [nq, nk]: [usize; 2],
        heads: usize,
    ) -> Result<Data> {
        let out = self.scratch(rows_bytes(nq, heads * CHANNELS))?;
        let pipeline = self.attention.clone();
        self.dispatch(
            &pipeline,
            &[q, k, v, &out],
            &[
                nq as u32,
                nk as u32,
                CHANNELS as u32,
                (1. / (CHANNELS as f32).sqrt()).to_bits(),
            ],
            nq as u32,
            heads as u32,
        );
        Ok(out)
    }

    fn block(
        &mut self,
        index: usize,
        flow: &mut Flow,
        rows: usize,
        image: Option<&Data>,
        image_rows: usize,
        kv: &mut ImageKeys,
    ) -> Result<()> {
        let p = format!("blocks.{index}");
        if index > 10 {
            let skip = flow.skip.pop().ok_or("missing flow skip")?;
            let cat = self.op(Op::Concat, &[&skip, &flow.x], rows, 2 * WIDTH, WIDTH)?;
            let x = self.linear(&format!("{p}.skip_linear"), &cat, rows, 2 * WIDTH)?;
            flow.x = self.norm(&format!("{p}.skip_norm"), &x, rows)?;
        }
        let sa = format!("{p}.attn1");
        let x = {
            let h = self.norm(&format!("{p}.norm1"), &flow.x, rows)?;
            let q = self.linear(&format!("{sa}.to_q"), &h, rows, WIDTH)?;
            let k = self.linear(&format!("{sa}.to_k"), &h, rows, WIDTH)?;
            let v = self.linear(&format!("{sa}.to_v"), &h, rows, WIDTH)?;
            let [q, k, v] = self.unpack([&q, &k, &v], rows)?;
            let q = self.head_norm(&format!("{sa}.norm_q"), &q, rows)?;
            let k = self.head_norm(&format!("{sa}.norm_k"), &k, rows)?;
            let attended = self.attention(&q, &k, &v, rows, rows)?;
            self.linear(&format!("{sa}.to_out.0"), &attended, rows, WIDTH)?
        };
        flow.x = self.op(Op::Add, &[&flow.x, &x], rows, WIDTH, 0)?;
        let cross = format!("{p}.attn2");
        if let Some(image) = image {
            let h = self.norm(&format!("{p}.norm2"), &flow.x, rows)?;
            if kv[index].is_none() {
                let k = self.linear(&format!("{cross}.to_k"), image, image_rows, 1024)?;
                let v = self.linear(&format!("{cross}.to_v"), image, image_rows, 1024)?;
                let [k, v] = self.unpack([&k, &v], image_rows)?;
                let k = self.head_norm(&format!("{cross}.norm_k"), &k, image_rows)?;
                kv[index] = Some((k, v));
            }
            let (k, v) = kv[index]
                .as_ref()
                .ok_or("missing image key/value projections")?;
            let q = self.linear(&format!("{cross}.to_q"), &h, rows, WIDTH)?;
            let q = self.head_norm(&format!("{cross}.norm_q"), &q, rows)?;
            let attended = self.attention(&q, k, v, rows, image_rows)?;
            let x = self.linear(&format!("{cross}.to_out.0"), &attended, rows, WIDTH)?;
            flow.x = self.op(Op::Add, &[&flow.x, &x], rows, WIDTH, 0)?;
        } else {
            // The unconditional image is all zeros and V has no bias in
            // this checkpoint. Attention with zero values is exactly zero,
            // so its only contribution is the output projection's bias.
            let name = format!("{cross}.to_out.0.bias");
            if self.weights.tensors.contains_key(&name) {
                let bias = self.weight(&name)?;
                flow.x = self.op(Op::Bias, &[&flow.x, &bias], rows, WIDTH, 0)?;
            }
        }
        let x = {
            let h = self.norm(&format!("{p}.norm3"), &flow.x, rows)?;
            let h = self.linear(&format!("{p}.ff.net.0.proj"), &h, rows, WIDTH)?;
            let h = self.op(Op::Gelu, &[&h], rows, 4 * WIDTH, 0)?;
            self.linear(&format!("{p}.ff.net.2"), &h, rows, 4 * WIDTH)?
        };
        flow.x = self.op(Op::Add, &[&flow.x, &x], rows, WIDTH, 0)?;
        if index < 10 {
            flow.skip.push(flow.x.clone());
        }
        Ok(())
    }

    fn output(&mut self, x: &Data, tokens: usize) -> Result<Data> {
        let h = self.norm("norm_out", x, tokens + 1)?;
        let h = self.op(Op::DropFirst, &[&h], tokens, WIDTH, 0)?;
        self.linear("proj_out", &h, tokens, WIDTH)
    }
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum Op {
    Norm,
    Rms,
    Add,
    Bias,
    Gelu,
    Concat,
    Prepend,
    DropFirst,
    Step,
    Unpack,
}

pub(super) struct MeshDecoder<'a> {
    device: Resident<'a>,
    keys: Data,
    values: Data,
    tokens: usize,
}

impl<'a> MeshDecoder<'a> {
    const WIDTH: usize = 1024;
    const HEADS: usize = Self::WIDTH / CHANNELS;
    const LAST: &'static str = "decoder.blocks.16";

    pub(super) fn tile_batch(&self) -> usize {
        let limits = self.device.gpu.device().limits();
        mesh_tile_batch(
            self.device.limit.saturating_sub(self.device.allocated),
            u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size),
            limits.max_compute_workgroups_per_dimension,
        )
    }

    pub(super) fn load(
        gpu: &'a Vulkan,
        weights: &'a Weights,
        latent: &Tensor,
        limit: Option<u64>,
        mut progress: impl FnMut(usize) -> Result<()>,
    ) -> Result<Self> {
        let mut device = Resident::with_budget(
            gpu,
            weights,
            limit.unwrap_or_else(|| gpu.local_heap_bytes() / 2),
            256 * MIB,
            "mesh decoder",
        )?;
        let tokens = latent.dim(0)?;
        let input = device.data(&latent.flatten_all()?.to_vec1::<f32>()?)?;
        let mut z = device.linear("post_quant", &input, tokens, 64)?;
        for i in 0..16 {
            let p = format!("decoder.blocks.{i}");
            let h = device.norm_width(&format!("{p}.norm1"), &z, tokens, Self::WIDTH)?;
            let attn = format!("{p}.attn1");
            let q = device.linear(&format!("{attn}.to_q"), &h, tokens, Self::WIDTH)?;
            let (k, v) = Self::kv(&mut device, &attn, &h, tokens)?;
            let [q, k, v] = device.unpack_width([&q, &k, &v], tokens, Self::WIDTH)?;
            z = Self::attend(&mut device, &attn, &z, [&q, &k, &v], [tokens, tokens])?;
            z = Self::ffn(&mut device, &p, &z, tokens)?;
            device.submit(true)?;
            device.streamed.clear();
            progress(i + 1)?;
        }
        let attn = format!("{}.attn2", Self::LAST);
        let h = device.norm_width(&format!("{attn}.norm_cross"), &z, tokens, Self::WIDTH)?;
        let (k, v) = Self::kv(&mut device, &attn, &h, tokens)?;
        let [keys, values] = device.unpack_width([&k, &v], tokens, Self::WIDTH)?;
        device.submit(true)?;
        device.streamed.clear();
        progress(17)?;
        Ok(Self {
            device,
            keys,
            values,
            tokens,
        })
    }

    fn kv(device: &mut Resident<'_>, path: &str, x: &Data, rows: usize) -> Result<(Data, Data)> {
        Ok((
            device.linear(&format!("{path}.to_k"), x, rows, Self::WIDTH)?,
            device.linear(&format!("{path}.to_v"), x, rows, Self::WIDTH)?,
        ))
    }

    fn attend(
        device: &mut Resident<'_>,
        path: &str,
        x: &Data,
        [q, k, v]: [&Data; 3],
        dims: [usize; 2],
    ) -> Result<Data> {
        let [rows, _] = dims;
        let h = device.attention_heads(q, k, v, dims, Self::HEADS)?;
        let h = device.linear(&format!("{path}.to_out.0"), &h, rows, Self::WIDTH)?;
        device.element(Op::Add, &[x, &h], rows, Self::WIDTH, 0, [0.; 2])
    }

    fn ffn(device: &mut Resident<'_>, path: &str, x: &Data, rows: usize) -> Result<Data> {
        let h = device.norm_width(&format!("{path}.norm3"), x, rows, Self::WIDTH)?;
        let h = device.linear(&format!("{path}.ff.net.0.proj"), &h, rows, Self::WIDTH)?;
        let h = device.element(Op::Gelu, &[&h], rows, 4096, 0, [0.; 2])?;
        let h = device.linear(&format!("{path}.ff.net.2"), &h, rows, 4096)?;
        device.element(Op::Add, &[x, &h], rows, Self::WIDTH, 0, [0.; 2])
    }

    pub(super) fn eval(&mut self, points: &[[f32; 3]]) -> Result<Vec<f32>> {
        let device = &mut self.device;
        let rows = points.len();
        let data = super::query_features(points);
        let input = device.scratch(rows_bytes(rows, 51))?;
        device.upload(&input, bytemuck::cast_slice(&data))?;
        let x = device.linear("decoder.proj_query", &input, rows, 51)?;
        let h = device.norm_width("decoder.blocks.16.norm2", &x, rows, Self::WIDTH)?;
        let attn = "decoder.blocks.16.attn2";
        let q = device.linear(&format!("{attn}.to_q"), &h, rows, Self::WIDTH)?;
        let x = Self::attend(
            device,
            attn,
            &x,
            [&q, &self.keys, &self.values],
            [rows, self.tokens],
        )?;
        let x = Self::ffn(device, Self::LAST, &x, rows)?;
        let x = device.norm_width("decoder.norm_out", &x, rows, Self::WIDTH)?;
        let out = device.linear("decoder.proj_out", &x, rows, Self::WIDTH)?;
        let mut values = read_back(device, &out, rows)?;
        device.streamed.clear();
        values.iter_mut().for_each(|x| *x = -*x);
        Ok(values)
    }
}

fn mesh_tile_batch(headroom: u64, max_binding: u64, max_dispatch: u32) -> usize {
    let baseline = crate::surface::BATCH;
    [4 * baseline, 2 * baseline]
        .into_iter()
        .find(|&rows| {
            // The widest intermediate is the 4096-channel FFN. Allow room
            // for concurrent scratch buffers, retained setup scratch and weights.
            let widest = rows_bytes(rows, 4096);
            headroom >= 16 * widest && widest <= max_binding && rows <= max_dispatch as usize
        })
        .unwrap_or(baseline)
}

fn rows_bytes(rows: usize, cols: usize) -> u64 {
    (rows * cols * size_of::<f32>()) as u64
}

fn buffer(device: &wgpu::Device, size: u64, usage: Usage, mapped_at_creation: bool) -> Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("TripoSG resident buffer"),
        size,
        usage,
        mapped_at_creation,
    })
}

pub(super) fn denoise(
    gpu: &Vulkan,
    weights: &Weights,
    image: &[Tensor],
    z: &Tensor,
    options: Options,
    vram_limit: Option<u64>,
    mut progress: impl FnMut(usize) -> Result<()>,
) -> Result<Tensor> {
    let oom = gpu
        .device()
        .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
    let result = denoise_inner(gpu, weights, image, z, options, vram_limit, &mut progress);
    let validation = pollster::block_on(validation.pop());
    let oom = pollster::block_on(oom.pop());
    if let Some(error) = oom.or(validation) {
        return Err(format!("TripoSG Vulkan denoising: {error}").into());
    }
    result
}

fn denoise_inner(
    gpu: &Vulkan,
    weights: &Weights,
    images: &[Tensor],
    z: &Tensor,
    options: Options,
    vram_limit: Option<u64>,
    progress: &mut impl FnMut(usize) -> Result<()>,
) -> Result<Tensor> {
    let (image_rows, _) = images[0].dims2()?;
    let mut device = Resident::new(gpu, weights, options, image_rows, vram_limit)?;
    let tensor_data = |device: &mut Resident<'_>, tensor: &Tensor| {
        let (storage, layout) = tensor.storage_and_layout();
        device.data(f32_slice(&storage, layout)?)
    };
    let mut image = tensor_data(&mut device, &images[0])?;
    let mut current = 0;
    let use_guidance = options.guidance != 1.;
    let zero = if use_guidance
        && (0..BLOCKS).any(|index| {
            weights
                .tensors
                .contains_key(&format!("blocks.{index}.attn2.to_v.bias"))
        }) {
        Some(device.data(&vec![0.; image_rows * 1024])?)
    } else {
        None
    };
    let mut z = tensor_data(&mut device, z)?;
    let mut image_kv = ImageKeys::default();
    let mut null_kv = ImageKeys::default();
    let tokens = options.tokens;
    let rows = tokens + 1;
    // In the smallest budget, keep the U-Net skips and current block on
    // device, but recompute image K/V on demand rather than retain every
    // block's conditioning projections for subsequent steps.
    let retain_image_kv = device.limit > 1024 * MIB;
    for i in 0..options.steps {
        let start = Instant::now();
        let view = super::view_at(i, options.steps, images.len());
        if view != current {
            image_kv = ImageKeys::default();
            image = tensor_data(&mut device, &images[view])?;
            current = view;
        }
        let t = 1000. * (1. - i as f64 / options.steps as f64);
        let mut time = vec![0f32; WIDTH];
        for j in 0..WIDTH / 2 {
            let phase = t * (-10000f64.ln() * j as f64 / (WIDTH / 2) as f64).exp();
            time[j] = phase.sin() as f32;
            time[WIDTH / 2 + j] = phase.cos() as f32;
        }
        let x = {
            let time = device.data(&time)?;
            let time = device.linear("time_proj.linear_1", &time, 1, WIDTH)?;
            let time = device.op(Op::Gelu, &[&time], 1, 4 * WIDTH, 0)?;
            let time = device.linear("time_proj.linear_2", &time, 1, 4 * WIDTH)?;
            let x = device.linear("proj_in", &z, tokens, 64)?;
            device.op(Op::Prepend, &[&time, &x], rows, WIDTH, 0)?
        };
        device.streamed.clear();
        let mut cond = Flow {
            x: x.clone(),
            skip: Vec::new(),
        };
        let mut uncond = Flow {
            x,
            skip: Vec::new(),
        };
        for block in 0..BLOCKS {
            device.block(
                block,
                &mut cond,
                rows,
                Some(&image),
                image_rows,
                &mut image_kv,
            )?;
            if use_guidance {
                device.block(
                    block,
                    &mut uncond,
                    rows,
                    zero.as_ref(),
                    image_rows,
                    &mut null_kv,
                )?;
            }
            if !retain_image_kv {
                image_kv[block] = None;
                null_kv[block] = None;
            }
            device.submit(false)?;
            device.streamed.clear();
        }
        let pred = device.output(&cond.x, tokens)?;
        let null = if use_guidance {
            device.output(&uncond.x, tokens)?
        } else {
            device.dummy.clone()
        };
        z = device.element(
            Op::Step,
            &[&z, &pred, &null],
            tokens,
            64,
            0,
            [options.guidance as f32, (1. / options.steps as f64) as f32],
        )?;
        device.submit(true)?;
        device.streamed.clear();
        eprintln!(
            "TripoSG Vulkan denoising {}/{}: {:.2}s ({:.0} MiB cached, {:.0} MiB peak buffers)",
            i + 1,
            options.steps,
            start.elapsed().as_secs_f64(),
            device.cache_bytes as f64 / MIB as f64,
            device.peak as f64 / MIB as f64
        );
        progress(i + 1)?;
    }
    let out = read_back(&mut device, &z, tokens * 64)?;
    Ok(Tensor::from_vec(out, (tokens, 64), CPU)?)
}

fn read_back(device: &mut Resident<'_>, data: &Data, len: usize) -> Result<Vec<f32>> {
    let size = rows_bytes(len, 1);
    device.charge(size)?;
    let gpu = device.gpu;
    let download = buffer(gpu.device(), size, Usage::MAP_READ | Usage::COPY_DST, false);
    let (tx, rx) = mpsc::sync_channel(1);
    let encoder = device.encoder();
    encoder.copy_buffer_to_buffer(data, 0, &download, 0, size);
    encoder.map_buffer_on_submit(&download, wgpu::MapMode::Read, .., move |result| {
        let _ = tx.send(result);
    });
    device.submit(false)?;
    gpu.device().poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    let mapped = download.get_mapped_range(..)?;
    let out = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
    drop(mapped);
    download.unmap();
    Ok(out)
}

#[cfg(test)]
mod batch_tests {
    use super::*;

    #[test]
    fn mesh_batches_respect_working_memory_and_device_limits() {
        assert_eq!(mesh_tile_batch(1024 * MIB, 64 * MIB, 65535), 4096);
        assert_eq!(mesh_tile_batch(512 * MIB, 64 * MIB, 65535), 2048);
        assert_eq!(mesh_tile_batch(511 * MIB, 64 * MIB, 65535), 1024);
        assert_eq!(mesh_tile_batch(4096 * MIB, 32 * MIB, 65535), 2048);
        assert_eq!(mesh_tile_batch(4096 * MIB, 64 * MIB, 2048), 2048);
    }
}
