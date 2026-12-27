//! Vulkan denoising. Keep all transformer activations on the device, and
//! stream F32 weights at block boundaries when the entire model won't fit.

use mage_inference::resident::transformer::{
    Data, Op, Resident as Engine, WeightSource, read_back, rows_bytes,
};
use std::time::Instant;
impl WeightSource for Weights {
    fn f32_shape(&self, name: &str) -> Result<&[usize]> {
        self.f32_shape(name)
    }
    fn read_f32_bytes(&self, name: &str, dest: &mut [u8]) -> Result<&[usize]> {
        self.read_f32_bytes(name, dest)
    }
    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}
struct Resident<'a> {
    inner: Engine<'a>,
    weights: &'a Weights,
    gpu: &'a Vulkan,
}
impl<'a> std::ops::Deref for Resident<'a> {
    type Target = Engine<'a>;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}
impl std::ops::DerefMut for Resident<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}
use super::{CPU, EPS, Options, Result, Tensor, Weights, f32_slice};
use crate::gpu::Vulkan;

const MIB: u64 = 1 << 20;
const BLOCKS: usize = 21;
const WIDTH: usize = 2048;
const HEADS: usize = 16;
const CHANNELS: usize = WIDTH / HEADS;

type ImageKeys = [Option<(Data, Data)>; BLOCKS];

struct Flow {
    x: Data,
    skip: Vec<Data>,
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
        let inner = Engine::with_budget(
            gpu,
            weights,
            limit,
            reserve,
            stage,
            std::env::var_os("TRIPOSG_VULKAN_F32").is_none(),
        )?;
        Ok(Self {
            inner,
            gpu,
            weights,
        })
    }
    fn norm(&mut self, name: &str, x: &Data, rows: usize) -> Result<Data> {
        self.norm_width(name, x, rows, WIDTH, EPS)
    }

    fn head_norm(&mut self, name: &str, x: &Data, rows: usize) -> Result<Data> {
        let scale = self.weight(&format!("{name}.weight"))?;
        self.element(Op::Rms, &[x, &scale], rows * HEADS, CHANNELS, 0, [EPS, 0.])
    }

    fn unpack<const N: usize>(&mut self, inputs: [&Data; N], rows: usize) -> Result<[Data; N]> {
        self.unpack_width(inputs, rows, WIDTH)
    }
    fn attention(&mut self, q: &Data, k: &Data, v: &Data, nq: usize, nk: usize) -> Result<Data> {
        self.attention_heads(q, k, v, [nq, nk], HEADS)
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
            self.device.limit().saturating_sub(self.device.allocated()),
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
            let h = device.norm_width(&format!("{p}.norm1"), &z, tokens, Self::WIDTH, EPS)?;
            let attn = format!("{p}.attn1");
            let q = device.linear(&format!("{attn}.to_q"), &h, tokens, Self::WIDTH)?;
            let (k, v) = Self::kv(&mut device, &attn, &h, tokens)?;
            let [q, k, v] = device.unpack_width([&q, &k, &v], tokens, Self::WIDTH)?;
            z = Self::attend(&mut device, &attn, &z, [&q, &k, &v], [tokens, tokens])?;
            z = Self::ffn(&mut device, &p, &z, tokens)?;
            device.submit(true)?;
            device.clear_streamed();
            progress(i + 1)?;
        }
        let attn = format!("{}.attn2", Self::LAST);
        let h = device.norm_width(&format!("{attn}.norm_cross"), &z, tokens, Self::WIDTH, EPS)?;
        let (k, v) = Self::kv(&mut device, &attn, &h, tokens)?;
        let [keys, values] = device.unpack_width([&k, &v], tokens, Self::WIDTH)?;
        device.submit(true)?;
        device.clear_streamed();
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
        let h = device.norm_width(&format!("{path}.norm3"), x, rows, Self::WIDTH, EPS)?;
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
        let h = device.norm_width("decoder.blocks.16.norm2", &x, rows, Self::WIDTH, EPS)?;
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
        let x = device.norm_width("decoder.norm_out", &x, rows, Self::WIDTH, EPS)?;
        let out = device.linear("decoder.proj_out", &x, rows, Self::WIDTH)?;
        let mut values = read_back(device, &out, rows)?;
        device.clear_streamed();
        values.iter_mut().for_each(|x| *x = -*x);
        Ok(values)
    }
}

#[test]
fn mesh_batches_respect_working_memory_and_device_limits() {
    assert_eq!(mesh_tile_batch(1024 * MIB, 64 * MIB, 65535), 4096);
    assert_eq!(mesh_tile_batch(512 * MIB, 64 * MIB, 65535), 2048);
    assert_eq!(mesh_tile_batch(511 * MIB, 64 * MIB, 65535), 1024);
    assert_eq!(mesh_tile_batch(4096 * MIB, 32 * MIB, 65535), 2048);
    assert_eq!(mesh_tile_batch(4096 * MIB, 64 * MIB, 2048), 2048);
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
    let retain_image_kv = device.limit() > 1024 * MIB;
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
        device.clear_streamed();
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
            device.clear_streamed();
        }
        let pred = device.output(&cond.x, tokens)?;
        let null = if use_guidance {
            device.output(&uncond.x, tokens)?
        } else {
            device.dummy()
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
        device.clear_streamed();
        eprintln!(
            "TripoSG Vulkan denoising {}/{}: {:.2}s ({:.0} MiB cached, {:.0} MiB peak buffers)",
            i + 1,
            options.steps,
            start.elapsed().as_secs_f64(),
            device.cache_bytes() as f64 / MIB as f64,
            device.peak() as f64 / MIB as f64
        );
        progress(i + 1)?;
    }
    let out = read_back(&mut device, &z, tokens * 64)?;
    Ok(Tensor::from_vec(out, (tokens, 64), CPU)?)
}
