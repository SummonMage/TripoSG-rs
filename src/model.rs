use std::{
    cell::RefCell,
    collections::HashMap,
    error::Error,
    fs::File,
    io::{Read, Seek, SeekFrom},
    ops::ControlFlow,
    path::Path,
    time::Instant,
};

use candle_core::{Device, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Linear, Module, ops};
use image::{GenericImageView, RgbaImage, imageops};

use crate::{mesh::Mesh, noise::Noise, surface};

#[cfg(feature = "vulkan")]
#[path = "resident.rs"]
mod resident;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
const CPU: &Device = &Device::Cpu;
const EPS: f32 = 1e-5;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub steps: usize,
    pub tokens: usize,
    pub resolution: usize,
    pub seed: u32,
    pub guidance: f64,
    pub vulkan: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            steps: 50,
            tokens: 2048,
            resolution: 128,
            seed: 0,
            guidance: 7.0,
            vulkan: false,
        }
    }
}

impl Options {
    pub fn validate(&self) -> Result<()> {
        if !(1..=1000).contains(&self.steps)
            || !(1..=2048).contains(&self.tokens)
            || !valid_resolution(self.resolution)
            || !self.guidance.is_finite()
            || self.guidance < 1.
        {
            return Err(
                "expected steps 1..1000, tokens 1..2048, resolution 8..128 or one of 256, 512, 1024, 1536, 2048, and finite guidance >= 1"
                    .into(),
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stage {
    Preparing,
    Encoding,
    Denoising,
    Decoding,
    Extracting,
}

pub use crate::surface::ExtractionStats;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Progress {
    pub stage: Stage,
    pub completed: usize,
    pub total: Option<usize>,
    pub extraction: Option<ExtractionStats>,
}

impl Progress {
    fn extracting(percent: usize, stats: ExtractionStats) -> Self {
        Self {
            stage: Stage::Extracting,
            completed: percent,
            total: Some(100),
            extraction: Some(stats),
        }
    }
}

#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TripoSG generation cancelled")
    }
}

impl std::error::Error for Cancelled {}

#[derive(serde::Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

struct Weights {
    file: RefCell<File>,
    base: u64,
    len: u64,
    tensors: HashMap<String, TensorInfo>,
}

impl Weights {
    fn open(root: &Path, file: &str) -> Result<Self> {
        let path = root.join(file);
        let mut file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let len = file.metadata()?.len();
        let mut size = [0; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        if size > 16 * 1024 * 1024 || len < 8 + size {
            return Err("invalid safetensors header size".into());
        }
        let mut header = vec![0; size as usize];
        file.read_exact(&mut header)?;
        let mut header: HashMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
        header.remove("__metadata__");
        let tensors = header
            .into_iter()
            .map(|(name, info)| Ok((name, serde_json::from_value(info)?)))
            .collect::<serde_json::Result<_>>()?;
        Ok(Self {
            file: RefCell::new(file),
            base: size + 8,
            len,
            tensors,
        })
    }

    fn f32_info(&self, name: &str) -> Result<&TensorInfo> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        let [start, end] = info.data_offsets;
        let bytes = info
            .shape
            .iter()
            .try_fold(4u64, |n, &d| n.checked_mul(d as u64));
        if info.dtype != "F32"
            || end.checked_sub(start) != bytes
            || bytes.is_none()
            || end > self.len - self.base
        {
            return Err(format!("invalid F32 tensor {name}").into());
        }
        Ok(info)
    }

    #[cfg(feature = "vulkan")]
    fn f32_shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.f32_info(name)?.shape)
    }

    /// Read exact little-endian F32 checkpoint bytes into caller-owned staging memory.
    fn read_f32_bytes(&self, name: &str, dest: &mut [u8]) -> Result<&[usize]> {
        let info = self.f32_info(name)?;
        let [start, end] = info.data_offsets;
        if dest.len() as u64 != end - start {
            return Err(format!("incorrect destination size for F32 tensor {name}").into());
        }
        let mut file = self.file.borrow_mut();
        file.seek(SeekFrom::Start(self.base + start))?;
        file.read_exact(dest)?;
        Ok(&info.shape)
    }

    fn get(&self, name: &str) -> Result<Tensor> {
        let [start, end] = self.f32_info(name)?.data_offsets;
        let mut data = vec![0.0f32; usize::try_from((end - start) / 4)?];
        let shape = self.read_f32_bytes(name, bytemuck::cast_slice_mut(&mut data))?;
        #[cfg(target_endian = "big")]
        for value in &mut data {
            *value = f32::from_bits(u32::from_le(value.to_bits()));
        }
        Ok(Tensor::from_vec(data, shape, CPU)?)
    }

    fn linear(&self, name: &str) -> Result<Linear> {
        let weight = self.get(&format!("{name}.weight"))?;
        let bias = format!("{name}.bias");
        let bias = if self.tensors.contains_key(&bias) {
            Some(self.get(&bias)?)
        } else {
            None
        };
        Ok(Linear::new(weight, bias))
    }

    fn project(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        Ok(self.linear(name)?.forward(x)?)
    }

    fn norm(&self, name: &str, x: &Tensor, eps: f32) -> Result<Tensor> {
        let weight = self.get(&format!("{name}.weight"))?;
        let bias = format!("{name}.bias");
        let bias = if self.tensors.contains_key(&bias) {
            self.get(&bias)?
        } else {
            weight.zeros_like()?
        };
        Ok(ops::layer_norm(&x.contiguous()?, &weight, &bias, eps)?)
    }
}

struct Attention {
    #[cfg(feature = "vulkan")]
    gpu: Option<crate::gpu::Vulkan>,
    #[cfg(feature = "vulkan")]
    vram_limit_bytes: Option<u64>,
}

impl Attention {
    #[cfg(test)]
    fn open(vulkan: bool) -> Result<Self> {
        Self::open_with_limit(
            vulkan,
            None,
            #[cfg(feature = "vulkan")]
            None,
        )
    }

    fn open_with_limit(
        vulkan: bool,
        vram_limit_bytes: Option<u64>,
        #[cfg(feature = "vulkan")] adapter: Option<&wgpu::AdapterInfo>,
    ) -> Result<Self> {
        if !vulkan && vram_limit_bytes.is_some() {
            return Err("a Vulkan buffer budget requires Vulkan inference".into());
        }
        #[cfg(not(feature = "vulkan"))]
        if vulkan {
            return Err("--vulkan requires building with --features vulkan".into());
        }
        Ok(Self {
            #[cfg(feature = "vulkan")]
            gpu: if vulkan {
                Some(open_vulkan(adapter)?)
            } else {
                None
            },
            #[cfg(feature = "vulkan")]
            vram_limit_bytes,
        })
    }

    fn run(&self, q: Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Result<Tensor> {
        let (nq, width) = q.dims2()?;
        let nk = k.dim(0)?;
        let d = width / heads;
        let split = |x: &Tensor, n| x.reshape((n, heads, d))?.transpose(0, 1)?.contiguous();
        let q = split(&q, nq)?;
        let k = split(k, nk)?;
        let v = split(v, nk)?;
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &self.gpu {
            use crate::attention::AttentionShape;
            let shape = AttentionShape {
                heads,
                query_tokens: nq,
                key_tokens: nk,
                channels: d,
            };
            if let Some(limit) = self.vram_limit_bytes {
                let required = ((3 * nq + 2 * nk) * width * size_of::<f32>() + 16) as u64;
                if required > limit {
                    return Err(format!(
                        "Vulkan attention requires {required} buffer bytes, exceeding the {limit}-byte limit"
                    )
                    .into());
                }
            }
            let (qs, ql) = q.storage_and_layout();
            let (ks, kl) = k.storage_and_layout();
            let (vs, vl) = v.storage_and_layout();
            let out = gpu.attention(
                shape,
                f32_slice(&qs, ql)?,
                f32_slice(&ks, kl)?,
                f32_slice(&vs, vl)?,
            )?;
            return Ok(Tensor::from_vec(out, (heads, nq, d), CPU)?
                .transpose(0, 1)?
                .reshape((nq, width))?);
        }
        // Bound the CPU score buffer even when the user requests more tokens.
        let mut out = Vec::new();
        for start in (0..nq).step_by(128) {
            let q = q.narrow(1, start, (nq - start).min(128))?.contiguous()?;
            let scores = (q.matmul(&k.transpose(1, 2)?)? / (d as f64).sqrt())?;
            out.push(
                ops::softmax_last_dim(&scores)?
                    .matmul(&v)?
                    .transpose(0, 1)?
                    .reshape((q.dim(1)?, width))?,
            );
        }
        Ok(Tensor::cat(&out, 0)?)
    }
}

#[cfg(feature = "vulkan")]
fn open_vulkan(adapter: Option<&wgpu::AdapterInfo>) -> Result<crate::gpu::Vulkan> {
    let Some(adapter) = adapter else {
        return Ok(crate::gpu::Vulkan::open_with_cooperative_matrix(
            None, false, true,
        )?);
    };
    let adapters = crate::gpu::enumerate();
    let mut matches = adapters
        .iter()
        .enumerate()
        .filter(|(_, info)| *info == adapter);
    let (index, _) = matches
        .next()
        .ok_or_else(|| format!("selected Vulkan adapter not found: {}", adapter.name))?;
    // Multiple ICD manifests can expose the same physical GPU. When a
    // PCI address is available, matching records refer to the same GPU.
    if adapter.device_pci_bus_id.is_empty() && matches.next().is_some() {
        return Err(format!("selected Vulkan adapter is ambiguous: {}", adapter.name).into());
    }
    let gpu = crate::gpu::Vulkan::open_with_cooperative_matrix(Some(index), false, true)?;
    if gpu.info() != adapter {
        return Err(format!("selected Vulkan adapter changed: {}", adapter.name).into());
    }
    Ok(gpu)
}

fn pixels(rgba: &RgbaImage) -> Result<Tensor> {
    // Reuse the alpha-mask crop, but composite onto the white background used
    // by TripoSG before applying the DINOv2 processor's 256 -> 224 center crop.
    let inverted = RgbaImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0;
        image::Rgba([255 - r, 255 - g, 255 - b, a])
    });
    // Upstream leaves 10% of the foreground extent on each side. The smaller
    // TRELLIS margin would clip the subject after DINOv2's center crop.
    let mut rgb = crate::input::crop_masked_with_margin(&inverted, 1.2)?;
    imageops::invert(&mut rgb);
    let resized = imageops::resize(&rgb, 256, 256, imageops::FilterType::CatmullRom);
    let crop = imageops::crop_imm(&resized, 16, 16, 224, 224);
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];
    let mut data = Vec::with_capacity(3 * 224 * 224);
    for c in 0..3 {
        for y in 0..224 {
            for x in 0..224 {
                data.push((f32::from(crop.get_pixel(x, y)[c]) / 255. - mean[c]) / std[c]);
            }
        }
    }
    Ok(Tensor::from_vec(data, (1, 3, 224, 224), CPU)?)
}

const ENCODER_LAYERS: usize = 24;

fn encode(
    w: &Weights,
    a: &Attention,
    pixels: &Tensor,
    mut progress: impl FnMut(usize) -> Result<()>,
) -> Result<Tensor> {
    let p = "embeddings.patch_embeddings.projection";
    let patches = Conv2d::new(
        w.get(&format!("{p}.weight"))?,
        Some(w.get(&format!("{p}.bias"))?),
        Conv2dConfig {
            stride: 14,
            ..Default::default()
        },
    )
    .forward(pixels)?
    .reshape((1024, 256))?
    .transpose(0, 1)?;
    let cls = w.get("embeddings.cls_token")?.reshape((1, 1024))?;
    let pos = w
        .get("embeddings.position_embeddings")?
        .reshape((1370, 1024))?;
    let grid = pos.narrow(0, 1, 1369)?.to_vec2::<f32>()?;
    let mut resized = Vec::with_capacity(256 * 1024);
    // DINOv2 interpolates its learned 37x37 grid with PyTorch bicubic
    // (a = -0.75, no antialiasing, align_corners=false).
    let cubic = |x: f32| {
        let x = x.abs();
        if x <= 1. {
            ((1.25 * x - 2.25) * x) * x + 1.
        } else if x < 2. {
            ((-0.75 * x + 3.75) * x - 6.) * x + 3.
        } else {
            0.
        }
    };
    for y in 0..16 {
        for x in 0..16 {
            let src = |i| (i as f32 + 0.5) * 37. / 16. - 0.5;
            let (sx, sy) = (src(x), src(y));
            let mut row = vec![0f32; 1024];
            for iy in (sy.floor() as i32 - 1)..=(sy.floor() as i32 + 2) {
                for ix in (sx.floor() as i32 - 1)..=(sx.floor() as i32 + 2) {
                    let weight = cubic(sx - ix as f32) * cubic(sy - iy as f32);
                    let i = (iy.clamp(0, 36) * 37 + ix.clamp(0, 36)) as usize;
                    for (v, p) in row.iter_mut().zip(&grid[i]) {
                        *v += weight * p;
                    }
                }
            }
            resized.extend(row);
        }
    }
    let pos = Tensor::cat(
        &[
            pos.narrow(0, 0, 1)?,
            Tensor::from_vec(resized, (256, 1024), CPU)?,
        ],
        0,
    )?;
    let mut x = (Tensor::cat(&[cls, patches], 0)? + pos)?;
    for i in 0..ENCODER_LAYERS {
        let p = format!("encoder.layer.{i}");
        let h = w.norm(&format!("{p}.norm1"), &x, 1e-6)?;
        let q = w.project(&format!("{p}.attention.attention.query"), &h)?;
        let k = w.project(&format!("{p}.attention.attention.key"), &h)?;
        let v = w.project(&format!("{p}.attention.attention.value"), &h)?;
        let h = a.run(q, &k, &v, 16)?;
        let h = w.project(&format!("{p}.attention.output.dense"), &h)?;
        x = (x + h.broadcast_mul(&w.get(&format!("{p}.layer_scale1.lambda1"))?)?)?;
        let h = w.norm(&format!("{p}.norm2"), &x, 1e-6)?;
        let h = w.project(&format!("{p}.mlp.fc1"), &h)?.gelu_erf()?;
        let h = w.project(&format!("{p}.mlp.fc2"), &h)?;
        x = (x + h.broadcast_mul(&w.get(&format!("{p}.layer_scale2.lambda1"))?)?)?;
        progress(i + 1)?;
    }
    w.norm("layernorm", &x, 1e-6)
}

struct ProjectedAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
    rms: Option<(Tensor, Tensor)>,
}

// The checkpoint packs QKV (or cross-attention KV) by head across
// the concatenated projection outputs, not within each projection.
fn unpack_heads<const N: usize>(parts: [&Tensor; N], heads: usize) -> Result<[Tensor; N]> {
    let (rows, width) = parts[0].dims2()?;
    unpack_head_tensor(Tensor::cat(&parts, 1)?, rows, width, heads)
}

fn unpack_head_tensor<const N: usize>(
    packed: Tensor,
    rows: usize,
    width: usize,
    heads: usize,
) -> Result<[Tensor; N]> {
    let dim = width / heads;
    let packed = packed.reshape((rows, heads, N, dim))?;
    let unpack = |i| -> Result<Tensor> {
        Ok(packed
            .narrow(2, i, 1)?
            .contiguous()?
            .reshape((rows, width))?)
    };
    let result = (0..N).map(unpack).collect::<Result<Vec<_>>>()?;
    result.try_into().map_err(|_| "invalid QKV layout".into())
}

fn head_rms(x: Tensor, scale: &Tensor, heads: usize) -> Result<Tensor> {
    let shape = x.dims2()?;
    Ok(
        ops::rms_norm(&x.reshape((shape.0 * heads, shape.1 / heads))?, scale, EPS)?
            .reshape(shape)?,
    )
}

impl ProjectedAttention {
    fn load(w: &Weights, p: &str, heads: usize, qk_norm: bool) -> Result<Self> {
        Ok(Self {
            q: w.linear(&format!("{p}.to_q"))?,
            k: w.linear(&format!("{p}.to_k"))?,
            v: w.linear(&format!("{p}.to_v"))?,
            out: w.linear(&format!("{p}.to_out.0"))?,
            heads,
            rms: if qk_norm {
                Some((
                    w.get(&format!("{p}.norm_q.weight"))?,
                    w.get(&format!("{p}.norm_k.weight"))?,
                ))
            } else {
                None
            },
        })
    }

    fn norm(&self, x: Tensor, scale: &Tensor) -> Result<Tensor> {
        head_rms(x, scale, self.heads)
    }

    fn kv(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let [k, v] = unpack_heads([&self.k.forward(x)?, &self.v.forward(x)?], self.heads)?;
        Ok((self.normalize_key(k)?, v))
    }

    fn normalize_key(&self, k: Tensor) -> Result<Tensor> {
        if let Some((_, scale)) = &self.rms {
            return self.norm(k, scale);
        }
        Ok(k)
    }

    fn query(&self, a: &Attention, x: &Tensor, kv: &(Tensor, Tensor)) -> Result<Tensor> {
        self.attend(a, self.q.forward(x)?, &kv.0, &kv.1)
    }

    fn self_attention(&self, a: &Attention, x: &Tensor) -> Result<Tensor> {
        let [q, k, v] = unpack_heads(
            [self.q.forward(x)?, self.k.forward(x)?, self.v.forward(x)?].each_ref(),
            self.heads,
        )?;
        self.attend(a, q, &self.normalize_key(k)?, &v)
    }

    fn attend(&self, a: &Attention, mut q: Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        if let Some((scale, _)) = &self.rms {
            q = self.norm(q, scale)?;
        }
        Ok(self.out.forward(&a.run(q, k, v, self.heads)?)?)
    }
}

fn ffn(w: &Weights, p: &str, x: &Tensor) -> Result<Tensor> {
    let h = w.norm(&format!("{p}.norm3"), x, EPS)?;
    let h = w.project(&format!("{p}.ff.net.0.proj"), &h)?.gelu_erf()?;
    Ok((x + w.project(&format!("{p}.ff.net.2"), &h)?)?)
}

type ImageKv = [Option<(Tensor, Tensor)>; 21];

struct FlowWeights<'a> {
    weights: &'a Weights,
    small: RefCell<HashMap<String, Tensor>>,
    #[cfg(feature = "vulkan")]
    projections: RefCell<Option<crate::f32_projection::Projections<'a>>>,
}

impl<'a> FlowWeights<'a> {
    fn new(weights: &'a Weights, _attention: &'a Attention) -> Self {
        #[cfg(feature = "vulkan")]
        let projections = _attention.gpu.as_ref().and_then(|gpu| {
            match crate::f32_projection::Projections::new(gpu, _attention.vram_limit_bytes) {
                Ok(projections) => projections,
                Err(error) => {
                    eprintln!("Vulkan flow projections unavailable: {error}");
                    None
                }
            }
        });
        Self {
            weights,
            small: RefCell::new(HashMap::new()),
            #[cfg(feature = "vulkan")]
            projections: RefCell::new(projections),
        }
    }

    fn get(&self, name: &str) -> Result<Tensor> {
        if let Some(tensor) = self.small.borrow().get(name) {
            return Ok(tensor.clone());
        }
        let tensor = self.weights.get(name)?;
        if tensor.elem_count() <= 2048 {
            self.small
                .borrow_mut()
                .insert(name.to_owned(), tensor.clone());
        }
        Ok(tensor)
    }

    fn norm(&self, name: &str, x: &Tensor, eps: f32) -> Result<Tensor> {
        let weight = self.get(&format!("{name}.weight"))?;
        let bias = self.get(&format!("{name}.bias"))?;
        Ok(ops::layer_norm(&x.contiguous()?, &weight, &bias, eps)?)
    }

    fn bias(&self, name: &str) -> Result<Option<Tensor>> {
        let bias = format!("{name}.bias");
        if self.weights.tensors.contains_key(&bias) {
            Ok(Some(self.get(&bias)?))
        } else {
            Ok(None)
        }
    }

    fn project(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let weight = format!("{name}.weight");
        #[cfg(feature = "vulkan")]
        {
            let (rows, inner) = x.dims2()?;
            let shape = &self
                .weights
                .tensors
                .get(&weight)
                .ok_or("missing flow projection")?
                .shape;
            let &[cols, weight_inner] = shape.as_slice() else {
                return Err("invalid flow projection shape".into());
            };
            if weight_inner != inner {
                return Err("flow projection width mismatch".into());
            }
            let mut cache = self.projections.borrow_mut();
            if rows >= 64
                && cols >= 512
                && inner >= 512
                && let Some(gpu) = cache
                    .as_mut()
                    .filter(|gpu| gpu.fits(name, rows, cols, inner))
            {
                let matrix = if gpu.contains(name) {
                    None
                } else {
                    Some(self.weights.get(&weight)?)
                };
                let x = x.contiguous()?;
                let (storage, layout) = x.storage_and_layout();
                let input = f32_slice(&storage, layout)?;
                let result = if let Some(matrix) = matrix.as_ref() {
                    let (storage, layout) = matrix.storage_and_layout();
                    gpu.project(
                        name,
                        input,
                        Some(f32_slice(&storage, layout)?),
                        rows,
                        cols,
                        inner,
                    )
                } else {
                    gpu.project(name, input, None, rows, cols, inner)
                };
                match result {
                    Ok(output) => {
                        let output = Tensor::from_vec(output, (rows, cols), CPU)?;
                        return match self.bias(name)? {
                            Some(bias) => Ok(output.broadcast_add(&bias)?),
                            None => Ok(output),
                        };
                    }
                    Err(error) => {
                        eprintln!("Vulkan flow projection failed; continuing on CPU: {error}");
                        *cache = None;
                    }
                }
            }
        }
        Ok(Linear::new(self.weights.get(&weight)?, self.bias(name)?).forward(x)?)
    }

    fn self_qkv(&self, name: &str, x: &Tensor, heads: usize) -> Result<[Tensor; 3]> {
        let names = ["to_q", "to_k", "to_v"].map(|part| format!("{name}.{part}"));
        #[cfg(feature = "vulkan")]
        {
            let (rows, inner) = x.dims2()?;
            let width = self
                .weights
                .tensors
                .get(&format!("{}.weight", names[0]))
                .and_then(|weight| weight.shape.first().copied())
                .unwrap_or(0);
            let shapes_match = names.iter().all(|name| {
                self.weights
                    .tensors
                    .get(&format!("{name}.weight"))
                    .is_some_and(|meta| meta.shape == [width, inner])
            });
            let mut cache = self.projections.borrow_mut();
            if rows >= 64
                && width >= 512
                && inner >= 512
                && shapes_match
                && let Some(gpu) = cache
                    .as_mut()
                    .filter(|gpu| gpu.fits(name, rows, 3 * width, inner))
            {
                let matrix = if gpu.contains(name) {
                    None
                } else {
                    let matrices = names
                        .iter()
                        .map(|name| self.weights.get(&format!("{name}.weight")))
                        .collect::<Result<Vec<_>>>()?;
                    Some(Tensor::cat(&matrices, 0)?)
                };
                let x = x.contiguous()?;
                let (xs, xl) = x.storage_and_layout();
                let input = f32_slice(&xs, xl)?;
                let result = if let Some(matrix) = matrix.as_ref() {
                    let (ws, wl) = matrix.storage_and_layout();
                    gpu.project(
                        name,
                        input,
                        Some(f32_slice(&ws, wl)?),
                        rows,
                        3 * width,
                        inner,
                    )
                } else {
                    gpu.project(name, input, None, rows, 3 * width, inner)
                };
                match result {
                    Ok(output) => {
                        let mut output = Tensor::from_vec(output, (rows, 3 * width), CPU)?;
                        let bias = names
                            .iter()
                            .map(|name| self.bias(name))
                            .collect::<Result<Vec<_>>>()?;
                        if bias.iter().any(Option::is_some) {
                            let bias = bias
                                .into_iter()
                                .map(|bias| match bias {
                                    Some(bias) => Ok(bias),
                                    None => Ok(Tensor::zeros(width, candle_core::DType::F32, CPU)?),
                                })
                                .collect::<Result<Vec<_>>>()?;
                            output = output.broadcast_add(&Tensor::cat(&bias, 0)?)?;
                        }
                        return unpack_head_tensor(output, rows, width, heads);
                    }
                    Err(error) => {
                        eprintln!("Vulkan flow projection failed; continuing on CPU: {error}");
                        *cache = None;
                    }
                }
            }
        }
        unpack_heads(
            [
                self.project(&names[0], x)?,
                self.project(&names[1], x)?,
                self.project(&names[2], x)?,
            ]
            .each_ref(),
            heads,
        )
    }
}

#[cfg(feature = "vulkan")]
fn f32_slice<'a>(
    storage: &'a candle_core::Storage,
    layout: &candle_core::Layout,
) -> Result<&'a [f32]> {
    match (storage, layout.contiguous_offsets()) {
        (candle_core::Storage::Cpu(candle_core::CpuStorage::F32(data)), Some((start, end))) => {
            Ok(&data[start..end])
        }
        _ => Err("expected contiguous CPU F32 projection data".into()),
    }
}

fn flow(
    w: &FlowWeights<'_>,
    a: &Attention,
    z: &Tensor,
    image: &Tensor,
    t: f64,
    image_kv: &mut ImageKv,
) -> Result<Tensor> {
    let mut time = vec![0f32; 2048];
    for i in 0..1024 {
        let phase = t * (-10000f64.ln() * i as f64 / 1024.).exp();
        time[i] = phase.sin() as f32;
        time[1024 + i] = phase.cos() as f32;
    }
    let time = Tensor::from_vec(time, (1, 2048), CPU)?;
    let time = w.project("time_proj.linear_1", &time)?.gelu_erf()?;
    let time = w.project("time_proj.linear_2", &time)?;
    let mut x = Tensor::cat(&[time, w.project("proj_in", z)?], 0)?;
    let mut skip = Vec::new();
    for (i, kv) in image_kv.iter_mut().enumerate() {
        let p = format!("blocks.{i}");
        if i > 10 {
            let cat = Tensor::cat(&[skip.pop().ok_or("missing flow skip")?, x], 1)?;
            x = w.norm(
                &format!("{p}.skip_norm"),
                &w.project(&format!("{p}.skip_linear"), &cat)?,
                EPS,
            )?;
        }
        let h = w.norm(&format!("{p}.norm1"), &x, EPS)?;
        let sa = format!("{p}.attn1");
        let [q, k, v] = w.self_qkv(&sa, &h, 16)?;
        let q = head_rms(q, &w.get(&format!("{sa}.norm_q.weight"))?, 16)?;
        let k = head_rms(k, &w.get(&format!("{sa}.norm_k.weight"))?, 16)?;
        x = (x + w.project(&format!("{sa}.to_out.0"), &a.run(q, &k, &v, 16)?)?)?;
        let h = w.norm(&format!("{p}.norm2"), &x, EPS)?;
        let cross = format!("{p}.attn2");
        // The image and this block's weights do not change across steps.
        if kv.is_none() {
            let [k, v] = unpack_heads(
                [
                    &w.project(&format!("{cross}.to_k"), image)?,
                    &w.project(&format!("{cross}.to_v"), image)?,
                ],
                16,
            )?;
            let k = head_rms(k, &w.get(&format!("{cross}.norm_k.weight"))?, 16)?;
            *kv = Some((k, v));
        }
        let (k, v) = kv.as_ref().ok_or("missing image key/value projections")?;
        let q = head_rms(
            w.project(&format!("{cross}.to_q"), &h)?,
            &w.get(&format!("{cross}.norm_q.weight"))?,
            16,
        )?;
        x = (x + w.project(&format!("{cross}.to_out.0"), &a.run(q, k, v, 16)?)?)?;
        let h = w.norm(&format!("{p}.norm3"), &x, EPS)?;
        let h = w.project(&format!("{p}.ff.net.0.proj"), &h)?.gelu_erf()?;
        x = (x + w.project(&format!("{p}.ff.net.2"), &h)?)?;
        if i < 10 {
            skip.push(x.clone());
        }
    }
    let x = w
        .norm("norm_out", &x, EPS)?
        .narrow(0, 1, z.dim(0)?)?
        .contiguous()?;
    w.project("proj_out", &x)
}

struct DecoderBlock {
    attn: ProjectedAttention,
    kv: (Tensor, Tensor),
    norm2: (Tensor, Tensor),
    norm3: (Tensor, Tensor),
    up: Linear,
    down: Linear,
}

struct Decoder {
    block: DecoderBlock,
    input: Linear,
    output: Linear,
    norm: (Tensor, Tensor),
}

impl Decoder {
    fn load(
        w: &Weights,
        a: &Attention,
        z: &Tensor,
        mut progress: impl FnMut(usize) -> Result<()>,
    ) -> Result<Self> {
        let mut z = w.project("post_quant", z)?;
        let norm = |p: &str| -> Result<_> {
            Ok((w.get(&format!("{p}.weight"))?, w.get(&format!("{p}.bias"))?))
        };
        for i in 0..16 {
            let p = format!("decoder.blocks.{i}");
            let attn = ProjectedAttention::load(w, &format!("{p}.attn1"), 8, false)?;
            let h = w.norm(&format!("{p}.norm1"), &z, EPS)?;
            z = (z + attn.self_attention(a, &h)?)?;
            z = ffn(w, &p, &z)?;
            progress(i + 1)?;
        }
        let p = "decoder.blocks.16";
        let attn_path = format!("{p}.attn2");
        let attn = ProjectedAttention::load(w, &attn_path, 8, false)?;
        let kv = attn.kv(&w.norm(&format!("{attn_path}.norm_cross"), &z, EPS)?)?;
        progress(17)?;
        Ok(Self {
            block: DecoderBlock {
                attn,
                kv,
                norm2: norm(&format!("{p}.norm2"))?,
                norm3: norm(&format!("{p}.norm3"))?,
                up: w.linear(&format!("{p}.ff.net.0.proj"))?,
                down: w.linear(&format!("{p}.ff.net.2"))?,
            },
            input: w.linear("decoder.proj_query")?,
            output: w.linear("decoder.proj_out")?,
            norm: norm("decoder.norm_out")?,
        })
    }

    fn eval(&self, a: &Attention, points: &[[f32; 3]]) -> Result<Vec<f32>> {
        let mut x = self.input.forward(&Tensor::from_vec(
            query_features(points),
            (points.len(), 51),
            CPU,
        )?)?;
        let b = &self.block;
        let h = ops::layer_norm(&x, &b.norm2.0, &b.norm2.1, EPS)?;
        x = (x + b.attn.query(a, &h, &b.kv)?)?;
        let h = ops::layer_norm(&x, &b.norm3.0, &b.norm3.1, EPS)?;
        x = (x + b.down.forward(&b.up.forward(&h)?.gelu_erf()?)?)?;
        let x = ops::layer_norm(&x, &self.norm.0, &self.norm.1, EPS)?;
        Ok(self.output.forward(&x)?.neg()?.flatten_all()?.to_vec1()?)
    }
}

fn query_features(points: &[[f32; 3]]) -> Vec<f32> {
    let mut data = Vec::with_capacity(points.len() * 51);
    for &p in points {
        data.extend(p);
        for trig in [f32::sin, f32::cos] {
            for coord in p {
                data.extend((0..8).map(|i| trig(coord * ((1 << i) as f32))));
            }
        }
    }
    data
}

fn valid_resolution(resolution: usize) -> bool {
    (8..=128).contains(&resolution) || matches!(resolution, 256 | 512 | 1024 | 1536 | 2048)
}

/// Generate a mesh from a masked image and the official TripoSG safetensors.
pub fn generate(root: &Path, input: &Path, options: Options) -> Result<Mesh> {
    generate_multi(root, &[input], options)
}

/// Generate one mesh from one or more masked image files of the same object.
pub fn generate_multi(root: &Path, inputs: &[impl AsRef<Path>], options: Options) -> Result<Mesh> {
    options.validate()?;
    let inputs = inputs
        .iter()
        .map(|path| image::open(path).map(|image| image.into_rgba8()))
        .collect::<image::ImageResult<Vec<_>>>()?;
    let stamp = Instant::now();
    generate_multi_with_progress(root, &inputs, options, |p| {
        let elapsed = stamp.elapsed().as_secs_f32();
        match p {
            Progress {
                stage: Stage::Encoding,
                completed,
                total: Some(total),
                ..
            } if completed == total => {
                let label = if inputs.len() == 1 { "image" } else { "images" };
                eprintln!("{label} encoded in {elapsed:.1}s");
            }
            Progress {
                stage: Stage::Denoising,
                completed,
                total: Some(total),
                ..
            } if completed != 0 => {
                eprintln!("flow {completed}/{total} ({elapsed:.1}s)");
            }
            Progress {
                stage: Stage::Extracting,
                completed: 0,
                ..
            } => {
                eprintln!("decoding SDF grid ({elapsed:.1}s)");
            }
            _ => {}
        }
        ControlFlow::Continue(())
    })
}

/// Generate from an in-memory masked image. Return `Break(())` at a progress
/// checkpoint to stop generation without returning a partial mesh.
pub fn generate_with_progress(
    root: &Path,
    input: &RgbaImage,
    options: Options,
    progress: impl FnMut(Progress) -> ControlFlow<()>,
) -> Result<Mesh> {
    generate_with_progress_and_vram_limit(root, input, options, None, progress)
}

/// Anchor the shape to the first view and rotate other views into later steps.
/// Encoding progress spans all input images.
pub fn generate_multi_with_progress(
    root: &Path,
    inputs: &[RgbaImage],
    options: Options,
    progress: impl FnMut(Progress) -> ControlFlow<()>,
) -> Result<Mesh> {
    generate_multi_with_progress_and_vram_limit(root, inputs, options, None, progress)
}

/// Like [`generate_with_progress`], with a limit on explicitly allocated resident
/// denoiser buffers and on attention buffers per dispatch. This is not a limit
/// on driver overhead or on other GPU processes.
pub fn generate_with_progress_and_vram_limit(
    root: &Path,
    input: &RgbaImage,
    options: Options,
    vram_limit_bytes: Option<u64>,
    progress: impl FnMut(Progress) -> ControlFlow<()>,
) -> Result<Mesh> {
    generate_multi_with_progress_and_vram_limit(
        root,
        std::slice::from_ref(input),
        options,
        vram_limit_bytes,
        progress,
    )
}

/// Multi-reference counterpart of [`generate_with_progress_and_vram_limit`].
pub fn generate_multi_with_progress_and_vram_limit(
    root: &Path,
    inputs: &[RgbaImage],
    options: Options,
    vram_limit_bytes: Option<u64>,
    progress: impl FnMut(Progress) -> ControlFlow<()>,
) -> Result<Mesh> {
    generate_impl(
        root,
        inputs,
        options,
        vram_limit_bytes,
        #[cfg(feature = "vulkan")]
        None,
        progress,
    )
}

/// Generate using a new Vulkan device on the selected adapter. Only adapter
/// metadata is needed; the caller may drop its original device first. This
/// enables Vulkan regardless of `options.vulkan` and does not select another
/// adapter or use CPU denoising if Vulkan denoising fails.
#[cfg(feature = "vulkan")]
pub fn generate_with_progress_on_adapter(
    root: &Path,
    input: &RgbaImage,
    options: Options,
    adapter: &wgpu::AdapterInfo,
    vram_limit_bytes: Option<u64>,
    progress: impl FnMut(Progress) -> ControlFlow<()>,
) -> Result<Mesh> {
    generate_multi_with_progress_on_adapter(
        root,
        std::slice::from_ref(input),
        options,
        adapter,
        vram_limit_bytes,
        progress,
    )
}

/// Multi-reference counterpart of [`generate_with_progress_on_adapter`].
#[cfg(feature = "vulkan")]
pub fn generate_multi_with_progress_on_adapter(
    root: &Path,
    inputs: &[RgbaImage],
    mut options: Options,
    adapter: &wgpu::AdapterInfo,
    vram_limit_bytes: Option<u64>,
    progress: impl FnMut(Progress) -> ControlFlow<()>,
) -> Result<Mesh> {
    options.vulkan = true;
    generate_impl(
        root,
        inputs,
        options,
        vram_limit_bytes,
        Some(adapter),
        progress,
    )
}

// Anchor coarse geometry and the last step to the first view.
fn view_at(step: usize, steps: usize, views: usize) -> usize {
    let start = steps / 2;
    if views < 2 || step < start || step + 1 == steps || !(step - start).is_multiple_of(4) {
        return 0;
    }
    1 + ((step - start) / 4) % (views - 1)
}

fn generate_impl(
    root: &Path,
    inputs: &[RgbaImage],
    options: Options,
    vram_limit_bytes: Option<u64>,
    #[cfg(feature = "vulkan")] adapter: Option<&wgpu::AdapterInfo>,
    mut progress: impl FnMut(Progress) -> ControlFlow<()>,
) -> Result<Mesh> {
    options.validate()?;
    if inputs.is_empty() {
        return Err("expected at least one reference image".into());
    }
    let mut report = |update| -> Result<()> {
        if progress(update).is_break() {
            return Err(Cancelled.into());
        }
        Ok(())
    };
    let mut emit = |stage, completed, total| {
        report(Progress {
            stage,
            completed,
            total,
            extraction: None,
        })
    };
    emit(Stage::Preparing, 0, Some(1))?;
    let a = Attention::open_with_limit(
        options.vulkan,
        vram_limit_bytes,
        #[cfg(feature = "vulkan")]
        adapter,
    )?;
    emit(Stage::Preparing, 1, Some(1))?;
    let total = Some(ENCODER_LAYERS * inputs.len());
    emit(Stage::Encoding, 0, total)?;
    let image = {
        let encoder = Weights::open(root, "image_encoder_dinov2/model.safetensors")?;
        let mut views = Vec::with_capacity(inputs.len());
        for (i, input) in inputs.iter().enumerate() {
            views.push(encode(&encoder, &a, &pixels(input)?, |n| {
                emit(Stage::Encoding, i * ENCODER_LAYERS + n, total)
            })?);
        }
        views
    };
    emit(Stage::Denoising, 0, Some(options.steps))?;
    let mut rng = Noise::new(options.seed);
    let z = Tensor::from_vec(rng.latent(options.tokens * 64), (options.tokens, 64), CPU)?;
    let z = {
        let w = Weights::open(root, "transformer/diffusion_pytorch_model.safetensors")?;
        let progress = |n| emit(Stage::Denoising, n, Some(options.steps));
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = a.gpu.as_ref() {
            resident::denoise(gpu, &w, &image, &z, options, vram_limit_bytes, progress)?
        } else {
            denoise_cpu(&w, &a, &image, z, options, progress)?
        }
        #[cfg(not(feature = "vulkan"))]
        denoise_cpu(&w, &a, &image, z, options, progress)?
    };
    emit(Stage::Decoding, 0, Some(17))?;
    let w = Weights::open(root, "vae/diffusion_pytorch_model.safetensors")?;
    #[cfg(feature = "vulkan")]
    if let Some(gpu) = a.gpu.as_ref() {
        let mut decoder = resident::MeshDecoder::load(gpu, &w, &z, vram_limit_bytes, |n| {
            emit(Stage::Decoding, n, Some(17))
        })?;
        return surface::extract_progress(
            options.resolution,
            decoder.tile_batch(),
            |points| decoder.eval(points),
            |percent, stats| report(Progress::extracting(percent, stats)),
        );
    }
    let decoder = Decoder::load(&w, &a, &z, |n| emit(Stage::Decoding, n, Some(17)))?;
    drop(w);
    surface::extract_progress(
        options.resolution,
        surface::BATCH,
        |points| decoder.eval(&a, points),
        |percent, stats| report(Progress::extracting(percent, stats)),
    )
}

fn denoise_cpu(
    weights: &Weights,
    a: &Attention,
    images: &[Tensor],
    mut z: Tensor,
    options: Options,
    mut progress: impl FnMut(usize) -> Result<()>,
) -> Result<Tensor> {
    let w = FlowWeights::new(weights, a);
    let zero = images[0].zeros_like()?;
    let mut conditioned_kv = ImageKv::default();
    let mut null_kv = ImageKv::default();
    for i in 0..options.steps {
        let view = view_at(i, options.steps, images.len());
        if i > 0 && view != view_at(i - 1, options.steps, images.len()) {
            conditioned_kv = ImageKv::default();
        }
        let image = &images[view];
        let timestep = 1000. * (1. - i as f64 / options.steps as f64);
        let pred = flow(&w, a, &z, image, timestep, &mut conditioned_kv)?;
        let pred = if options.guidance == 1. {
            pred
        } else {
            let uncond = flow(&w, a, &z, &zero, timestep, &mut null_kv)?;
            (&uncond + ((pred - &uncond)? * options.guidance)?)?
        };
        z = (z + (pred / options.steps as f64)?)?;
        progress(i + 1)?;
    }
    Ok(z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primary_anchors_geometry_and_supports_rotate() {
        assert!((0..50).all(|i| view_at(i, 50, 1) == 0));
        assert!((0..25).all(|i| view_at(i, 50, 4) == 0));
        assert_eq!(view_at(49, 50, 4), 0);
        let support: Vec<_> = (0..50)
            .map(|i| view_at(i, 50, 4))
            .filter(|&v| v != 0)
            .collect();
        assert_eq!(support, [1, 2, 3, 1, 2, 3]);
    }

    #[test]
    fn multi_view_encoding_progress_counts_every_layer() {
        let inputs = [RgbaImage::new(1, 1), RgbaImage::new(1, 1)];
        let result = generate_multi_with_progress(
            Path::new("missing-model"),
            &inputs,
            Options::default(),
            |p| {
                if p.stage == Stage::Encoding {
                    assert_eq!((p.completed, p.total), (0, Some(48)));
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            },
        );
        assert!(result.err().unwrap().is::<Cancelled>());
    }

    #[test]
    fn no_views_rejected_before_model_access() {
        let result = generate_multi_with_progress(
            Path::new("missing-model"),
            &[],
            Options::default(),
            |_| panic!("unexpected progress"),
        );
        assert_eq!(
            result.err().unwrap().to_string(),
            "expected at least one reference image"
        );
    }

    #[test]
    fn accepts_high_resolution_only_for_supported_refinement_grids() {
        assert!(valid_resolution(128));
        assert!(valid_resolution(256));
        assert!(valid_resolution(512));
        for resolution in [1024, 1536, 2048] {
            Options {
                resolution,
                ..Options::default()
            }
            .validate()
            .unwrap();
        }
        assert!(!valid_resolution(255));
        assert!(!valid_resolution(257));
        assert!(!valid_resolution(511));
        assert!(!valid_resolution(513));
        assert!(!valid_resolution(1025));
        assert!(!valid_resolution(1535));
        assert!(!valid_resolution(2049));
    }

    #[test]
    fn cancelled_at_first_checkpoint_before_model_access() {
        let input = RgbaImage::new(1, 1);
        let mut seen = Vec::new();
        let result = generate_with_progress(
            Path::new("missing-model"),
            &input,
            Options::default(),
            |p| {
                seen.push(p);
                ControlFlow::Break(())
            },
        );
        assert!(result.err().unwrap().is::<Cancelled>());
        assert_eq!(
            seen,
            [Progress {
                stage: Stage::Preparing,
                completed: 0,
                total: Some(1),
                extraction: None,
            }]
        );
    }

    /// Set TRIPOSG_RESIDENT_MODELS to the official checkpoint directory to
    /// run the one-step CPU/GPU comparison using the default budget and an
    /// explicit 2 GiB budget. Set TRIPOSG_RESIDENT_BENCH_STEPS to a positive
    /// step count to also time a full-token GPU denoise (no VAE or mesh
    /// extraction). Requires a hardware Vulkan device.
    #[cfg(feature = "vulkan")]
    #[test]
    fn resident_denoiser_actual_model() -> Result<()> {
        use std::time::Instant;

        let Some(root) = std::env::var_os("TRIPOSG_RESIDENT_MODELS") else {
            eprintln!("Skipping resident checkpoint test: set TRIPOSG_RESIDENT_MODELS");
            return Ok(());
        };
        let w = Weights::open(
            Path::new(&root),
            "transformer/diffusion_pytorch_model.safetensors",
        )?;
        let adapter = crate::gpu::enumerate()
            .into_iter()
            .find(|info| info.device_type != wgpu::DeviceType::Cpu)
            .ok_or("resident checkpoint test requires a hardware Vulkan device")?;
        let gpu = open_vulkan(Some(&adapter))?;
        let a = Attention::open(false)?;
        let inputs = |image_rows, tokens| -> Result<(Tensor, Tensor)> {
            let mut rng = Noise::new(8);
            let image = Tensor::from_vec(rng.latent(image_rows * 1024), (image_rows, 1024), CPU)?;
            let z = Tensor::from_vec(rng.latent(tokens * 64), (tokens, 64), CPU)?;
            Ok((image, z))
        };
        let options = Options {
            steps: 1,
            tokens: 8,
            vulkan: true,
            ..Options::default()
        };
        let (image, z) = inputs(17, options.tokens)?;

        let start = Instant::now();
        let images = &[image];
        let expected =
            denoise_cpu(&w, &a, images, z.clone(), options, |_| Ok(()))?.to_vec2::<f32>()?;
        let cpu_elapsed = start.elapsed();
        for (limit, label) in [(None, "default"), (Some(1 << 30), "1 GiB")] {
            let start = Instant::now();
            let mut checkpoints = Vec::new();
            let actual = resident::denoise(&gpu, &w, images, &z, options, limit, |n| {
                checkpoints.push(n);
                Ok(())
            })?
            .to_vec2::<f32>()?;
            let gpu_elapsed = start.elapsed();
            assert_eq!(checkpoints, [1]);
            assert_eq!(actual.len(), expected.len());
            let mut max_error = 0.0f32;
            let mut squared_error = 0.0;
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_eq!(actual.len(), expected.len());
                for (&actual, &expected) in actual.iter().zip(expected) {
                    assert!(actual.is_finite() && expected.is_finite());
                    let error = (actual - expected).abs();
                    max_error = max_error.max(error);
                    squared_error += f64::from(error).powi(2);
                }
            }
            let rms = (squared_error / z.elem_count() as f64).sqrt();
            eprintln!(
                "resident actual model on {} ({label} budget): CPU {cpu_elapsed:.2?}, \
                 GPU {gpu_elapsed:.2?}, max abs {max_error:.6}, RMS {rms:.6}",
                gpu.info().name
            );
            assert!(max_error < 0.02 && rms < 0.005, "{label} budget");
        }

        if let Some(steps) = std::env::var("TRIPOSG_RESIDENT_BENCH_STEPS")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
        {
            let options = Options {
                steps,
                vulkan: true,
                ..Options::default()
            };
            options.validate()?;
            let (image, z) = inputs(1370, options.tokens)?;
            let start = Instant::now();
            let budget = std::env::var("TRIPOSG_RESIDENT_BENCH_GIB")
                .ok()
                .map(|gib| gib.parse::<u64>().map(|gib| gib << 30))
                .transpose()?;
            let output = resident::denoise(&gpu, &w, &[image], &z, options, budget, |_| Ok(()))?;
            let elapsed = start.elapsed();
            assert_eq!(output.dims(), z.dims());
            assert!(
                output
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .all(|x| x.is_finite())
            );
            eprintln!(
                "resident full-token benchmark: {} tokens, {steps} steps in {elapsed:.2?} \
                 (includes preparation and final readback)",
                options.tokens
            );
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires the real VAE checkpoint and hardware Vulkan"]
    fn resident_mesh_decoder_matches_cpu() -> Result<()> {
        let root = std::env::var_os("TRIPOSG_RESIDENT_MODELS")
            .ok_or("set TRIPOSG_RESIDENT_MODELS to the checkpoint directory")?;
        let w = Weights::open(Path::new(&root), "vae/diffusion_pytorch_model.safetensors")?;
        let adapter = crate::gpu::enumerate()
            .into_iter()
            .find(|info| info.device_type == wgpu::DeviceType::DiscreteGpu)
            .ok_or("test requires a discrete Vulkan device")?;
        let gpu = open_vulkan(Some(&adapter))?;
        let cpu = Attention::open(false)?;
        let latent = Tensor::from_vec(Noise::new(8).latent(33 * 64), (33, 64), CPU)?;
        let cpu_decoder = Decoder::load(&w, &cpu, &latent, |_| Ok(()))?;
        let mut completed = Vec::new();
        let mut device = resident::MeshDecoder::load(&gpu, &w, &latent, Some(1 << 30), |layer| {
            completed.push(layer);
            Ok(())
        })?;
        assert_eq!(completed, (1..=17).collect::<Vec<_>>());
        let points: Vec<_> = (0..129)
            .map(|i| {
                let x = i as f32 / 64. - 1.;
                [x, (3. * x).sin(), (2. * x).cos()]
            })
            .collect();
        for queries in [&points[..], &points[7..68], &points[0..1]] {
            let expected = cpu_decoder.eval(&cpu, queries)?;
            let actual = device.eval(queries)?;
            assert_eq!(actual.len(), expected.len());
            let max = actual.iter().zip(expected).fold(0_f32, |max, (a, b)| {
                assert!(a.is_finite() && b.is_finite());
                max.max((a - b).abs())
            });
            eprintln!(
                "GPU mesh decoder, {} points: max abs {max:.6}",
                queries.len()
            );
            assert!(max < 0.02);
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires the real VAE checkpoint and hardware Vulkan"]
    fn resident_mesh_decoder_large_batch_matches_small_batches() -> Result<()> {
        let root = std::env::var_os("TRIPOSG_RESIDENT_MODELS")
            .ok_or("set TRIPOSG_RESIDENT_MODELS to the checkpoint directory")?;
        let w = Weights::open(Path::new(&root), "vae/diffusion_pytorch_model.safetensors")?;
        let adapter = crate::gpu::enumerate()
            .into_iter()
            .find(|info| info.device_type == wgpu::DeviceType::DiscreteGpu)
            .ok_or("test requires a discrete Vulkan device")?;
        let gpu = open_vulkan(Some(&adapter))?;
        let tokens = Options::default().tokens;
        let latent = Tensor::from_vec(Noise::new(8).latent(tokens * 64), (tokens, 64), CPU)?;
        let mut decoder =
            resident::MeshDecoder::load(&gpu, &w, &latent, Some(16 << 30), |_| Ok(()))?;
        let batch = decoder.tile_batch();
        assert!(batch > surface::BATCH, "no headroom for large mesh batches");
        let points: Vec<_> = (0..2 * batch)
            .map(|i| {
                let x = i as f32 / batch as f32 - 1.;
                [x, (3. * x).sin(), (2. * x).cos()]
            })
            .collect();
        decoder.eval(&points[..batch])?;
        let mut measure = |size| -> Result<_> {
            let start = std::time::Instant::now();
            let mut values = Vec::with_capacity(points.len());
            for queries in points.chunks(size) {
                values.extend(decoder.eval(queries)?);
            }
            eprintln!(
                "Vulkan mesh decoder: {size} points/batch, {:.0} points/s",
                points.len() as f64 / start.elapsed().as_secs_f64()
            );
            Ok(values)
        };
        let small = measure(surface::BATCH)?;
        let large = measure(batch)?;
        assert_eq!(small.len(), large.len());
        for (a, b) in small.iter().zip(large) {
            assert!((a - b).abs() < 0.002, "mesh logits differ: {a} vs {b}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires official VAE weights and a reference latent dump"]
    fn decode_reference_latents() -> Result<()> {
        use std::path::PathBuf;
        let root = PathBuf::from(std::env::var("TRIPOSG_PROBE_MODELS")?);
        let input = std::env::var("TRIPOSG_PROBE_LATENTS")?;
        let output = std::env::var("TRIPOSG_PROBE_GLB")?;
        let bytes = std::fs::read(input)?;
        if bytes.is_empty() || bytes.len() % (64 * 4) != 0 {
            return Err(
                "expected a nonempty array of little-endian F32 latent rows of width 64".into(),
            );
        }
        let values: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let tokens = values.len() / 64;
        let z = Tensor::from_vec(values, (tokens, 64), CPU)?;
        let a = Attention::open(cfg!(feature = "vulkan"))?;
        let w = Weights::open(&root, "vae/diffusion_pytorch_model.safetensors")?;
        let decoder = Decoder::load(&w, &a, &z, |_| Ok(()))?;
        let resolution = std::env::var("TRIPOSG_PROBE_RESOLUTION")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or_else(|| Options::default().resolution);
        assert!(valid_resolution(resolution));
        let start = Instant::now();
        let mut samples = 0;
        let mesh = surface::extract(resolution, |points| {
            samples += points.len();
            decoder.eval(&a, points)
        })?;
        eprintln!(
            "{samples} SDF queries in {:.1}s",
            start.elapsed().as_secs_f32()
        );
        eprintln!(
            "{} vertices, {} triangles",
            mesh.vertices.len(),
            mesh.triangles.len()
        );
        crate::mesh::write_glb(output, &mesh)?;
        Ok(())
    }

    // Export identical inputs and intermediate values for an upstream parity run.
    #[test]
    #[ignore = "requires the official checkpoint and a masked image"]
    fn export_reference_probe() -> Result<()> {
        use std::{io::Write, path::PathBuf};
        let root = PathBuf::from(std::env::var("TRIPOSG_PROBE_MODELS")?);
        let input = PathBuf::from(std::env::var("TRIPOSG_PROBE_IMAGE")?);
        let out = PathBuf::from(std::env::var("TRIPOSG_PROBE_OUTPUT")?);
        std::fs::create_dir_all(&out)?;
        let save = |name: &str, t: &Tensor| -> Result<()> {
            let mut file = std::io::BufWriter::new(std::fs::File::create(out.join(name))?);
            for v in t.flatten_all()?.to_vec1::<f32>()? {
                file.write_all(&v.to_le_bytes())?;
            }
            file.flush()?;
            Ok(())
        };
        let a = Attention::open(false)?;
        let px = pixels(&image::open(input)?.into_rgba8())?;
        save("pixels.f32", &px)?;
        let image = encode(
            &Weights::open(&root, "image_encoder_dinov2/model.safetensors")?,
            &a,
            &px,
            |_| Ok(()),
        )?;
        save("image.f32", &image)?;
        let z = Tensor::from_vec(Noise::new(17).latent(64 * 64), (64, 64), CPU)?;
        save("latent.f32", &z)?;
        let model = Weights::open(&root, "transformer/diffusion_pytorch_model.safetensors")?;
        let mut kv = ImageKv::default();
        let model = FlowWeights::new(&model, &a);
        let pred = flow(&model, &a, &z, &image, 1000., &mut kv)?;
        let reused = flow(&model, &a, &z, &image, 1000., &mut kv)?;
        assert_eq!(
            pred.flatten_all()?.to_vec1::<f32>()?,
            reused.flatten_all()?.to_vec1::<f32>()?,
        );
        save("flow.f32", &pred)?;
        let decoder = Decoder::load(
            &Weights::open(&root, "vae/diffusion_pytorch_model.safetensors")?,
            &a,
            &z,
            |_| Ok(()),
        )?;
        let points = [[0., 0., 0.], [0.13, 0.25, 0.4], [-0.1, 0.4, 0.3]];
        save("sdf.f32", &Tensor::new(decoder.eval(&a, &points)?, CPU)?)?;
        Ok(())
    }

    #[test]
    fn attention_projections_are_packed_by_head() -> Result<()> {
        let q = Tensor::from_vec(vec![0f32, 1., 2., 3., 12., 13., 14., 15.], (2, 4), CPU)?;
        let k = (&q + 4.)?;
        let v = (&q + 8.)?;
        let [uq, uk, uv] = unpack_heads([&q, &k, &v], 2)?;
        assert_eq!(
            uq.to_vec2::<f32>()?,
            [[0., 1., 6., 7.], [12., 13., 18., 19.]]
        );
        assert_eq!(
            uk.to_vec2::<f32>()?,
            [[2., 3., 8., 9.], [14., 15., 20., 21.]]
        );
        assert_eq!(
            uv.to_vec2::<f32>()?,
            [[4., 5., 10., 11.], [16., 17., 22., 23.]]
        );
        let [uk, uv] = unpack_heads([&k, &v], 2)?;
        assert_eq!(
            uk.to_vec2::<f32>()?,
            [[4., 5., 8., 9.], [16., 17., 20., 21.]]
        );
        assert_eq!(
            uv.to_vec2::<f32>()?,
            [[6., 7., 10., 11.], [18., 19., 22., 23.]]
        );
        Ok(())
    }
}
