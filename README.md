# TripoSG-rs

Standalone Rust inference for the official TripoSG image-to-shape checkpoint.
It reads an alpha-masked PNG and writes an untextured GLB without Python, CUDA,
or a hosted account. This is not integrated into Arcana yet.

## Run on Linux

Cargo fetches a pinned revision of [MAGE-Inference-rs](https://github.com/SummonMage/MAGE-Inference-rs).
CPU builds do not require Vulkan.

Download `image_encoder_dinov2/model.safetensors`,
`transformer/diffusion_pytorch_model.safetensors`, and
`vae/diffusion_pytorch_model.safetensors` from the
[official checkpoint at `2c1c516`](https://huggingface.co/VAST-AI/TripoSG/tree/2c1c516d22d58db486a058d98d31bb6177344e06).
Keep their directory layout. The loader expects the original F32 files, not
quantized files or Tripo Studio model IDs.

```sh
cargo build --release --locked
target/release/triposg /path/to/checkpoint masked.png output.glb --seed 17
```

The default is 50 steps, 2,048 latent tokens, guidance 7, and a 128-cell grid per
axis. Reducing steps, tokens, or grid resolution reduces compute but can
degrade geometry or miss thin parts. Very low token counts are useful only
for exercising the pipeline, not for evaluating shape quality.
Use `--resolution 256` or `--resolution 512` for a denser surface grid.
The 1024, 1536, and 2048 presets stream refined surface tiles instead of
allocating a full-resolution volume. The mesh still grows with surface
complexity. Features missed by coarse sampling won't be recovered by refinement.
These increase SDF decode time and host memory use without changing the
denoised latents or adding texture.
`--guidance 1` disables classifier-free
guidance and runs one flow prediction per step rather than two.

Build with `--features vulkan` and pass `--vulkan` to keep denoiser activations,
attention, and scheduler updates on the GPU. The denoiser caches weights within
its working-buffer limit and streams the rest per block, reusing them across both
guidance branches. On compatible AMD RADV devices, projections use F16 matrix
operands with F32 accumulation. Other devices use tiled F32; set
`TRIPOSG_VULKAN_F32=1` to force tiled F32. The original F32 checkpoint is
unchanged. The image encoder and decoder still use CPU. The Vulkan working-buffer
limit excludes the driver and other apps.
Mesh extraction samples a dense base grid, refines around sign changes, then
uses marching tetrahedra. A feature that never crosses the base grid samples
can still be missed. This is not the reference FlashVDM implementation.

## Provenance

- TripoSG model and behavior reference: [VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG/tree/a2fce33522cebc080247ad35ab811aeeedc19581).
  See [LICENSE-TRIPOSG](LICENSE-TRIPOSG) for the upstream notice.
- Reused from local `TRELLIS.2-rs` at `6e7257d`: masked-image crop, deterministic
  noise, GLB writer, tiled attention WGSL and Vulkan device code. The generic
  GGUF/Q4 utilities were also copied; official TripoSG inference does not use
  quantized weights. TRELLIS.2 topology, conditioning, and decoders are not
  loaded by this crate.
