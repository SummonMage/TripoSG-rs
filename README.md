# TripoSG-rs

Standalone Rust inference for the official TripoSG image-to-shape checkpoint.
It reads an alpha-masked PNG and writes an untextured GLB without Python, CUDA,
or a hosted account. This is not integrated into Arcana yet.

## Run on Linux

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

Build with `--features vulkan` and pass `--vulkan` to run tiled attention and
large denoiser projections on a Vulkan device. Projections use F32 checkpoint
weights, reuse bounded device buffers, and fall back to CPU when they don't fit.
The embedding, decoder, and remaining tensor operations still use CPU.
The library's Vulkan working-buffer limit excludes the driver and other apps.
Image-attention keys and values are reused separately for each guidance branch.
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
