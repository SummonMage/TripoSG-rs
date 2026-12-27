use std::path::PathBuf;

use triposg::{Options, generate_multi, mesh::write_glb};

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: triposg MODEL_DIR MASKED_PNG OUTPUT_GLB [--reference MASKED_PNG]... [--steps N] [--tokens N] [--resolution N] [--seed N] [--guidance N] [--vulkan]";
    let model = PathBuf::from(args.next().ok_or(usage)?);
    if model == std::path::Path::new("--help") {
        println!("{usage}");
        return Ok(());
    }
    let mut inputs = vec![PathBuf::from(args.next().ok_or(usage)?)];
    let output = PathBuf::from(args.next().ok_or(usage)?);
    let mut options = Options::default();
    while let Some(option) = args.next() {
        let mut value = || -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
            Ok(args
                .next()
                .ok_or("missing option value")?
                .into_string()
                .map_err(|_| "option value is not UTF-8")?)
        };
        match option.to_str() {
            Some("--reference") => inputs.push(PathBuf::from(
                args.next().ok_or("missing --reference image path")?,
            )),
            Some("--steps") => options.steps = value()?.parse()?,
            Some("--tokens") => options.tokens = value()?.parse()?,
            Some("--resolution") => options.resolution = value()?.parse()?,
            Some("--seed") => options.seed = value()?.parse()?,
            Some("--guidance") => options.guidance = value()?.parse()?,
            Some("--vulkan") => options.vulkan = true,
            _ => return Err(format!("unknown option: {option:?}\n{usage}").into()),
        }
    }
    let mesh = generate_multi(&model, &inputs, options)?;
    write_glb(output, &mesh)?;
    eprintln!(
        "{} vertices, {} triangles",
        mesh.vertices.len(),
        mesh.triangles.len()
    );
    Ok(())
}
