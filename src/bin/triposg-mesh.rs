use clap::Parser;
use mage_inference::runtime::Session;
use std::{ops::ControlFlow, path::PathBuf};
use triposg::model::{Options, generate_multi_with_progress_and_vram_limit};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    weights: PathBuf,
    #[arg(long, required = true)]
    image: Vec<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    seed: u32,
    #[arg(long)]
    steps: usize,
    #[arg(long)]
    resolution: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let session = Session::enter()?;
    let args = Args::parse();
    let images = args.image.iter()
        .map(|path| image::open(path).map(|image| image.into_rgba8()))
        .collect::<Result<Vec<_>, _>>()?;
    let options = Options {
        steps: args.steps,
        resolution: args.resolution,
        seed: args.seed,
        vulkan: session.gib() > 0,
        ..Options::default()
    };
    let mesh = generate_multi_with_progress_and_vram_limit(
        &args.weights, &images, options,
        options.vulkan.then(|| u64::from(session.gib()) << 30),
        |update| {
            if let Some(total) = update.total {
                eprintln!("ARCANA_PROGRESS|{:?}|{}|{total}", update.stage, update.completed);
            }
            ControlFlow::Continue(())
        },
    )?;
    triposg::mesh::write_glb(&args.out, &mesh)?;
    Ok(())
}
