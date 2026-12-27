use mage_inference::noise;
#[cfg(feature = "vulkan")]
pub use mage_inference::{attention, gpu};
pub use mage_inference::{gguf, input, q4};

#[cfg(feature = "vulkan")]
use mage_inference::resident::f32_projection;
pub mod mesh;
pub mod model;
mod surface;

pub use model::{
    Cancelled, Options, Progress, Stage, generate, generate_multi, generate_multi_with_progress,
    generate_multi_with_progress_and_vram_limit, generate_with_progress,
    generate_with_progress_and_vram_limit,
};
#[cfg(feature = "vulkan")]
pub use model::{generate_multi_with_progress_on_adapter, generate_with_progress_on_adapter};
