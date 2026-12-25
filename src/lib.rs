use mage_inference::noise;
#[cfg(feature = "vulkan")]
pub use mage_inference::{attention, gpu};
pub use mage_inference::{gguf, input, q4};

#[cfg(feature = "vulkan")]
mod f32_projection;
pub mod mesh;
pub mod model;
mod surface;

#[cfg(feature = "vulkan")]
pub use model::generate_with_progress_on_adapter;
pub use model::{
    Cancelled, Options, Progress, Stage, generate, generate_with_progress,
    generate_with_progress_and_vram_limit,
};
