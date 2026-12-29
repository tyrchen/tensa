//! Safe Rust bindings for Direct Apple Neural Engine (`_ANEInMemoryModel`), pure-Rust MIL 1.3
//! text program construction, and zero-copy `IOSurface` <-> `MTLBuffer` unified memory handoff.
//!
//! Available automatically on macOS Apple Silicon (links only public `Foundation`, `IOSurface`,
//! `Metal`, and `objc` frameworks; loads `AppleNeuralEngine.framework` lazily at runtime with
//! graceful fallback if unavailable). Compiles as an empty zero-dependency crate on non-macOS
//! targets.

#[cfg(target_os = "macos")]
mod direct;
#[cfg(target_os = "macos")]
mod mil;

#[cfg(target_os = "macos")]
pub use direct::{
    DirectClient, DirectModel, DirectModelStats, DirectRequest, DirectSurface,
    DirectZeroCopySurface,
};
#[cfg(target_os = "macos")]
pub use mil::{Dtype, MilBuilder, MilTextFunc, MilTextProgram, Var, merge_mil_text_program};
