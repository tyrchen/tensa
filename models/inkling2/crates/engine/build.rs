//! AOT-compiles Inkling-2 model-private Metal compute shaders via `tensa-metal-build`
//! (`clade:DES-525`, `clade:PLAN-121`).
#![allow(clippy::expect_used)]

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn main() {
    use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

    let config = MetalBuildConfig::new("inkling2", ShaderTiers::Metal3And4);
    compile_shaders(&config).expect("failed to compile Inkling-2 Metal shaders");
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn main() {}
