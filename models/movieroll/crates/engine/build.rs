//! Compiles MovieRoll AOT Metal shaders on macOS via `tensa-metal-build`.

#[cfg(target_os = "macos")]
fn main() {
    use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

    let mut cfg = MetalBuildConfig::new("movieroll_kernels", ShaderTiers::Metal2And3And4);
    cfg.const_name = "MOVIEROLL_KERNELS_METALLIB".to_owned();
    let _ = compile_shaders(&cfg).unwrap_or_else(|e| {
        panic!("failed to compile tensa-movieroll Metal shaders: {e}");
    });
}

#[cfg(not(target_os = "macos"))]
fn main() {}
