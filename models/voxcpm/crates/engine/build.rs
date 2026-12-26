//! AOT-compiles VoxCPM2 Metal 2.4 / 3.1 / 4.0 shaders via `tensa-metal-build` (`clade:RFC-109`).
#![allow(clippy::expect_used)]

#[cfg(target_os = "macos")]
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

    let mut cfg = MetalBuildConfig::new("voxcpm", ShaderTiers::Metal2And3And4);
    cfg.metal_bin_env = Some("VOXCPM_METAL_BIN".to_owned());
    cfg.metallib_bin_env = Some("VOXCPM_METALLIB_BIN".to_owned());
    compile_shaders(&cfg).expect("failed to compile VoxCPM2 Metal shaders");
}

#[cfg(not(target_os = "macos"))]
fn main() {}
