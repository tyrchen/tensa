//! AOT-compiles all native Metal 3.2 / Metal 4.0 (`.metal`) compute shaders for Unlimited-SVG
//! via the shared `tensa-metal-build` pipeline on macOS targets (`clade:DES-401`, `clade:RFC-109`).

#[cfg(target_os = "macos")]
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

    let mut config = MetalBuildConfig::new("unlimited_svg", ShaderTiers::Metal3And4);
    config.metal_bin_env = Some("UNLIMITED_SVG_METAL_BIN".to_owned());
    config.metallib_bin_env = Some("UNLIMITED_SVG_METALLIB_BIN".to_owned());

    if let Err(err) = compile_shaders(&config) {
        panic!("unlimited-svg Metal shader compilation failed: {err}");
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {}
