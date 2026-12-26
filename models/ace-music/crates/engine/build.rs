//! Build script: AOT-compiles ACE-Music Metal 3.1+ and Metal 4.0 NAX compute shaders via
//! `tensa-metal-build`. No-op on non-macOS targets.

#[cfg(target_os = "macos")]
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

    let mut cfg = MetalBuildConfig::new("acemusic", ShaderTiers::Metal3And4);
    cfg.const_name = "ACEMUSIC_METALLIB".to_owned();
    if let Err(err) = compile_shaders(&cfg) {
        panic!("failed to compile ace-music Metal shaders: {err}");
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {}
