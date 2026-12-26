//! AOT-compiles Cohere Transcribe 2 Metal shaders via `tensa-metal-build` (`clade:RFC-109`).
#![allow(clippy::expect_used)]

#[cfg(target_os = "macos")]
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

    let mut cfg = MetalBuildConfig::new("cohere_transcribe", ShaderTiers::Metal3And4);
    cfg.metal_bin_env = Some("COHERE_TRANSCRIBE_METAL_BIN".to_owned());
    cfg.metallib_bin_env = Some("COHERE_TRANSCRIBE_METALLIB_BIN".to_owned());
    compile_shaders(&cfg).expect("failed to compile Cohere Transcribe Metal shaders");
}

#[cfg(not(target_os = "macos"))]
fn main() {}
