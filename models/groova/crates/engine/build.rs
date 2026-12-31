//! Compiles GroovaMusic AOT Metal 2.4 / 3.1 / 4.0 shaders on macOS via `tensa-metal-build`
//! (`clade:RFC-174`, `clade:DES-597`).

#[cfg(target_os = "macos")]
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

    let mut cfg = MetalBuildConfig::new("groova_kernels", ShaderTiers::Metal2And3And4);
    cfg.const_name = "GROOVA_KERNELS_METALLIB".to_owned();
    cfg.metal_bin_env = Some("GROOVA_METAL_BIN".to_owned());
    cfg.metallib_bin_env = Some("GROOVA_METALLIB_BIN".to_owned());
    if let Err(err) = compile_shaders(&cfg) {
        panic!("failed to compile tensa-groova Metal shaders: {err}");
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {}
