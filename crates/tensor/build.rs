//! Build script: AOT-compiles `tensa-tensor` Metal 2.4 / 3.1+ / 4.0 PrimOps kernels into an
//! embedded `TENSA_TENSOR_METALLIB`.

#[cfg(target_os = "macos")]
fn main() {
    use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

    let mut cfg = MetalBuildConfig::new("tensa_tensor", ShaderTiers::Metal2And3And4);
    cfg.const_name = "TENSA_TENSOR_METALLIB".to_owned();
    let out = compile_shaders(&cfg).unwrap_or_else(|e| {
        panic!("failed to compile tensa-tensor Metal shaders: {e}");
    });
    if out.has_metal4 {
        println!("cargo:rustc-cfg=tensa_tensor_has_metal4");
    }
    if out.has_metal2 {
        println!("cargo:rustc-cfg=tensa_tensor_has_metal2");
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {}
