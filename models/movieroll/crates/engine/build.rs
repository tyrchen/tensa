//! AOT-compiles MovieRoll Metal 2.4 / 3.1 / 4.0 shaders via `tensa-metal-build`.

#[cfg(target_os = "macos")]
fn main() {
    tensa_metal_build::compile_macos_model_shaders(
        "movieroll_kernels",
        tensa_metal_build::ShaderTiers::Metal2And3And4,
    );
}

#[cfg(not(target_os = "macos"))]
fn main() {}
