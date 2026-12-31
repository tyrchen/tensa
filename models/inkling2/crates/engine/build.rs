//! AOT-compiles Inkling-2 model-private Metal compute shaders via `tensa-metal-build`
//! (`clade:DES-525`, `clade:PLAN-121`).

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn main() {
    tensa_metal_build::compile_model_shaders(
        "inkling2",
        tensa_metal_build::ShaderTiers::Metal3And4,
    );
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn main() {}
