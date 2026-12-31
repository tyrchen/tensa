//! AOT-compiles ACE-Music Metal 3.1+ and Metal 4.0 NAX compute shaders via `tensa-metal-build`.

#[cfg(target_os = "macos")]
fn main() {
    tensa_metal_build::compile_macos_model_shaders(
        "acemusic",
        tensa_metal_build::ShaderTiers::Metal3And4,
    );
}

#[cfg(not(target_os = "macos"))]
fn main() {}
