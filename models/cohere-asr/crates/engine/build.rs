//! AOT-compiles Cohere Transcribe 2 Metal shaders via `tensa-metal-build` (`clade:RFC-109`).

#[cfg(target_os = "macos")]
fn main() {
    tensa_metal_build::MetalBuildConfig::new(
        "cohere_transcribe",
        tensa_metal_build::ShaderTiers::Metal3And4,
    )
    .tool_env_prefix("COHERE_TRANSCRIBE")
    .compile_macos_only_or_exit();
}

#[cfg(not(target_os = "macos"))]
fn main() {}
