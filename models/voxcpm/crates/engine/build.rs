//! AOT-compiles VoxCPM2 Metal 2.4 / 3.1 / 4.0 shaders via `tensa-metal-build` (`clade:RFC-109`).

#[cfg(target_os = "macos")]
fn main() {
    tensa_metal_build::MetalBuildConfig::new(
        "voxcpm",
        tensa_metal_build::ShaderTiers::Metal2And3And4,
    )
    .tool_env_prefix("VOXCPM")
    .compile_macos_only_or_exit();
}

#[cfg(not(target_os = "macos"))]
fn main() {}
