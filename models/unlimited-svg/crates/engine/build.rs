//! AOT-compiles Unlimited-SVG Metal 3.2 / Metal 4.0 compute shaders via `tensa-metal-build`
//! (`clade:DES-401`, `clade:RFC-109`).

#[cfg(target_os = "macos")]
fn main() {
    tensa_metal_build::MetalBuildConfig::new(
        "unlimited_svg",
        tensa_metal_build::ShaderTiers::Metal3And4,
    )
    .tool_env_prefix("UNLIMITED_SVG")
    .compile_macos_only_or_exit();
}

#[cfg(not(target_os = "macos"))]
fn main() {}
