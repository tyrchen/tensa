//! AOT-compiles Qwen4 Metal 3.1+, Metal 4.0, and Metal 4.1 NAX compute shaders via
//! `tensa-metal-build` (`clade:RFC-109`, `clade:RES-236`).
#![allow(clippy::expect_used)]

use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

fn main() {
    let config = MetalBuildConfig::new("qwen4", ShaderTiers::Metal3And4);
    compile_shaders(&config).expect("failed to compile Qwen4 Metal shaders");
}
