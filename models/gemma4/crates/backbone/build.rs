//! AOT-compiles shared Gemma 4 Metal compute shaders via `tensa-metal-build` (`clade:DES-479`).
#![allow(clippy::expect_used)]

use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

fn main() {
    let config = MetalBuildConfig::new("gemma4", ShaderTiers::Metal3And4);
    compile_shaders(&config).expect("failed to compile Gemma 4 Metal shaders");
}
