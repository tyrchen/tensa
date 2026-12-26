//! AOT-compiles Fish Audio Encoder Metal compute shaders via `tensa-metal-build` (`clade:RFC-134`).
#![allow(clippy::expect_used)]

use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

fn main() {
    let config = MetalBuildConfig::new("fish_audio", ShaderTiers::LatestSingle);
    compile_shaders(&config).expect("failed to compile Fish Audio Metal shaders");
}
