//! AOT-compiles Fish Audio Encoder Metal compute shaders via `tensa-metal-build` (`clade:RFC-134`).

fn main() {
    tensa_metal_build::compile_model_shaders(
        "fish_audio",
        tensa_metal_build::ShaderTiers::LatestSingle,
    );
}
