//! AOT-compiles shared Gemma 4 Metal compute shaders via `tensa-metal-build` (`clade:DES-479`).

fn main() {
    tensa_metal_build::compile_model_shaders("gemma4", tensa_metal_build::ShaderTiers::Metal3And4);
}
