//! AOT-compiles Qwen4 Metal 3.1+, Metal 4.0, and Metal 4.1 NAX compute shaders via
//! `tensa-metal-build` (`clade:RFC-109`, `clade:RES-236`).

fn main() {
    tensa_metal_build::compile_model_shaders("qwen4", tensa_metal_build::ShaderTiers::Metal3And4);
}
