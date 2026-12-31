//! Build script: AOT-compiles shared Tensa Metal compute shaders into an embedded
//! `TENSA_OPS_METALLIB`, trimmed strictly to the active Cargo feature set (`clade:DES-509`).

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn main() {
    use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

    let has = |feat: &str| std::env::var_os(feat).is_some();

    let infer_bf16 = has("CARGO_FEATURE_INFER_BF16");
    let infer_f32 = has("CARGO_FEATURE_INFER_F32");
    let infer_f16 = has("CARGO_FEATURE_INFER_F16");
    let infer_audio = has("CARGO_FEATURE_INFER_AUDIO");
    let train = has("CARGO_FEATURE_TRAIN");
    let train_vision = has("CARGO_FEATURE_TRAIN_VISION");
    let train_audio = has("CARGO_FEATURE_TRAIN_AUDIO");
    let metal3_only = has("CARGO_FEATURE_METAL3_ONLY");

    let mut include_files: Vec<String> = Vec::new();
    if infer_bf16 {
        include_files.push("dense_bf16.metal".to_owned());
        include_files.push("nvfp_mxfp.metal".to_owned());
        include_files.push("gguf_quant.metal".to_owned());
        include_files.push("kv_rot_4b.metal".to_owned());
        include_files.push("lowbit_ortho_moe.metal".to_owned());
        include_files.push("mamba2.metal".to_owned());
        include_files.push("moe_relu2_router.metal".to_owned());
        include_files.push("attn_nope.metal".to_owned());
        include_files.push("mla.metal".to_owned());
        include_files.push("sparse_attn.metal".to_owned());
        include_files.push("delta_attn.metal".to_owned());
        include_files.push("rope_shift.metal".to_owned());
        include_files.push("moe_swiglu.metal".to_owned());
        include_files.push("diffusion_ops.metal".to_owned());
    }
    if infer_f32 {
        include_files.push("dense_f32.metal".to_owned());
    }
    if infer_f16 || infer_bf16 {
        include_files.push("infer_quant_common.metal".to_owned());
        include_files.push("infer_attn_lora.metal".to_owned());
    }
    if infer_audio {
        include_files.push("audio_infer.metal".to_owned());
    }
    if infer_bf16 || infer_f32 || infer_audio || train {
        include_files.push("seq_block.metal".to_owned());
    }
    if train {
        include_files.push("train_bf16.metal".to_owned());
        include_files.push("paged_infer.metal".to_owned());
        include_files.push("qat_ste.metal".to_owned());
        include_files.push("seq_loss.metal".to_owned());
        include_files.push("seq_block_bwd.metal".to_owned());
        include_files.push("optim_fused.metal".to_owned());
        include_files.push("distill_kl.metal".to_owned());
        include_files.push("moe_train.metal".to_owned());
        include_files.push("gemma4_bwd.metal".to_owned());
        include_files.push("mamba2_bwd.metal".to_owned());
        include_files.push("gdn_bwd.metal".to_owned());
        include_files.push("fp8_train.metal".to_owned());
    }
    if train_vision {
        include_files.push("vision_f32.metal".to_owned());
        include_files.push("vision_train_f32.metal".to_owned());
        include_files.push("vision_bf16_train.metal".to_owned());
    }
    if train_audio {
        include_files.push("audio_train.metal".to_owned());
    }

    let tiers = if metal3_only {
        ShaderTiers::Metal3Only
    } else {
        ShaderTiers::Metal2And3And4
    };
    let mut cfg = MetalBuildConfig::new("tensa_ops", tiers)
        .const_name("TENSA_OPS_METALLIB")
        .define("TENSA_SELECT_DTYPES");
    if infer_f16 || (infer_audio && !infer_bf16) {
        cfg = cfg.define("TENSA_ENABLE_F16");
    }
    if infer_bf16 || (infer_audio && !infer_f16) {
        cfg = cfg.define("TENSA_ENABLE_BF16");
    }
    if !include_files.is_empty() {
        cfg = cfg.include_files(include_files);
    }

    let out = compile_shaders(&cfg).unwrap_or_else(|e| {
        panic!("failed to compile tensa-ops Metal shaders: {e}");
    });
    println!("cargo:rustc-check-cfg=cfg(tensa_ops_has_metal4)");
    println!("cargo:rustc-check-cfg=cfg(tensa_ops_has_metal2)");
    if out.has_metal4 {
        println!("cargo:rustc-cfg=tensa_ops_has_metal4");
    }
    if out.has_metal2 {
        println!("cargo:rustc-cfg=tensa_ops_has_metal2");
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn main() {}
