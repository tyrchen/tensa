//! End-to-end verification for [`BlueprintVlmModel<B>`] (`Qwen2.5-VL`, `Pixtral`, `SigLIP2` +
//! `DecoderBlueprint`), runtime [`KvQuantMode`] (`Bf16`, `Fp8E4m3`, `Int8`, `RotQ4`), 3D mRoPE
//! multi-image prefill + decode continuity, [`BlueprintLoraOverlay<B>`], and [`VlmInputLimits`]
//! across CPU, Apple Metal GPU, and NVIDIA CUDA GPU.
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::unwrap_used
)]

mod common;

use std::{fs, path::Path, sync::Arc};

use common::{Bf16Map, cosine_similarity, det_norm_w, det_rgb, det_vec};
use half::bf16;
use serde_json::json;
use tempfile::TempDir;
use tensa_core::Backend;
use tensa_model_kit::{
    BlueprintDecoderModel, BlueprintLoraOverlay, BlueprintLoraTarget, BlueprintVlmModel,
    KvQuantMode, ModelKitError, RawImage, SamplerConfig, VisionArchitecture, VlmInputLimits,
};
use tensa_ops::{LoadTimeQuantBits, RuntimeLoraOverlay};

fn add_decoder_weights(
    m: &mut Bf16Map,
    pfx: &str,
    v: usize,
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    inter: usize,
    qkv_bias: bool,
    qk_norm: bool,
    seed: u64,
) {
    let (qd, kvd) = (nh * hd, nkv * hd);
    m.put(
        format!("{pfx}embed_tokens.weight"),
        &[v, d],
        det_vec(v * d, seed, 0.15),
    );
    m.put(
        format!("{pfx}layers.0.input_layernorm.weight"),
        &[d],
        det_norm_w(d, seed + 1),
    );
    m.put(
        format!("{pfx}layers.0.self_attn.q_proj.weight"),
        &[qd, d],
        det_vec(qd * d, seed + 2, 0.1),
    );
    m.put(
        format!("{pfx}layers.0.self_attn.k_proj.weight"),
        &[kvd, d],
        det_vec(kvd * d, seed + 3, 0.1),
    );
    m.put(
        format!("{pfx}layers.0.self_attn.v_proj.weight"),
        &[kvd, d],
        det_vec(kvd * d, seed + 4, 0.1),
    );
    m.put(
        format!("{pfx}layers.0.self_attn.o_proj.weight"),
        &[d, qd],
        det_vec(d * qd, seed + 5, 0.1),
    );
    if qkv_bias {
        m.put(
            format!("{pfx}layers.0.self_attn.q_proj.bias"),
            &[qd],
            det_vec(qd, seed + 6, 0.02),
        );
        m.put(
            format!("{pfx}layers.0.self_attn.k_proj.bias"),
            &[kvd],
            det_vec(kvd, seed + 7, 0.02),
        );
        m.put(
            format!("{pfx}layers.0.self_attn.v_proj.bias"),
            &[kvd],
            det_vec(kvd, seed + 8, 0.02),
        );
    }
    if qk_norm {
        m.put(
            format!("{pfx}layers.0.self_attn.q_norm.weight"),
            &[hd],
            det_norm_w(hd, seed + 9),
        );
        m.put(
            format!("{pfx}layers.0.self_attn.k_norm.weight"),
            &[hd],
            det_norm_w(hd, seed + 10),
        );
    }
    m.put(
        format!("{pfx}layers.0.post_attention_layernorm.weight"),
        &[d],
        det_norm_w(d, seed + 11),
    );
    m.put(
        format!("{pfx}layers.0.mlp.gate_proj.weight"),
        &[inter, d],
        det_vec(inter * d, seed + 12, 0.1),
    );
    m.put(
        format!("{pfx}layers.0.mlp.up_proj.weight"),
        &[inter, d],
        det_vec(inter * d, seed + 13, 0.1),
    );
    m.put(
        format!("{pfx}layers.0.mlp.down_proj.weight"),
        &[d, inter],
        det_vec(d * inter, seed + 14, 0.1),
    );
    m.put(format!("{pfx}norm.weight"), &[d], det_norm_w(d, seed + 15));
    m.put("lm_head.weight", &[v, d], det_vec(v * d, seed + 16, 0.15));
}

fn write_synthetic_qwen2_5_vl_dir(dir: &Path) {
    let (vh, vi, v_heads, patch, tp, merge) = (64, 96, 4, 8, 2, 2);
    let patch_dim = 3 * tp * patch * patch;
    let (v, d, nh, nkv, hd, inter) = (64, 64, 2, 2, 32, 96);
    let cfg = json!({
        "model_type": "qwen2_5_vl",
        "vocab_size": v,
        "hidden_size": d,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "rope_scaling": { "mrope_section": [4, 6, 6] },
        "max_position_embeddings": 256,
        "tie_word_embeddings": false,
        "image_token_id": 60,
        "eos_token_id": [63],
        "vision_config": {
            "model_type": "qwen2_5_vl",
            "hidden_size": vh,
            "intermediate_size": vi,
            "depth": 1,
            "num_heads": v_heads,
            "patch_size": patch,
            "temporal_patch_size": tp,
            "spatial_merge_size": merge,
            "in_chans": 3,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "out_hidden_size": d,
            "min_pixels": 256,
            "max_pixels": 4096
        }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
    let mut m = Bf16Map::new();
    m.put(
        "visual.patch_embed.proj.weight",
        &[vh, 3, tp, patch, patch],
        det_vec(vh * patch_dim, 100, 0.12),
    );
    m.put("visual.blocks.0.norm1.weight", &[vh], det_norm_w(vh, 101));
    m.put(
        "visual.blocks.0.attn.qkv.weight",
        &[3 * vh, vh],
        det_vec(3 * vh * vh, 102, 0.1),
    );
    m.put(
        "visual.blocks.0.attn.qkv.bias",
        &[3 * vh],
        det_vec(3 * vh, 103, 0.02),
    );
    m.put(
        "visual.blocks.0.attn.proj.weight",
        &[vh, vh],
        det_vec(vh * vh, 104, 0.1),
    );
    m.put(
        "visual.blocks.0.attn.proj.bias",
        &[vh],
        det_vec(vh, 105, 0.02),
    );
    m.put("visual.blocks.0.norm2.weight", &[vh], det_norm_w(vh, 106));
    m.put(
        "visual.blocks.0.mlp.gate_proj.weight",
        &[vi, vh],
        det_vec(vi * vh, 107, 0.1),
    );
    m.put(
        "visual.blocks.0.mlp.up_proj.weight",
        &[vi, vh],
        det_vec(vi * vh, 108, 0.1),
    );
    m.put(
        "visual.blocks.0.mlp.down_proj.weight",
        &[vh, vi],
        det_vec(vh * vi, 109, 0.1),
    );
    let merged_in = vh * merge * merge;
    m.put("visual.merger.ln_q.weight", &[vh], det_norm_w(vh, 110));
    m.put(
        "visual.merger.mlp.0.weight",
        &[merged_in, merged_in],
        det_vec(merged_in * merged_in, 111, 0.08),
    );
    m.put(
        "visual.merger.mlp.0.bias",
        &[merged_in],
        det_vec(merged_in, 112, 0.02),
    );
    m.put(
        "visual.merger.mlp.2.weight",
        &[d, merged_in],
        det_vec(d * merged_in, 113, 0.08),
    );
    m.put("visual.merger.mlp.2.bias", &[d], det_vec(d, 114, 0.02));
    add_decoder_weights(&mut m, "model.", v, d, nh, nkv, hd, inter, true, false, 200);
    m.write_to_dir(dir, false);
}

fn write_synthetic_pixtral_vlm_dir(dir: &Path) {
    let (vh, vi, v_heads, patch) = (64, 96, 4, 8);
    let patch_dim = 3 * patch * patch;
    let (v, d, nh, nkv, hd, inter) = (64, 64, 2, 2, 32, 96);
    let cfg = json!({
        "model_type": "mistral3",
        "image_token_index": 10,
        "vision_config": {
            "model_type": "pixtral",
            "hidden_size": vh,
            "intermediate_size": vi,
            "num_hidden_layers": 1,
            "num_attention_heads": v_heads,
            "patch_size": patch,
            "image_size": 32,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10_000.0
        },
        "text_config": {
            "model_type": "mistral",
            "vocab_size": v,
            "hidden_size": d,
            "intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1_000_000.0,
            "max_position_embeddings": 256,
            "tie_word_embeddings": false,
            "eos_token_id": [63]
        }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).expect("write pixtral config");
    let mut m = Bf16Map::new();
    m.put(
        "vision_tower.patch_conv.weight",
        &[vh, 3, patch, patch],
        det_vec(vh * patch_dim, 300, 0.12),
    );
    m.put(
        "vision_tower.transformer.layers.0.attention_norm.weight",
        &[vh],
        det_norm_w(vh, 301),
    );
    m.put(
        "vision_tower.transformer.layers.0.attention.q_proj.weight",
        &[vh, vh],
        det_vec(vh * vh, 302, 0.1),
    );
    m.put(
        "vision_tower.transformer.layers.0.attention.k_proj.weight",
        &[vh, vh],
        det_vec(vh * vh, 303, 0.1),
    );
    m.put(
        "vision_tower.transformer.layers.0.attention.v_proj.weight",
        &[vh, vh],
        det_vec(vh * vh, 304, 0.1),
    );
    m.put(
        "vision_tower.transformer.layers.0.attention.o_proj.weight",
        &[vh, vh],
        det_vec(vh * vh, 305, 0.1),
    );
    m.put(
        "vision_tower.transformer.layers.0.ffn_norm.weight",
        &[vh],
        det_norm_w(vh, 306),
    );
    m.put(
        "vision_tower.transformer.layers.0.feed_forward.gate_proj.weight",
        &[vi, vh],
        det_vec(vi * vh, 307, 0.1),
    );
    m.put(
        "vision_tower.transformer.layers.0.feed_forward.up_proj.weight",
        &[vi, vh],
        det_vec(vi * vh, 308, 0.1),
    );
    m.put(
        "vision_tower.transformer.layers.0.feed_forward.down_proj.weight",
        &[vh, vi],
        det_vec(vh * vi, 309, 0.1),
    );
    m.put(
        "multi_modal_projector.linear_1.weight",
        &[d, vh],
        det_vec(d * vh, 310, 0.1),
    );
    m.put(
        "multi_modal_projector.linear_2.weight",
        &[d, d],
        det_vec(d * d, 311, 0.1),
    );
    add_decoder_weights(
        &mut m,
        "language_model.model.",
        v,
        d,
        nh,
        nkv,
        hd,
        inter,
        false,
        false,
        400,
    );
    m.write_to_dir(dir, false);
}

fn verify_vlm_and_kv_modes<B: Backend>(dev: Arc<B>, lib: Option<&B::Library>, label: &str) {
    let tmp = TempDir::new().expect("tempdir");
    let qwen_dir = tmp.path().join("qwen2_5_vl");
    let pix_dir = tmp.path().join("pixtral_vlm");
    fs::create_dir_all(&qwen_dir).expect("mkdir qwen");
    fs::create_dir_all(&pix_dir).expect("mkdir pixtral");
    write_synthetic_qwen2_5_vl_dir(&qwen_dir);
    write_synthetic_pixtral_vlm_dir(&pix_dir);

    // 1. Qwen2.5-VL auto-load + multi-image prefill + 3D mRoPE + KV quant parity + VRAM savings.
    let vlm = BlueprintVlmModel::load_from_dir_with_library(
        Arc::clone(&dev),
        lib,
        &qwen_dir,
        LoadTimeQuantBits::None,
        KvQuantMode::Bf16,
    )
    .expect("load Qwen2.5-VL");
    assert_eq!(
        vlm.vision_tower().config().architecture,
        VisionArchitecture::QwenNaViT
    );
    assert!(vlm.uses_3d_mrope());
    assert_eq!(vlm.image_token_id(), 60);

    let img1 = det_rgb(32, 32, 11);
    let img2 = det_rgb(48, 32, 22);
    let raw_imgs = [
        RawImage::new(&img1, 32, 32).expect("img1"),
        RawImage::new(&img2, 48, 32).expect("img2"),
    ];
    let counts = vlm.expected_image_token_counts(&raw_imgs).expect("counts");
    assert_eq!(counts, vec![4, 6]);
    let mut prompt = vec![1_u32, 5];
    prompt.extend(std::iter::repeat_n(60_u32, counts[0]));
    prompt.push(7);
    prompt.extend(std::iter::repeat_n(60_u32, counts[1]));
    prompt.extend([9, 10]);

    let mut bf16_sess = vlm
        .new_session_with_kv_mode(128, SamplerConfig::default(), KvQuantMode::Bf16)
        .expect("bf16 session");
    let (ref_prefill_logits, cached) = vlm
        .prefill_session_logits(&mut bf16_sess, &prompt, &raw_imgs)
        .expect("bf16 multimodal prefill");
    assert_eq!(cached, 0);
    assert_eq!(ref_prefill_logits.len(), 64);
    assert!(ref_prefill_logits.iter().all(|v| v.is_finite()));
    let ref_decode_logits = bf16_sess.decode_step_logits(12).expect("bf16 decode step");
    assert!(ref_decode_logits.iter().all(|v| v.is_finite()));
    let bf16_kv_bytes = bf16_sess.kv_cache().kv_storage_bytes();

    for (mode, min_cos, min_ratio) in [
        (KvQuantMode::Fp8E4m3, 0.99, 1.5),
        (KvQuantMode::Int8, 0.99, 1.5),
        (KvQuantMode::RotQ4, 0.94, 2.2),
    ] {
        let mut q_sess = vlm
            .new_session_with_kv_mode(128, SamplerConfig::default(), mode)
            .expect("quant session");
        assert_eq!(q_sess.kv_quant_mode(), mode);
        assert!(
            q_sess.kv_cache().kv_storage_bytes() < bf16_kv_bytes,
            "{label} {mode:?}: expected KV bytes < bf16 ({} >= {bf16_kv_bytes})",
            q_sess.kv_cache().kv_storage_bytes()
        );
        assert!(
            q_sess.kv_cache().compression_ratio_vs_bf16() > min_ratio,
            "{label} {mode:?}: ratio {:.2}x <= {min_ratio:.2}x",
            q_sess.kv_cache().compression_ratio_vs_bf16()
        );
        let (q_prefill, _) = vlm
            .prefill_session_logits(&mut q_sess, &prompt, &raw_imgs)
            .expect("quant multimodal prefill");
        let q_decode = q_sess.decode_step_logits(12).expect("quant decode step");
        let cos_pre = cosine_similarity(&ref_prefill_logits, &q_prefill);
        let cos_dec = cosine_similarity(&ref_decode_logits, &q_decode);
        assert!(
            cos_pre > min_cos && cos_dec > min_cos,
            "{label} {mode:?}: prefill cos={cos_pre:.4}, decode cos={cos_dec:.4} (min {min_cos})"
        );
    }

    // 2. LoRA overlay mounted on session perturbs multimodal logits deterministically.
    let mut lora_sess = vlm
        .new_session(128, SamplerConfig::default())
        .expect("lora session");
    let mut overlay = BlueprintLoraOverlay::new(1);
    let a_bytes: Vec<u8> = det_vec(4 * 64, 701, 0.25)
        .into_iter()
        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let b_bytes: Vec<u8> = det_vec(64 * 4, 702, 0.25)
        .into_iter()
        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let pair =
        RuntimeLoraOverlay::from_bf16_bytes(dev.as_ref(), &a_bytes, &b_bytes, 64, 64, 4, 1.0)
            .expect("lora pair");
    overlay
        .insert(0, BlueprintLoraTarget::QProj, pair)
        .expect("insert lora");
    lora_sess
        .set_lora_overlay(Some(Arc::new(overlay)))
        .expect("mount lora");
    let (lora_logits, _) = vlm
        .prefill_session_logits(&mut lora_sess, &prompt, &raw_imgs)
        .expect("lora prefill");
    let diff: f32 = ref_prefill_logits
        .iter()
        .zip(&lora_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        diff > 1e-4,
        "{label}: expected LoRA overlay to change logits, diff={diff}"
    );

    // 3. VlmInputLimits enforces max_images and max_pixels_per_image.
    let strict_vlm = vlm.with_input_limits(VlmInputLimits {
        max_images: 1,
        max_pixels_per_image: 1024,
        ..VlmInputLimits::default()
    });
    assert!(matches!(
        strict_vlm.encode_and_project_images(&raw_imgs),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        strict_vlm.encode_and_project_images(&[raw_imgs[1]]),
        Err(ModelKitError::InvalidInput(_))
    ));

    // 4. Pixtral VLM auto-load + text-only fallback + multi-image prefill under FP8 KV.
    let pix = BlueprintVlmModel::load_from_dir_with_library(
        Arc::clone(&dev),
        lib,
        &pix_dir,
        LoadTimeQuantBits::None,
        KvQuantMode::Fp8E4m3,
    )
    .expect("load Pixtral VLM");
    assert_eq!(
        pix.vision_tower().config().architecture,
        VisionArchitecture::PixtralVit
    );
    assert_eq!(pix.image_token_id(), 10);
    assert_eq!(pix.kv_mode(), KvQuantMode::Fp8E4m3);

    let mut pix_sess = pix
        .new_session(128, SamplerConfig::default())
        .expect("pixtral session");
    let (text_logits, _) = pix
        .prefill_session_logits(&mut pix_sess, &[1, 2, 3, 4], &[])
        .expect("pixtral text fallback");
    assert_eq!(text_logits.len(), 64);
    assert!(text_logits.iter().all(|v| v.is_finite()));

    let p_img = det_rgb(16, 16, 33);
    let p_raw = [RawImage::new(&p_img, 16, 16).expect("p_img")];
    let p_cnt = pix.expected_image_token_counts(&p_raw).expect("p_cnt");
    assert_eq!(p_cnt, vec![4]);
    let p_prompt = vec![1, 10, 10, 10, 10, 5];
    let (p_logits, _) = pix
        .prefill_session_logits(&mut pix_sess, &p_prompt, &p_raw)
        .expect("pixtral multimodal prefill");
    assert!(p_logits.iter().all(|v| v.is_finite()));

    // 5. BlueprintDecoderModel standalone runtime KvQuantMode verification.
    let dec = Arc::new(
        BlueprintDecoderModel::load_from_dir_with_library(
            dev,
            lib,
            &qwen_dir,
            LoadTimeQuantBits::None,
        )
        .expect("load standalone decoder")
        .with_kv_mode(KvQuantMode::RotQ4),
    );
    assert_eq!(dec.kv_mode(), KvQuantMode::RotQ4);
    let mut ds = dec
        .new_session(64, SamplerConfig::default())
        .expect("rotq4 dec session");
    let l0 = ds.prefill_logits(&[1, 2, 3, 4]).expect("rotq4 dec prefill");
    let l1 = ds.decode_step_logits(5).expect("rotq4 dec step");
    assert!(l0.iter().all(|v| v.is_finite()) && l1.iter().all(|v| v.is_finite()));
}

#[test]
fn blueprint_vlm_and_kv_quant_e2e_cpu() {
    verify_vlm_and_kv_modes(Arc::new(tensa_cpu::CpuContext::new()), None, "CPU");
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
#[test]
fn blueprint_vlm_and_kv_quant_e2e_metal() {
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext::new"));
    let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev)).expect("ops lib");
    verify_vlm_and_kv_modes(dev, Some(lib.library()), "Metal");
}

#[cfg(feature = "cuda")]
#[test]
fn blueprint_vlm_and_kv_quant_e2e_cuda() {
    let Some(dev) = common::try_cuda_context() else {
        return;
    };
    let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev)).expect("cuda ops lib");
    verify_vlm_and_kv_modes(dev, Some(lib.library()), "CUDA");
}
