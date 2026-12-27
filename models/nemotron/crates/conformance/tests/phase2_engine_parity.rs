//! End-to-end Metal GPU vs CPU FP32 golden oracle parity tests for `tensa-nemotron` across all
//! three checkpoint formats (`BF16`, `MLX-4bit`, `ModelOpt NVFP4`), both KV policies (`Bf16` and
//! `RotQ4`), Chunked SSD prefill vs sequential decode, Split-KV FlashDecoding (`kv_len >= 256`),
//! and fused GPU `decode_greedy_step` (`clade:RFC-160`, `clade:PLAN-122` Phase 2).
#![cfg(any(target_os = "macos", target_os = "ios", feature = "cuda"))]
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use half::bf16;
use nemotron_conformance::reference::{NemotronRefCache, NemotronRefLayer, NemotronRefModel};
use safetensors::{Dtype, tensor::TensorView};
use tensa_core::quant::quantize_bf16_mlx_affine;
#[cfg(feature = "cuda")]
use tensa_cuda::CudaContext as TestBackend;
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
use tensa_metal::MetalContext as TestBackend;
use tensa_nemotron::{NemotronConfig, NemotronEngine, NemotronKvPrecision, NemotronWeightFormat};

fn new_test_dev() -> Arc<TestBackend> {
    #[cfg(feature = "cuda")]
    {
        Arc::new(TestBackend::with_ordinal(0).expect("CudaContext"))
    }
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    {
        Arc::new(TestBackend::new().expect("MetalContext"))
    }
}

fn small_hybrid_config_json(extra_json: &str) -> String {
    format!(
        r#"{{
  "model_type": "nemotron_h",
  "architectures": ["NemotronHForCausalLM"],
  "vocab_size": 128,
  "hidden_size": 128,
  "num_hidden_layers": 5,
  "hybrid_override_pattern": "MEM*E",
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 32,
  "intermediate_size": 128,
  "moe_intermediate_size": 128,
  "moe_shared_expert_intermediate_size": 128,
  "n_routed_experts": 8,
  "n_shared_experts": 1,
  "num_experts_per_tok": 2,
  "n_group": 1,
  "topk_group": 1,
  "norm_topk_prob": true,
  "routed_scaling_factor": 2.5,
  "mamba_num_heads": 4,
  "mamba_head_dim": 16,
  "ssm_state_size": 16,
  "conv_kernel": 4,
  "n_groups": 2,
  "chunk_size": 4,
  "use_conv_bias": true,
  "layer_norm_epsilon": 1e-5,
  "max_position_embeddings": 1024,
  "tie_word_embeddings": false,
  "bos_token_id": 1,
  "eos_token_id": [2, 11],
  "pad_token_id": 0{extra_json}
}}"#
    )
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_slice_to_le_bytes(vals: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

fn insert_bf16(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    vals: &[f32],
) {
    tensors.insert(name, (Dtype::BF16, shape, f32_to_bf16_bytes(vals)));
}

fn insert_f32(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    vals: &[f32],
) {
    tensors.insert(name, (Dtype::F32, shape, f32_to_le_bytes(vals)));
}

fn insert_mlx_q4(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    vals: &[f32],
) -> Vec<f32> {
    let bf16_bytes = f32_to_bf16_bytes(vals);
    let (packed, scales, biases) =
        quantize_bf16_mlx_affine(&bf16_bytes, out_dim, in_dim, 4, 64).expect("mlx quantize");
    let mut deq = vec![0.0f32; out_dim * in_dim];
    let n_grps = in_dim / 64;
    for r in 0..out_dim {
        for g in 0..n_grps {
            let s = scales[r * n_grps + g].to_f32();
            let b = biases[r * n_grps + g].to_f32();
            for j in 0..64 {
                let col = g * 64 + j;
                let byte = packed[r * (in_dim / 2) + col / 2];
                let q = if col % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                deq[r * in_dim + col] = (q as f32) * s + b;
            }
        }
    }
    tensors.insert(
        format!("{prefix}.weight"),
        (Dtype::U32, vec![out_dim, in_dim / 8], packed),
    );
    tensors.insert(
        format!("{prefix}.scales"),
        (
            Dtype::BF16,
            vec![out_dim, in_dim / 64],
            bf16_slice_to_le_bytes(&scales),
        ),
    );
    tensors.insert(
        format!("{prefix}.biases"),
        (
            Dtype::BF16,
            vec![out_dim, in_dim / 64],
            bf16_slice_to_le_bytes(&biases),
        ),
    );
    deq
}

// FP4 E2M1 positive lookup table & quantization helper matching `nvfp_mxfp.metal`.
const E2M1_POS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn f32_to_e4m3_byte(val: f32) -> u8 {
    let v = val.clamp(0.0, 448.0);
    if v == 0.0 {
        return 0;
    }
    let mut best_code = 1u8;
    let mut best_err = f32::INFINITY;
    for code in 1u8..=126u8 {
        let exp = ((code >> 3) & 0x0F) as i32;
        let mant = (code & 0x07) as f32;
        let decoded = if exp == 0 {
            (mant / 8.0) * 2.0f32.powi(-6)
        } else {
            (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        };
        let err = (decoded - v).abs();
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    best_code
}

fn e4m3_decode(code: u8) -> f32 {
    let exp = ((code >> 3) & 0x0F) as i32;
    let mant = (code & 0x07) as f32;
    if exp == 0 {
        (mant / 8.0) * 2.0f32.powi(-6)
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

fn quantize_nvfp4_modelopt(vals: &[f32], out_dim: usize, in_dim: usize) -> (Vec<u8>, Vec<u8>, f32) {
    assert_eq!(in_dim % 16, 0);
    let max_abs = vals.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
    // Keep block scales well inside E4M3 range (~1.0..16.0).
    let outer_scale = max_abs / 24.0;
    let mut packed = vec![0u8; out_dim * (in_dim / 2)];
    let mut scales = vec![0u8; out_dim * (in_dim / 16)];
    for r in 0..out_dim {
        for g in 0..(in_dim / 16) {
            let base = r * in_dim + g * 16;
            let block = &vals[base..base + 16];
            let bmax = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let raw_s = (bmax / (6.0 * outer_scale)).max(1e-6);
            let sc_code = f32_to_e4m3_byte(raw_s);
            scales[r * (in_dim / 16) + g] = sc_code;
            let eff_s = (e4m3_decode(sc_code) * outer_scale).max(1e-8);
            for pair in 0..8 {
                let q0 = quantize_e2m1(block[pair * 2] / eff_s);
                let q1 = quantize_e2m1(block[pair * 2 + 1] / eff_s);
                packed[r * (in_dim / 2) + g * 8 + pair] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
    }
    (packed, scales, outer_scale)
}

fn quantize_e2m1(x: f32) -> u8 {
    let sign = u8::from(x < 0.0) << 3;
    let ax = x.abs();
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for (i, &v) in E2M1_POS.iter().enumerate() {
        let err = (ax - v).abs();
        if err < best_err {
            best_err = err;
            best = i as u8;
        }
    }
    sign | best
}

fn insert_nvfp4(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    vals: &[f32],
) -> Vec<f32> {
    let (packed, scales, outer_scale) = quantize_nvfp4_modelopt(vals, out_dim, in_dim);
    let mut deq = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        for g in 0..(in_dim / 16) {
            let eff_s = e4m3_decode(scales[r * (in_dim / 16) + g]) * outer_scale;
            for pair in 0..8 {
                let byte = packed[r * (in_dim / 2) + g * 8 + pair];
                let q0 = byte & 0x0F;
                let q1 = byte >> 4;
                let v0 = E2M1_POS[(q0 & 7) as usize] * if (q0 & 8) != 0 { -1.0 } else { 1.0 };
                let v1 = E2M1_POS[(q1 & 7) as usize] * if (q1 & 8) != 0 { -1.0 } else { 1.0 };
                deq[r * in_dim + g * 16 + pair * 2] = v0 * eff_s;
                deq[r * in_dim + g * 16 + pair * 2 + 1] = v1 * eff_s;
            }
        }
    }
    tensors.insert(
        format!("{prefix}.weight"),
        (Dtype::U8, vec![out_dim, in_dim / 2], packed),
    );
    tensors.insert(
        format!("{prefix}.weight_scale"),
        (Dtype::F8_E4M3, vec![out_dim, in_dim / 16], scales),
    );
    tensors.insert(
        format!("{prefix}.weight_scale_2"),
        (Dtype::F32, vec![1], outer_scale.to_le_bytes().to_vec()),
    );
    deq
}

fn write_safetensors_dir(
    dir: &Path,
    config_json: &str,
    tensors: &BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
) {
    fs::write(dir.join("config.json"), config_json).expect("write config.json");
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, (dt, sh, bytes))| {
            (
                k.as_str(),
                TensorView::new(*dt, sh.clone(), bytes.as_slice()).expect("tensor view"),
            )
        })
        .collect();
    let serialized = safetensors::serialize(views, None).expect("serialize safetensors");
    fs::write(dir.join("model.safetensors"), serialized).expect("write model.safetensors");
}

fn write_side_weights(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    ref_model: &NemotronRefModel,
) {
    let cfg = &ref_model.cfg;
    let d = cfg.hidden_size;
    insert_bf16(
        tensors,
        "backbone.norm_f.weight".to_owned(),
        vec![d],
        &ref_model.norm_f,
    );
    for (l, layer) in ref_model.layers.iter().enumerate() {
        match layer {
            NemotronRefLayer::Mamba(ml) => {
                insert_bf16(
                    tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &ml.norm_w,
                );
                let pfx = format!("backbone.layers.{l}.mixer");
                insert_bf16(
                    tensors,
                    format!("{pfx}.conv1d.weight"),
                    vec![cfg.mamba_conv_dim(), 1, cfg.conv_kernel],
                    &ml.conv_w,
                );
                if let Some(ref b) = ml.conv_b {
                    insert_bf16(
                        tensors,
                        format!("{pfx}.conv1d.bias"),
                        vec![cfg.mamba_conv_dim()],
                        b,
                    );
                }
                insert_f32(
                    tensors,
                    format!("{pfx}.A_log"),
                    vec![cfg.mamba_num_heads],
                    &ml.a_log,
                );
                insert_f32(
                    tensors,
                    format!("{pfx}.dt_bias"),
                    vec![cfg.mamba_num_heads],
                    &ml.dt_bias,
                );
                insert_f32(
                    tensors,
                    format!("{pfx}.D"),
                    vec![cfg.mamba_num_heads],
                    &ml.d_skip,
                );
                insert_f32(
                    tensors,
                    format!("{pfx}.norm.weight"),
                    vec![cfg.mamba_d_inner()],
                    &ml.gated_norm_w,
                );
            }
            NemotronRefLayer::Moe(moel) => {
                insert_bf16(
                    tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &moel.norm_w,
                );
                let pfx = format!("backbone.layers.{l}.mixer.gate");
                insert_bf16(
                    tensors,
                    format!("{pfx}.weight"),
                    vec![cfg.n_routed_experts, d],
                    &moel.router_w,
                );
                insert_f32(
                    tensors,
                    format!("{pfx}.e_score_correction_bias"),
                    vec![cfg.n_routed_experts],
                    &moel.router_bias,
                );
            }
            NemotronRefLayer::Attention(al) => {
                insert_bf16(
                    tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &al.norm_w,
                );
            }
            NemotronRefLayer::Mlp(mlpl) => {
                insert_bf16(
                    tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &mlpl.norm_w,
                );
            }
        }
    }
}

fn export_bf16_checkpoint(dir: &Path, ref_model: &NemotronRefModel) {
    let cfg = &ref_model.cfg;
    let d = cfg.hidden_size;
    let mut tensors = BTreeMap::new();
    write_side_weights(&mut tensors, ref_model);
    insert_bf16(
        &mut tensors,
        "backbone.embeddings.weight".to_owned(),
        vec![cfg.vocab_size, d],
        &ref_model.embeddings,
    );
    insert_bf16(
        &mut tensors,
        "lm_head.weight".to_owned(),
        vec![cfg.vocab_size, d],
        &ref_model.lm_head,
    );
    for (l, layer) in ref_model.layers.iter().enumerate() {
        let pfx = format!("backbone.layers.{l}.mixer");
        match layer {
            NemotronRefLayer::Mamba(ml) => {
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.in_proj.weight"),
                    vec![cfg.mamba_in_proj_dim(), d],
                    &ml.in_proj_w,
                );
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.out_proj.weight"),
                    vec![d, cfg.mamba_d_inner()],
                    &ml.out_proj_w,
                );
            }
            NemotronRefLayer::Moe(moel) => {
                for (ei, (up, dn)) in moel
                    .experts_up
                    .iter()
                    .zip(moel.experts_down.iter())
                    .enumerate()
                {
                    insert_bf16(
                        &mut tensors,
                        format!("{pfx}.experts.{ei}.up_proj.weight"),
                        vec![cfg.moe_intermediate_size, d],
                        up,
                    );
                    insert_bf16(
                        &mut tensors,
                        format!("{pfx}.experts.{ei}.down_proj.weight"),
                        vec![d, cfg.moe_intermediate_size],
                        dn,
                    );
                }
                if let Some((ref su, ref sd)) = moel.shared_expert {
                    insert_bf16(
                        &mut tensors,
                        format!("{pfx}.shared_experts.up_proj.weight"),
                        vec![cfg.moe_shared_expert_intermediate_size, d],
                        su,
                    );
                    insert_bf16(
                        &mut tensors,
                        format!("{pfx}.shared_experts.down_proj.weight"),
                        vec![d, cfg.moe_shared_expert_intermediate_size],
                        sd,
                    );
                }
            }
            NemotronRefLayer::Attention(al) => {
                let q_dim = cfg.num_attention_heads * cfg.head_dim;
                let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.q_proj.weight"),
                    vec![q_dim, d],
                    &al.q_w,
                );
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.k_proj.weight"),
                    vec![kv_dim, d],
                    &al.k_w,
                );
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.v_proj.weight"),
                    vec![kv_dim, d],
                    &al.v_w,
                );
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.o_proj.weight"),
                    vec![d, q_dim],
                    &al.o_w,
                );
            }
            NemotronRefLayer::Mlp(mlpl) => {
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.up_proj.weight"),
                    vec![cfg.intermediate_size, d],
                    &mlpl.up_w,
                );
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.down_proj.weight"),
                    vec![d, cfg.intermediate_size],
                    &mlpl.down_w,
                );
            }
        }
    }
    write_safetensors_dir(dir, &small_hybrid_config_json(""), &tensors);
}

fn export_mlx4_checkpoint(dir: &Path, ref_model: &NemotronRefModel) -> NemotronRefModel {
    let mut deq_model = ref_model.clone();
    let cfg = &ref_model.cfg;
    let d = cfg.hidden_size;
    let mut tensors = BTreeMap::new();
    write_side_weights(&mut tensors, ref_model);
    deq_model.embeddings = insert_mlx_q4(
        &mut tensors,
        "backbone.embeddings",
        cfg.vocab_size,
        d,
        &ref_model.embeddings,
    );
    deq_model.lm_head = insert_mlx_q4(
        &mut tensors,
        "lm_head",
        cfg.vocab_size,
        d,
        &ref_model.lm_head,
    );
    for (l, (layer, deq_layer)) in ref_model
        .layers
        .iter()
        .zip(deq_model.layers.iter_mut())
        .enumerate()
    {
        let pfx = format!("backbone.layers.{l}.mixer");
        match (layer, deq_layer) {
            (NemotronRefLayer::Mamba(ml), NemotronRefLayer::Mamba(dml)) => {
                dml.in_proj_w = insert_mlx_q4(
                    &mut tensors,
                    &format!("{pfx}.in_proj"),
                    cfg.mamba_in_proj_dim(),
                    d,
                    &ml.in_proj_w,
                );
                dml.out_proj_w = insert_mlx_q4(
                    &mut tensors,
                    &format!("{pfx}.out_proj"),
                    d,
                    cfg.mamba_d_inner(),
                    &ml.out_proj_w,
                );
            }
            (NemotronRefLayer::Moe(moel), NemotronRefLayer::Moe(dmoel)) => {
                let mut fc1_flat = Vec::new();
                let mut fc2_flat = Vec::new();
                for (up, dn) in moel.experts_up.iter().zip(moel.experts_down.iter()) {
                    fc1_flat.extend_from_slice(up);
                    fc2_flat.extend_from_slice(dn);
                }
                let e = cfg.n_routed_experts;
                let inter = cfg.moe_intermediate_size;
                let deq1 = insert_mlx_q4(
                    &mut tensors,
                    &format!("{pfx}.switch_mlp.fc1"),
                    e * inter,
                    d,
                    &fc1_flat,
                );
                let deq2 = insert_mlx_q4(
                    &mut tensors,
                    &format!("{pfx}.switch_mlp.fc2"),
                    e * d,
                    inter,
                    &fc2_flat,
                );
                for ei in 0..e {
                    dmoel.experts_up[ei] = deq1[ei * inter * d..(ei + 1) * inter * d].to_vec();
                    dmoel.experts_down[ei] = deq2[ei * d * inter..(ei + 1) * d * inter].to_vec();
                }
                if let (Some((su, sd)), Some((dsu, dsd))) =
                    (&moel.shared_expert, &mut dmoel.shared_expert)
                {
                    *dsu = insert_mlx_q4(
                        &mut tensors,
                        &format!("{pfx}.shared_experts.up_proj"),
                        cfg.moe_shared_expert_intermediate_size,
                        d,
                        su,
                    );
                    *dsd = insert_mlx_q4(
                        &mut tensors,
                        &format!("{pfx}.shared_experts.down_proj"),
                        d,
                        cfg.moe_shared_expert_intermediate_size,
                        sd,
                    );
                }
            }
            (NemotronRefLayer::Attention(al), NemotronRefLayer::Attention(dal)) => {
                let q_dim = cfg.num_attention_heads * cfg.head_dim;
                let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                dal.q_w = insert_mlx_q4(&mut tensors, &format!("{pfx}.q_proj"), q_dim, d, &al.q_w);
                dal.k_w = insert_mlx_q4(&mut tensors, &format!("{pfx}.k_proj"), kv_dim, d, &al.k_w);
                dal.v_w = insert_mlx_q4(&mut tensors, &format!("{pfx}.v_proj"), kv_dim, d, &al.v_w);
                dal.o_w = insert_mlx_q4(&mut tensors, &format!("{pfx}.o_proj"), d, q_dim, &al.o_w);
            }
            (NemotronRefLayer::Mlp(mlpl), NemotronRefLayer::Mlp(dmlpl)) => {
                dmlpl.up_w = insert_mlx_q4(
                    &mut tensors,
                    &format!("{pfx}.up_proj"),
                    cfg.intermediate_size,
                    d,
                    &mlpl.up_w,
                );
                dmlpl.down_w = insert_mlx_q4(
                    &mut tensors,
                    &format!("{pfx}.down_proj"),
                    d,
                    cfg.intermediate_size,
                    &mlpl.down_w,
                );
            }
            _ => unreachable!(),
        }
    }
    let extra = r#", "quantization": {"group_size": 64, "bits": 4}"#;
    write_safetensors_dir(dir, &small_hybrid_config_json(extra), &tensors);
    deq_model
}

fn export_nvfp4_checkpoint(dir: &Path, ref_model: &NemotronRefModel) -> NemotronRefModel {
    let mut deq_model = ref_model.clone();
    let cfg = &ref_model.cfg;
    let d = cfg.hidden_size;
    let mut tensors = BTreeMap::new();
    write_side_weights(&mut tensors, ref_model);
    insert_bf16(
        &mut tensors,
        "backbone.embeddings.weight".to_owned(),
        vec![cfg.vocab_size, d],
        &ref_model.embeddings,
    );
    insert_bf16(
        &mut tensors,
        "lm_head.weight".to_owned(),
        vec![cfg.vocab_size, d],
        &ref_model.lm_head,
    );
    for (l, (layer, deq_layer)) in ref_model
        .layers
        .iter()
        .zip(deq_model.layers.iter_mut())
        .enumerate()
    {
        let pfx = format!("backbone.layers.{l}.mixer");
        match (layer, deq_layer) {
            (NemotronRefLayer::Mamba(ml), NemotronRefLayer::Mamba(dml)) => {
                dml.in_proj_w = insert_nvfp4(
                    &mut tensors,
                    &format!("{pfx}.in_proj"),
                    cfg.mamba_in_proj_dim(),
                    d,
                    &ml.in_proj_w,
                );
                dml.out_proj_w = insert_nvfp4(
                    &mut tensors,
                    &format!("{pfx}.out_proj"),
                    d,
                    cfg.mamba_d_inner(),
                    &ml.out_proj_w,
                );
            }
            (NemotronRefLayer::Moe(moel), NemotronRefLayer::Moe(dmoel)) => {
                for (ei, (up, dn)) in moel
                    .experts_up
                    .iter()
                    .zip(moel.experts_down.iter())
                    .enumerate()
                {
                    dmoel.experts_up[ei] = insert_nvfp4(
                        &mut tensors,
                        &format!("{pfx}.experts.{ei}.up_proj"),
                        cfg.moe_intermediate_size,
                        d,
                        up,
                    );
                    dmoel.experts_down[ei] = insert_nvfp4(
                        &mut tensors,
                        &format!("{pfx}.experts.{ei}.down_proj"),
                        d,
                        cfg.moe_intermediate_size,
                        dn,
                    );
                }
                if let (Some((su, sd)), Some((dsu, dsd))) =
                    (&moel.shared_expert, &mut dmoel.shared_expert)
                {
                    *dsu = insert_nvfp4(
                        &mut tensors,
                        &format!("{pfx}.shared_experts.up_proj"),
                        cfg.moe_shared_expert_intermediate_size,
                        d,
                        su,
                    );
                    *dsd = insert_nvfp4(
                        &mut tensors,
                        &format!("{pfx}.shared_experts.down_proj"),
                        d,
                        cfg.moe_shared_expert_intermediate_size,
                        sd,
                    );
                }
            }
            (NemotronRefLayer::Attention(al), NemotronRefLayer::Attention(_)) => {
                // ModelOpt NVFP4 keeps attention projections in BF16.
                let q_dim = cfg.num_attention_heads * cfg.head_dim;
                let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.q_proj.weight"),
                    vec![q_dim, d],
                    &al.q_w,
                );
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.k_proj.weight"),
                    vec![kv_dim, d],
                    &al.k_w,
                );
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.v_proj.weight"),
                    vec![kv_dim, d],
                    &al.v_w,
                );
                insert_bf16(
                    &mut tensors,
                    format!("{pfx}.o_proj.weight"),
                    vec![d, q_dim],
                    &al.o_w,
                );
            }
            (NemotronRefLayer::Mlp(mlpl), NemotronRefLayer::Mlp(dmlpl)) => {
                dmlpl.up_w = insert_nvfp4(
                    &mut tensors,
                    &format!("{pfx}.up_proj"),
                    cfg.intermediate_size,
                    d,
                    &mlpl.up_w,
                );
                dmlpl.down_w = insert_nvfp4(
                    &mut tensors,
                    &format!("{pfx}.down_proj"),
                    d,
                    cfg.intermediate_size,
                    &mlpl.down_w,
                );
            }
            _ => unreachable!(),
        }
    }
    write_safetensors_dir(dir, &small_hybrid_config_json(""), &tensors);
    deq_model
}

#[test]
fn bf16_metal_engine_matches_cpu_oracle_prefill_decode_rotq4_and_splitkv() {
    let cfg =
        NemotronConfig::from_json_bytes(small_hybrid_config_json("").as_bytes()).expect("cfg");
    let ref_model = NemotronRefModel::synthetic(cfg.clone(), 0xC0DE_5201);
    let tmp = tempfile::tempdir().expect("tempdir");
    export_bf16_checkpoint(tmp.path(), &ref_model);

    let dev = new_test_dev();
    let mut engine =
        NemotronEngine::load_from_dir(Arc::clone(&dev), tmp.path()).expect("load bf16");
    assert_eq!(engine.weight_format(), NemotronWeightFormat::Bf16);

    let prompt = [1u32, 7, 13, 42, 99, 5, 19, 64, 3, 27];

    // 1. CPU FP32 oracle prefill + 4 decode steps
    let mut ref_cache = NemotronRefCache::new(&cfg);
    let ref_prefill = ref_model.forward(&prompt, &mut ref_cache, false);
    let ref_last = &ref_prefill[(prompt.len() - 1) * cfg.vocab_size..];

    // 2. GPU BF16 prefill (crosses multiple Chunked SSD chunks since T=10, chunk_size=4)
    let mut cache = engine
        .new_cache(512, NemotronKvPrecision::Bf16)
        .expect("cache");
    let gpu_last = engine
        .forward_last_logits_f32(&prompt, &mut cache)
        .expect("gpu prefill");
    let cos = cosine(ref_last, &gpu_last);
    let max_diff = ref_last
        .iter()
        .zip(gpu_last.iter())
        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
    assert!(
        cos > 0.999 && max_diff < 0.08,
        "BF16 prefill vs CPU oracle mismatch: cos={cos}, max_diff={max_diff}"
    );
    assert_eq!(
        argmax(ref_last),
        argmax(&gpu_last),
        "prefill argmax mismatch"
    );

    // 3. Compare GPU prefill vs GPU token-by-token (proves Chunked SSD == sequential SSM step)
    let mut seq_cache = engine
        .new_cache(512, NemotronKvPrecision::Bf16)
        .expect("seq cache");
    let mut seq_last = Vec::new();
    for &tok in &prompt {
        seq_last = engine
            .forward_last_logits_f32(&[tok], &mut seq_cache)
            .expect("step");
    }
    let cos_seq = cosine(&gpu_last, &seq_last);
    assert!(
        cos_seq > 0.9995,
        "GPU chunked prefill vs sequential decode mismatch: cos={cos_seq}"
    );

    // 4. Incremental decode: fused GPU `decode_greedy_step` vs logits argmax & CPU oracle
    let mut next_tok = argmax(&gpu_last);
    let mut fused_cache = engine
        .new_cache(512, NemotronKvPrecision::Bf16)
        .expect("fused cache");
    let _ = engine
        .forward_last_logits_f32(&prompt, &mut fused_cache)
        .expect("prefill fused");

    for step in 0..4 {
        let ref_step = ref_model.forward(&[next_tok], &mut ref_cache, false);
        let gpu_step = engine
            .forward_last_logits_f32(&[next_tok], &mut cache)
            .expect("gpu step");
        let fused_next = engine
            .decode_greedy_step(next_tok, &mut fused_cache)
            .expect("fused greedy");
        let cos_s = cosine(&ref_step, &gpu_step);
        assert!(cos_s > 0.999, "step {step} cosine too low: {cos_s}");
        assert_eq!(
            fused_next,
            argmax(&gpu_step),
            "step {step} fused GPU argmax != logits argmax"
        );
        assert_eq!(
            fused_next,
            argmax(&ref_step),
            "step {step} GPU greedy != CPU FP32 oracle"
        );
        next_tok = fused_next;
    }

    // 5. RotQ4 KV parity vs BF16 KV
    let mut rot_cache = engine
        .new_cache(512, NemotronKvPrecision::RotQ4)
        .expect("rotq4 cache");
    let rot_last = engine
        .forward_last_logits_f32(&prompt, &mut rot_cache)
        .expect("rotq4 prefill");
    let cos_rot = cosine(&gpu_last, &rot_last);
    assert!(cos_rot > 0.99, "RotQ4 vs BF16 KV cosine too low: {cos_rot}");

    // 6. Long-context Split-KV FlashDecoding trigger (kv_len >= 256) on both BF16 & RotQ4
    let long_prompt: Vec<u32> = (0..260).map(|i| ((i * 17 + 3) % 128) as u32).collect();
    let mut long_bf16 = engine
        .new_cache(512, NemotronKvPrecision::Bf16)
        .expect("long bf16");
    let _ = engine
        .forward_last_logits_f32(&long_prompt, &mut long_bf16)
        .expect("long prefill bf16");
    let split_bf16_tok = engine
        .decode_greedy_step(7, &mut long_bf16)
        .expect("splitkv bf16 decode");
    assert!((split_bf16_tok as usize) < cfg.vocab_size);

    let mut long_rot = engine
        .new_cache(512, NemotronKvPrecision::RotQ4)
        .expect("long rot");
    let _ = engine
        .forward_last_logits_f32(&long_prompt, &mut long_rot)
        .expect("long prefill rot");
    let split_rot_tok = engine
        .decode_greedy_step(7, &mut long_rot)
        .expect("splitkv rotq4 decode");
    assert!((split_rot_tok as usize) < cfg.vocab_size);
}

#[test]
fn mlx4_metal_engine_autodetects_and_matches_oracle() {
    let cfg =
        NemotronConfig::from_json_bytes(small_hybrid_config_json("").as_bytes()).expect("cfg");
    let ref_model = NemotronRefModel::synthetic(cfg.clone(), 0x4B17_AA02);
    let tmp = tempfile::tempdir().expect("tempdir");
    let deq_ref = export_mlx4_checkpoint(tmp.path(), &ref_model);

    let dev = new_test_dev();
    let mut engine =
        NemotronEngine::load_from_dir(Arc::clone(&dev), tmp.path()).expect("load mlx4");
    assert_eq!(
        engine.weight_format(),
        NemotronWeightFormat::MlxAffine {
            bits: 4,
            group_size: 64
        }
    );

    let prompt = [1u32, 9, 24, 55, 11, 33];
    let mut ref_cache = NemotronRefCache::new(&cfg);
    let ref_prefill = deq_ref.forward(&prompt, &mut ref_cache, false);
    let ref_last = &ref_prefill[(prompt.len() - 1) * cfg.vocab_size..];

    let mut cache = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("cache");
    let gpu_last = engine
        .forward_last_logits_f32(&prompt, &mut cache)
        .expect("mlx4 prefill");
    let cos = cosine(ref_last, &gpu_last);
    assert!(
        cos > 0.999,
        "MLX-4bit vs dequantized FP32 oracle cosine too low: {cos}"
    );

    // Verify fused Q4 GPU argmax matches logits argmax on decode step
    let mut cache2 = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("cache2");
    let _ = engine
        .forward_last_logits_f32(&prompt, &mut cache2)
        .expect("mlx4 prefill 2");
    let logits_step = engine
        .forward_last_logits_f32(&[42], &mut cache)
        .expect("mlx4 step logits");
    let fused_tok = engine
        .decode_greedy_step(42, &mut cache2)
        .expect("mlx4 fused argmax");
    assert_eq!(
        fused_tok,
        argmax(&logits_step),
        "MLX-4bit fused argmax mismatch"
    );
}

#[test]
fn nvfp4_modelopt_metal_engine_autodetects_and_matches_oracle() {
    let cfg =
        NemotronConfig::from_json_bytes(small_hybrid_config_json("").as_bytes()).expect("cfg");
    let ref_model = NemotronRefModel::synthetic(cfg.clone(), 0xF004_BB03);
    let tmp = tempfile::tempdir().expect("tempdir");
    let deq_ref = export_nvfp4_checkpoint(tmp.path(), &ref_model);

    let dev = new_test_dev();
    let mut engine =
        NemotronEngine::load_from_dir(Arc::clone(&dev), tmp.path()).expect("load nvfp4");
    assert_eq!(engine.weight_format(), NemotronWeightFormat::Nvfp4ModelOpt);

    let prompt = [1u32, 12, 31, 4, 88, 17];
    let mut ref_cache = NemotronRefCache::new(&cfg);
    let ref_prefill = deq_ref.forward(&prompt, &mut ref_cache, false);
    let ref_last = &ref_prefill[(prompt.len() - 1) * cfg.vocab_size..];

    let mut cache = engine
        .new_cache(256, NemotronKvPrecision::Bf16)
        .expect("cache");
    let gpu_last = engine
        .forward_last_logits_f32(&prompt, &mut cache)
        .expect("nvfp4 prefill");
    let cos = cosine(ref_last, &gpu_last);
    assert!(
        cos > 0.999,
        "ModelOpt NVFP4 vs dequantized FP32 oracle cosine too low: {cos}"
    );

    let next = engine
        .decode_greedy_step(19, &mut cache)
        .expect("nvfp4 greedy step");
    assert!((next as usize) < cfg.vocab_size);
}
