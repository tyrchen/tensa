//! End-to-end integration tests for `tensa-mla-lm` covering:
//! 1. DeepSeek-V2-Lite / Moonlight style SafeTensors BF16 (`q_lora_rank = None`, Softmax MoE +
//!    shared expert) across `CpuContext` and Apple Silicon `MetalContext` (prefill vs decode
//!    equivalence, CPU vs Metal parity, Split-KV long-context decode, O(1)
//!    `truncate`/`rollback_to`, and D2D prefix `snapshot_prefix_d2d` / `restore_prefix_d2d`).
//! 2. DeepSeek-V3 style SafeTensors 2D `BlockFp8 (128x128)` (`q_lora_rank = Some(32)`, Sigmoid +
//!    `e_score_correction_bias` + group-limited routing) across CPU and Metal.
//! 3. GGUF `deepseek2` checkpoint with native 3D GGUF MoE (`Q8_0` gate/up + `Q4_K` down) and both
//!    split (`attn_k_b`/`attn_v_b`) and combined (`attn_kv_b`) latent projections loaded via
//!    `MlaLmModel::load_auto` across CPU and Metal.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::disallowed_methods
)]

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tensa_core::{Backend, GgmlType, quantize_f32_to_block_fp8_e4m3};
use tensa_cpu::CpuContext;
use tensa_mla_lm::{
    MlaLinear, MlaLmBackend, MlaLmConfig, MlaLmModel, MlaMlpWeights, MlaQueryWeights,
    MlaRoutedExperts, ScoringFunc,
};
use tensa_model_kit::{SamplerConfig, UnifiedStateCache, argmax_logits};

// ============================================================================
// Deterministic Synthetic Weight & Checkpoint Builders
// ============================================================================

fn det_f32_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<f32> {
    let n = rows * cols;
    let mut out = Vec::with_capacity(n);
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for _ in 0..n {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn det_norm_bf16(dim: usize, seed: u64) -> Vec<u8> {
    let vals = det_f32_matrix(1, dim, seed, 0.08);
    let mut out = Vec::with_capacity(dim * 2);
    for v in vals {
        out.extend_from_slice(&bf16::from_f32(1.0 + v).to_le_bytes());
    }
    out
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

fn quantize_q8_0(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let d_f16 = f16::from_f32(if amax == 0.0 { 1.0_f32 } else { amax / 127.0 });
        let d_eff = d_f16.to_f32();
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in blk {
            let q = if d_eff == 0.0 {
                0_i8
            } else {
                (v / d_eff).round().clamp(-127.0, 127.0) as i8
            };
            out.push(q as u8);
        }
    }
    out
}

fn quantize_q4_k(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 256, 0);
    let mut out = Vec::with_capacity((vals.len() / 256) * 144);
    for sb in vals.as_chunks::<256>().0 {
        let mut sub_scales = [0.0_f32; 8];
        let mut sub_mins = [0.0_f32; 8];
        for (j, chunk) in sb.as_chunks::<32>().0.iter().enumerate() {
            let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
            for &v in chunk {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            let min_shift = (-mn).max(0.0);
            sub_scales[j] = (mx + min_shift).max(1e-6) / 15.0;
            sub_mins[j] = min_shift;
        }
        let max_sc = sub_scales.iter().copied().fold(0.0_f32, f32::max).max(1e-6);
        let max_mn = sub_mins.iter().copied().fold(0.0_f32, f32::max);
        let d = f16::from_f32(max_sc / 63.0);
        let dmin = f16::from_f32(if max_mn > 0.0 { max_mn / 63.0 } else { 0.0 });
        let (d_f, dmin_f) = (d.to_f32(), dmin.to_f32());

        let (mut sc_q, mut mn_q) = ([0_u8; 8], [0_u8; 8]);
        for j in 0..8 {
            sc_q[j] = if d_f > 0.0 {
                (sub_scales[j] / d_f).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            mn_q[j] = if dmin_f > 0.0 {
                (sub_mins[j] / dmin_f).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
        }

        let mut scales = [0_u8; 12];
        for j in 0..4 {
            scales[j] = (sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6);
            scales[j + 4] = (mn_q[j] & 63) | ((mn_q[j + 4] >> 4) << 6);
            scales[j + 8] = (sc_q[j + 4] & 0x0F) | ((mn_q[j + 4] & 0x0F) << 4);
        }

        let mut qs = [0_u8; 128];
        for chunk in 0..4 {
            let is = chunk * 2;
            let (d1, m1) = (d_f * f32::from(sc_q[is]), dmin_f * f32::from(mn_q[is]));
            let (d2, m2) = (
                d_f * f32::from(sc_q[is + 1]),
                dmin_f * f32::from(mn_q[is + 1]),
            );
            let base = chunk * 64;
            for l in 0..32 {
                let q_lo = if d1 > 0.0 {
                    ((sb[base + l] + m1) / d1).round().clamp(0.0, 15.0) as u8
                } else {
                    0
                };
                let q_hi = if d2 > 0.0 {
                    ((sb[base + 32 + l] + m2) / d2).round().clamp(0.0, 15.0) as u8
                } else {
                    0
                };
                qs[chunk * 32 + l] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
            }
        }
        out.extend_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&dmin.to_le_bytes());
        out.extend_from_slice(&scales);
        out.extend_from_slice(&qs);
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn assert_finite(logits: &[f32]) {
    assert!(!logits.is_empty());
    assert!(logits.iter().all(|v| v.is_finite()), "non-finite logit");
}

struct StBuilder {
    tensors: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
}

impl StBuilder {
    fn new() -> Self {
        Self {
            tensors: BTreeMap::new(),
        }
    }

    fn insert_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, data: Vec<u8>) {
        self.tensors
            .insert(name.into(), (StDtype::BF16, shape, data));
    }

    fn insert_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        self.tensors
            .insert(name.into(), (StDtype::F32, shape, f32_to_le_bytes(vals)));
    }

    fn insert_linear(
        &mut self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        seed: u64,
        scale: f32,
        use_fp8: bool,
    ) {
        let vals = det_f32_matrix(out_dim, in_dim, seed, scale);
        if use_fp8 {
            let (q, scale_inv) =
                quantize_f32_to_block_fp8_e4m3(&vals, out_dim, in_dim, 128, 128).expect("fp8");
            self.tensors.insert(
                format!("{prefix}.weight"),
                (StDtype::F8_E4M3, vec![out_dim, in_dim], q),
            );
            self.insert_f32(
                format!("{prefix}.weight_scale_inv"),
                vec![out_dim.div_ceil(128), in_dim.div_ceil(128)],
                &scale_inv,
            );
        } else {
            self.insert_bf16(
                format!("{prefix}.weight"),
                vec![out_dim, in_dim],
                f32_to_bf16_bytes(&vals),
            );
        }
    }

    fn insert_swiglu(
        &mut self,
        prefix: &str,
        d: usize,
        inter: usize,
        seed: u64,
        scale: f32,
        use_fp8: bool,
    ) {
        self.insert_linear(
            &format!("{prefix}.gate_proj"),
            inter,
            d,
            seed,
            scale,
            use_fp8,
        );
        self.insert_linear(
            &format!("{prefix}.up_proj"),
            inter,
            d,
            seed + 1,
            scale,
            use_fp8,
        );
        self.insert_linear(
            &format!("{prefix}.down_proj"),
            d,
            inter,
            seed + 2,
            scale,
            use_fp8,
        );
    }

    fn write_to(&self, path: &Path) {
        let views: Vec<(&str, TensorView<'_>)> = self
            .tensors
            .iter()
            .map(|(k, (dt, shape, bytes))| {
                (
                    k.as_str(),
                    TensorView::new(*dt, shape.clone(), bytes.as_slice()).expect("tensor view"),
                )
            })
            .collect();
        fs::write(
            path,
            safetensors::serialize(views, None).expect("serialize"),
        )
        .expect("write");
    }
}

fn write_synthetic_safetensors_checkpoint(
    dir: &Path,
    q_lora_rank: Option<usize>,
    scoring_func: ScoringFunc,
    use_fp8: bool,
) {
    let (vocab, d, h, dk, dn, dr, dv) = (128_usize, 64, 4, 32, 16, 16, 16);
    let (inter, moe_inter, n_exp, top_k, n_shared) = (96_usize, 48, 4, 2, 1);
    let (n_group, topk_group, routed_scale) = if scoring_func == ScoringFunc::Sigmoid {
        (2, 1, 2.5_f32)
    } else {
        (1, 1, 1.5_f32)
    };

    let cfg_json = serde_json::json!({
        "model_type": if q_lora_rank.is_some() { "deepseek_v3" } else { "deepseek_v2" },
        "vocab_size": vocab, "hidden_size": d, "num_hidden_layers": 2,
        "num_attention_heads": h, "kv_lora_rank": dk, "q_lora_rank": q_lora_rank,
        "qk_nope_head_dim": dn, "qk_rope_head_dim": dr, "v_head_dim": dv,
        "intermediate_size": inter, "moe_intermediate_size": moe_inter,
        "n_routed_experts": n_exp, "num_experts_per_tok": top_k, "n_shared_experts": n_shared,
        "first_k_dense_replace": 1, "moe_layer_freq": 1, "routed_scaling_factor": routed_scale,
        "scoring_func": match scoring_func {
            ScoringFunc::Softmax => "softmax",
            ScoringFunc::Sigmoid => "sigmoid",
        },
        "norm_topk_prob": true, "n_group": n_group, "topk_group": topk_group,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 256,
        "tie_word_embeddings": false, "eos_token_id": [127],
        "quantization_config": if use_fp8 {
            serde_json::json!({ "weight_block_size": [128, 128] })
        } else {
            serde_json::Value::Null
        }
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).expect("json"),
    )
    .expect("write config.json");

    let mut st = StBuilder::new();
    st.insert_bf16(
        "model.embed_tokens.weight",
        vec![vocab, d],
        f32_to_bf16_bytes(&det_f32_matrix(vocab, d, 10, 0.25)),
    );
    st.insert_bf16("model.norm.weight", vec![d], det_norm_bf16(d, 11));
    st.insert_linear("lm_head", vocab, d, 12, 0.15, use_fp8);

    for l in 0..2 {
        let lp = format!("model.layers.{l}");
        let base = 100_u64 * (l as u64 + 1);
        st.insert_bf16(
            format!("{lp}.input_layernorm.weight"),
            vec![d],
            det_norm_bf16(d, base + 1),
        );
        st.insert_bf16(
            format!("{lp}.post_attention_layernorm.weight"),
            vec![d],
            det_norm_bf16(d, base + 2),
        );
        let ap = format!("{lp}.self_attn");
        match q_lora_rank {
            None => st.insert_linear(
                &format!("{ap}.q_proj"),
                h * (dn + dr),
                d,
                base + 3,
                0.14,
                use_fp8,
            ),
            Some(qr) => {
                st.insert_linear(&format!("{ap}.q_a_proj"), qr, d, base + 3, 0.14, use_fp8);
                st.insert_bf16(
                    format!("{ap}.q_a_layernorm.weight"),
                    vec![qr],
                    det_norm_bf16(qr, base + 4),
                );
                st.insert_linear(
                    &format!("{ap}.q_b_proj"),
                    h * (dn + dr),
                    qr,
                    base + 5,
                    0.14,
                    use_fp8,
                );
            }
        }
        st.insert_linear(
            &format!("{ap}.kv_a_proj_with_mqa"),
            dk + dr,
            d,
            base + 6,
            0.14,
            use_fp8,
        );
        st.insert_bf16(
            format!("{ap}.kv_a_layernorm.weight"),
            vec![dk],
            det_norm_bf16(dk, base + 7),
        );
        st.insert_linear(
            &format!("{ap}.kv_b_proj"),
            h * (dn + dv),
            dk,
            base + 8,
            0.14,
            use_fp8,
        );
        st.insert_linear(&format!("{ap}.o_proj"), d, h * dv, base + 9, 0.14, use_fp8);

        let mp = format!("{lp}.mlp");
        if l == 0 {
            st.insert_swiglu(&mp, d, inter, base + 10, 0.12, use_fp8);
        } else {
            st.insert_linear(&format!("{mp}.gate"), n_exp, d, base + 20, 0.2, false);
            if scoring_func == ScoringFunc::Sigmoid {
                st.insert_f32(
                    format!("{mp}.gate.e_score_correction_bias"),
                    vec![n_exp],
                    &[0.15, -0.1, 0.25, -0.05],
                );
            }
            for e in 0..n_exp {
                st.insert_swiglu(
                    &format!("{mp}.experts.{e}"),
                    d,
                    moe_inter,
                    base + 30 + (e as u64) * 5,
                    0.12,
                    use_fp8,
                );
            }
            st.insert_swiglu(
                &format!("{mp}.shared_experts"),
                d,
                moe_inter * n_shared,
                base + 80,
                0.1,
                use_fp8,
            );
        }
    }
    st.write_to(&dir.join("model.safetensors"));
}

// ============================================================================
// Synthetic GGUF v3 Writer (`deepseek2` with Q8_0 + Q4_K 3D MoE)
// ============================================================================

struct GgufWriter {
    kv: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

impl GgufWriter {
    fn new() -> Self {
        Self {
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn add_str(&mut self, k: &str, v: &str) {
        let mut buf = Vec::new();
        Self::push_str(&mut buf, v);
        self.kv.push((k.to_owned(), 8, buf));
    }

    fn add_u32(&mut self, k: &str, v: u32) {
        self.kv.push((k.to_owned(), 4, v.to_le_bytes().to_vec()));
    }

    fn add_f32(&mut self, k: &str, v: f32) {
        self.kv.push((k.to_owned(), 6, v.to_le_bytes().to_vec()));
    }

    fn add_bool(&mut self, k: &str, v: bool) {
        self.kv.push((k.to_owned(), 7, vec![u8::from(v)]));
    }

    fn add_tensor(&mut self, name: &str, row_major: &[usize], ty: GgmlType, payload: Vec<u8>) {
        let dims: Vec<u64> = row_major.iter().rev().map(|&d| d as u64).collect();
        self.tensors.push((name.to_owned(), dims, ty, payload));
    }

    fn add_f32_ones(&mut self, name: &str, dim: usize) {
        self.add_tensor(
            name,
            &[dim],
            GgmlType::F32,
            f32_to_le_bytes(&vec![1.0_f32; dim]),
        );
    }

    fn add_q8(&mut self, name: &str, shape: &[usize], seed: u64, scale: f32) {
        let cols = *shape.last().expect("shape");
        let rows: usize = shape[..shape.len() - 1].iter().product();
        self.add_tensor(
            name,
            shape,
            GgmlType::Q8_0,
            quantize_q8_0(&det_f32_matrix(rows, cols, seed, scale)),
        );
    }

    fn add_q4k(&mut self, name: &str, shape: &[usize], seed: u64, scale: f32) {
        let cols = *shape.last().expect("shape");
        let rows: usize = shape[..shape.len() - 1].iter().product();
        self.add_tensor(
            name,
            shape,
            GgmlType::Q4K,
            quantize_q4_k(&det_f32_matrix(rows, cols, seed, scale)),
        );
    }

    fn write_to(&self, path: &Path) {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3_u32.to_le_bytes());
        hdr.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, vty, vbytes) in &self.kv {
            Self::push_str(&mut hdr, k);
            hdr.extend_from_slice(&vty.to_le_bytes());
            hdr.extend_from_slice(vbytes);
        }
        let mut cur = 0_u64;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (_, _, _, payload) in &self.tensors {
            offsets.push(cur);
            cur = (cur + payload.len() as u64).next_multiple_of(32);
        }
        for ((name, dims, ty, _), &off) in self.tensors.iter().zip(&offsets) {
            Self::push_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&ty.as_u32().to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        hdr.resize(hdr.len().next_multiple_of(32), 0);
        for (_, _, _, payload) in &self.tensors {
            hdr.extend_from_slice(payload);
            hdr.resize(hdr.len().next_multiple_of(32), 0);
        }
        fs::write(path, hdr).expect("write gguf");
    }
}

fn write_synthetic_deepseek2_gguf(path: &Path) {
    let (vocab, d, h, dk, dn, dr, dv) = (64_usize, 256, 4, 32, 16, 16, 16);
    let (inter, moe_inter, n_exp, top_k) = (256_usize, 256, 4, 2);

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "deepseek2");
    w.add_u32("deepseek2.vocab_size", vocab as u32);
    w.add_u32("deepseek2.embedding_length", d as u32);
    w.add_u32("deepseek2.block_count", 2);
    w.add_u32("deepseek2.attention.head_count", h as u32);
    w.add_u32("deepseek2.attention.kv_lora_rank", dk as u32);
    w.add_u32("deepseek2.attention.key_length", (dn + dr) as u32);
    w.add_u32("deepseek2.rope.dimension_count", dr as u32);
    w.add_u32("deepseek2.attention.value_length", dv as u32);
    w.add_u32("deepseek2.feed_forward_length", inter as u32);
    w.add_u32("deepseek2.expert_feed_forward_length", moe_inter as u32);
    w.add_u32("deepseek2.expert_count", n_exp as u32);
    w.add_u32("deepseek2.expert_used_count", top_k as u32);
    w.add_u32("deepseek2.expert_shared_count", 1);
    w.add_u32("deepseek2.leading_dense_block_count", 1);
    w.add_f32("deepseek2.expert_weights_scale", 1.25);
    w.add_bool("deepseek2.expert_weights_norm", true);
    w.add_u32("deepseek2.expert_gating_func", 2);
    w.add_f32("deepseek2.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("deepseek2.rope.freq_base", 10_000.0);
    w.add_u32("deepseek2.context_length", 256);
    w.add_u32("tokenizer.ggml.eos_token_id", 63);

    w.add_q8("token_embd.weight", &[vocab, d], 500, 0.2);
    w.add_f32_ones("output_norm.weight", d);
    w.add_q8("output.weight", &[vocab, d], 501, 0.12);

    for l in 0..2 {
        let bp = format!("blk.{l}");
        let base = 600_u64 * (l as u64 + 1);
        w.add_f32_ones(&format!("{bp}.attn_norm.weight"), d);
        w.add_f32_ones(&format!("{bp}.ffn_norm.weight"), d);
        w.add_q8(
            &format!("{bp}.attn_q.weight"),
            &[h * (dn + dr), d],
            base + 1,
            0.1,
        );
        w.add_q8(
            &format!("{bp}.attn_kv_a_mqa.weight"),
            &[dk + dr, d],
            base + 2,
            0.1,
        );
        w.add_f32_ones(&format!("{bp}.attn_kv_a_norm.weight"), dk);
        if l == 0 {
            w.add_tensor(
                &format!("{bp}.attn_k_b.weight"),
                &[h, dk, dn],
                GgmlType::F32,
                f32_to_le_bytes(&det_f32_matrix(h * dk, dn, base + 3, 0.1)),
            );
            w.add_tensor(
                &format!("{bp}.attn_v_b.weight"),
                &[h, dv, dk],
                GgmlType::F32,
                f32_to_le_bytes(&det_f32_matrix(h * dv, dk, base + 4, 0.1)),
            );
        } else {
            w.add_tensor(
                &format!("{bp}.attn_kv_b.weight"),
                &[h * (dn + dv), dk],
                GgmlType::F32,
                f32_to_le_bytes(&det_f32_matrix(h * (dn + dv), dk, base + 5, 0.1)),
            );
        }
        w.add_q8(
            &format!("{bp}.attn_output.weight"),
            &[d, h * dv],
            base + 6,
            0.1,
        );

        if l == 0 {
            w.add_q8(
                &format!("{bp}.ffn_gate.weight"),
                &[inter, d],
                base + 10,
                0.08,
            );
            w.add_q8(&format!("{bp}.ffn_up.weight"), &[inter, d], base + 11, 0.08);
            w.add_q4k(
                &format!("{bp}.ffn_down.weight"),
                &[d, inter],
                base + 12,
                0.08,
            );
        } else {
            w.add_tensor(
                &format!("{bp}.ffn_gate_inp.weight"),
                &[n_exp, d],
                GgmlType::F32,
                f32_to_le_bytes(&det_f32_matrix(n_exp, d, base + 20, 0.15)),
            );
            w.add_tensor(
                &format!("{bp}.exp_probs_b.bias"),
                &[n_exp],
                GgmlType::F32,
                f32_to_le_bytes(&[0.2, -0.1, 0.05, -0.15]),
            );
            w.add_q8(
                &format!("{bp}.ffn_gate_exps.weight"),
                &[n_exp, moe_inter, d],
                base + 21,
                0.08,
            );
            w.add_q8(
                &format!("{bp}.ffn_up_exps.weight"),
                &[n_exp, moe_inter, d],
                base + 22,
                0.08,
            );
            w.add_q4k(
                &format!("{bp}.ffn_down_exps.weight"),
                &[n_exp, d, moe_inter],
                base + 23,
                0.08,
            );
            w.add_q8(
                &format!("{bp}.ffn_gate_shexp.weight"),
                &[moe_inter, d],
                base + 24,
                0.06,
            );
            w.add_q8(
                &format!("{bp}.ffn_up_shexp.weight"),
                &[moe_inter, d],
                base + 25,
                0.06,
            );
            w.add_q4k(
                &format!("{bp}.ffn_down_shexp.weight"),
                &[d, moe_inter],
                base + 26,
                0.06,
            );
        }
    }
    w.write_to(path);
}

// ============================================================================
// Shared Backend-Generic Verification Suite
// ============================================================================

fn verify_prefill_vs_decode_and_lifecycle<B: MlaLmBackend>(
    dev: Arc<B>,
    ckpt_path: &Path,
    prompt: &[u32],
    use_d2d_snapshot: bool,
) -> (Vec<f32>, Vec<u32>) {
    let mut model = MlaLmModel::load_auto(Arc::clone(&dev), ckpt_path, 32).expect("load_auto");
    let cfg = model.config().clone();
    let max_seq = 128;

    // 1. Prefill whole prompt in one forward pass
    let mut cache_prefill =
        UnifiedStateCache::new(dev.as_ref(), cfg.to_state_cache_config(max_seq)).expect("cache");
    let logits_prefill = model
        .forward_logits(prompt, &mut cache_prefill)
        .expect("prefill forward");
    cache_prefill.advance(prompt.len()).expect("advance");
    assert_finite(&logits_prefill);

    // 2. Feed exact same tokens one-by-one into a fresh cache
    let mut cache_step =
        UnifiedStateCache::new(dev.as_ref(), cfg.to_state_cache_config(max_seq)).expect("cache2");
    let mut logits_last_step = Vec::new();
    for &tok in prompt {
        logits_last_step = model
            .forward_logits(&[tok], &mut cache_step)
            .expect("step forward");
        cache_step.advance(1).expect("advance step");
    }
    assert_finite(&logits_last_step);

    let prefill_step_diff = max_abs_diff(&logits_prefill, &logits_last_step);
    assert!(
        prefill_step_diff < 5e-2,
        "{}: prefill vs token-by-token mismatch: max_abs_diff={prefill_step_diff}",
        B::NAME
    );
    assert_eq!(
        argmax_logits(&logits_prefill).expect("argmax prefill"),
        argmax_logits(&logits_last_step).expect("argmax step"),
        "{}: prefill vs step argmax diverged",
        B::NAME
    );

    // 2b. Verify UnifiedStateCache O(1) truncate directly on the live LatentMlaKv buffer
    let probe_tok = 5_u32;
    let logits_before_rollback = model
        .forward_logits(&[probe_tok], &mut cache_prefill)
        .expect("probe before rollback");
    cache_prefill.advance(1).expect("adv probe");
    let _ = model
        .forward_logits(&[7_u32], &mut cache_prefill)
        .expect("extra token");
    cache_prefill.advance(1).expect("adv extra");
    assert!(cache_prefill.can_truncate_o1(prompt.len()));
    cache_prefill.truncate(prompt.len()).expect("o1 truncate");
    let logits_after_rollback = model
        .forward_logits(&[probe_tok], &mut cache_prefill)
        .expect("probe after rollback");
    assert!(
        max_abs_diff(&logits_before_rollback, &logits_after_rollback) < 1e-4,
        "{}: O(1) LatentMlaKv rollback logits diverged",
        B::NAME
    );

    // 3. HybridDecoderEngine: prefill, D2D prefix snapshot, decode, rollback_to, restore
    let mut engine = model
        .into_engine(max_seq, SamplerConfig::greedy())
        .expect("into_engine");
    let first = engine.prefill(prompt).expect("engine prefill");
    assert_eq!(first.seq_len, prompt.len());

    let snap = if use_d2d_snapshot {
        let infer_ops = engine
            .runner()
            .ops()
            .infer_ops()
            .expect("GPU SharedInferOps");
        engine
            .session()
            .snapshot_prefix_d2d(infer_ops)
            .expect("snapshot_prefix_d2d")
    } else {
        engine.snapshot_prefix().expect("snapshot_prefix")
    };

    let mut branch_a = vec![first.token_id];
    for _ in 0..3 {
        if engine.session().is_stopped() {
            break;
        }
        branch_a.push(engine.decode_step().expect("decode A").token_id);
    }

    assert!(engine.session().state_cache().can_truncate_o1(prompt.len()));
    engine
        .session_mut()
        .rollback_to(prompt.len())
        .expect("rollback_to");
    assert_eq!(engine.session().seq_len(), prompt.len());

    if use_d2d_snapshot {
        let dev_arc = Arc::clone(engine.runner().dev());
        let ops_ref = dev_arc.load_mla_lm_ops().expect("ops");
        let inf = ops_ref.infer_ops().expect("infer ops");
        engine
            .session_mut()
            .restore_prefix_d2d(inf, &snap)
            .expect("restore_prefix_d2d");
    } else {
        engine.restore_prefix(&snap).expect("restore_prefix");
    }

    let mut branch_b = vec![first.token_id];
    for _ in 0..3 {
        if engine.session().is_stopped() {
            break;
        }
        branch_b.push(engine.decode_step().expect("decode B").token_id);
    }
    assert_eq!(
        branch_a,
        branch_b,
        "{}: prefix snapshot restore produced different continuation",
        B::NAME
    );

    (logits_prefill, branch_a)
}

// ============================================================================
// 1. SafeTensors BF16 (DeepSeek-V2-Lite / Moonlight style, q_lora_rank = None)
// ============================================================================

#[test]
fn safetensors_bf16_deepseek_v2_lite_cpu_and_metal_e2e() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_synthetic_safetensors_checkpoint(dir.path(), None, ScoringFunc::Softmax, false);
    let prompt = [1_u32, 7, 13, 29, 41];

    let cpu = Arc::new(CpuContext::new());
    let cpu_model = MlaLmModel::load_auto(Arc::clone(&cpu), dir.path(), 32).expect("cpu load");
    assert!(matches!(
        cpu_model.weights().layers[0].attn.query,
        MlaQueryWeights::Direct(MlaLinear::Dense(_))
    ));
    assert!(matches!(
        cpu_model.weights().layers[0].mlp,
        MlaMlpWeights::Dense(_)
    ));
    assert!(matches!(
        cpu_model.weights().layers[1].mlp,
        MlaMlpWeights::Moe {
            routed: MlaRoutedExperts::StackedBf16 { .. },
            shared: Some(_),
            ..
        }
    ));
    drop(cpu_model);

    let (cpu_logits, cpu_tokens) =
        verify_prefill_vs_decode_and_lifecycle(Arc::clone(&cpu), dir.path(), &prompt, false);

    // Verify Split-KV long-context decode (> 64 tokens) on CPU
    let long_prompt: Vec<u32> = (0..70).map(|i| (i * 7 + 3) % 120).collect();
    let mut cpu_long = MlaLmModel::load_auto(Arc::clone(&cpu), dir.path(), 80).expect("cpu long");
    let mut cpu_long_cache =
        UnifiedStateCache::new(cpu.as_ref(), cpu_long.config().to_state_cache_config(96))
            .expect("long cache");
    let _ = cpu_long
        .forward_logits(&long_prompt, &mut cpu_long_cache)
        .expect("long prefill");
    cpu_long_cache.advance(long_prompt.len()).expect("adv");
    let cpu_splitkv = cpu_long
        .forward_logits(&[5], &mut cpu_long_cache)
        .expect("splitkv decode");
    assert_finite(&cpu_splitkv);

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        let metal = Arc::new(tensa_metal::MetalContext::open().expect("open MetalContext"));
        let (gpu_logits, gpu_tokens) =
            verify_prefill_vs_decode_and_lifecycle(Arc::clone(&metal), dir.path(), &prompt, true);

        let diff = max_abs_diff(&cpu_logits, &gpu_logits);
        assert!(diff < 5e-2, "BF16 CPU vs Metal mismatch: {diff}");
        assert_eq!(cpu_tokens, gpu_tokens, "CPU vs Metal tokens diverged");

        let mut gpu_long =
            MlaLmModel::load_auto(Arc::clone(&metal), dir.path(), 80).expect("gpu long");
        let mut gpu_long_cache =
            UnifiedStateCache::new(metal.as_ref(), gpu_long.config().to_state_cache_config(96))
                .expect("gpu long cache");
        let _ = gpu_long
            .forward_logits(&long_prompt, &mut gpu_long_cache)
            .expect("gpu long prefill");
        gpu_long_cache.advance(long_prompt.len()).expect("adv");
        let gpu_splitkv = gpu_long
            .forward_logits(&[5], &mut gpu_long_cache)
            .expect("gpu splitkv");
        assert_finite(&gpu_splitkv);
        assert!(
            max_abs_diff(&cpu_splitkv, &gpu_splitkv) < 5e-2,
            "Split-KV CPU vs Metal logits diverged"
        );
    }
    let _ = (cpu_logits, cpu_tokens);
}

// ============================================================================
// 2. DeepSeek-V3 Style (`q_lora_rank = Some(32)`, Sigmoid + Bias + BlockFp8)
// ============================================================================

#[test]
fn safetensors_block_fp8_deepseek_v3_cpu_and_metal_e2e() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_synthetic_safetensors_checkpoint(dir.path(), Some(32), ScoringFunc::Sigmoid, true);
    let prompt = [2_u32, 11, 19, 37];

    let cpu = Arc::new(CpuContext::new());
    let model = MlaLmModel::load_auto(Arc::clone(&cpu), dir.path(), 16).expect("load fp8");
    assert!(matches!(
        model.weights().layers[0].attn.query,
        MlaQueryWeights::Compressed {
            q_a_proj: MlaLinear::BlockFp8(_),
            q_b_proj: MlaLinear::BlockFp8(_),
            ..
        }
    ));
    assert!(matches!(
        model.weights().layers[1].mlp,
        MlaMlpWeights::Moe {
            e_score_correction_bias: Some(_),
            routed: MlaRoutedExperts::PerExpert(_),
            ..
        }
    ));
    drop(model);

    let (cpu_logits, cpu_tokens) =
        verify_prefill_vs_decode_and_lifecycle(Arc::clone(&cpu), dir.path(), &prompt, false);

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        let metal = Arc::new(tensa_metal::MetalContext::open().expect("open MetalContext"));
        let (gpu_logits, gpu_tokens) =
            verify_prefill_vs_decode_and_lifecycle(Arc::clone(&metal), dir.path(), &prompt, true);

        let diff = max_abs_diff(&cpu_logits, &gpu_logits);
        assert!(
            diff < 5e-2,
            "DeepSeek-V3 BlockFp8 CPU vs Metal mismatch: {diff}"
        );
        assert_eq!(
            cpu_tokens, gpu_tokens,
            "BlockFp8 CPU vs Metal tokens diverged"
        );
    }
    let _ = (cpu_logits, cpu_tokens);
}

// ============================================================================
// 3. GGUF `deepseek2` Checkpoint with Native 3D GGUF MoE (`Q8_0` + `Q4_K`)
// ============================================================================

#[test]
fn gguf_deepseek2_native_3d_moe_cpu_and_metal_e2e() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gguf_path = dir.path().join("deepseek2-tiny-q8_0-q4_k.gguf");
    write_synthetic_deepseek2_gguf(&gguf_path);
    let prompt = [3_u32, 9, 17, 25];

    let cfg = MlaLmConfig::from_path(&gguf_path).expect("parse gguf config");
    assert_eq!(cfg.hidden_size, 256);
    assert_eq!(cfg.scoring_func, ScoringFunc::Sigmoid);
    assert_eq!(cfg.n_routed_experts, 4);
    assert_eq!(cfg.num_experts_per_tok, 2);

    let cpu = Arc::new(CpuContext::new());
    let model = MlaLmModel::load_auto(Arc::clone(&cpu), &gguf_path, 16).expect("load gguf");
    assert!(matches!(
        model.weights().layers[0].attn.query,
        MlaQueryWeights::Direct(MlaLinear::Gguf(_))
    ));
    assert!(matches!(
        model.weights().layers[1].mlp,
        MlaMlpWeights::Moe {
            routed: MlaRoutedExperts::Gguf3d { .. },
            shared: Some(_),
            ..
        }
    ));
    drop(model);

    let (cpu_logits, cpu_tokens) =
        verify_prefill_vs_decode_and_lifecycle(Arc::clone(&cpu), &gguf_path, &prompt, false);

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        let metal = Arc::new(tensa_metal::MetalContext::open().expect("open MetalContext"));
        let (gpu_logits, gpu_tokens) =
            verify_prefill_vs_decode_and_lifecycle(Arc::clone(&metal), &gguf_path, &prompt, true);

        let diff = max_abs_diff(&cpu_logits, &gpu_logits);
        assert!(diff < 5e-2, "GGUF deepseek2 CPU vs Metal mismatch: {diff}");
        assert_eq!(
            cpu_tokens, gpu_tokens,
            "GGUF deepseek2 CPU vs Metal tokens diverged"
        );
    }
    let _ = (cpu_logits, cpu_tokens);
}
