#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::path::Path;

use half::bf16;
use serde_json::json;
use tensa_qwen4::engine::TextConfig;

use super::config::{tiny_2layer_text_config, tiny_2layer_text_config_json};

/// Pure-Rust deterministic xoshiro256++ PRNG (seeded via SplitMix64, bf16-rounded normals)
/// matching `qwen4-rs-reference::Rng` bit-for-bit without pulling in workspace-only dev-deps.
pub struct TestRng {
    state: [u64; 4],
    spare: Option<f32>,
}

impl TestRng {
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut next = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            state: [next(), next(), next(), next()],
            spare: None,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let [s0, s1, s2, s3] = self.state;
        let result = s0.wrapping_add(s3).rotate_left(23).wrapping_add(s0);
        let t = s1 << 17;
        let mut s = [s0, s1, s2 ^ s0, s3 ^ s1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        self.state = s;
        result
    }

    fn uniform(&mut self) -> f64 {
        const TWO_POW_53: f64 = 9_007_199_254_740_992.0;
        (((self.next_u64() >> 11) as f64) + 0.5) / TWO_POW_53
    }

    fn standard_normal(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let theta = std::f64::consts::TAU * self.uniform();
        self.spare = Some((r * theta.sin()) as f32);
        (r * theta.cos()) as f32
    }

    pub fn normal(&mut self, len: usize, std: f32) -> Vec<f32> {
        (0..len)
            .map(|_| bf16::from_f32(self.standard_normal() * std).to_f32())
            .collect()
    }
}

/// Pure-Rust MLX-compatible affine quantization (`w ≈ scale * q + bias`) for synthetic weights.
fn quantize_affine_mlx(
    w: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    group_size: u32,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let gs = group_size as usize;
    let row_bytes = cols * bits as usize / 8;
    let n_groups = (rows * cols) / gs;
    let n_bins = ((1_u32 << bits) - 1) as f32;
    let mut packed = vec![0_u8; rows * row_bytes];
    let (mut scales_bytes, mut biases_bytes) = (
        Vec::with_capacity(n_groups * 2),
        Vec::with_capacity(n_groups * 2),
    );

    for (row, row_vals) in w.chunks_exact(cols).enumerate() {
        let row_out = &mut packed[row * row_bytes..(row + 1) * row_bytes];
        for (g, group) in row_vals.chunks_exact(gs).enumerate() {
            let (w_min, w_max) = group
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                    (lo.min(v), hi.max(v))
                });
            let mag = ((w_max - w_min) / n_bins).max(1e-7);
            let (raw_s, edge) = if w_min.abs() > w_max.abs() {
                (mag, w_min)
            } else {
                (-mag, w_max)
            };
            let q0 = (edge / raw_s).round();
            let (raw_scale, raw_offset) = if q0 == 0.0 {
                (raw_s, 0.0)
            } else {
                (edge / q0, edge)
            };
            let (s_bf16, b_bf16) = (bf16::from_f32(raw_scale), bf16::from_f32(raw_offset));
            scales_bytes.extend_from_slice(&s_bf16.to_le_bytes());
            biases_bytes.extend_from_slice(&b_bf16.to_le_bytes());

            let (step, offset) = (s_bf16.to_f32(), b_bf16.to_f32());
            for (j, &v) in group.iter().enumerate() {
                let code = ((v - offset) / step).round().clamp(0.0, n_bins) as u32;
                let start = (g * gs + j) * bits as usize;
                for b in 0..bits {
                    if (code >> b) & 1 == 1 {
                        let bit = start + b as usize;
                        row_out[bit / 8] |= 1 << (bit % 8);
                    }
                }
            }
        }
    }
    (packed, scales_bytes, biases_bytes)
}

pub struct SafetensorsBuilder {
    entries: Vec<String>,
    payload: Vec<u8>,
}

impl SafetensorsBuilder {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            payload: Vec::new(),
        }
    }

    pub fn add_raw(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        let start = self.payload.len();
        self.payload.extend_from_slice(bytes);
        let end = self.payload.len();
        let shape_s = shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        self.entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},\
             {end}]}}"
        ));
    }

    pub fn add_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        self.add_raw(name, "BF16", shape, &bytes);
    }

    pub fn add_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.add_raw(name, "F32", shape, &bytes);
    }

    #[allow(clippy::too_many_arguments)]
    fn add_quant_triplet(
        &mut self,
        prefix: &str,
        w_shape: &[usize],
        sb_shape: &[usize],
        packed: &[u8],
        scales: &[u8],
        biases: &[u8],
    ) {
        self.add_raw(&format!("{prefix}.weight"), "U32", w_shape, packed);
        self.add_raw(&format!("{prefix}.scales"), "BF16", sb_shape, scales);
        self.add_raw(&format!("{prefix}.biases"), "BF16", sb_shape, biases);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_quant_2d(
        &mut self,
        prefix: &str,
        rows: usize,
        cols: usize,
        bits: u32,
        group_size: u32,
        rng: &mut TestRng,
        std: f32,
    ) {
        let w = rng.normal(rows * cols, std);
        let (packed, s, b) = quantize_affine_mlx(&w, rows, cols, bits, group_size);
        self.add_quant_triplet(
            prefix,
            &[rows, (cols * bits as usize) / 32],
            &[rows, cols / group_size as usize],
            &packed,
            &s,
            &b,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_quant_3d(
        &mut self,
        prefix: &str,
        experts: usize,
        rows: usize,
        cols: usize,
        bits: u32,
        group_size: u32,
        rng: &mut TestRng,
        std: f32,
    ) {
        let (mut w_all, mut s_all, mut b_all) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..experts {
            let w = rng.normal(rows * cols, std);
            let (packed, s, b) = quantize_affine_mlx(&w, rows, cols, bits, group_size);
            w_all.extend_from_slice(&packed);
            s_all.extend_from_slice(&s);
            b_all.extend_from_slice(&b);
        }
        self.add_quant_triplet(
            prefix,
            &[experts, rows, (cols * bits as usize) / 32],
            &[experts, rows, cols / group_size as usize],
            &w_all,
            &s_all,
            &b_all,
        );
    }

    pub fn finish(self) -> Vec<u8> {
        let header = format!("{{{}}}", self.entries.join(","));
        let hb = header.as_bytes();
        let mut out = Vec::with_capacity(8 + hb.len() + self.payload.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(hb);
        out.extend_from_slice(&self.payload);
        out
    }
}

/// Writes a deterministic 2-layer synthetic Qwen4 checkpoint (with optional vision tower) to `dir`.
pub fn write_tiny_qwen4_checkpoint(dir: &Path, seed: u64, with_vision: bool) -> TextConfig {
    let tc = tiny_2layer_text_config();
    let mut cfg_json = json!({
        "text_config": tiny_2layer_text_config_json(),
        "image_token_id": 250,
        "vision_start_token_id": 251,
        "vision_end_token_id": 252,
        "quantization": { "bits": 4, "group_size": 64 }
    });

    let (vd, v_inter, v_heads, v_pos, v_patch, v_tpatch, v_merge) = (128, 256, 2, 16, 16, 2, 2);
    if with_vision {
        cfg_json["vision_config"] = json!({
            "depth": 1, "hidden_size": vd, "intermediate_size": v_inter, "num_heads": v_heads,
            "in_channels": 3, "patch_size": v_patch, "spatial_merge_size": v_merge,
            "temporal_patch_size": v_tpatch, "out_hidden_size": tc.hidden_size,
            "num_position_embeddings": v_pos, "hidden_act": "gelu_pytorch_tanh"
        });
    }
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&cfg_json).expect("cfg"),
    )
    .expect("write cfg");

    let mut rng = TestRng::new(seed);
    let mut st = SafetensorsBuilder::new();
    let (d, hc, lr, v) = (
        tc.hidden_size as usize,
        tc.hc_count as usize,
        tc.hc_lowrank_dim as usize,
        tc.vocab_size as usize,
    );
    let (hc_d, e, moe_i, sh_i) = (
        hc * d,
        tc.num_experts as usize,
        tc.moe_intermediate_size as usize,
        tc.shared_expert_intermediate_size as usize,
    );

    st.add_quant_2d("model.embed_tokens", v, d, 4, 64, &mut rng, 0.2);
    st.add_quant_2d("lm_head", v, d, 6, 64, &mut rng, 0.15);

    let add_hc = |st: &mut SafetensorsBuilder, pfx: &str, emit_inj: bool, rng: &mut TestRng| {
        st.add_bf16(&format!("{pfx}.hc_norm.weight"), &[hc_d], &vec![1.0; hc_d]);
        st.add_quant_2d(
            &format!("{pfx}.input_mix_weight_down"),
            lr,
            hc_d,
            8,
            64,
            rng,
            0.08,
        );
        if emit_inj {
            st.add_quant_2d(
                &format!("{pfx}.block_inject_weight"),
                hc,
                hc_d,
                8,
                64,
                rng,
                0.08,
            );
        }
        st.add_quant_2d(
            &format!("{pfx}.input_mix_weight_up"),
            hc_d,
            lr,
            8,
            64,
            rng,
            0.08,
        );
    };

    for li in 0..tc.num_hidden_layers {
        let lp = format!("model.layers.{li}");
        add_hc(
            &mut st,
            &format!("{lp}.attn_hyper_connection"),
            true,
            &mut rng,
        );
        if tc.is_full_attention(li) {
            let sp = format!("{lp}.self_attn");
            let (hq, hk, hd) = (
                tc.num_attention_heads as usize,
                tc.num_key_value_heads as usize,
                tc.head_dim as usize,
            );
            let idxd = tc.indexer_head_dim as usize;
            let idx_dim = (tc.indexer_n_heads as usize + 1) * idxd;
            for (name, r, c) in [
                ("q_proj", 2 * hq * hd, d),
                ("k_proj", hk * hd, d),
                ("v_proj", hk * hd, d),
                ("indexer.index_qk_proj", idx_dim, d),
                ("o_proj", d, hq * hd),
            ] {
                st.add_quant_2d(&format!("{sp}.{name}"), r, c, 8, 64, &mut rng, 0.08);
            }
            for (name, n) in [
                ("q_norm.weight", hd),
                ("k_norm.weight", hd),
                ("indexer.q_layernorm.weight", idxd),
                ("indexer.k_layernorm.weight", idxd),
            ] {
                st.add_bf16(&format!("{sp}.{name}"), &[n], &vec![1.0; n]);
            }
        } else {
            let gp = format!("{lp}.linear_attn");
            let (hk, hv, kd, vd_g, conv_k) = (
                tc.linear_num_key_heads as usize,
                tc.linear_num_value_heads as usize,
                tc.linear_key_head_dim as usize,
                tc.linear_value_head_dim as usize,
                tc.linear_conv_kernel_dim as usize,
            );
            let conv_dim = (2 * hk + hv) * kd;
            for (name, r, c) in [
                ("in_proj_qkv", conv_dim, d),
                ("in_proj_z", hv * vd_g, d),
                ("in_proj_b", hv, d),
                ("in_proj_a", hv, d),
            ] {
                st.add_quant_2d(&format!("{gp}.{name}"), r, c, 8, 64, &mut rng, 0.08);
            }
            let cw = rng.normal(conv_dim * conv_k, 0.1);
            st.add_bf16(&format!("{gp}.conv1d.weight"), &[conv_dim, conv_k], &cw);
            st.add_f32(&format!("{gp}.A_log"), &[hv], &vec![-1.0_f32; hv]);
            st.add_bf16(&format!("{gp}.dt_bias"), &[hv], &vec![0.1_f32; hv]);
            st.add_bf16(&format!("{gp}.norm.weight"), &[vd_g], &vec![1.0_f32; vd_g]);
            st.add_quant_2d(
                &format!("{gp}.out_proj"),
                d,
                hv * vd_g,
                8,
                64,
                &mut rng,
                0.08,
            );
        }

        add_hc(
            &mut st,
            &format!("{lp}.mlp_hyper_connection"),
            true,
            &mut rng,
        );
        let mp = format!("{lp}.mlp");
        let gw = rng.normal(e * d, 0.1);
        st.add_bf16(&format!("{mp}.gate.weight"), &[e, d], &gw);
        for (name, r, c) in [
            ("switch_mlp.gate_proj", moe_i, d),
            ("switch_mlp.up_proj", moe_i, d),
            ("switch_mlp.down_proj", d, moe_i),
        ] {
            st.add_quant_3d(&format!("{mp}.{name}"), e, r, c, 4, 64, &mut rng, 0.08);
        }
        for (name, r, c) in [
            ("shared_expert.gate_proj", sh_i, d),
            ("shared_expert.up_proj", sh_i, d),
            ("shared_expert.down_proj", d, sh_i),
            ("shared_expert_gate", 1, d),
        ] {
            st.add_quant_2d(&format!("{mp}.{name}"), r, c, 8, 64, &mut rng, 0.08);
        }
    }
    add_hc(&mut st, "model.hyper_connection_mixer", false, &mut rng);

    if with_vision {
        let pfx = "vision_tower";
        let patch_dim = 3 * v_tpatch * v_patch * v_patch;
        let pe_w = rng.normal(vd * patch_dim, 0.05);
        st.add_bf16(
            &format!("{pfx}.patch_embed.proj.weight"),
            &[vd, 3, v_tpatch, v_patch, v_patch],
            &pe_w,
        );
        st.add_bf16(
            &format!("{pfx}.patch_embed.proj.bias"),
            &[vd],
            &vec![0.0_f32; vd],
        );
        let pos_w = rng.normal(v_pos * vd, 0.05);
        st.add_bf16(&format!("{pfx}.pos_embed.weight"), &[v_pos, vd], &pos_w);

        let bp = format!("{pfx}.blocks.0");
        let merger_in = vd * v_merge * v_merge;
        let mp = format!("{pfx}.merger");
        for norm in [
            format!("{bp}.norm1"),
            format!("{bp}.norm2"),
            format!("{mp}.norm"),
        ] {
            st.add_bf16(&format!("{norm}.weight"), &[vd], &vec![1.0; vd]);
            st.add_bf16(&format!("{norm}.bias"), &[vd], &vec![0.0; vd]);
        }
        for (name, r, c, std) in [
            (format!("{bp}.attn.qkv"), 3 * vd, vd, 0.06),
            (format!("{bp}.attn.proj"), vd, vd, 0.06),
            (format!("{bp}.mlp.linear_fc1"), v_inter, vd, 0.06),
            (format!("{bp}.mlp.linear_fc2"), vd, v_inter, 0.06),
            (format!("{mp}.linear_fc1"), merger_in, merger_in, 0.05),
            (format!("{mp}.linear_fc2"), d, merger_in, 0.05),
        ] {
            let w = rng.normal(r * c, std);
            st.add_bf16(&format!("{name}.weight"), &[r, c], &w);
            st.add_bf16(&format!("{name}.bias"), &[r], &vec![0.0; r]);
        }
    }

    std::fs::write(dir.join("model.safetensors"), st.finish()).expect("write model.safetensors");
    tc
}

fn finish_peft_lora(dir: &Path, rank: usize, lora_alpha: f32, st: SafetensorsBuilder) {
    std::fs::write(
        dir.join("adapter_config.json"),
        format!(r#"{{"r": {rank}, "lora_alpha": {lora_alpha}}}"#),
    )
    .expect("write adapter_config.json");
    std::fs::write(dir.join("adapter_model.safetensors"), st.finish())
        .expect("write adapter_model.safetensors");
}

/// Writes a PEFT LoRA adapter directory with explicit `lora_A` / `lora_B` tensors.
#[allow(clippy::too_many_arguments)]
pub fn write_peft_lora_explicit(
    dir: &Path,
    layer_idx: usize,
    proj: &str,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    lora_alpha: f32,
    a_vals: &[f32],
    b_vals: &[f32],
) {
    let mut st = SafetensorsBuilder::new();
    st.add_f32(
        &format!("model.layers.{layer_idx}.{proj}.lora_A.weight"),
        &[rank, in_dim],
        a_vals,
    );
    st.add_f32(
        &format!("model.layers.{layer_idx}.{proj}.lora_B.weight"),
        &[out_dim, rank],
        b_vals,
    );
    finish_peft_lora(dir, rank, lora_alpha, st);
}

/// Writes a PEFT LoRA adapter directory with seeded deterministic random weights for `targets`.
pub fn write_peft_lora_random(
    dir: &Path,
    targets: &[(usize, &str, usize, usize)],
    rank: usize,
    lora_alpha: f32,
    seed: u64,
) {
    let mut rng = TestRng::new(seed);
    let mut st = SafetensorsBuilder::new();
    for &(layer_idx, proj, in_dim, out_dim) in targets {
        let a = rng.normal(rank * in_dim, 0.4);
        let b = rng.normal(out_dim * rank, 0.4);
        st.add_f32(
            &format!("model.layers.{layer_idx}.{proj}.lora_A.weight"),
            &[rank, in_dim],
            &a,
        );
        st.add_f32(
            &format!("model.layers.{layer_idx}.{proj}.lora_B.weight"),
            &[out_dim, rank],
            &b,
        );
    }
    finish_peft_lora(dir, rank, lora_alpha, st);
}
