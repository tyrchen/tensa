//! Orthogonal E2E and exact FP32 numerical parity test suite for [`tensa_model_kit::vision`]
//! (`VisionTower`, `Siglip2Tower`, `QwenNaViTTower`, `PixtralVitTower`, `VisionProjector`,
//! `ImagePreprocessor`, and `BlueprintVlmModel`) across CPU, Apple Metal GPU, and NVIDIA CUDA GPU.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::too_many_arguments
)]

use std::{collections::BTreeMap, path::Path, sync::Arc};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::TempDir;
use tensa_core::Backend;
use tensa_model_kit::{
    BlueprintDecoderModel, BlueprintVlmModel, ImagePreprocessor, ImagePreprocessorConfig,
    PreprocessedImages, RawImage, ResizeFilter, ResizeMode, SamplerConfig, VisionArchitecture,
    VisionMlpKind, VisionNormKind, VisionProjector, VisionProjectorActivation, VisionProjectorKind,
    VisionTower, VisionTowerConfig, smart_resize,
};
use tensa_ops::{LoadTimeQuantBits, MRoPeMode, MRoPeSectionSpec, build_vit_2d_positions};

// ---------------------------------------------------------------------------
// Deterministic synthetic tensor & SafeTensors checkpoint helpers
// ---------------------------------------------------------------------------

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 33) as f32) / ((1_u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn det_norm_w(len: usize, seed: u64) -> Vec<f32> {
    det_vec(len, seed, 0.12)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect()
}

fn det_rgb(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x517C_C1B7_2722_0A95);
    (0..width * height * 3)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (s >> 56) as u8
        })
        .collect()
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

fn write_safetensors(path: &Path, tensors: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>) {
    // Round stored tensor values to BF16 so the FP32 reference evaluates the exact weights saved
    // in the BF16 checkpoint on disk.
    for (_, vals) in tensors.values_mut() {
        for v in vals {
            *v = bf16::from_f32(*v).to_f32();
        }
    }
    let encoded: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(k, (shape, vals))| (k.clone(), shape.clone(), f32_to_bf16_bytes(vals)))
        .collect();
    let views: Vec<(&str, TensorView<'_>)> = encoded
        .iter()
        .map(|(k, shape, bytes)| {
            (
                k.as_str(),
                TensorView::new(Dtype::BF16, shape.clone(), bytes).expect("tensor view"),
            )
        })
        .collect();
    let raw = safetensors::serialize(views, None).expect("serialize safetensors");
    std::fs::write(path, raw).expect("write safetensors");
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

// ---------------------------------------------------------------------------
// Independent pure-FP32 mathematical reference for ViT + Projector
// ---------------------------------------------------------------------------

fn ref_linear(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    rows: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows * n];
    for r in 0..rows {
        for o in 0..n {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += f64::from(x[r * k + j]) * f64::from(w[o * k + j]);
            }
            if let Some(bias) = b {
                acc += f64::from(bias[o]);
            }
            y[r * n + o] = acc as f32;
        }
    }
    y
}

fn ref_norm(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    rows: usize,
    d: usize,
    is_rms: bool,
    eps: f32,
) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let (mean, inv_std) = if is_rms {
            let sq: f64 = xr.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            (0.0_f64, 1.0 / (sq / (d as f64) + f64::from(eps)).sqrt())
        } else {
            let mean: f64 = xr.iter().map(|&v| f64::from(v)).sum::<f64>() / (d as f64);
            let var: f64 = xr
                .iter()
                .map(|&v| {
                    let df = f64::from(v) - mean;
                    df * df
                })
                .sum();
            (mean, 1.0 / (var / (d as f64) + f64::from(eps)).sqrt())
        };
        for j in 0..d {
            let mut v = (f64::from(xr[j]) - mean) * inv_std * f64::from(w[j]);
            if let Some(bias) = b {
                v += f64::from(bias[j]);
            }
            y[r * d + j] = v as f32;
        }
    }
    y
}

fn ref_gelu(g: f32) -> f32 {
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    const K: f64 = 0.044_715;
    let x = f64::from(g);
    let inner = ((x + K * x * x * x) * SQRT_2_OVER_PI).clamp(-15.0, 15.0);
    (0.5 * x * (1.0 + inner.tanh())) as f32
}

fn ref_silu(g: f32) -> f32 {
    let x = f64::from(g);
    (x / (1.0 + (-x).exp())) as f32
}

fn ref_rope_2d(
    x: &mut [f32],
    pos_ids: &[i32],
    n: usize,
    n_heads: usize,
    head_dim: usize,
    spec: MRoPeSectionSpec,
) {
    let [_, s1, s2] = spec.mrope_section;
    let half_rot = s1 + s2;
    for tok in 0..n {
        let coords = [pos_ids[tok * 3], pos_ids[tok * 3 + 1], pos_ids[tok * 3 + 2]];
        for h in 0..n_heads {
            let base = (tok * n_heads + h) * head_dim;
            for j in 0..half_rot {
                let (axis, inv_freq) = match spec.mode {
                    MRoPeMode::Vit2dLocalFreq => {
                        if j < s1 {
                            (1, f64::from(spec.theta).powf(-(j as f64) / (s1 as f64)))
                        } else {
                            (
                                2,
                                f64::from(spec.theta).powf(-((j - s1) as f64) / (s2 as f64)),
                            )
                        }
                    }
                    MRoPeMode::Vit2dPixtral => {
                        let (ax, idx) = if j < s1 {
                            (1, 2 * j)
                        } else {
                            (2, 2 * (j - s1) + 1)
                        };
                        (
                            ax,
                            f64::from(spec.theta).powf(-(idx as f64) / (half_rot as f64)),
                        )
                    }
                    _ => unreachable!(),
                };
                let (s, c) = (f64::from(coords[axis]) * inv_freq).sin_cos();
                let x0 = f64::from(x[base + j]);
                let x1 = f64::from(x[base + half_rot + j]);
                x[base + j] = (x0 * c - x1 * s) as f32;
                x[base + half_rot + j] = (x0 * s + x1 * c) as f32;
            }
        }
    }
}

fn ref_varlen_attn(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cu_seqlens: &[u32],
    n_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let total = *cu_seqlens.last().unwrap() as usize;
    let h = n_heads * head_dim;
    let mut out = vec![0.0_f32; total * h];
    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    for win in cu_seqlens.windows(2) {
        let s = win[0] as usize;
        let e = win[1] as usize;
        let len = e - s;
        for head in 0..n_heads {
            let hoff = head * head_dim;
            for qi in 0..len {
                let mut scores = vec![0.0_f64; len];
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..len {
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += f64::from(q[(s + qi) * h + hoff + d])
                            * f64::from(k[(s + ki) * h + hoff + d]);
                    }
                    let sc = dot * scale;
                    scores[ki] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum = 0.0_f64;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum += *sc;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0_f64;
                    for (ki, &w) in scores.iter().enumerate() {
                        acc += (w / sum) * f64::from(v[(s + ki) * h + hoff + d]);
                    }
                    out[(s + qi) * h + hoff + d] = acc as f32;
                }
            }
        }
    }
    out
}

fn ref_pos_embed_bilinear(
    table: &[f32],
    base_side: usize,
    hidden: usize,
    grid_thw: &[[usize; 3]],
) -> Vec<f32> {
    let side_max = (base_side - 1) as isize;
    let side_m1 = (base_side - 1) as f64;
    let mut out = Vec::new();
    for &[t, gh, gw] in grid_thw {
        for _ in 0..t {
            for r in 0..gh {
                let sy = if gh <= 1 {
                    0.0
                } else {
                    (r as f64) * side_m1 / ((gh - 1) as f64)
                };
                let fy = sy.floor();
                let y0 = (fy as isize).clamp(0, side_max) as usize;
                let y1 = ((fy as isize) + 1).clamp(0, side_max) as usize;
                let wy1 = (sy - fy).clamp(0.0, 1.0);
                let wy0 = 1.0 - wy1;
                for c in 0..gw {
                    let sx = if gw <= 1 {
                        0.0
                    } else {
                        (c as f64) * side_m1 / ((gw - 1) as f64)
                    };
                    let fx = sx.floor();
                    let x0 = (fx as isize).clamp(0, side_max) as usize;
                    let x1 = ((fx as isize) + 1).clamp(0, side_max) as usize;
                    let wx1 = (sx - fx).clamp(0.0, 1.0);
                    let wx0 = 1.0 - wx1;
                    for d in 0..hidden {
                        let v = f64::from(table[(y0 * base_side + x0) * hidden + d]) * (wy0 * wx0)
                            + f64::from(table[(y0 * base_side + x1) * hidden + d]) * (wy0 * wx1)
                            + f64::from(table[(y1 * base_side + x0) * hidden + d]) * (wy1 * wx0)
                            + f64::from(table[(y1 * base_side + x1) * hidden + d]) * (wy1 * wx1);
                        out.push(v as f32);
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Synthetic checkpoint builders + exact FP32 reference forward passes
// ---------------------------------------------------------------------------

struct SyntheticCheckpoint {
    dir: TempDir,
    tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

fn build_siglip2_checkpoint() -> SyntheticCheckpoint {
    let dir = tempfile::tempdir().expect("tempdir");
    let h = 64;
    let inter = 128;
    let heads = 4;
    let patch = 8;
    let img_sz = 32;
    let layers = 2;
    let llm_h = 80;
    let base_side = img_sz / patch; // 4
    let num_pos = base_side * base_side; // 16

    let config = format!(
        r#"{{
            "model_type": "siglip_vision_model",
            "hidden_size": {h},
            "intermediate_size": {inter},
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "patch_size": {patch},
            "image_size": {img_sz},
            "num_channels": 3,
            "layer_norm_eps": 1e-6,
            "out_hidden_size": {llm_h}
        }}"#
    );
    std::fs::write(dir.path().join("config.json"), config).expect("write config");

    let mut t = BTreeMap::new();
    let pfx = "vision_model.";
    t.insert(
        format!("{pfx}embeddings.patch_embedding.weight"),
        (
            vec![h, 3, patch, patch],
            det_vec(h * 3 * patch * patch, 10, 0.12),
        ),
    );
    t.insert(
        format!("{pfx}embeddings.patch_embedding.bias"),
        (vec![h], det_vec(h, 11, 0.05)),
    );
    t.insert(
        format!("{pfx}embeddings.position_embedding.weight"),
        (vec![num_pos, h], det_vec(num_pos * h, 12, 0.08)),
    );
    for l in 0..layers {
        let bp = format!("{pfx}encoder.layers.{l}");
        let s = 100 + l as u64 * 20;
        t.insert(
            format!("{bp}.layer_norm1.weight"),
            (vec![h], det_norm_w(h, s)),
        );
        t.insert(
            format!("{bp}.layer_norm1.bias"),
            (vec![h], det_vec(h, s + 1, 0.03)),
        );
        for (idx, name) in ["q_proj", "k_proj", "v_proj", "out_proj"]
            .iter()
            .enumerate()
        {
            t.insert(
                format!("{bp}.self_attn.{name}.weight"),
                (vec![h, h], det_vec(h * h, s + 2 + idx as u64 * 2, 0.07)),
            );
            t.insert(
                format!("{bp}.self_attn.{name}.bias"),
                (vec![h], det_vec(h, s + 3 + idx as u64 * 2, 0.02)),
            );
        }
        t.insert(
            format!("{bp}.layer_norm2.weight"),
            (vec![h], det_norm_w(h, s + 10)),
        );
        t.insert(
            format!("{bp}.layer_norm2.bias"),
            (vec![h], det_vec(h, s + 11, 0.03)),
        );
        t.insert(
            format!("{bp}.mlp.fc1.weight"),
            (vec![inter, h], det_vec(inter * h, s + 12, 0.07)),
        );
        t.insert(
            format!("{bp}.mlp.fc1.bias"),
            (vec![inter], det_vec(inter, s + 13, 0.02)),
        );
        t.insert(
            format!("{bp}.mlp.fc2.weight"),
            (vec![h, inter], det_vec(h * inter, s + 14, 0.06)),
        );
        t.insert(
            format!("{bp}.mlp.fc2.bias"),
            (vec![h], det_vec(h, s + 15, 0.02)),
        );
    }
    t.insert(
        format!("{pfx}post_layernorm.weight"),
        (
            vec![h],
            det_vec(h, 500, 0.06).into_iter().map(|v| 0.4 + v).collect(),
        ),
    );
    t.insert(
        format!("{pfx}post_layernorm.bias"),
        (vec![h], det_vec(h, 501, 0.03)),
    );

    // Mlp2Layer(Gelu) projector
    t.insert(
        "multi_modal_projector.linear_1.weight".to_owned(),
        (vec![llm_h, h], det_vec(llm_h * h, 600, 0.07)),
    );
    t.insert(
        "multi_modal_projector.linear_1.bias".to_owned(),
        (vec![llm_h], det_vec(llm_h, 601, 0.02)),
    );
    t.insert(
        "multi_modal_projector.linear_2.weight".to_owned(),
        (vec![llm_h, llm_h], det_vec(llm_h * llm_h, 602, 0.07)),
    );
    t.insert(
        "multi_modal_projector.linear_2.bias".to_owned(),
        (vec![llm_h], det_vec(llm_h, 603, 0.02)),
    );

    write_safetensors(&dir.path().join("model.safetensors"), &mut t);
    SyntheticCheckpoint { dir, tensors: t }
}

fn ref_forward_siglip2(
    t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    pre: &PreprocessedImages,
) -> (Vec<f32>, Vec<f32>) {
    let n = pre.total_patches;
    let h = 64;
    let inter = 128;
    let heads = 4;
    let head_dim = 16;
    let llm_h = 80;
    let pfx = "vision_model.";

    let mut x = ref_linear(
        &pre.patches_f32,
        &t[&format!("{pfx}embeddings.patch_embedding.weight")].1,
        Some(&t[&format!("{pfx}embeddings.patch_embedding.bias")].1),
        n,
        pre.patch_dim,
        h,
    );
    let pe = ref_pos_embed_bilinear(
        &t[&format!("{pfx}embeddings.position_embedding.weight")].1,
        4,
        h,
        &pre.grid_thw,
    );
    for (xv, &pv) in x.iter_mut().zip(&pe) {
        *xv += pv;
    }

    for l in 0..2 {
        let bp = format!("{pfx}encoder.layers.{l}");
        let xn = ref_norm(
            &x,
            &t[&format!("{bp}.layer_norm1.weight")].1,
            Some(&t[&format!("{bp}.layer_norm1.bias")].1),
            n,
            h,
            false,
            1e-6,
        );
        let q = ref_linear(
            &xn,
            &t[&format!("{bp}.self_attn.q_proj.weight")].1,
            Some(&t[&format!("{bp}.self_attn.q_proj.bias")].1),
            n,
            h,
            h,
        );
        let k = ref_linear(
            &xn,
            &t[&format!("{bp}.self_attn.k_proj.weight")].1,
            Some(&t[&format!("{bp}.self_attn.k_proj.bias")].1),
            n,
            h,
            h,
        );
        let v = ref_linear(
            &xn,
            &t[&format!("{bp}.self_attn.v_proj.weight")].1,
            Some(&t[&format!("{bp}.self_attn.v_proj.bias")].1),
            n,
            h,
            h,
        );
        let attn = ref_varlen_attn(&q, &k, &v, &pre.cu_seqlens, heads, head_dim);
        let out = ref_linear(
            &attn,
            &t[&format!("{bp}.self_attn.out_proj.weight")].1,
            Some(&t[&format!("{bp}.self_attn.out_proj.bias")].1),
            n,
            h,
            h,
        );
        for (xv, ov) in x.iter_mut().zip(&out) {
            *xv += *ov;
        }
        let xn2 = ref_norm(
            &x,
            &t[&format!("{bp}.layer_norm2.weight")].1,
            Some(&t[&format!("{bp}.layer_norm2.bias")].1),
            n,
            h,
            false,
            1e-6,
        );
        let mut mid = ref_linear(
            &xn2,
            &t[&format!("{bp}.mlp.fc1.weight")].1,
            Some(&t[&format!("{bp}.mlp.fc1.bias")].1),
            n,
            h,
            inter,
        );
        for m in &mut mid {
            *m = ref_gelu(*m);
        }
        let mlp_out = ref_linear(
            &mid,
            &t[&format!("{bp}.mlp.fc2.weight")].1,
            Some(&t[&format!("{bp}.mlp.fc2.bias")].1),
            n,
            inter,
            h,
        );
        for (xv, mv) in x.iter_mut().zip(&mlp_out) {
            *xv += *mv;
        }
    }
    let vis = ref_norm(
        &x,
        &t[&format!("{pfx}post_layernorm.weight")].1,
        Some(&t[&format!("{pfx}post_layernorm.bias")].1),
        n,
        h,
        false,
        1e-6,
    );
    let mut p1 = ref_linear(
        &vis,
        &t["multi_modal_projector.linear_1.weight"].1,
        Some(&t["multi_modal_projector.linear_1.bias"].1),
        n,
        h,
        llm_h,
    );
    for v in &mut p1 {
        *v = ref_gelu(*v);
    }
    let proj = ref_linear(
        &p1,
        &t["multi_modal_projector.linear_2.weight"].1,
        Some(&t["multi_modal_projector.linear_2.bias"].1),
        n,
        llm_h,
        llm_h,
    );
    (vis, proj)
}

fn build_qwen_navit_checkpoint(llm_h: usize) -> SyntheticCheckpoint {
    let dir = tempfile::tempdir().expect("tempdir");
    let h = 64;
    let inter = 128;
    let heads = 4;
    let patch = 8;
    let tp = 2;
    let merge = 2;
    let layers = 2;
    let merged_in = h * merge * merge; // 256

    let config = format!(
        r#"{{
            "model_type": "qwen2_5_vl",
            "vision_config": {{
                "model_type": "qwen2_5_vl",
                "hidden_size": {h},
                "intermediate_size": {inter},
                "depth": {layers},
                "num_heads": {heads},
                "patch_size": {patch},
                "temporal_patch_size": {tp},
                "spatial_merge_size": {merge},
                "in_chans": 3,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "out_hidden_size": {llm_h},
                "min_pixels": 256,
                "max_pixels": 16384
            }}
        }}"#
    );
    std::fs::write(dir.path().join("config.json"), config).expect("write config");

    let mut t = BTreeMap::new();
    let pfx = "visual.";
    t.insert(
        format!("{pfx}patch_embed.proj.weight"),
        (
            vec![h, 3, tp, patch, patch],
            det_vec(h * 3 * tp * patch * patch, 1001, 0.04),
        ),
    );
    for l in 0..layers {
        let bp = format!("{pfx}blocks.{l}");
        let s = 1100 + l as u64 * 30;
        t.insert(format!("{bp}.norm1.weight"), (vec![h], det_norm_w(h, s)));
        t.insert(
            format!("{bp}.attn.qkv.weight"),
            (vec![3 * h, h], det_vec(3 * h * h, s + 1, 0.07)),
        );
        t.insert(
            format!("{bp}.attn.qkv.bias"),
            (vec![3 * h], det_vec(3 * h, s + 2, 0.02)),
        );
        t.insert(
            format!("{bp}.attn.proj.weight"),
            (vec![h, h], det_vec(h * h, s + 3, 0.07)),
        );
        t.insert(
            format!("{bp}.attn.proj.bias"),
            (vec![h], det_vec(h, s + 4, 0.02)),
        );
        t.insert(
            format!("{bp}.norm2.weight"),
            (vec![h], det_norm_w(h, s + 5)),
        );
        t.insert(
            format!("{bp}.mlp.gate_proj.weight"),
            (vec![inter, h], det_vec(inter * h, s + 6, 0.07)),
        );
        t.insert(
            format!("{bp}.mlp.up_proj.weight"),
            (vec![inter, h], det_vec(inter * h, s + 7, 0.07)),
        );
        t.insert(
            format!("{bp}.mlp.down_proj.weight"),
            (vec![h, inter], det_vec(h * inter, s + 8, 0.06)),
        );
    }

    // SpatialMergeMlp (Qwen2.5-VL `visual.merger.*`): pre-merge RMSNorm on [N, H] -> reshape
    // [N/4, 4*H] -> mlp.0 -> GELU -> mlp.2 -> [N/4, llm_h].
    t.insert(
        format!("{pfx}merger.ln_q.weight"),
        (vec![h], det_norm_w(h, 1500)),
    );
    t.insert(
        format!("{pfx}merger.mlp.0.weight"),
        (
            vec![merged_in, merged_in],
            det_vec(merged_in * merged_in, 1501, 0.05),
        ),
    );
    t.insert(
        format!("{pfx}merger.mlp.0.bias"),
        (vec![merged_in], det_vec(merged_in, 1502, 0.02)),
    );
    t.insert(
        format!("{pfx}merger.mlp.2.weight"),
        (
            vec![llm_h, merged_in],
            det_vec(llm_h * merged_in, 1503, 0.05),
        ),
    );
    t.insert(
        format!("{pfx}merger.mlp.2.bias"),
        (vec![llm_h], det_vec(llm_h, 1504, 0.02)),
    );

    write_safetensors(&dir.path().join("model.safetensors"), &mut t);
    SyntheticCheckpoint { dir, tensors: t }
}

fn ref_forward_qwen_navit(
    t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    pre: &PreprocessedImages,
    llm_h: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = pre.total_patches;
    let h = 64;
    let inter = 128;
    let heads = 4;
    let head_dim = 16;
    let merge = 2;
    let merged_in = h * merge * merge;
    let pfx = "visual.";

    let mut x = ref_linear(
        &pre.patches_f32,
        &t[&format!("{pfx}patch_embed.proj.weight")].1,
        None,
        n,
        pre.patch_dim,
        h,
    );
    let pos_ids = build_vit_2d_positions(&pre.grid_thw, merge).expect("navit pos");
    let rope_spec = MRoPeSectionSpec::vit_2d(head_dim, 10_000.0);

    for l in 0..2 {
        let bp = format!("{pfx}blocks.{l}");
        let xn = ref_norm(
            &x,
            &t[&format!("{bp}.norm1.weight")].1,
            None,
            n,
            h,
            true,
            1e-6,
        );
        let qkv_w = &t[&format!("{bp}.attn.qkv.weight")].1;
        let qkv_b = &t[&format!("{bp}.attn.qkv.bias")].1;
        let mut q = ref_linear(&xn, &qkv_w[0..h * h], Some(&qkv_b[0..h]), n, h, h);
        let mut k = ref_linear(
            &xn,
            &qkv_w[h * h..2 * h * h],
            Some(&qkv_b[h..2 * h]),
            n,
            h,
            h,
        );
        let v = ref_linear(
            &xn,
            &qkv_w[2 * h * h..3 * h * h],
            Some(&qkv_b[2 * h..3 * h]),
            n,
            h,
            h,
        );
        ref_rope_2d(&mut q, &pos_ids, n, heads, head_dim, rope_spec);
        ref_rope_2d(&mut k, &pos_ids, n, heads, head_dim, rope_spec);
        let attn = ref_varlen_attn(&q, &k, &v, &pre.cu_seqlens, heads, head_dim);
        let out = ref_linear(
            &attn,
            &t[&format!("{bp}.attn.proj.weight")].1,
            Some(&t[&format!("{bp}.attn.proj.bias")].1),
            n,
            h,
            h,
        );
        for (xv, ov) in x.iter_mut().zip(&out) {
            *xv += *ov;
        }
        let xn2 = ref_norm(
            &x,
            &t[&format!("{bp}.norm2.weight")].1,
            None,
            n,
            h,
            true,
            1e-6,
        );
        let gate = ref_linear(
            &xn2,
            &t[&format!("{bp}.mlp.gate_proj.weight")].1,
            None,
            n,
            h,
            inter,
        );
        let up = ref_linear(
            &xn2,
            &t[&format!("{bp}.mlp.up_proj.weight")].1,
            None,
            n,
            h,
            inter,
        );
        let mid: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| ref_silu(g) * u)
            .collect();
        let mlp_out = ref_linear(
            &mid,
            &t[&format!("{bp}.mlp.down_proj.weight")].1,
            None,
            n,
            inter,
            h,
        );
        for (xv, mv) in x.iter_mut().zip(&mlp_out) {
            *xv += *mv;
        }
    }
    let vis = x;
    let normed = ref_norm(
        &vis,
        &t[&format!("{pfx}merger.ln_q.weight")].1,
        None,
        n,
        h,
        true,
        1e-6,
    );
    let merged_tokens = n / (merge * merge);
    let mut m1 = ref_linear(
        &normed,
        &t[&format!("{pfx}merger.mlp.0.weight")].1,
        Some(&t[&format!("{pfx}merger.mlp.0.bias")].1),
        merged_tokens,
        merged_in,
        merged_in,
    );
    for v in &mut m1 {
        *v = ref_gelu(*v);
    }
    let proj = ref_linear(
        &m1,
        &t[&format!("{pfx}merger.mlp.2.weight")].1,
        Some(&t[&format!("{pfx}merger.mlp.2.bias")].1),
        merged_tokens,
        merged_in,
        llm_h,
    );
    (vis, proj)
}

fn build_pixtral_checkpoint() -> SyntheticCheckpoint {
    let dir = tempfile::tempdir().expect("tempdir");
    let h = 64;
    let inter = 128;
    let heads = 4;
    let patch = 8;
    let layers = 2;
    let llm_h = 80;

    let config = format!(
        r#"{{
            "model_type": "pixtral",
            "hidden_size": {h},
            "intermediate_size": {inter},
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "patch_size": {patch},
            "image_size": 64,
            "num_channels": 3,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "out_hidden_size": {llm_h}
        }}"#
    );
    std::fs::write(dir.path().join("config.json"), config).expect("write config");

    let mut t = BTreeMap::new();
    let pfx = "vision_tower.";
    t.insert(
        format!("{pfx}patch_conv.weight"),
        (
            vec![h, 3, patch, patch],
            det_vec(h * 3 * patch * patch, 2001, 0.06),
        ),
    );
    t.insert(
        format!("{pfx}ln_pre.weight"),
        (
            vec![h],
            det_vec(h, 2002, 0.06)
                .into_iter()
                .map(|v| 0.45 + v)
                .collect(),
        ),
    );
    for l in 0..layers {
        let bp = format!("{pfx}transformer.layers.{l}");
        let s = 2100 + l as u64 * 20;
        t.insert(
            format!("{bp}.attention_norm.weight"),
            (vec![h], det_norm_w(h, s)),
        );
        for (idx, name) in ["q_proj", "k_proj", "v_proj", "o_proj"].iter().enumerate() {
            t.insert(
                format!("{bp}.attention.{name}.weight"),
                (vec![h, h], det_vec(h * h, s + 1 + idx as u64, 0.07)),
            );
        }
        t.insert(
            format!("{bp}.ffn_norm.weight"),
            (vec![h], det_norm_w(h, s + 10)),
        );
        t.insert(
            format!("{bp}.feed_forward.gate_proj.weight"),
            (vec![inter, h], det_vec(inter * h, s + 11, 0.07)),
        );
        t.insert(
            format!("{bp}.feed_forward.up_proj.weight"),
            (vec![inter, h], det_vec(inter * h, s + 12, 0.07)),
        );
        t.insert(
            format!("{bp}.feed_forward.down_proj.weight"),
            (vec![h, inter], det_vec(h * inter, s + 13, 0.06)),
        );
    }

    // Mlp2Layer(Silu) projector + Linear projector
    t.insert(
        "multi_modal_projector.linear_1.weight".to_owned(),
        (vec![llm_h, h], det_vec(llm_h * h, 2500, 0.07)),
    );
    t.insert(
        "multi_modal_projector.linear_2.weight".to_owned(),
        (vec![llm_h, llm_h], det_vec(llm_h * llm_h, 2501, 0.07)),
    );
    t.insert(
        "multi_modal_projector.linear.weight".to_owned(),
        (vec![llm_h, h], det_vec(llm_h * h, 2502, 0.07)),
    );

    write_safetensors(&dir.path().join("model.safetensors"), &mut t);
    SyntheticCheckpoint { dir, tensors: t }
}

fn ref_forward_pixtral(
    t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    pre: &PreprocessedImages,
) -> (Vec<f32>, Vec<f32>) {
    let n = pre.total_patches;
    let h = 64;
    let inter = 128;
    let heads = 4;
    let head_dim = 16;
    let llm_h = 80;
    let pfx = "vision_tower.";

    let mut x = ref_linear(
        &pre.patches_f32,
        &t[&format!("{pfx}patch_conv.weight")].1,
        None,
        n,
        pre.patch_dim,
        h,
    );
    x = ref_norm(
        &x,
        &t[&format!("{pfx}ln_pre.weight")].1,
        None,
        n,
        h,
        true,
        1e-5,
    );

    let pos_ids = build_vit_2d_positions(&pre.grid_thw, 1).expect("pixtral pos");
    let rope_spec = MRoPeSectionSpec::pixtral_2d(head_dim, 10_000.0);

    for l in 0..2 {
        let bp = format!("{pfx}transformer.layers.{l}");
        let xn = ref_norm(
            &x,
            &t[&format!("{bp}.attention_norm.weight")].1,
            None,
            n,
            h,
            true,
            1e-5,
        );
        let mut q = ref_linear(
            &xn,
            &t[&format!("{bp}.attention.q_proj.weight")].1,
            None,
            n,
            h,
            h,
        );
        let mut k = ref_linear(
            &xn,
            &t[&format!("{bp}.attention.k_proj.weight")].1,
            None,
            n,
            h,
            h,
        );
        let v = ref_linear(
            &xn,
            &t[&format!("{bp}.attention.v_proj.weight")].1,
            None,
            n,
            h,
            h,
        );
        ref_rope_2d(&mut q, &pos_ids, n, heads, head_dim, rope_spec);
        ref_rope_2d(&mut k, &pos_ids, n, heads, head_dim, rope_spec);
        let attn = ref_varlen_attn(&q, &k, &v, &pre.cu_seqlens, heads, head_dim);
        let out = ref_linear(
            &attn,
            &t[&format!("{bp}.attention.o_proj.weight")].1,
            None,
            n,
            h,
            h,
        );
        for (xv, ov) in x.iter_mut().zip(&out) {
            *xv += *ov;
        }
        let xn2 = ref_norm(
            &x,
            &t[&format!("{bp}.ffn_norm.weight")].1,
            None,
            n,
            h,
            true,
            1e-5,
        );
        let gate = ref_linear(
            &xn2,
            &t[&format!("{bp}.feed_forward.gate_proj.weight")].1,
            None,
            n,
            h,
            inter,
        );
        let up = ref_linear(
            &xn2,
            &t[&format!("{bp}.feed_forward.up_proj.weight")].1,
            None,
            n,
            h,
            inter,
        );
        let mid: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| ref_silu(g) * u)
            .collect();
        let mlp_out = ref_linear(
            &mid,
            &t[&format!("{bp}.feed_forward.down_proj.weight")].1,
            None,
            n,
            inter,
            h,
        );
        for (xv, mv) in x.iter_mut().zip(&mlp_out) {
            *xv += *mv;
        }
    }

    let mut p1 = ref_linear(
        &x,
        &t["multi_modal_projector.linear_1.weight"].1,
        None,
        n,
        h,
        llm_h,
    );
    for v in &mut p1 {
        *v = ref_silu(*v);
    }
    let proj = ref_linear(
        &p1,
        &t["multi_modal_projector.linear_2.weight"].1,
        None,
        n,
        llm_h,
        llm_h,
    );
    (x, proj)
}

fn build_tiny_qwen3_decoder_checkpoint(hidden: usize) -> TempDir {
    let dir = tempfile::tempdir().expect("decoder tempdir");
    let vocab = 64;
    let inter = 128;
    let heads = 4;
    let kv_heads = 2;
    let head_dim = 16;
    let layers = 1;

    let config = format!(
        r#"{{
            "model_type": "qwen3",
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": true,
            "eos_token_id": 2
        }}"#
    );
    std::fs::write(dir.path().join("config.json"), config).expect("write decoder config");

    let mut t = BTreeMap::new();
    t.insert(
        "model.embed_tokens.weight".to_owned(),
        (vec![vocab, hidden], det_vec(vocab * hidden, 3001, 0.05)),
    );
    let lp = "model.layers.0";
    t.insert(
        format!("{lp}.input_layernorm.weight"),
        (vec![hidden], det_norm_w(hidden, 3002)),
    );
    t.insert(
        format!("{lp}.self_attn.q_proj.weight"),
        (
            vec![heads * head_dim, hidden],
            det_vec(heads * head_dim * hidden, 3003, 0.06),
        ),
    );
    t.insert(
        format!("{lp}.self_attn.k_proj.weight"),
        (
            vec![kv_heads * head_dim, hidden],
            det_vec(kv_heads * head_dim * hidden, 3004, 0.06),
        ),
    );
    t.insert(
        format!("{lp}.self_attn.v_proj.weight"),
        (
            vec![kv_heads * head_dim, hidden],
            det_vec(kv_heads * head_dim * hidden, 3005, 0.06),
        ),
    );
    t.insert(
        format!("{lp}.self_attn.o_proj.weight"),
        (
            vec![hidden, heads * head_dim],
            det_vec(hidden * heads * head_dim, 3006, 0.06),
        ),
    );
    t.insert(
        format!("{lp}.self_attn.q_norm.weight"),
        (vec![head_dim], det_norm_w(head_dim, 3007)),
    );
    t.insert(
        format!("{lp}.self_attn.k_norm.weight"),
        (vec![head_dim], det_norm_w(head_dim, 3008)),
    );
    t.insert(
        format!("{lp}.post_attention_layernorm.weight"),
        (vec![hidden], det_norm_w(hidden, 3009)),
    );
    t.insert(
        format!("{lp}.mlp.gate_proj.weight"),
        (vec![inter, hidden], det_vec(inter * hidden, 3010, 0.06)),
    );
    t.insert(
        format!("{lp}.mlp.up_proj.weight"),
        (vec![inter, hidden], det_vec(inter * hidden, 3011, 0.06)),
    );
    t.insert(
        format!("{lp}.mlp.down_proj.weight"),
        (vec![hidden, inter], det_vec(hidden * inter, 3012, 0.06)),
    );
    t.insert(
        "model.norm.weight".to_owned(),
        (vec![hidden], det_norm_w(hidden, 3013)),
    );

    write_safetensors(&dir.path().join("model.safetensors"), &mut t);
    dir
}

// ---------------------------------------------------------------------------
// 1. Config parsing matrix & ImagePreprocessor invariants
// ---------------------------------------------------------------------------

#[test]
fn test_should_parse_hf_vision_config_matrix() {
    // 1. Standalone SigLIP2
    let siglip = VisionTowerConfig::from_hf_config_json(
        r#"{
            "model_type": "siglip_vision_model",
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "patch_size": 14,
            "image_size": 384,
            "layer_norm_eps": 1e-6
        }"#,
    )
    .expect("siglip2 config");
    assert_eq!(siglip.architecture, VisionArchitecture::Siglip2);
    assert_eq!(siglip.head_dim, 72);
    assert_eq!(siglip.norm, VisionNormKind::LayerNorm { eps: 1e-6 });
    assert_eq!(siglip.mlp, VisionMlpKind::Gelu);
    assert_eq!(siglip.rope_theta, None);
    assert_eq!(siglip.num_position_embeddings, Some(27 * 27));
    assert!(siglip.use_post_norm);

    // 2. Nested Gemma-4 / PaliGemma VLM config
    let gemma4_vlm = VisionTowerConfig::from_hf_config_json(
        r#"{
            "model_type": "gemma4",
            "text_config": { "hidden_size": 2560 },
            "vision_config": {
                "model_type": "siglip_vision_model",
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "patch_size": 14,
                "image_size": 384
            }
        }"#,
    )
    .expect("nested gemma4 vision_config");
    assert_eq!(gemma4_vlm.architecture, VisionArchitecture::Siglip2);
    assert_eq!(gemma4_vlm.out_hidden_size, Some(2560));

    // 3. Qwen2.5-VL nested vision_config
    let q25 = VisionTowerConfig::from_hf_config_json(
        r#"{
            "model_type": "qwen2_5_vl",
            "vision_config": {
                "depth": 32,
                "hidden_size": 1280,
                "intermediate_size": 3420,
                "num_heads": 16,
                "patch_size": 14,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "out_hidden_size": 3584,
                "hidden_act": "silu"
            }
        }"#,
    )
    .expect("qwen2_5_vl config");
    assert_eq!(q25.architecture, VisionArchitecture::QwenNaViT);
    assert_eq!(q25.head_dim, 80);
    assert_eq!(q25.mlp, VisionMlpKind::SwiGlu);
    assert!(q25.norm.is_rmsnorm());
    assert_eq!(q25.spatial_merge_size, 2);
    assert_eq!(q25.temporal_patch_size, 2);
    assert_eq!(q25.out_hidden_size, Some(3584));
    assert_eq!(
        q25.projector_kind,
        Some(VisionProjectorKind::SpatialMergeMlp {
            spatial_merge_size: 2,
            activation: VisionProjectorActivation::Gelu
        })
    );

    // 4. Qwen3-VL nested vision_config (LayerNorm + GELU + learned pos_embed)
    let q3 = VisionTowerConfig::from_hf_config_json(
        r#"{
            "model_type": "qwen3_vl",
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_heads": 16,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "num_position_embeddings": 2304,
                "out_hidden_size": 4096,
                "hidden_act": "gelu_pytorch_tanh"
            }
        }"#,
    )
    .expect("qwen3_vl config");
    assert_eq!(q3.architecture, VisionArchitecture::QwenNaViT);
    assert_eq!(q3.head_dim, 72);
    assert_eq!(q3.mlp, VisionMlpKind::Gelu);
    assert!(!q3.norm.is_rmsnorm());
    assert_eq!(q3.num_position_embeddings, Some(2304));

    // 5. Pixtral nested inside Mistral-3
    let pix = VisionTowerConfig::from_hf_config_json(
        r#"{
            "model_type": "mistral3",
            "text_config": { "hidden_size": 5120 },
            "vision_config": {
                "model_type": "pixtral",
                "hidden_size": 1024,
                "intermediate_size": 4096,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "patch_size": 16,
                "image_size": 1024,
                "rope_theta": 10000.0,
                "rms_norm_eps": 1e-5
            }
        }"#,
    )
    .expect("pixtral config");
    assert_eq!(pix.architecture, VisionArchitecture::PixtralVit);
    assert_eq!(pix.head_dim, 64);
    assert_eq!(pix.norm, VisionNormKind::RmsNorm { eps: 1e-5 });
    assert_eq!(pix.mlp, VisionMlpKind::SwiGlu);
    assert_eq!(pix.out_hidden_size, Some(5120));

    // 6. Error rejection on unknown architecture
    assert!(VisionTowerConfig::from_hf_config_json(r#"{"model_type": "unknown_vit"}"#).is_err());
}

#[test]
fn test_should_enforce_image_preprocessor_invariants() {
    // Smart dynamic aspect-ratio rounding to factor = patch_size * spatial_merge_size = 28.
    let (h, w) = smart_resize(100, 200, 28, 28 * 28 * 4, 28 * 28 * 100).expect("smart_resize");
    assert_eq!(h % 28, 0);
    assert_eq!(w % 28, 0);
    assert!(h * w >= 28 * 28 * 4 && h * w <= 28 * 28 * 100);
    // Aspect ratio 1:2 preserved (w >= h).
    assert!(w > h);

    // Extreme aspect ratio (>200:1) rejected.
    assert!(smart_resize(10, 5000, 28, 28 * 28, 28 * 28 * 1000).is_err());

    // Multi-image dynamic packing with exact grid_thw & cu_seqlens.
    let pre = ImagePreprocessor::new(ImagePreprocessorConfig {
        patch_size: 8,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
        resize_mode: ResizeMode::SmartDynamic {
            min_pixels: 256,
            max_pixels: 16384,
        },
        filter: ResizeFilter::Bicubic,
        block_major_patches: true,
    })
    .expect("preprocessor");

    let img1_rgb = det_rgb(32, 32, 1);
    let img2_rgb = det_rgb(48, 32, 2);
    let packed = pre
        .preprocess(&[
            RawImage::new(&img1_rgb, 32, 32).expect("img1"),
            RawImage::new(&img2_rgb, 48, 32).expect("img2"),
        ])
        .expect("preprocess multi-image");
    assert_eq!(packed.grid_thw, vec![[1, 4, 4], [1, 4, 6]]);
    assert_eq!(packed.cu_seqlens, vec![0, 16, 40]);
    assert_eq!(packed.total_patches, 40);
    assert_eq!(packed.total_merged_tokens(), 10);
    assert_eq!(packed.patch_dim, 3 * 2 * 8 * 8);
    assert_eq!(packed.patches_f32.len(), 40 * packed.patch_dim);

    // Normalization check: constant RGB=255 with mean=0.5, std=0.5 -> +1.0 everywhere.
    let white = vec![255_u8; 16 * 16 * 3];
    let nchw = pre
        .preprocess_nchw(RawImage::new(&white, 16, 16).expect("white"))
        .expect("white nchw");
    for &v in &nchw.nchw_f32 {
        assert!((v - 1.0).abs() < 1e-5, "expected +1.0 for white, got {v}");
    }
}

// ---------------------------------------------------------------------------
// 2. Backend-generic E2E numerical parity suite (CPU, Metal, CUDA)
// ---------------------------------------------------------------------------

fn verify_vision_towers_and_vlm<B: Backend>(dev: Arc<B>, lib: Option<&B::Library>) {
    // --- A. SigLIP2 (3x32x32 native + 3x32x48 bilinear pos_embed interp + Mlp2Layer(Gelu)) ---
    {
        let ckpt = build_siglip2_checkpoint();
        let tower = VisionTower::load_from_dir_with_library(
            Arc::clone(&dev),
            lib,
            ckpt.dir.path(),
            LoadTimeQuantBits::None,
        )
        .expect("load siglip2");
        assert!(matches!(tower, VisionTower::Siglip2(_)));
        let proj = VisionProjector::load_from_dir_with_library(
            Arc::clone(&dev),
            lib,
            ckpt.dir.path(),
            VisionProjectorKind::Mlp2Layer {
                activation: VisionProjectorActivation::Gelu,
            },
            VisionNormKind::LayerNorm { eps: 1e-6 },
            64,
            80,
            LoadTimeQuantBits::None,
        )
        .expect("load siglip2 projector");

        // A1: Native 32x32
        let pre_native = ImagePreprocessor::from_vision_config(tower.config()).expect("pre");
        let rgb32 = det_rgb(32, 32, 42);
        let packed32 = pre_native
            .preprocess(&[RawImage::new(&rgb32, 32, 32).expect("img")])
            .expect("pack 32x32");
        let emb = tower
            .encode_images(&packed32)
            .expect("siglip2 encode 32x32");
        let projected = proj.project(&emb).expect("siglip2 project");
        let (ref_vis, ref_proj) = ref_forward_siglip2(&ckpt.tensors, &packed32);
        let vis_diff = max_abs_diff(&emb.to_vec_f32(dev.as_ref()).expect("read vis"), &ref_vis);
        let proj_diff = max_abs_diff(
            &projected.to_vec_f32(dev.as_ref()).expect("read proj"),
            &ref_proj,
        );
        assert!(
            vis_diff < 1.5e-2,
            "SigLIP2 native 32x32 vision parity failed on {}: diff={vis_diff}",
            B::NAME
        );
        assert!(
            proj_diff < 1.5e-2,
            "SigLIP2 projector parity failed on {}: diff={proj_diff}",
            B::NAME
        );

        // A2: Dynamic resized 48x32 exercising 4-tap bilinear pos_embed interpolation
        let pre_dyn = ImagePreprocessor::new(ImagePreprocessorConfig {
            patch_size: 8,
            temporal_patch_size: 1,
            spatial_merge_size: 1,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            resize_mode: ResizeMode::Fixed {
                height: 48,
                width: 32,
            },
            filter: ResizeFilter::Bilinear,
            block_major_patches: false,
        })
        .expect("pre_dyn");
        let rgb48 = det_rgb(32, 48, 43);
        let packed48 = pre_dyn
            .preprocess(&[RawImage::new(&rgb48, 32, 48).expect("img48")])
            .expect("pack 48x32");
        let emb48 = tower
            .encode_images(&packed48)
            .expect("siglip2 encode 48x32");
        let (ref_vis48, _) = ref_forward_siglip2(&ckpt.tensors, &packed48);
        let diff48 = max_abs_diff(
            &emb48.to_vec_f32(dev.as_ref()).expect("read 48"),
            &ref_vis48,
        );
        assert!(
            diff48 < 1.5e-2,
            "SigLIP2 bilinear pos_embed interp parity failed on {}: diff={diff48}",
            B::NAME
        );
    }

    // --- B. Qwen-NaViT (2 dynamic images + 2D RoPE + varlen cu_seqlens + SpatialMergeMlp) ---
    {
        let llm_h = 64;
        let ckpt = build_qwen_navit_checkpoint(llm_h);
        let tower = VisionTower::load_from_dir_with_library(
            Arc::clone(&dev),
            lib,
            ckpt.dir.path(),
            LoadTimeQuantBits::None,
        )
        .expect("load qwen_navit");
        assert!(matches!(tower, VisionTower::QwenNaViT(_)));
        let proj = VisionProjector::load_from_dir_with_library(
            Arc::clone(&dev),
            lib,
            ckpt.dir.path(),
            VisionProjectorKind::SpatialMergeMlp {
                spatial_merge_size: 2,
                activation: VisionProjectorActivation::Gelu,
            },
            VisionNormKind::RmsNorm { eps: 1e-6 },
            64,
            llm_h,
            LoadTimeQuantBits::None,
        )
        .expect("load qwen_navit merger");

        let pre = ImagePreprocessor::from_vision_config(tower.config()).expect("navit pre");
        let img1 = det_rgb(32, 32, 101);
        let img2 = det_rgb(48, 32, 102);
        let packed = pre
            .preprocess(&[
                RawImage::new(&img1, 32, 32).expect("img1"),
                RawImage::new(&img2, 48, 32).expect("img2"),
            ])
            .expect("pack 2 dynamic images");
        assert_eq!(packed.grid_thw, vec![[1, 4, 4], [1, 4, 6]]);
        assert_eq!(packed.cu_seqlens, vec![0, 16, 40]);

        let emb = tower.encode_images(&packed).expect("navit encode");
        assert_eq!(emb.num_tokens, 40);
        let merged = proj.project(&emb).expect("navit spatial merge project");
        assert_eq!(merged.num_tokens, 10);
        assert_eq!(merged.hidden_size, llm_h);
        assert_eq!(merged.grid_thw, vec![[1, 2, 2], [1, 2, 3]]);
        assert_eq!(merged.cu_seqlens, vec![0, 4, 10]);

        let (ref_vis, ref_proj) = ref_forward_qwen_navit(&ckpt.tensors, &packed, llm_h);
        let vis_got = emb.to_vec_f32(dev.as_ref()).expect("read navit vis");
        let proj_got = merged.to_vec_f32(dev.as_ref()).expect("read navit proj");
        let vis_diff = max_abs_diff(&vis_got, &ref_vis);
        let proj_diff = max_abs_diff(&proj_got, &ref_proj);
        assert!(
            vis_diff < 1.5e-2,
            "Qwen-NaViT vision parity failed on {}: diff={vis_diff}",
            B::NAME
        );
        assert!(
            proj_diff < 1.5e-2,
            "Qwen-NaViT SpatialMergeMlp parity failed on {}: diff={proj_diff}",
            B::NAME
        );

        // Multi-image varlen cu_seqlens isolation invariant: perturbing image 2 must NOT change
        // image 1's output tokens!
        let img2_alt = det_rgb(48, 32, 999);
        let packed_alt = pre
            .preprocess(&[
                RawImage::new(&img1, 32, 32).expect("img1"),
                RawImage::new(&img2_alt, 48, 32).expect("img2_alt"),
            ])
            .expect("pack alt");
        let emb_alt = tower.encode_images(&packed_alt).expect("navit encode alt");
        let vis_alt = emb_alt.to_vec_f32(dev.as_ref()).expect("read alt");
        assert_eq!(
            &vis_got[0..16 * 64],
            &vis_alt[0..16 * 64],
            "Qwen-NaViT cu_seqlens leaked cross-image attention on {}",
            B::NAME
        );

        // --- D. Composable BlueprintVlmModel<B> proof-of-concept ---
        let dec_dir = build_tiny_qwen3_decoder_checkpoint(llm_h);
        let decoder = Arc::new(
            BlueprintDecoderModel::load_from_dir_with_library(
                Arc::clone(&dev),
                lib,
                dec_dir.path(),
                LoadTimeQuantBits::None,
            )
            .expect("load tiny qwen3 decoder"),
        );
        // Decoder head_dim=16 -> half_rot=8 -> interleaved [3, 3, 2]
        let mrope_spec = MRoPeSectionSpec::qwen3_vl_3d([3, 3, 2], 1_000_000.0);
        let image_tok = 60_u32;
        let vlm = BlueprintVlmModel::new(tower, proj, decoder, mrope_spec, image_tok)
            .expect("assemble BlueprintVlmModel");

        // Prompt: Text(2) + Img1(4) + Text(1) + Img2(6) + Text(2) = 15 tokens
        let prompt = vec![
            1, 5, image_tok, image_tok, image_tok, image_tok, 7, image_tok, image_tok, image_tok,
            image_tok, image_tok, image_tok, 9, 10,
        ];
        let prepared = vlm
            .prepare_multimodal_inputs(
                &prompt,
                &[
                    RawImage::new(&img1, 32, 32).expect("img1"),
                    RawImage::new(&img2, 48, 32).expect("img2"),
                ],
            )
            .expect("prepare_multimodal_inputs");
        assert_eq!(prepared.text_token_count, 5);
        assert_eq!(prepared.visual_token_count, 10);
        assert_eq!(prepared.spans.len(), 2);
        assert_eq!(prepared.mrope_positions.at(0), Some([0, 0, 0]));
        assert_eq!(prepared.mrope_positions.at(2), Some([2, 2, 2]));
        assert_eq!(prepared.mrope_positions.at(5), Some([2, 3, 3]));
        assert_eq!(prepared.mrope_positions.at(6), Some([4, 4, 4]));
        assert_eq!(prepared.mrope_positions.at(7), Some([5, 5, 5]));
        assert_eq!(prepared.mrope_positions.at(12), Some([5, 6, 7]));
        assert_eq!(prepared.mrope_positions.at(14), Some([9, 9, 9]));
        assert_eq!(prepared.mrope_positions.rope_delta, -5);

        let dummy_text_emb = vec![0.25_f32; prompt.len() * llm_h];
        let merged_seq = prepared
            .merge_into_text_embeddings(dev.as_ref(), &dummy_text_emb)
            .expect("merge_into_text_embeddings");
        assert_eq!(&merged_seq[0..llm_h], &vec![0.25_f32; llm_h]);
        assert_eq!(
            &merged_seq[2 * llm_h..6 * llm_h],
            &proj_got[0..4 * llm_h],
            "visual span 0 must be injected into merged embeddings"
        );
        assert_eq!(
            &merged_seq[7 * llm_h..13 * llm_h],
            &proj_got[4 * llm_h..10 * llm_h],
            "visual span 1 must be injected into merged embeddings"
        );

        // Verify the composed BlueprintDecoderModel text session runs cleanly.
        let mut sess = vlm
            .new_text_session(32, SamplerConfig::default())
            .expect("new_text_session");
        let logits = sess.prefill_logits(&[1, 5, 7, 9]).expect("prefill_logits");
        assert_eq!(logits.len(), 64);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    // --- C. Pixtral-ViT (2 images + 2D Pixtral RoPE + Pre-RMSNorm + SwiGLU + Mlp2Layer(Silu)) ---
    {
        let ckpt = build_pixtral_checkpoint();
        let tower = VisionTower::load_from_dir_with_library(
            Arc::clone(&dev),
            lib,
            ckpt.dir.path(),
            LoadTimeQuantBits::None,
        )
        .expect("load pixtral");
        assert!(matches!(tower, VisionTower::PixtralVit(_)));
        let proj = VisionProjector::load_from_dir_with_library(
            Arc::clone(&dev),
            lib,
            ckpt.dir.path(),
            VisionProjectorKind::Mlp2Layer {
                activation: VisionProjectorActivation::Silu,
            },
            VisionNormKind::RmsNorm { eps: 1e-5 },
            64,
            80,
            LoadTimeQuantBits::None,
        )
        .expect("load pixtral projector");

        let pre = ImagePreprocessor::from_vision_config(tower.config()).expect("pixtral pre");
        let img1 = det_rgb(32, 24, 201); // 3x4 = 12 patches
        let img2 = det_rgb(32, 32, 202); // 4x4 = 16 patches
        let packed = pre
            .preprocess(&[
                RawImage::new(&img1, 32, 24).expect("p1"),
                RawImage::new(&img2, 32, 32).expect("p2"),
            ])
            .expect("pack pixtral");
        assert_eq!(packed.grid_thw, vec![[1, 3, 4], [1, 4, 4]]);
        assert_eq!(packed.cu_seqlens, vec![0, 12, 28]);

        let emb = tower.encode_images(&packed).expect("pixtral encode");
        let projected = proj.project(&emb).expect("pixtral project");
        let (ref_vis, ref_proj) = ref_forward_pixtral(&ckpt.tensors, &packed);

        let vis_got = emb.to_vec_f32(dev.as_ref()).expect("read pixtral vis");
        let proj_got = projected
            .to_vec_f32(dev.as_ref())
            .expect("read pixtral proj");
        let vis_diff = max_abs_diff(&vis_got, &ref_vis);
        let proj_diff = max_abs_diff(&proj_got, &ref_proj);
        assert!(
            vis_diff < 1.5e-2,
            "Pixtral-ViT vision parity failed on {}: diff={vis_diff}",
            B::NAME
        );
        assert!(
            proj_diff < 1.5e-2,
            "Pixtral-ViT Mlp2Layer(Silu) parity failed on {}: diff={proj_diff}",
            B::NAME
        );

        // Also verify VisionProjectorKind::Linear parity and multi-image block-diagonal isolation.
        let lin_proj = VisionProjector::load_from_dir_with_library(
            Arc::clone(&dev),
            lib,
            ckpt.dir.path(),
            VisionProjectorKind::Linear,
            VisionNormKind::RmsNorm { eps: 1e-5 },
            64,
            80,
            LoadTimeQuantBits::None,
        )
        .expect("load pixtral linear projector");
        let lin_out = lin_proj.project(&emb).expect("pixtral linear project");
        let ref_lin = ref_linear(
            &ref_vis,
            &ckpt.tensors["multi_modal_projector.linear.weight"].1,
            None,
            28,
            64,
            80,
        );
        let lin_diff = max_abs_diff(
            &lin_out.to_vec_f32(dev.as_ref()).expect("read lin"),
            &ref_lin,
        );
        assert!(
            lin_diff < 1.5e-2,
            "Pixtral-ViT Linear projector parity failed on {}: diff={lin_diff}",
            B::NAME
        );

        let img2_alt = det_rgb(32, 32, 888);
        let packed_alt = pre
            .preprocess(&[
                RawImage::new(&img1, 32, 24).expect("p1"),
                RawImage::new(&img2_alt, 32, 32).expect("p2_alt"),
            ])
            .expect("pack pixtral alt");
        let emb_alt = tower.encode_images(&packed_alt).expect("pixtral alt");
        let vis_alt = emb_alt.to_vec_f32(dev.as_ref()).expect("read pixtral alt");
        assert_eq!(
            &vis_got[0..12 * 64],
            &vis_alt[0..12 * 64],
            "Pixtral-ViT block-diagonal attention leaked across images on {}",
            B::NAME
        );
    }
}

#[test]
fn test_should_match_fp32_reference_for_all_vision_towers_on_cpu() {
    let dev = Arc::new(tensa_cpu::CpuContext::new());
    verify_vision_towers_and_vlm(dev, None);
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
#[test]
fn test_should_match_fp32_reference_for_all_vision_towers_on_metal_gpu() {
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext::new"));
    let lib =
        tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev)).expect("SharedOpsLibrary::load");
    verify_vision_towers_and_vlm(dev, Some(lib.library()));
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_match_fp32_reference_for_all_vision_towers_on_cuda_gpu() {
    let dev =
        Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("CudaContext::with_ordinal"));
    let lib =
        tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev)).expect("SharedOpsLibrary::load");
    verify_vision_towers_and_vlm(dev, Some(lib.library()));
}
