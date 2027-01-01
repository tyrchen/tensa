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

mod common;

use std::sync::Arc;

use common::{
    Bf16Map, det_norm_w, det_rgb, det_vec, max_abs_diff, ref_add_inplace, ref_gelu, ref_linear,
    ref_sdpa, ref_silu,
};
use tempfile::TempDir;
use tensa_core::Backend;
use tensa_model_kit::{
    BlueprintDecoderModel, BlueprintVlmModel, ImagePreprocessor, ImagePreprocessorConfig,
    PreprocessedImages, RawImage, ResizeFilter, ResizeMode, SamplerConfig, VisionArchitecture,
    VisionMlpKind, VisionNormKind, VisionProjector, VisionProjectorActivation, VisionProjectorKind,
    VisionTower, VisionTowerConfig, smart_resize,
};
use tensa_ops::{LoadTimeQuantBits, MRoPeMode, MRoPeSectionSpec, build_vit_2d_positions};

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
                    MRoPeMode::Vit2dLocalFreq if j < s1 => {
                        (1, f64::from(spec.theta).powf(-(j as f64) / (s1 as f64)))
                    }
                    MRoPeMode::Vit2dLocalFreq => (
                        2,
                        f64::from(spec.theta).powf(-((j - s1) as f64) / (s2 as f64)),
                    ),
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
                let (x0, x1) = (f64::from(x[base + j]), f64::from(x[base + half_rot + j]));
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
    cu: &[u32],
    n_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let h = n_heads * head_dim;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0_f32; (*cu.last().unwrap() as usize) * h];
    for win in cu.windows(2) {
        let (s, e) = (win[0] as usize, win[1] as usize);
        let seg = ref_sdpa(
            &q[s * h..e * h],
            &k[s * h..e * h],
            &v[s * h..e * h],
            e - s,
            e - s,
            0,
            n_heads,
            n_heads,
            head_dim,
            scale,
            false,
            None,
        );
        out[s * h..e * h].copy_from_slice(&seg);
    }
    out
}

fn ref_pos_embed_bilinear(
    table: &[f32],
    base_side: usize,
    hidden: usize,
    grid_thw: &[[usize; 3]],
) -> Vec<f32> {
    let (side_max, side_m1) = ((base_side - 1) as isize, (base_side - 1) as f64);
    let tap = |i: usize, sz: usize| {
        let s = if sz <= 1 {
            0.0
        } else {
            (i as f64) * side_m1 / ((sz - 1) as f64)
        };
        let fl = s.floor();
        let w1 = (s - fl).clamp(0.0, 1.0);
        (
            (fl as isize).clamp(0, side_max) as usize,
            ((fl as isize) + 1).clamp(0, side_max) as usize,
            1.0 - w1,
            w1,
        )
    };
    let mut out = Vec::new();
    for &[t, gh, gw] in grid_thw {
        for _ in 0..t {
            for r in 0..gh {
                let (y0, y1, wy0, wy1) = tap(r, gh);
                for c in 0..gw {
                    let (x0, x1, wx0, wx1) = tap(c, gw);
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

struct VitRefSpec<'a> {
    block_pfx: &'a str,
    n1: &'a str,
    n2: &'a str,
    o_proj: &'a str,
    qkv: Option<&'a str>,
    qkv_sep: [&'a str; 3],
    mlp_swiglu: Option<&'a str>,
    mlp_gelu: [&'a str; 2],
    rms: bool,
    norm_bias: bool,
    attn_bias: bool,
    eps: f32,
}

fn ref_vit_blocks(
    m: &Bf16Map,
    x: &mut [f32],
    pre: &PreprocessedImages,
    layers: usize,
    h: usize,
    inter: usize,
    heads: usize,
    hd: usize,
    rope: Option<(&[i32], MRoPeSectionSpec)>,
    spec: &VitRefSpec<'_>,
) {
    let n = pre.total_patches;
    let apply_norm = |inp: &[f32], pfx: &str| {
        if spec.rms {
            m.rms(inp, pfx, n, h, spec.eps, false)
        } else {
            m.ln(inp, pfx, spec.norm_bias, n, h, spec.eps)
        }
    };
    for l in 0..layers {
        let bp = format!("{}.{l}", spec.block_pfx);
        let xn = apply_norm(x, &format!("{bp}.{}", spec.n1));
        let (mut q, mut k, v) = if let Some(qkv_name) = spec.qkv {
            let qw = m.get(&format!("{bp}.{qkv_name}.weight"));
            let qb = spec
                .attn_bias
                .then(|| m.get(&format!("{bp}.{qkv_name}.bias")));
            (
                ref_linear(&xn, &qw[0..h * h], qb.map(|b| &b[0..h]), n, h, h),
                ref_linear(
                    &xn,
                    &qw[h * h..2 * h * h],
                    qb.map(|b| &b[h..2 * h]),
                    n,
                    h,
                    h,
                ),
                ref_linear(
                    &xn,
                    &qw[2 * h * h..3 * h * h],
                    qb.map(|b| &b[2 * h..3 * h]),
                    n,
                    h,
                    h,
                ),
            )
        } else {
            (
                m.lin(
                    &xn,
                    &format!("{bp}.{}", spec.qkv_sep[0]),
                    spec.attn_bias,
                    n,
                    h,
                    h,
                ),
                m.lin(
                    &xn,
                    &format!("{bp}.{}", spec.qkv_sep[1]),
                    spec.attn_bias,
                    n,
                    h,
                    h,
                ),
                m.lin(
                    &xn,
                    &format!("{bp}.{}", spec.qkv_sep[2]),
                    spec.attn_bias,
                    n,
                    h,
                    h,
                ),
            )
        };
        if let Some((pos_ids, rspec)) = rope {
            ref_rope_2d(&mut q, pos_ids, n, heads, hd, rspec);
            ref_rope_2d(&mut k, pos_ids, n, heads, hd, rspec);
        }
        let attn = ref_varlen_attn(&q, &k, &v, &pre.cu_seqlens, heads, hd);
        ref_add_inplace(
            x,
            &m.lin(
                &attn,
                &format!("{bp}.{}", spec.o_proj),
                spec.attn_bias,
                n,
                h,
                h,
            ),
        );

        let xn2 = apply_norm(x, &format!("{bp}.{}", spec.n2));
        let mlp_out = if let Some(mlp_pfx) = spec.mlp_swiglu {
            m.gated_mlp(&xn2, &format!("{bp}.{mlp_pfx}"), n, h, inter, false)
        } else {
            let mid: Vec<f32> = m
                .lin(
                    &xn2,
                    &format!("{bp}.{}", spec.mlp_gelu[0]),
                    spec.attn_bias,
                    n,
                    h,
                    inter,
                )
                .into_iter()
                .map(ref_gelu)
                .collect();
            m.lin(
                &mid,
                &format!("{bp}.{}", spec.mlp_gelu[1]),
                spec.attn_bias,
                n,
                inter,
                h,
            )
        };
        ref_add_inplace(x, &mlp_out);
    }
}

struct SyntheticCheckpoint {
    dir: TempDir,
    m: Bf16Map,
}

fn build_siglip2_checkpoint() -> SyntheticCheckpoint {
    let dir = tempfile::tempdir().expect("tempdir");
    let (h, inter, heads, patch, img_sz, layers, llm_h) = (64, 128, 4, 8, 32, 2, 80);
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type":"siglip_vision_model","hidden_size":{h},"intermediate_size":{inter},"num_hidden_layers":{layers},"num_attention_heads":{heads},"patch_size":{patch},"image_size":{img_sz},"num_channels":3,"layer_norm_eps":1e-6,"out_hidden_size":{llm_h}}}"#),
    ).expect("write config");

    let mut m = Bf16Map::new();
    let num_pos = (img_sz / patch) * (img_sz / patch);
    m.put(
        "vision_model.embeddings.patch_embedding.weight",
        &[h, 3, patch, patch],
        det_vec(h * 3 * patch * patch, 10, 0.12),
    );
    m.put(
        "vision_model.embeddings.patch_embedding.bias",
        &[h],
        det_vec(h, 11, 0.05),
    );
    m.put(
        "vision_model.embeddings.position_embedding.weight",
        &[num_pos, h],
        det_vec(num_pos * h, 12, 0.08),
    );
    for l in 0..layers {
        let (bp, s) = (
            format!("vision_model.encoder.layers.{l}"),
            100 + l as u64 * 20,
        );
        m.put(format!("{bp}.layer_norm1.weight"), &[h], det_norm_w(h, s));
        m.put(
            format!("{bp}.layer_norm1.bias"),
            &[h],
            det_vec(h, s + 1, 0.03),
        );
        for (idx, name) in ["q_proj", "k_proj", "v_proj", "out_proj"]
            .iter()
            .enumerate()
        {
            m.put_det_lin(
                &format!("{bp}.self_attn.{name}"),
                h,
                h,
                s + 2 + idx as u64 * 2,
                0.07,
                Some(0.02),
            );
        }
        m.put(
            format!("{bp}.layer_norm2.weight"),
            &[h],
            det_norm_w(h, s + 10),
        );
        m.put(
            format!("{bp}.layer_norm2.bias"),
            &[h],
            det_vec(h, s + 11, 0.03),
        );
        m.put_det_lin(&format!("{bp}.mlp.fc1"), inter, h, s + 12, 0.07, Some(0.02));
        m.put_det_lin(&format!("{bp}.mlp.fc2"), h, inter, s + 14, 0.06, Some(0.02));
    }
    m.put(
        "vision_model.post_layernorm.weight",
        &[h],
        det_vec(h, 500, 0.06).into_iter().map(|v| 0.4 + v).collect(),
    );
    m.put(
        "vision_model.post_layernorm.bias",
        &[h],
        det_vec(h, 501, 0.03),
    );
    m.put_det_lin(
        "multi_modal_projector.linear_1",
        llm_h,
        h,
        600,
        0.07,
        Some(0.02),
    );
    m.put_det_lin(
        "multi_modal_projector.linear_2",
        llm_h,
        llm_h,
        602,
        0.07,
        Some(0.02),
    );
    m.write_to_dir(dir.path(), true);
    SyntheticCheckpoint { dir, m }
}

fn ref_forward_siglip2(m: &Bf16Map, pre: &PreprocessedImages) -> (Vec<f32>, Vec<f32>) {
    let (n, h, inter, heads, hd, llm_h) = (pre.total_patches, 64, 128, 4, 16, 80);
    let mut x = m.lin(
        &pre.patches_f32,
        "vision_model.embeddings.patch_embedding",
        true,
        n,
        pre.patch_dim,
        h,
    );
    ref_add_inplace(
        &mut x,
        &ref_pos_embed_bilinear(
            m.get("vision_model.embeddings.position_embedding.weight"),
            4,
            h,
            &pre.grid_thw,
        ),
    );
    ref_vit_blocks(
        m,
        &mut x,
        pre,
        2,
        h,
        inter,
        heads,
        hd,
        None,
        &VitRefSpec {
            block_pfx: "vision_model.encoder.layers",
            n1: "layer_norm1",
            n2: "layer_norm2",
            o_proj: "self_attn.out_proj",
            qkv: None,
            qkv_sep: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            mlp_swiglu: None,
            mlp_gelu: ["mlp.fc1", "mlp.fc2"],
            rms: false,
            norm_bias: true,
            attn_bias: true,
            eps: 1e-6,
        },
    );
    let vis = m.ln(&x, "vision_model.post_layernorm", true, n, h, 1e-6);
    let p1: Vec<f32> = m
        .lin(&vis, "multi_modal_projector.linear_1", true, n, h, llm_h)
        .into_iter()
        .map(ref_gelu)
        .collect();
    let proj = m.lin(&p1, "multi_modal_projector.linear_2", true, n, llm_h, llm_h);
    (vis, proj)
}

fn build_qwen_navit_checkpoint(llm_h: usize) -> SyntheticCheckpoint {
    let dir = tempfile::tempdir().expect("tempdir");
    let (h, inter, heads, patch, tp, merge, layers) = (64, 128, 4, 8, 2, 2, 2);
    let merged_in = h * merge * merge;
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type":"qwen2_5_vl","vision_config":{{"model_type":"qwen2_5_vl","hidden_size":{h},"intermediate_size":{inter},"depth":{layers},"num_heads":{heads},"patch_size":{patch},"temporal_patch_size":{tp},"spatial_merge_size":{merge},"in_chans":3,"hidden_act":"silu","rms_norm_eps":1e-6,"rope_theta":10000.0,"out_hidden_size":{llm_h},"min_pixels":256,"max_pixels":16384}}}}"#),
    ).expect("write config");

    let mut m = Bf16Map::new();
    m.put(
        "visual.patch_embed.proj.weight",
        &[h, 3, tp, patch, patch],
        det_vec(h * 3 * tp * patch * patch, 1001, 0.04),
    );
    for l in 0..layers {
        let (bp, s) = (format!("visual.blocks.{l}"), 1100 + l as u64 * 30);
        m.put(format!("{bp}.norm1.weight"), &[h], det_norm_w(h, s));
        m.put_det_lin(&format!("{bp}.attn.qkv"), 3 * h, h, s + 1, 0.07, Some(0.02));
        m.put_det_lin(&format!("{bp}.attn.proj"), h, h, s + 3, 0.07, Some(0.02));
        m.put(format!("{bp}.norm2.weight"), &[h], det_norm_w(h, s + 5));
        m.put_det_lin(&format!("{bp}.mlp.gate_proj"), inter, h, s + 6, 0.07, None);
        m.put_det_lin(&format!("{bp}.mlp.up_proj"), inter, h, s + 7, 0.07, None);
        m.put_det_lin(&format!("{bp}.mlp.down_proj"), h, inter, s + 8, 0.06, None);
    }
    m.put("visual.merger.ln_q.weight", &[h], det_norm_w(h, 1500));
    m.put_det_lin(
        "visual.merger.mlp.0",
        merged_in,
        merged_in,
        1501,
        0.05,
        Some(0.02),
    );
    m.put_det_lin(
        "visual.merger.mlp.2",
        llm_h,
        merged_in,
        1503,
        0.05,
        Some(0.02),
    );
    m.write_to_dir(dir.path(), true);
    SyntheticCheckpoint { dir, m }
}

fn ref_forward_qwen_navit(
    m: &Bf16Map,
    pre: &PreprocessedImages,
    llm_h: usize,
) -> (Vec<f32>, Vec<f32>) {
    let (n, h, inter, heads, hd, merge) = (pre.total_patches, 64, 128, 4, 16, 2);
    let merged_in = h * merge * merge;
    let mut x = m.lin(
        &pre.patches_f32,
        "visual.patch_embed.proj",
        false,
        n,
        pre.patch_dim,
        h,
    );
    let pos_ids = build_vit_2d_positions(&pre.grid_thw, merge).expect("navit pos");
    ref_vit_blocks(
        m,
        &mut x,
        pre,
        2,
        h,
        inter,
        heads,
        hd,
        Some((&pos_ids, MRoPeSectionSpec::vit_2d(hd, 10_000.0))),
        &VitRefSpec {
            block_pfx: "visual.blocks",
            n1: "norm1",
            n2: "norm2",
            o_proj: "attn.proj",
            qkv: Some("attn.qkv"),
            qkv_sep: ["", "", ""],
            mlp_swiglu: Some("mlp"),
            mlp_gelu: ["", ""],
            rms: true,
            norm_bias: false,
            attn_bias: true,
            eps: 1e-6,
        },
    );
    let normed = m.rms(&x, "visual.merger.ln_q", n, h, 1e-6, false);
    let merged_tokens = n / (merge * merge);
    let m1: Vec<f32> = m
        .lin(
            &normed,
            "visual.merger.mlp.0",
            true,
            merged_tokens,
            merged_in,
            merged_in,
        )
        .into_iter()
        .map(ref_gelu)
        .collect();
    let proj = m.lin(
        &m1,
        "visual.merger.mlp.2",
        true,
        merged_tokens,
        merged_in,
        llm_h,
    );
    (x, proj)
}

fn build_pixtral_checkpoint() -> SyntheticCheckpoint {
    let dir = tempfile::tempdir().expect("tempdir");
    let (h, inter, heads, patch, layers, llm_h) = (64, 128, 4, 8, 2, 80);
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type":"pixtral","hidden_size":{h},"intermediate_size":{inter},"num_hidden_layers":{layers},"num_attention_heads":{heads},"patch_size":{patch},"image_size":64,"num_channels":3,"rms_norm_eps":1e-5,"rope_theta":10000.0,"out_hidden_size":{llm_h}}}"#),
    ).expect("write config");

    let mut m = Bf16Map::new();
    m.put(
        "vision_tower.patch_conv.weight",
        &[h, 3, patch, patch],
        det_vec(h * 3 * patch * patch, 2001, 0.06),
    );
    m.put(
        "vision_tower.ln_pre.weight",
        &[h],
        det_vec(h, 2002, 0.06)
            .into_iter()
            .map(|v| 0.45 + v)
            .collect(),
    );
    for l in 0..layers {
        let (bp, s) = (
            format!("vision_tower.transformer.layers.{l}"),
            2100 + l as u64 * 20,
        );
        m.put(
            format!("{bp}.attention_norm.weight"),
            &[h],
            det_norm_w(h, s),
        );
        for (idx, name) in ["q_proj", "k_proj", "v_proj", "o_proj"].iter().enumerate() {
            m.put_det_lin(
                &format!("{bp}.attention.{name}"),
                h,
                h,
                s + 1 + idx as u64,
                0.07,
                None,
            );
        }
        m.put(format!("{bp}.ffn_norm.weight"), &[h], det_norm_w(h, s + 10));
        for (name, out_d, in_d, off, sc) in [
            ("gate_proj", inter, h, 11, 0.07),
            ("up_proj", inter, h, 12, 0.07),
            ("down_proj", h, inter, 13, 0.06),
        ] {
            m.put_det_lin(
                &format!("{bp}.feed_forward.{name}"),
                out_d,
                in_d,
                s + off,
                sc,
                None,
            );
        }
    }
    for (name, out_d, in_d, s) in [
        ("multi_modal_projector.linear_1", llm_h, h, 2500),
        ("multi_modal_projector.linear_2", llm_h, llm_h, 2501),
        ("multi_modal_projector.linear", llm_h, h, 2502),
    ] {
        m.put_det_lin(name, out_d, in_d, s, 0.07, None);
    }
    m.write_to_dir(dir.path(), true);
    SyntheticCheckpoint { dir, m }
}

fn ref_forward_pixtral(m: &Bf16Map, pre: &PreprocessedImages) -> (Vec<f32>, Vec<f32>) {
    let (n, h, inter, heads, hd, llm_h) = (pre.total_patches, 64, 128, 4, 16, 80);
    let x0 = m.lin(
        &pre.patches_f32,
        "vision_tower.patch_conv",
        false,
        n,
        pre.patch_dim,
        h,
    );
    let mut x = m.rms(&x0, "vision_tower.ln_pre", n, h, 1e-5, false);
    let pos_ids = build_vit_2d_positions(&pre.grid_thw, 1).expect("pixtral pos");
    ref_vit_blocks(
        m,
        &mut x,
        pre,
        2,
        h,
        inter,
        heads,
        hd,
        Some((&pos_ids, MRoPeSectionSpec::pixtral_2d(hd, 10_000.0))),
        &VitRefSpec {
            block_pfx: "vision_tower.transformer.layers",
            n1: "attention_norm",
            n2: "ffn_norm",
            o_proj: "attention.o_proj",
            qkv: None,
            qkv_sep: ["attention.q_proj", "attention.k_proj", "attention.v_proj"],
            mlp_swiglu: Some("feed_forward"),
            mlp_gelu: ["", ""],
            rms: true,
            norm_bias: false,
            attn_bias: false,
            eps: 1e-5,
        },
    );
    let p1: Vec<f32> = m
        .lin(&x, "multi_modal_projector.linear_1", false, n, h, llm_h)
        .into_iter()
        .map(ref_silu)
        .collect();
    let proj = m.lin(
        &p1,
        "multi_modal_projector.linear_2",
        false,
        n,
        llm_h,
        llm_h,
    );
    (x, proj)
}

fn build_tiny_qwen3_decoder_checkpoint(hidden: usize) -> TempDir {
    let dir = tempfile::tempdir().expect("decoder tempdir");
    let (vocab, inter, heads, kv_heads, head_dim) = (64, 128, 4, 2, 16);
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type":"qwen3","vocab_size":{vocab},"hidden_size":{hidden},"intermediate_size":{inter},"num_hidden_layers":1,"num_attention_heads":{heads},"num_key_value_heads":{kv_heads},"head_dim":{head_dim},"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true,"eos_token_id":2}}"#),
    ).expect("write decoder config");

    let mut m = Bf16Map::new();
    let lp = "model.layers.0";
    m.put(
        "model.embed_tokens.weight",
        &[vocab, hidden],
        det_vec(vocab * hidden, 3001, 0.05),
    );
    for (name, len, seed) in [
        (format!("{lp}.input_layernorm.weight"), hidden, 3002),
        (format!("{lp}.self_attn.q_norm.weight"), head_dim, 3007),
        (format!("{lp}.self_attn.k_norm.weight"), head_dim, 3008),
        (
            format!("{lp}.post_attention_layernorm.weight"),
            hidden,
            3009,
        ),
        ("model.norm.weight".to_owned(), hidden, 3013),
    ] {
        m.put(name, &[len], det_norm_w(len, seed));
    }
    for (name, out_d, in_d, seed) in [
        ("self_attn.q_proj", heads * head_dim, hidden, 3003),
        ("self_attn.k_proj", kv_heads * head_dim, hidden, 3004),
        ("self_attn.v_proj", kv_heads * head_dim, hidden, 3005),
        ("self_attn.o_proj", hidden, heads * head_dim, 3006),
        ("mlp.gate_proj", inter, hidden, 3010),
        ("mlp.up_proj", inter, hidden, 3011),
        ("mlp.down_proj", hidden, inter, 3012),
    ] {
        m.put_det_lin(&format!("{lp}.{name}"), out_d, in_d, seed, 0.06, None);
    }
    m.write_to_dir(dir.path(), true);
    dir
}

#[test]
fn test_should_parse_hf_vision_config_matrix() {
    let siglip = VisionTowerConfig::from_hf_config_json(
        r#"{"model_type":"siglip_vision_model","hidden_size":1152,"intermediate_size":4304,"num_hidden_layers":27,"num_attention_heads":16,"patch_size":14,"image_size":384,"layer_norm_eps":1e-6}"#,
    ).expect("siglip2 config");
    assert_eq!(
        (
            siglip.architecture,
            siglip.head_dim,
            siglip.norm,
            siglip.mlp
        ),
        (
            VisionArchitecture::Siglip2,
            72,
            VisionNormKind::LayerNorm { eps: 1e-6 },
            VisionMlpKind::Gelu
        )
    );
    assert_eq!(
        (
            siglip.rope_theta,
            siglip.num_position_embeddings,
            siglip.use_post_norm
        ),
        (None, Some(27 * 27), true)
    );

    let gemma4_vlm = VisionTowerConfig::from_hf_config_json(
        r#"{"model_type":"gemma4","text_config":{"hidden_size":2560},"vision_config":{"model_type":"siglip_vision_model","hidden_size":1152,"intermediate_size":4304,"num_hidden_layers":27,"num_attention_heads":16,"patch_size":14,"image_size":384}}"#,
    ).expect("nested gemma4 vision_config");
    assert_eq!(
        (gemma4_vlm.architecture, gemma4_vlm.out_hidden_size),
        (VisionArchitecture::Siglip2, Some(2560))
    );

    let q25 = VisionTowerConfig::from_hf_config_json(
        r#"{"model_type":"qwen2_5_vl","vision_config":{"depth":32,"hidden_size":1280,"intermediate_size":3420,"num_heads":16,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,"out_hidden_size":3584,"hidden_act":"silu"}}"#,
    ).expect("qwen2_5_vl config");
    assert_eq!(
        (
            q25.architecture,
            q25.head_dim,
            q25.mlp,
            q25.norm.is_rmsnorm()
        ),
        (
            VisionArchitecture::QwenNaViT,
            80,
            VisionMlpKind::SwiGlu,
            true
        )
    );
    assert_eq!(
        (
            q25.spatial_merge_size,
            q25.temporal_patch_size,
            q25.out_hidden_size
        ),
        (2, 2, Some(3584))
    );
    assert_eq!(
        q25.projector_kind,
        Some(VisionProjectorKind::SpatialMergeMlp {
            spatial_merge_size: 2,
            activation: VisionProjectorActivation::Gelu
        })
    );

    let q3 = VisionTowerConfig::from_hf_config_json(
        r#"{"model_type":"qwen3_vl","vision_config":{"depth":27,"hidden_size":1152,"intermediate_size":4304,"num_heads":16,"patch_size":16,"temporal_patch_size":2,"spatial_merge_size":2,"num_position_embeddings":2304,"out_hidden_size":4096,"hidden_act":"gelu_pytorch_tanh"}}"#,
    ).expect("qwen3_vl config");
    assert_eq!(
        (
            q3.architecture,
            q3.head_dim,
            q3.mlp,
            q3.norm.is_rmsnorm(),
            q3.num_position_embeddings
        ),
        (
            VisionArchitecture::QwenNaViT,
            72,
            VisionMlpKind::Gelu,
            false,
            Some(2304)
        )
    );

    let pix = VisionTowerConfig::from_hf_config_json(
        r#"{"model_type":"mistral3","text_config":{"hidden_size":5120},"vision_config":{"model_type":"pixtral","hidden_size":1024,"intermediate_size":4096,"num_hidden_layers":24,"num_attention_heads":16,"patch_size":16,"image_size":1024,"rope_theta":10000.0,"rms_norm_eps":1e-5}}"#,
    ).expect("pixtral config");
    assert_eq!(
        (
            pix.architecture,
            pix.head_dim,
            pix.norm,
            pix.mlp,
            pix.out_hidden_size
        ),
        (
            VisionArchitecture::PixtralVit,
            64,
            VisionNormKind::RmsNorm { eps: 1e-5 },
            VisionMlpKind::SwiGlu,
            Some(5120)
        )
    );

    assert!(VisionTowerConfig::from_hf_config_json(r#"{"model_type":"unknown_vit"}"#).is_err());
}

#[test]
fn test_should_enforce_image_preprocessor_invariants() {
    let (h, w) = smart_resize(100, 200, 28, 28 * 28 * 4, 28 * 28 * 100).expect("smart_resize");
    assert_eq!((h % 28, w % 28), (0, 0));
    assert!(h * w >= 28 * 28 * 4 && h * w <= 28 * 28 * 100 && w > h);
    assert!(smart_resize(10, 5000, 28, 28 * 28, 28 * 28 * 1000).is_err());

    let pre = ImagePreprocessor::new(ImagePreprocessorConfig {
        patch_size: 8,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
        resize_mode: ResizeMode::SmartDynamic {
            min_pixels: 256,
            max_pixels: 16384,
        },
        filter: ResizeFilter::Bicubic,
        block_major_patches: true,
    })
    .expect("preprocessor");

    let (img1_rgb, img2_rgb) = (det_rgb(32, 32, 1), det_rgb(48, 32, 2));
    let packed = pre
        .preprocess(&[
            RawImage::new(&img1_rgb, 32, 32).expect("img1"),
            RawImage::new(&img2_rgb, 48, 32).expect("img2"),
        ])
        .expect("preprocess");
    assert_eq!(packed.grid_thw, vec![[1, 4, 4], [1, 4, 6]]);
    assert_eq!(packed.cu_seqlens, vec![0, 16, 40]);
    assert_eq!(
        (
            packed.total_patches,
            packed.total_merged_tokens(),
            packed.patch_dim,
            packed.patches_f32.len()
        ),
        (40, 10, 3 * 2 * 8 * 8, 40 * 3 * 2 * 8 * 8)
    );

    let white = vec![255_u8; 16 * 16 * 3];
    let nchw = pre
        .preprocess_nchw(RawImage::new(&white, 16, 16).expect("white"))
        .expect("white nchw");
    assert!(nchw.nchw_f32.iter().all(|&v| (v - 1.0).abs() < 1e-5));
}

fn assert_parity(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    let diff = max_abs_diff(got, expected);
    assert!(diff < tol, "{label} parity failed: diff={diff} >= {tol}");
}

fn load_tower_and_proj<B: Backend>(
    dev: &Arc<B>,
    lib: Option<&B::Library>,
    dir: &std::path::Path,
    kind: VisionProjectorKind,
    norm: VisionNormKind,
    in_h: usize,
    out_h: usize,
) -> (VisionTower<B>, VisionProjector<B>) {
    let tower =
        VisionTower::load_from_dir_with_library(Arc::clone(dev), lib, dir, LoadTimeQuantBits::None)
            .expect("load tower");
    let proj = VisionProjector::load_from_dir_with_library(
        Arc::clone(dev),
        lib,
        dir,
        kind,
        norm,
        in_h,
        out_h,
        LoadTimeQuantBits::None,
    )
    .expect("load projector");
    (tower, proj)
}

fn pack_imgs(pre: &ImagePreprocessor, imgs: &[(&[u8], usize, usize)]) -> PreprocessedImages {
    let raw: Vec<RawImage<'_>> = imgs
        .iter()
        .map(|&(rgb, w, h)| RawImage::new(rgb, w, h).expect("raw img"))
        .collect();
    pre.preprocess(&raw).expect("preprocess")
}

fn assert_varlen_isolated<B: Backend>(
    dev: &B,
    tower: &VisionTower<B>,
    pre: &ImagePreprocessor,
    img1: &[u8],
    (w1, h1): (usize, usize),
    (w2, h2): (usize, usize),
    alt_seed: u64,
    vis_got: &[f32],
    prefix_elems: usize,
) {
    let img2_alt = det_rgb(w2, h2, alt_seed);
    let packed_alt = pack_imgs(pre, &[(img1, w1, h1), (&img2_alt, w2, h2)]);
    let vis_alt = tower
        .encode_images(&packed_alt)
        .expect("encode alt")
        .to_vec_f32(dev)
        .expect("read alt");
    assert_eq!(&vis_got[0..prefix_elems], &vis_alt[0..prefix_elems]);
}

fn verify_vision_towers_and_vlm<B: Backend>(dev: Arc<B>, lib: Option<&B::Library>) {
    // --- A. SigLIP2 ---
    {
        let ckpt = build_siglip2_checkpoint();
        let (tower, proj) = load_tower_and_proj(
            &dev,
            lib,
            ckpt.dir.path(),
            VisionProjectorKind::Mlp2Layer {
                activation: VisionProjectorActivation::Gelu,
            },
            VisionNormKind::LayerNorm { eps: 1e-6 },
            64,
            80,
        );
        assert!(matches!(tower, VisionTower::Siglip2(_)));

        let pre_native = ImagePreprocessor::from_vision_config(tower.config()).expect("pre");
        let rgb32 = det_rgb(32, 32, 42);
        let packed32 = pack_imgs(&pre_native, &[(&rgb32, 32, 32)]);
        let emb = tower
            .encode_images(&packed32)
            .expect("siglip2 encode 32x32");
        let projected = proj.project(&emb).expect("siglip2 project");
        let (ref_vis, ref_proj) = ref_forward_siglip2(&ckpt.m, &packed32);
        assert_parity(
            "SigLIP2 native 32x32 vision",
            &emb.to_vec_f32(dev.as_ref()).expect("vis"),
            &ref_vis,
            1.5e-2,
        );
        assert_parity(
            "SigLIP2 projector",
            &projected.to_vec_f32(dev.as_ref()).expect("proj"),
            &ref_proj,
            1.5e-2,
        );

        let pre_dyn = ImagePreprocessor::new(ImagePreprocessorConfig {
            patch_size: 8,
            temporal_patch_size: 1,
            spatial_merge_size: 1,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            resize_mode: ResizeMode::Fixed {
                height: 48,
                width: 32,
            },
            filter: ResizeFilter::Bilinear,
            block_major_patches: false,
        })
        .expect("pre_dyn");
        let rgb48 = det_rgb(32, 48, 43);
        let packed48 = pack_imgs(&pre_dyn, &[(&rgb48, 32, 48)]);
        let emb48 = tower
            .encode_images(&packed48)
            .expect("siglip2 encode 48x32");
        let (ref_vis48, _) = ref_forward_siglip2(&ckpt.m, &packed48);
        assert_parity(
            "SigLIP2 bilinear pos_embed",
            &emb48.to_vec_f32(dev.as_ref()).expect("48"),
            &ref_vis48,
            1.5e-2,
        );
    }

    // --- B. Qwen-NaViT + D. BlueprintVlmModel<B> ---
    {
        let llm_h = 64;
        let ckpt = build_qwen_navit_checkpoint(llm_h);
        let (tower, proj) = load_tower_and_proj(
            &dev,
            lib,
            ckpt.dir.path(),
            VisionProjectorKind::SpatialMergeMlp {
                spatial_merge_size: 2,
                activation: VisionProjectorActivation::Gelu,
            },
            VisionNormKind::RmsNorm { eps: 1e-6 },
            64,
            llm_h,
        );
        assert!(matches!(tower, VisionTower::QwenNaViT(_)));

        let pre = ImagePreprocessor::from_vision_config(tower.config()).expect("navit pre");
        let (img1, img2) = (det_rgb(32, 32, 101), det_rgb(48, 32, 102));
        let packed = pack_imgs(&pre, &[(&img1, 32, 32), (&img2, 48, 32)]);
        assert_eq!(
            (packed.grid_thw.as_slice(), packed.cu_seqlens.as_slice()),
            ([[1, 4, 4], [1, 4, 6]].as_slice(), [0, 16, 40].as_slice())
        );

        let emb = tower.encode_images(&packed).expect("navit encode");
        assert_eq!(emb.num_tokens, 40);
        let merged = proj.project(&emb).expect("navit spatial merge project");
        assert_eq!((merged.num_tokens, merged.hidden_size), (10, llm_h));
        assert_eq!(
            (merged.grid_thw.as_slice(), merged.cu_seqlens.as_slice()),
            ([[1, 2, 2], [1, 2, 3]].as_slice(), [0, 4, 10].as_slice())
        );

        let (ref_vis, ref_proj) = ref_forward_qwen_navit(&ckpt.m, &packed, llm_h);
        let vis_got = emb.to_vec_f32(dev.as_ref()).expect("read navit vis");
        let proj_got = merged.to_vec_f32(dev.as_ref()).expect("read navit proj");
        assert_parity("Qwen-NaViT vision", &vis_got, &ref_vis, 1.5e-2);
        assert_parity("Qwen-NaViT SpatialMergeMlp", &proj_got, &ref_proj, 1.5e-2);
        assert_varlen_isolated(
            dev.as_ref(),
            &tower,
            &pre,
            &img1,
            (32, 32),
            (48, 32),
            999,
            &vis_got,
            16 * 64,
        );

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
        let image_tok = 60_u32;
        let vlm = BlueprintVlmModel::new(
            tower,
            proj,
            decoder,
            MRoPeSectionSpec::qwen3_vl_3d([3, 3, 2], 1_000_000.0),
            image_tok,
        )
        .expect("assemble VLM");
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
            .expect("prepare");
        assert_eq!(
            (
                prepared.text_token_count,
                prepared.visual_token_count,
                prepared.spans.len(),
                prepared.mrope_positions.rope_delta
            ),
            (5, 10, 2, -5)
        );
        for (idx, exp) in [
            (0, [0, 0, 0]),
            (2, [2, 2, 2]),
            (5, [2, 3, 3]),
            (6, [4, 4, 4]),
            (7, [5, 5, 5]),
            (12, [5, 6, 7]),
            (14, [9, 9, 9]),
        ] {
            assert_eq!(prepared.mrope_positions.at(idx), Some(exp));
        }
        let merged_seq = prepared
            .merge_into_text_embeddings(dev.as_ref(), &vec![0.25_f32; prompt.len() * llm_h])
            .expect("merge");
        assert_eq!(&merged_seq[0..llm_h], &vec![0.25_f32; llm_h]);
        assert_eq!(&merged_seq[2 * llm_h..6 * llm_h], &proj_got[0..4 * llm_h]);
        assert_eq!(
            &merged_seq[7 * llm_h..13 * llm_h],
            &proj_got[4 * llm_h..10 * llm_h]
        );

        let mut sess = vlm
            .new_text_session(32, SamplerConfig::default())
            .expect("new_text_session");
        let logits = sess.prefill_logits(&[1, 5, 7, 9]).expect("prefill_logits");
        assert_eq!(logits.len(), 64);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    // --- C. Pixtral-ViT ---
    {
        let ckpt = build_pixtral_checkpoint();
        let (tower, proj) = load_tower_and_proj(
            &dev,
            lib,
            ckpt.dir.path(),
            VisionProjectorKind::Mlp2Layer {
                activation: VisionProjectorActivation::Silu,
            },
            VisionNormKind::RmsNorm { eps: 1e-5 },
            64,
            80,
        );
        assert!(matches!(tower, VisionTower::PixtralVit(_)));

        let pre = ImagePreprocessor::from_vision_config(tower.config()).expect("pixtral pre");
        let (img1, img2) = (det_rgb(32, 24, 201), det_rgb(32, 32, 202));
        let packed = pack_imgs(&pre, &[(&img1, 32, 24), (&img2, 32, 32)]);
        assert_eq!(
            (packed.grid_thw.as_slice(), packed.cu_seqlens.as_slice()),
            ([[1, 3, 4], [1, 4, 4]].as_slice(), [0, 12, 28].as_slice())
        );

        let emb = tower.encode_images(&packed).expect("pixtral encode");
        let projected = proj.project(&emb).expect("pixtral project");
        let (ref_vis, ref_proj) = ref_forward_pixtral(&ckpt.m, &packed);
        let vis_got = emb.to_vec_f32(dev.as_ref()).expect("read pixtral vis");
        assert_parity("Pixtral-ViT vision", &vis_got, &ref_vis, 1.5e-2);
        assert_parity(
            "Pixtral-ViT Mlp2Layer(Silu)",
            &projected.to_vec_f32(dev.as_ref()).expect("proj"),
            &ref_proj,
            1.5e-2,
        );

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
        let ref_lin = ckpt
            .m
            .lin(&ref_vis, "multi_modal_projector.linear", false, 28, 64, 80);
        assert_parity(
            "Pixtral-ViT Linear projector",
            &lin_out.to_vec_f32(dev.as_ref()).expect("lin"),
            &ref_lin,
            1.5e-2,
        );
        assert_varlen_isolated(
            dev.as_ref(),
            &tower,
            &pre,
            &img1,
            (32, 24),
            (32, 32),
            888,
            &vis_got,
            12 * 64,
        );
    }
}

#[test]
fn test_should_match_fp32_reference_for_all_vision_towers_on_cpu() {
    verify_vision_towers_and_vlm(Arc::new(tensa_cpu::CpuContext::new()), None);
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
