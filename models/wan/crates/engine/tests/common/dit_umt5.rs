//! Synthetic Wan DiT and UMT5-XXL checkpoint and WordLevel tokenizer builders.

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use tensa_wan::core::{WanDitConfig, WanUmt5Config, WanVariant};

use super::{
    TestResult,
    ckpt::{OwnedTensor, add_linear, bf16_t, det_ones, det_vec, f32_t, write_st_map},
};

pub fn tiny_dit_cfg(
    variant: WanVariant,
    dim: usize,
    num_layers: usize,
    in_dim: usize,
    out_dim: usize,
    text_len: usize,
) -> WanDitConfig {
    WanDitConfig {
        variant,
        dim,
        ffn_dim: dim * 2,
        num_heads: 2,
        head_dim: dim / 2,
        num_layers,
        in_dim,
        out_dim,
        freq_dim: dim / 2,
        text_dim: dim / 2,
        text_len,
        patch_size: [1, 2, 2],
        eps: 1e-6,
        rope_theta: 10_000.0,
        boundary_ratio: variant.default_boundary_ratio(),
    }
}

pub fn build_dit_tensors(
    cfg: &WanDitConfig,
    seed_offset: u64,
    use_fp8: bool,
) -> BTreeMap<String, OwnedTensor> {
    let d = cfg.dim;
    let ffn_d = cfg.ffn_dim;
    let patch_in = cfg.in_dim * cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2];
    let patch_out = cfg.out_dim * cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2];
    let mut t = BTreeMap::new();

    t.insert(
        "patch_embedding.weight".to_owned(),
        bf16_t(
            vec![
                d,
                cfg.in_dim,
                cfg.patch_size[0],
                cfg.patch_size[1],
                cfg.patch_size[2],
            ],
            &det_vec(1 + seed_offset, d * patch_in, 0.08),
        ),
    );
    t.insert(
        "patch_embedding.bias".to_owned(),
        bf16_t(vec![d], &det_vec(2 + seed_offset, d, 0.02)),
    );
    for (name, out_f, in_f, s_w, sc_w, s_b, sc_b) in [
        (
            "time_embedding.0",
            d,
            cfg.freq_dim,
            3u64,
            0.08_f32,
            4u64,
            0.02_f32,
        ),
        ("time_embedding.2", d, d, 5, 0.08, 6, 0.02),
        ("time_projection.1", 6 * d, d, 7, 0.05, 8, 0.01),
        ("text_embedding.0", d, cfg.text_dim, 9, 0.08, 10, 0.01),
        ("text_embedding.2", d, d, 11, 0.08, 12, 0.01),
    ] {
        add_linear(
            &mut t,
            name,
            out_f,
            in_f,
            &det_vec(s_w + seed_offset, out_f * in_f, sc_w),
            Some(&det_vec(s_b + seed_offset, out_f, sc_b)),
            use_fp8,
        );
    }

    for layer in 0..cfg.num_layers {
        let ls = seed_offset + (layer as u64) * 100;
        let p = format!("blocks.{layer}");
        t.insert(
            format!("{p}.modulation"),
            f32_t(vec![1, 6, d], &det_vec(13 + ls, 6 * d, 0.05)),
        );
        for (idx, name) in [
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.o",
            "cross_attn.q",
            "cross_attn.k",
            "cross_attn.v",
            "cross_attn.o",
        ]
        .iter()
        .enumerate()
        {
            let s = 20 + ls + (idx as u64) * 2;
            add_linear(
                &mut t,
                &format!("{p}.{name}"),
                d,
                d,
                &det_vec(s, d * d, 0.08),
                Some(&det_vec(s + 1, d, 0.02)),
                use_fp8,
            );
        }
        for (idx, name) in [
            "self_attn.norm_q.weight",
            "self_attn.norm_k.weight",
            "cross_attn.norm_q.weight",
            "cross_attn.norm_k.weight",
            "norm3.weight",
        ]
        .iter()
        .enumerate()
        {
            t.insert(
                format!("{p}.{name}"),
                bf16_t(vec![d], &det_ones(40 + ls + idx as u64, d, 0.1)),
            );
        }
        t.insert(
            format!("{p}.norm3.bias"),
            bf16_t(vec![d], &det_vec(46 + ls, d, 0.02)),
        );
        add_linear(
            &mut t,
            &format!("{p}.ffn.0"),
            ffn_d,
            d,
            &det_vec(50 + ls, ffn_d * d, 0.08),
            Some(&det_vec(51 + ls, ffn_d, 0.02)),
            use_fp8,
        );
        add_linear(
            &mut t,
            &format!("{p}.ffn.2"),
            d,
            ffn_d,
            &det_vec(52 + ls, d * ffn_d, 0.08),
            Some(&det_vec(53 + ls, d, 0.02)),
            use_fp8,
        );
    }

    t.insert(
        "head.modulation".to_owned(),
        f32_t(vec![1, 2, d], &det_vec(900 + seed_offset, 2 * d, 0.05)),
    );
    add_linear(
        &mut t,
        "head.head",
        patch_out,
        d,
        &det_vec(901 + seed_offset, patch_out * d, 0.08),
        Some(&det_vec(902 + seed_offset, patch_out, 0.02)),
        use_fp8,
    );
    t
}

pub fn write_dit_ckpt(
    path: &Path,
    cfg: &WanDitConfig,
    seed_offset: u64,
    use_fp8: bool,
) -> TestResult {
    write_st_map(path, &build_dit_tensors(cfg, seed_offset, use_fp8))
}

pub fn tiny_umt5_cfg(
    vocab_size: usize,
    d_model: usize,
    num_layers: usize,
    max_seq_len: usize,
) -> WanUmt5Config {
    WanUmt5Config {
        vocab_size,
        d_model,
        d_ff: d_model * 2,
        num_heads: 2,
        d_kv: d_model / 2,
        num_layers,
        relative_attention_num_buckets: 32,
        relative_attention_max_distance: 128,
        layer_norm_epsilon: 1e-6,
        max_seq_len,
        eos_token_id: 1,
        pad_token_id: 0,
    }
}

pub fn build_umt5_tensors(
    cfg: &WanUmt5Config,
    embed_key: &str,
    embed_f32: bool,
    use_fp8: bool,
    seed_base: u64,
) -> BTreeMap<String, OwnedTensor> {
    let (d, dff) = (cfg.d_model, cfg.d_ff);
    let mut t = BTreeMap::new();
    let emb_vals = det_vec(seed_base, cfg.vocab_size * d, 0.5);
    t.insert(
        embed_key.to_owned(),
        if embed_f32 {
            f32_t(vec![cfg.vocab_size, d], &emb_vals)
        } else {
            bf16_t(vec![cfg.vocab_size, d], &emb_vals)
        },
    );
    let ones = vec![1.0_f32; d];
    for layer in 0..cfg.num_layers {
        let ls = seed_base + 100 + (layer as u64) * 50;
        let p = format!("encoder.block.{layer}");
        t.insert(
            format!("{p}.layer.0.layer_norm.weight"),
            bf16_t(vec![d], &ones),
        );
        for (idx, sub) in ["q", "k", "v", "o"].iter().enumerate() {
            add_linear(
                &mut t,
                &format!("{p}.layer.0.SelfAttention.{sub}"),
                d,
                d,
                &det_vec(ls + idx as u64, d * d, 0.08),
                None,
                use_fp8,
            );
        }
        t.insert(
            format!("{p}.layer.0.SelfAttention.relative_attention_bias.weight"),
            bf16_t(
                vec![cfg.relative_attention_num_buckets, cfg.num_heads],
                &det_vec(
                    ls + 10,
                    cfg.relative_attention_num_buckets * cfg.num_heads,
                    0.15,
                ),
            ),
        );
        t.insert(
            format!("{p}.layer.1.layer_norm.weight"),
            bf16_t(vec![d], &ones),
        );
        for (idx, (sub, out_f, in_f)) in [("wi_0", dff, d), ("wi_1", dff, d), ("wo", d, dff)]
            .iter()
            .enumerate()
        {
            add_linear(
                &mut t,
                &format!("{p}.layer.1.DenseReluDense.{sub}"),
                *out_f,
                *in_f,
                &det_vec(ls + 20 + idx as u64, out_f * in_f, 0.08),
                None,
                use_fp8,
            );
        }
    }
    t.insert(
        "encoder.final_layer_norm.weight".to_owned(),
        bf16_t(vec![d], &ones),
    );
    t
}

/// Writes a minimal HuggingFace WordLevel `tokenizer.json` with `<pad>:0`, `</s>:1`, and
/// `extra_vocab` assigned sequential IDs starting from `2`.
pub fn write_wordlevel_tokenizer(path: &Path, extra_vocab: &[&str]) -> TestResult {
    let mut vocab = serde_json::Map::with_capacity(extra_vocab.len() + 2);
    vocab.insert("<pad>".to_owned(), serde_json::json!(0));
    vocab.insert("</s>".to_owned(), serde_json::json!(1));
    for (idx, word) in extra_vocab.iter().enumerate() {
        vocab.insert((*word).to_owned(), serde_json::json!(idx + 2));
    }
    let doc = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<pad>"
        }
    });
    std::fs::write(path, doc.to_string())?;
    Ok(())
}
