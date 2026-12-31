//! Shared DRY synthetic model, dataset, and numerical-parity helpers for `tensa-lm-train`
//! integration and E2E tests.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use std::{collections::BTreeMap, sync::Arc};

use half::bf16;
use tensa_lm_train::{
    CausalExample, CausalLmConfig, CausalLmFamily, FullWeightSnapshot, SplitMix64,
    model::{CausalDecoderLayer, CausalLmModel, LinearWeight},
    template::ChatTemplate,
};
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

/// Builds a compact, deterministic Qwen3-style [`CausalLmConfig`] for fast E2E tests.
#[must_use]
pub fn synthetic_lm_cfg(
    num_layers: usize,
    n_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
) -> CausalLmConfig {
    CausalLmConfig {
        model_type: "qwen3".to_owned(),
        family: CausalLmFamily::Qwen3,
        hidden_size: n_heads * head_dim,
        intermediate_size: n_heads * head_dim * 2,
        num_hidden_layers: num_layers,
        num_attention_heads: n_heads,
        num_key_value_heads: kv_heads,
        head_dim,
        vocab_size,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 512,
        tie_word_embeddings: false,
        attention_bias: false,
        has_qk_norm: false,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    }
}

/// Constructs a deterministic BF16 [`CausalLmModel`] on `dev` without loading external files.
#[must_use]
pub fn build_synthetic_lm<B: TrainBackend>(
    dev: Arc<B>,
    cfg: CausalLmConfig,
    seed: u64,
) -> CausalLmModel<B> {
    let ops = dev.load_train_ops().expect("load_train_ops");
    let mut rng = SplitMix64::new(seed);
    let mk_bf16 = |n: usize, scale: f64, r: &mut SplitMix64| {
        let vals: Vec<bf16> = (0..n)
            .map(|_| bf16::from_f32(((r.next_f64() * 2.0 - 1.0) * scale) as f32))
            .collect();
        dev.device_buffer_from_slice(&vals).expect("bf16 buf")
    };
    let mk_ones = |n: usize| {
        let vals = vec![bf16::from_f32(1.0); n];
        dev.device_buffer_from_slice(&vals).expect("ones buf")
    };
    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let inter = cfg.intermediate_size;
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for _ in 0..cfg.num_hidden_layers {
        layers.push(CausalDecoderLayer {
            input_layernorm: mk_ones(d),
            q_proj: LinearWeight::Bf16(mk_bf16(q_dim * d, 0.12, &mut rng)),
            q_bias: None,
            q_norm: None,
            k_proj: LinearWeight::Bf16(mk_bf16(kv_dim * d, 0.12, &mut rng)),
            k_bias: None,
            k_norm: None,
            v_proj: LinearWeight::Bf16(mk_bf16(kv_dim * d, 0.12, &mut rng)),
            v_bias: None,
            o_proj: LinearWeight::Bf16(mk_bf16(d * q_dim, 0.12, &mut rng)),
            post_attention_subnorm: None,
            post_attention_layernorm: mk_ones(d),
            gate_proj: LinearWeight::Bf16(mk_bf16(inter * d, 0.12, &mut rng)),
            up_proj: LinearWeight::Bf16(mk_bf16(inter * d, 0.12, &mut rng)),
            down_proj: LinearWeight::Bf16(mk_bf16(d * inter, 0.12, &mut rng)),
            post_feedforward_layernorm: None,
        });
    }
    let is_cuda = dev.caps().kind == tensa_core::DeviceKind::Cuda;
    CausalLmModel {
        dev: Arc::clone(&dev),
        ops,
        is_cuda,
        dummy_bias: dev
            .device_buffer_from_slice(&[bf16::ZERO; 4])
            .expect("dummy"),
        embed_tokens: mk_bf16(cfg.vocab_size * d, 0.15, &mut rng),
        layers,
        final_norm: mk_ones(d),
        lm_head: Some(mk_bf16(cfg.vocab_size * d, 0.15, &mut rng)),
        config: cfg,
        tokenizer: Tokenizer::new(WordLevel::default()),
        chat_template: ChatTemplate::fallback_chatml(),
        source_dir: None,
    }
}

/// Generates a deterministic [`CausalExample`] of length `len` with `prompt_mask` ignored prefix
/// positions and valid target tokens in `[3, vocab_size - 2)`.
#[must_use]
pub fn make_causal_example(
    len: usize,
    vocab_size: usize,
    seed: u64,
    prompt_mask: usize,
) -> CausalExample {
    let mut rng = SplitMix64::new(seed);
    let span = (vocab_size.saturating_sub(5)).max(2) as u64;
    let input_ids: Vec<u32> = (0..len)
        .map(|_| 3 + (rng.next_u64() % span) as u32)
        .collect();
    let mut targets = Vec::with_capacity(len);
    for i in 0..len {
        if i < prompt_mask || i + 1 >= len {
            targets.push(CCE_IGNORE_INDEX);
        } else {
            targets.push(3 + (rng.next_u64() % span) as u32);
        }
    }
    CausalExample { input_ids, targets }
}

/// Maximum absolute difference between two equal-length `f32` slices (panics on non-finite).
#[must_use]
pub fn max_slice_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    let mut max_d = 0.0_f32;
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value: {x}, {y}");
        max_d = max_d.max((x - y).abs());
    }
    max_d
}

/// Maximum absolute difference across two gradient maps keyed by parameter name.
#[must_use]
pub fn max_grad_map_diff(a: &BTreeMap<String, Vec<f32>>, b: &BTreeMap<String, Vec<f32>>) -> f32 {
    assert_eq!(a.len(), b.len(), "grad map key count mismatch");
    let mut max_d = 0.0_f32;
    for (k, va) in a {
        let vb = b.get(k).expect("missing grad key");
        max_d = max_d.max(max_slice_diff(va, vb));
    }
    max_d
}

/// Generates 5 fixed-bucket (`bucket_tokens = 64`, `active_tokens = 40`) packed batches with
/// varying per-document segment layouts for whole-step CUDA Graph tests.
#[must_use]
pub fn make_varlen_step_batches(vocab_size: usize) -> Vec<Vec<CausalExample>> {
    vec![
        vec![
            make_causal_example(16, vocab_size, 11, 3),
            make_causal_example(24, vocab_size, 12, 4),
        ],
        vec![
            make_causal_example(12, vocab_size, 13, 2),
            make_causal_example(28, vocab_size, 14, 5),
        ],
        vec![
            make_causal_example(20, vocab_size, 15, 3),
            make_causal_example(20, vocab_size, 16, 3),
        ],
        vec![
            make_causal_example(14, vocab_size, 17, 2),
            make_causal_example(26, vocab_size, 18, 4),
        ],
        vec![
            make_causal_example(18, vocab_size, 19, 3),
            make_causal_example(22, vocab_size, 20, 3),
        ],
    ]
}

/// Maximum absolute parameter difference across two [`FullWeightSnapshot`]s (panics on missing
/// keys, shape mismatch, or non-finite values).
#[must_use]
pub fn max_full_weight_snapshot_diff(a: &FullWeightSnapshot, b: &FullWeightSnapshot) -> f32 {
    assert_eq!(
        a.weights.len(),
        b.weights.len(),
        "snapshot key count mismatch"
    );
    let mut max_d = 0.0_f32;
    for (k, (sa, va)) in &a.weights {
        let (sb, vb) = b.weights.get(k).expect("missing snapshot param key");
        assert_eq!(sa, sb, "snapshot shape mismatch for {k}");
        max_d = max_d.max(max_slice_diff(va, vb));
    }
    max_d
}

/// Cosine similarity between two equal-length `f32` vectors.
#[must_use]
pub fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "cosine_sim length mismatch");
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na <= 1e-24 || nb <= 1e-24 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}
