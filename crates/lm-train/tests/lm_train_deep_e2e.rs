//! Strictly orthogonal deep mathematical, fault-tolerance, and invariant E2E test suite
//! for `tensa-lm-train` (LM-Train half of Domain D23 of `clade:VP-50`).
//!
//! Strictly orthogonal to `lm_train_recipes_e2e.rs`:
//! 1. Exact mathematical equivalence of gradient accumulation (`micro_batch=1 x accum_steps=4` vs
//!    `full_batch=4`) across Full SFT, LoRA SFT, DPO, and heterogeneous sequence lengths.
//! 2. Multi-stage checkpoint fault-tolerance & continuity: truncated safetensors, 1-byte bitflip
//!    BLAKE3 mismatch, corrupt/missing metadata JSON & unsupported schema, rank/8-bit config
//!    mismatch, missing tensor past BLAKE3 check, and 3-cycle save -> resume -> train exact
//!    trajectory equivalence for both FP32 AdamW and 8-bit AdamW.
//! 3. Causal attention leakage & label masking invariants: zero future-token leakage in Full & LoRA
//!    models, prompt masking isolation, all-masked (`-100`) batch safety, and packed varlen
//!    cross-sequence isolation.
//! 4. LoRA structural invariants: zero-B initial identity & `alpha <= 0` validation, rank sweep (`r
//!    = 2, 4, 8`), module target selection (`q_proj,v_proj` vs `attention` vs `mlp` vs `all`),
//!    `layer_range` scoping, snapshot/restore + disk `merge_peft_to_safetensors` reload parity.
//! 5. Preference alignment sensitivities: DPO `beta` scaling, SimPO `gamma` target margin
//!    monotonicity, ORPO `lambda = 0` exact SFT reduction, and empty DPO batch rejection.
//! 6. Tokenizer cache multi-axis invalidation (content/size/max_seq_len/system_prompt/tokenizer),
//!    chat template edge cases (empty system, 6-turn alternating, CJK/emoji, tool role, zero
//!    assistant rejection), `plan` VRAM monotonicity across all 5 axes + Router/Cartridge/quant
//!    ordering, and OOM backoff exhaustion / atomic dir overwrite cleanliness.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::{collections::BTreeMap, fs, sync::Arc};

use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tensa_autograd::Variable;
use tensa_core::{Backend, QuantWeight};
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    BaseQuantMode, CausalDecoderLayer, CausalExample, CausalFullConfig, CausalFullTrainer,
    CausalLmConfig, CausalLmFamily, CausalLmModel, CausalLoraConfig, CausalLoraTrainer,
    ChatMessage, ChatTemplate, DpoExample, LinearWeight, LoraTarget, SplitMix64, TrainPlanMode,
    TrainPlanRequest, TrainingResumeMeta, compute_dpo_token_coeffs, dpo_step_batch,
    estimate_training_plan, load_or_build_tokenized_dataset, merge_peft_to_safetensors, orpo_loss,
    run_with_oom_backoff, simpo_loss, write_atomic_dir,
};
use tensa_nn::Parameter;
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};
use tensa_tensor::{Device, Tensor};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};

// ================================================================================================
// Shared Deterministic Synthetic Fixtures
// ================================================================================================

fn rvec(rng: &mut SplitMix64, n: usize, bound: f64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let v = ((rng.next_f64() * 2.0 - 1.0) * bound) as f32;
            f64::from(bf16::from_f32(v).to_f32())
        })
        .collect()
}

fn rnorm(rng: &mut SplitMix64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let v = (1.0 + (rng.next_f64() * 2.0 - 1.0) * 0.1) as f32;
            f64::from(bf16::from_f32(v).to_f32())
        })
        .collect()
}

fn bf16_buf<B: Backend>(dev: &B, vals: &[f64]) -> B::Buffer {
    let b: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    dev.device_buffer_from_slice(&b).expect("upload bf16")
}

fn linear_w<B: Backend>(
    dev: &B,
    rows: usize,
    cols: usize,
    vals: &[f64],
    quant: BaseQuantMode,
) -> LinearWeight<B> {
    match quant {
        BaseQuantMode::Bf16 => LinearWeight::Bf16(bf16_buf(dev, vals)),
        BaseQuantMode::Q8 { group_size }
        | BaseQuantMode::Q4 { group_size }
        | BaseQuantMode::DynamicQ4 { group_size } => {
            let bits = if matches!(
                quant,
                BaseQuantMode::Q4 { .. } | BaseQuantMode::DynamicQ4 { .. }
            ) {
                4
            } else {
                8
            };
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&bf16::from_f32(v as f32).to_le_bytes());
            }
            LinearWeight::Quant(
                QuantWeight::from_bf16_bytes(dev, &bytes, rows, cols, bits, group_size)
                    .expect("quantize synthetic weight"),
            )
        }
    }
}

fn make_wordlevel_tokenizer(vocab_size: usize) -> Tokenizer {
    let specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "system",
        "user",
        "assistant",
        "tool",
        "hello",
        "world",
        "你好世界",
        "🚀🔥",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "result",
    ];
    let vocab = (0..vocab_size)
        .map(|i| {
            let token = specials
                .get(i)
                .map_or_else(|| format!("tok{i}"), |&s| s.to_owned());
            (token, i as u32)
        })
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("<|endoftext|>".to_owned())
        .build()
        .unwrap();
    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(Whitespace));
    tok
}

fn build_tiny_lm<B: TrainBackend>(
    dev: Arc<B>,
    family: CausalLmFamily,
    quant: BaseQuantMode,
    tie_embeddings: bool,
    seed: u64,
) -> CausalLmModel<B> {
    let d = 32_usize;
    let nh = 4_usize;
    let nkv = 2_usize;
    let hd = 8_usize;
    let inter = 64_usize;
    let vocab = 64_usize;
    let num_layers = 2_usize;
    let mut rng = SplitMix64::new(seed);
    let has_bias = matches!(family, CausalLmFamily::Qwen2);
    let has_qk_norm = matches!(family, CausalLmFamily::Qwen3);

    let config = CausalLmConfig {
        family,
        model_type: match family {
            CausalLmFamily::Qwen2 => "qwen2",
            CausalLmFamily::Qwen3 => "qwen3",
            CausalLmFamily::Llama => "llama",
            CausalLmFamily::Mistral => "mistral",
            CausalLmFamily::Gemma => "gemma",
            CausalLmFamily::Gemma2 => "gemma2",
            CausalLmFamily::Gemma3 => "gemma3",
            CausalLmFamily::Gemma4 => "gemma4",
            CausalLmFamily::Hunyuan => "hunyuan_v1_dense",
        }
        .to_owned(),
        vocab_size: vocab,
        hidden_size: d,
        intermediate_size: inter,
        num_hidden_layers: num_layers,
        num_attention_heads: nh,
        num_key_value_heads: nkv,
        head_dim: hd,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 256,
        tie_word_embeddings: tie_embeddings,
        attention_bias: has_bias,
        has_qk_norm,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };

    let ops = dev.load_train_ops().expect("load_train_ops");
    let is_cuda = dev.caps().kind == tensa_core::DeviceKind::Cuda;
    let dummy_bias = dev
        .device_buffer_from_slice(&[bf16::ZERO; 4])
        .expect("dummy_bias");

    let embed_vals = rvec(&mut rng, vocab * d, 0.25);
    let embed_tokens = bf16_buf(dev.as_ref(), &embed_vals);
    let lm_head =
        (!tie_embeddings).then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, vocab * d, 0.25)));
    let final_norm = bf16_buf(dev.as_ref(), &rnorm(&mut rng, d));

    let mut layers = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        layers.push(CausalDecoderLayer {
            input_layernorm: bf16_buf(dev.as_ref(), &rnorm(&mut rng, d)),
            post_attention_layernorm: bf16_buf(dev.as_ref(), &rnorm(&mut rng, d)),
            post_attention_subnorm: None,
            post_feedforward_layernorm: None,
            q_proj: linear_w(
                dev.as_ref(),
                q_dim,
                d,
                &rvec(&mut rng, q_dim * d, 0.2),
                quant,
            ),
            k_proj: linear_w(
                dev.as_ref(),
                kv_dim,
                d,
                &rvec(&mut rng, kv_dim * d, 0.2),
                quant,
            ),
            v_proj: linear_w(
                dev.as_ref(),
                kv_dim,
                d,
                &rvec(&mut rng, kv_dim * d, 0.2),
                quant,
            ),
            o_proj: linear_w(
                dev.as_ref(),
                d,
                q_dim,
                &rvec(&mut rng, d * q_dim, 0.2),
                quant,
            ),
            q_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, q_dim, 0.05))),
            k_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, kv_dim, 0.05))),
            v_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, kv_dim, 0.05))),
            q_norm: has_qk_norm.then(|| bf16_buf(dev.as_ref(), &rnorm(&mut rng, hd))),
            k_norm: has_qk_norm.then(|| bf16_buf(dev.as_ref(), &rnorm(&mut rng, hd))),
            gate_proj: linear_w(
                dev.as_ref(),
                inter,
                d,
                &rvec(&mut rng, inter * d, 0.2),
                quant,
            ),
            up_proj: linear_w(
                dev.as_ref(),
                inter,
                d,
                &rvec(&mut rng, inter * d, 0.2),
                quant,
            ),
            down_proj: linear_w(
                dev.as_ref(),
                d,
                inter,
                &rvec(&mut rng, d * inter, 0.2),
                quant,
            ),
        });
    }

    CausalLmModel {
        dev,
        ops,
        is_cuda,
        dummy_bias,
        config,
        embed_tokens,
        layers,
        final_norm,
        lm_head,
        tokenizer: make_wordlevel_tokenizer(vocab),
        chat_template: ChatTemplate::fallback_chatml(),
        source_dir: None,
    }
}

fn max_grad_diff(a: &BTreeMap<String, Vec<f32>>, b: &BTreeMap<String, Vec<f32>>) -> f32 {
    assert_eq!(a.len(), b.len(), "gradient key count mismatch");
    let mut max_d = 0.0_f32;
    for (k, va) in a {
        let vb = b.get(k).unwrap_or_else(|| panic!("missing grad key {k}"));
        assert_eq!(va.len(), vb.len(), "grad len mismatch for {k}");
        for (&x, &y) in va.iter().zip(vb.iter()) {
            assert!(x.is_finite() && y.is_finite(), "non-finite grad in {k}");
            max_d = max_d.max((x - y).abs());
        }
    }
    max_d
}

fn max_slice_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn supervised_count(ex: &CausalExample) -> usize {
    ex.targets
        .iter()
        .filter(|&&t| t != CCE_IGNORE_INDEX)
        .count()
}

// ================================================================================================
// Section 1: Exact Mathematical Equivalence of Gradient Accumulation (micro=1 x 4 vs batch=4)
// ================================================================================================

#[test]
fn deep_01_grad_accum_equivalence_full_sft_micro1x4_vs_batch4() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let cfg = CausalFullConfig {
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        grad_clip_norm: 0.0, // disable clip to verify raw accumulated gradient equality
        weight_decay: 0.0,
        ..CausalFullConfig::default()
    };
    let mut tr_batch = CausalFullTrainer::new(
        build_tiny_lm(
            Arc::clone(&cpu),
            CausalLmFamily::Qwen3,
            BaseQuantMode::Bf16,
            false,
            7001,
        ),
        cfg.clone(),
    )
    .unwrap();
    let mut tr_accum = CausalFullTrainer::new(
        build_tiny_lm(cpu, CausalLmFamily::Qwen3, BaseQuantMode::Bf16, false, 7001),
        cfg,
    )
    .unwrap();

    // 4 equal-supervised-count examples
    let examples = [
        CausalExample::from_prompt_completion(&[1, 3, 5], &[10, 11, 12, 2], 64).unwrap(),
        CausalExample::from_prompt_completion(&[1, 4, 6], &[13, 14, 15, 2], 64).unwrap(),
        CausalExample::from_prompt_completion(&[1, 7, 8], &[16, 17, 18, 2], 64).unwrap(),
        CausalExample::from_prompt_completion(&[1, 9, 2], &[19, 20, 21, 2], 64).unwrap(),
    ];
    let refs: Vec<&CausalExample> = examples.iter().collect();

    // Single full batch of 4
    tr_batch.zero_grad().unwrap();
    let _ = tr_batch.forward_backward_sft_batch(&refs, 1.0).unwrap();
    let grads_batch = tr_batch.read_grads().unwrap();

    // 4 micro-steps of 1 with loss_scale = 1/4
    tr_accum.zero_grad().unwrap();
    for ex in &examples {
        let _ = tr_accum.forward_backward_sft(ex, 0.25).unwrap();
    }
    let grads_accum = tr_accum.read_grads().unwrap();

    let grad_diff = max_grad_diff(&grads_batch, &grads_accum);
    assert!(
        grad_diff < 5e-4,
        "Full SFT micro_batch=1 x 4 gradients diverged from full_batch=4: max_diff={grad_diff:.6}"
    );

    // Post-AdamW step forward logprobs must match closely
    let _ = tr_batch.optim_step(1e-3).unwrap();
    let _ = tr_accum.optim_step(1e-3).unwrap();
    let lp_batch = tr_batch.forward_logprobs(&examples[0]).unwrap();
    let lp_accum = tr_accum.forward_logprobs(&examples[0]).unwrap();
    let lp_diff = max_slice_diff(&lp_batch.logprobs, &lp_accum.logprobs);
    assert!(
        lp_diff < 5e-4,
        "Full SFT post-step logprobs diverged: max_diff={lp_diff:.6}"
    );
}

#[test]
fn deep_02_grad_accum_equivalence_lora_sft_micro1x4_vs_batch4() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Llama,
        BaseQuantMode::Bf16,
        false,
        7002,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        grad_clip_norm: 0.0,
        weight_decay: 0.0,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 702,
        ..CausalLoraConfig::default()
    };

    let mut tr_batch = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut tr_accum = CausalLoraTrainer::new(model, cfg).unwrap();

    let examples = [
        CausalExample::from_prompt_completion(&[1, 3, 5], &[12, 14, 16, 2], 64).unwrap(),
        CausalExample::from_prompt_completion(&[1, 6, 7], &[18, 20, 22, 2], 64).unwrap(),
        CausalExample::from_prompt_completion(&[1, 8, 9], &[24, 26, 28, 2], 64).unwrap(),
        CausalExample::from_prompt_completion(&[1, 10, 11], &[30, 32, 34, 2], 64).unwrap(),
    ];
    let refs: Vec<&CausalExample> = examples.iter().collect();

    // Warm both identically by 1 step so B is non-zero and both A and B receive non-zero grads
    for tr in [&mut tr_batch, &mut tr_accum] {
        tr.zero_grad().unwrap();
        let _ = tr.forward_backward_sft(&examples[0], 1.0).unwrap();
        let _ = tr.optim_step(1e-2).unwrap();
    }

    let total_sup: usize = examples.iter().map(supervised_count).sum();
    let inv_sup = 1.0_f32 / (total_sup as f32);

    tr_batch.zero_grad().unwrap();
    let _ = tr_batch.forward_backward_sft_batch(&refs, inv_sup).unwrap();
    let grads_batch = tr_batch.read_lora_grads().unwrap();

    tr_accum.zero_grad().unwrap();
    for ex in &examples {
        let _ = tr_accum.forward_backward_sft(ex, inv_sup).unwrap();
    }
    let grads_accum = tr_accum.read_lora_grads().unwrap();

    let grad_diff = max_grad_diff(&grads_batch, &grads_accum);
    assert!(
        grad_diff < 5e-4,
        "LoRA SFT micro_batch=1 x 4 gradients diverged from full_batch=4: max_diff={grad_diff:.6}"
    );

    let _ = tr_batch.optim_step(5e-3).unwrap();
    let _ = tr_accum.optim_step(5e-3).unwrap();
    let lp_b = tr_batch.forward_logprobs(&examples[2], true).unwrap();
    let lp_a = tr_accum.forward_logprobs(&examples[2], true).unwrap();
    assert!(max_slice_diff(&lp_b.logprobs, &lp_a.logprobs) < 5e-4);
}

#[test]
fn deep_03_grad_accum_equivalence_dpo_micro1x4_vs_batch4() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7003,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::attention(),
        grad_clip_norm: 0.0,
        weight_decay: 0.0,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 703,
        ..CausalLoraConfig::default()
    };

    let pairs = [
        DpoExample {
            chosen: CausalExample::from_prompt_completion(&[1, 3], &[10, 11, 2], 64).unwrap(),
            rejected: CausalExample::from_prompt_completion(&[1, 3], &[20, 21, 2], 64).unwrap(),
        },
        DpoExample {
            chosen: CausalExample::from_prompt_completion(&[1, 4], &[12, 13, 2], 64).unwrap(),
            rejected: CausalExample::from_prompt_completion(&[1, 4], &[22, 23, 2], 64).unwrap(),
        },
        DpoExample {
            chosen: CausalExample::from_prompt_completion(&[1, 5], &[14, 15, 2], 64).unwrap(),
            rejected: CausalExample::from_prompt_completion(&[1, 5], &[24, 25, 2], 64).unwrap(),
        },
        DpoExample {
            chosen: CausalExample::from_prompt_completion(&[1, 6], &[16, 17, 2], 64).unwrap(),
            rejected: CausalExample::from_prompt_completion(&[1, 6], &[26, 27, 2], 64).unwrap(),
        },
    ];
    let pair_refs: Vec<&DpoExample> = pairs.iter().collect();

    let mut tr_batch = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut tr_accum = CausalLoraTrainer::new(model, cfg).unwrap();

    let beta = 0.2_f32;
    let lr = 1e-2_f32;

    // 1. Full batch of 4 via dpo_step_batch
    let stats_batch = dpo_step_batch(&mut tr_batch, &pair_refs, beta, lr).unwrap();

    // 2. Manual micro_batch=1 x 4 accumulation before a single optim_step(lr)
    tr_accum.zero_grad().unwrap();
    let mut loss_sum = 0.0_f64;
    for pair in &pairs {
        let ref_c = tr_accum.forward_logprobs(&pair.chosen, false).unwrap();
        let ref_r = tr_accum.forward_logprobs(&pair.rejected, false).unwrap();
        let cur_c = tr_accum.forward_logprobs(&pair.chosen, true).unwrap();
        let cur_r = tr_accum.forward_logprobs(&pair.rejected, true).unwrap();
        let dpo = compute_dpo_token_coeffs(
            &cur_c.logprobs,
            &ref_c.logprobs,
            &pair.chosen.targets,
            &cur_r.logprobs,
            &ref_r.logprobs,
            &pair.rejected.targets,
            beta,
            0.25,
        )
        .unwrap();
        loss_sum += dpo.loss;
        let _ = tr_accum
            .forward_backward_linear(&pair.chosen, &dpo.coeffs_chosen)
            .unwrap();
        let _ = tr_accum
            .forward_backward_linear(&pair.rejected, &dpo.coeffs_rejected)
            .unwrap();
    }
    let _ = tr_accum.optim_step(lr).unwrap();

    assert!(
        (stats_batch.mean_loss - loss_sum / 4.0).abs() < 1e-5,
        "DPO batch vs micro-accum mean loss diverged"
    );

    let lp_batch = tr_batch.forward_logprobs(&pairs[0].chosen, true).unwrap();
    let lp_accum = tr_accum.forward_logprobs(&pairs[0].chosen, true).unwrap();
    let diff = max_slice_diff(&lp_batch.logprobs, &lp_accum.logprobs);
    assert!(
        diff < 1e-4,
        "DPO post-step policy logprobs diverged: max_diff={diff:.6}"
    );
}

#[test]
fn deep_04_grad_accum_unequal_sequence_lengths_weighted_correctly() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen2,
        BaseQuantMode::Bf16,
        false,
        7004,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        grad_clip_norm: 0.0,
        weight_decay: 0.0,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 704,
        ..CausalLoraConfig::default()
    };

    // Heterogeneous lengths and supervised token counts (2, 4, 6, 8 supervised tokens)
    let examples = [
        CausalExample::from_prompt_completion(&[1, 3], &[10, 2], 64).unwrap(),
        CausalExample::from_prompt_completion(&[1, 4, 5], &[11, 12, 13, 2], 64).unwrap(),
        CausalExample::from_prompt_completion(&[1, 6, 7, 8], &[14, 15, 16, 17, 18, 2], 64).unwrap(),
        CausalExample::from_prompt_completion(
            &[1, 9, 10, 11, 12],
            &[19, 20, 21, 22, 23, 24, 25, 2],
            64,
        )
        .unwrap(),
    ];
    let refs: Vec<&CausalExample> = examples.iter().collect();
    let total_sup: usize = examples.iter().map(supervised_count).sum();

    let inv_sup = 1.0_f32 / (total_sup as f32);

    let mut tr_batch = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut tr_accum = CausalLoraTrainer::new(model, cfg).unwrap();

    tr_batch.zero_grad().unwrap();
    let _ = tr_batch.forward_backward_sft_batch(&refs, inv_sup).unwrap();
    let g_batch = tr_batch.read_lora_grads().unwrap();

    // Exact per-token weight inv_sup across heterogeneous sequence lengths
    tr_accum.zero_grad().unwrap();
    for ex in &examples {
        let _ = tr_accum.forward_backward_sft(ex, inv_sup).unwrap();
    }
    let g_accum = tr_accum.read_lora_grads().unwrap();

    let diff = max_grad_diff(&g_batch, &g_accum);
    assert!(
        diff < 5e-4,
        "heterogeneous-length micro-accum gradients diverged from packed batch: {diff:.6}"
    );
}

// ================================================================================================
// Section 2: Multi-Stage Checkpoint Fault-Tolerance & Continuity
// ================================================================================================

#[test]
fn deep_05_checkpoint_corrupted_truncated_safetensors_returns_err_and_preserves_trainer() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7005,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 705,
        ..CausalLoraConfig::default()
    };
    let ex = CausalExample::from_prompt_completion(&[1, 3, 5], &[12, 13, 14, 2], 64).unwrap();

    let mut tr = CausalLoraTrainer::new(model, cfg).unwrap();
    tr.zero_grad().unwrap();
    let _ = tr.forward_backward_sft(&ex, 1.0).unwrap();
    let _ = tr.optim_step(1e-2).unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let ckpt_dir = tmp.path().join("ckpt");
    tr.save_state(&ckpt_dir, 0, 1, 705).unwrap();
    let before_lp = tr.forward_logprobs(&ex, true).unwrap();

    // Truncate trainer_state.safetensors to half its size
    let st_path = ckpt_dir.join("trainer_state.safetensors");
    let orig = fs::read(&st_path).unwrap();
    fs::write(&st_path, &orig[..orig.len() / 2]).unwrap();

    let err = tr.load_state(&ckpt_dir);
    assert!(err.is_err(), "truncated safetensors must return Err");

    // Active trainer state must remain completely untouched
    let after_lp = tr.forward_logprobs(&ex, true).unwrap();
    assert_eq!(max_slice_diff(&before_lp.logprobs, &after_lp.logprobs), 0.0);
}

#[test]
fn deep_06_checkpoint_bitflip_checksum_mismatch_rejected() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7006,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 706,
        ..CausalLoraConfig::default()
    };
    let ex = CausalExample::from_prompt_completion(&[1, 3], &[10, 11, 2], 64).unwrap();
    let mut tr = CausalLoraTrainer::new(model, cfg).unwrap();
    tr.zero_grad().unwrap();
    let _ = tr.forward_backward_sft(&ex, 1.0).unwrap();
    let _ = tr.optim_step(1e-2).unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("ckpt");
    tr.save_state(&ckpt, 0, 1, 706).unwrap();
    let before = tr.forward_logprobs(&ex, true).unwrap();

    // Flip a single bit in the last byte of trainer_state.safetensors
    let st_path = ckpt.join("trainer_state.safetensors");
    let mut bytes = fs::read(&st_path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    fs::write(&st_path, &bytes).unwrap();

    let err = tr.load_state(&ckpt).unwrap_err();
    assert!(
        err.to_string().contains("BLAKE3"),
        "expected BLAKE3 checksum mismatch error, got: {err}"
    );
    let after = tr.forward_logprobs(&ex, true).unwrap();
    assert_eq!(max_slice_diff(&before.logprobs, &after.logprobs), 0.0);
}

#[test]
fn deep_07_checkpoint_corrupted_metadata_json_and_wrong_schema_rejected() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7007,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        ..CausalLoraConfig::default()
    };
    let mut tr = CausalLoraTrainer::new(model, cfg).unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("ckpt");
    tr.save_state(&ckpt, 0, 0, 1).unwrap();

    // 1. Corrupt JSON in state_meta.json
    let meta_path = ckpt.join("state_meta.json");
    let valid_meta = fs::read_to_string(&meta_path).unwrap();
    fs::write(&meta_path, "{corrupt json").unwrap();
    assert!(tr.load_state(&ckpt).is_err());

    // 2. Unsupported schema version
    let mut parsed: TrainingResumeMeta = serde_json::from_str(&valid_meta).unwrap();
    parsed.schema = "tensa.train_state/99".to_owned();
    fs::write(&meta_path, serde_json::to_string(&parsed).unwrap()).unwrap();
    assert!(tr.load_state(&ckpt).is_err());

    // 3. Missing state_meta.json completely
    fs::remove_file(&meta_path).unwrap();
    assert!(tr.load_state(&ckpt).is_err());
}

#[test]
fn deep_08_checkpoint_config_mismatch_rank_and_8bit_flag_rejected() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7008,
    ));
    let cfg_r4 = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        optimizer_8bit: false,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        ..CausalLoraConfig::default()
    };
    let tr_r4 = CausalLoraTrainer::new(Arc::clone(&model), cfg_r4).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("ckpt");
    tr_r4.save_state(&ckpt, 0, 0, 1).unwrap();

    // Wrong rank (8 vs 4)
    let mut tr_r8 = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 8,
            alpha: 16.0,
            optimizer_8bit: false,
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();
    assert!(tr_r8.load_state(&ckpt).is_err());

    // Wrong optimizer_8bit (true vs false)
    let mut tr_8bit = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            optimizer_8bit: true,
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();
    assert!(tr_8bit.load_state(&ckpt).is_err());
}

#[test]
fn deep_09_checkpoint_missing_tensor_in_valid_blake3_safetensors_rejected() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7009,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        ..CausalLoraConfig::default()
    };
    let mut tr = CausalLoraTrainer::new(model, cfg).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("ckpt");
    tr.save_state(&ckpt, 0, 0, 1).unwrap();

    // Rewrite trainer_state.safetensors with only 1 dummy tensor and matching BLAKE3 hash
    let dummy_data = [0_u8; 16];
    let view = TensorView::new(StDtype::F32, vec![4], &dummy_data).unwrap();
    let new_st_bytes = safetensors::serialize([("only_one_tensor", view)], None).unwrap();
    let new_hash = blake3::hash(&new_st_bytes).to_hex().to_string();
    fs::write(ckpt.join("trainer_state.safetensors"), &new_st_bytes).unwrap();

    let mut meta: TrainingResumeMeta =
        serde_json::from_str(&fs::read_to_string(ckpt.join("state_meta.json")).unwrap()).unwrap();
    meta.state_blake3 = new_hash;
    fs::write(
        ckpt.join("state_meta.json"),
        serde_json::to_string(&meta).unwrap(),
    )
    .unwrap();

    assert!(
        tr.load_state(&ckpt).is_err(),
        "missing expected LoRA/optimizer tensor must return Err even with valid BLAKE3"
    );
}

#[test]
fn deep_10_checkpoint_multi_cycle_save_resume_exact_trajectory_fp32_adamw() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7010,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        optimizer_8bit: false,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 710,
        ..CausalLoraConfig::default()
    };
    let examples = [
        CausalExample::from_prompt_completion(&[1, 3, 5], &[12, 13, 14, 2], 64).unwrap(),
        CausalExample::from_prompt_completion(&[1, 4, 6], &[15, 16, 17, 2], 64).unwrap(),
    ];
    let schedule_lr = |step: usize| -> f32 {
        let t = (step as f32) / 6.0;
        1e-2 * (0.5 * (1.0 + (std::f32::consts::PI * t).cos())).max(0.1)
    };

    // Uninterrupted 6-step run
    let mut tr_ref = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut ref_losses = Vec::new();
    for step in 0..6 {
        tr_ref.zero_grad().unwrap();
        let st = tr_ref
            .forward_backward_sft(&examples[step % 2], 1.0)
            .unwrap();
        ref_losses.push(st.mean_nll);
        let _ = tr_ref.optim_step(schedule_lr(step)).unwrap();
    }

    // 3-cycle save -> reload -> train (steps 0..2, 2..4, 4..6)
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("multi_cycle_fp32");
    let mut tr_cur = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut resumed_losses = Vec::new();
    for cycle in 0..3 {
        if cycle > 0 {
            tr_cur = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
            let meta = tr_cur.load_state(&ckpt).unwrap();
            assert_eq!(meta.step, (cycle * 2) as u64);
            assert_eq!(meta.data_cursor, cycle * 2);
        }
        for local in 0..2 {
            let step = cycle * 2 + local;
            tr_cur.zero_grad().unwrap();
            let st = tr_cur
                .forward_backward_sft(&examples[step % 2], 1.0)
                .unwrap();
            resumed_losses.push(st.mean_nll);
            let _ = tr_cur.optim_step(schedule_lr(step)).unwrap();
        }
        tr_cur.save_state(&ckpt, 0, (cycle + 1) * 2, 710).unwrap();
    }

    for (step, (a, b)) in ref_losses.iter().zip(&resumed_losses).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "FP32 multi-cycle loss mismatch at step {step}: ref={a:.8} resumed={b:.8}"
        );
    }
    let lp_ref = tr_ref.forward_logprobs(&examples[0], true).unwrap();
    let lp_res = tr_cur.forward_logprobs(&examples[0], true).unwrap();
    assert!(max_slice_diff(&lp_ref.logprobs, &lp_res.logprobs) < 1e-6);
}

#[test]
fn deep_11_checkpoint_multi_cycle_save_resume_exact_trajectory_8bit_adamw() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Llama,
        BaseQuantMode::Bf16,
        false,
        7011,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        optimizer_8bit: true,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 711,
        ..CausalLoraConfig::default()
    };
    let ex = CausalExample::from_prompt_completion(&[1, 3, 5], &[18, 19, 20, 2], 64).unwrap();

    let mut tr_ref = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut ref_losses = Vec::new();
    for _ in 0..6 {
        tr_ref.zero_grad().unwrap();
        ref_losses.push(tr_ref.forward_backward_sft(&ex, 1.0).unwrap().mean_nll);
        let _ = tr_ref.optim_step(8e-3).unwrap();
    }

    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("multi_cycle_8bit");
    let mut tr_cur = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut resumed_losses = Vec::new();
    for cycle in 0..3 {
        if cycle > 0 {
            tr_cur = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
            let meta = tr_cur.load_state(&ckpt).unwrap();
            assert_eq!(meta.step, (cycle * 2) as u64);
            assert!(meta.optimizer_8bit);
        }
        for _ in 0..2 {
            tr_cur.zero_grad().unwrap();
            resumed_losses.push(tr_cur.forward_backward_sft(&ex, 1.0).unwrap().mean_nll);
            let _ = tr_cur.optim_step(8e-3).unwrap();
        }
        tr_cur.save_state(&ckpt, 0, (cycle + 1) * 2, 711).unwrap();
    }

    for (step, (a, b)) in ref_losses.iter().zip(&resumed_losses).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "8-bit AdamW multi-cycle loss mismatch at step {step}: ref={a:.8} resumed={b:.8}"
        );
    }
    let lp_ref = tr_ref.forward_logprobs(&ex, true).unwrap();
    let lp_res = tr_cur.forward_logprobs(&ex, true).unwrap();
    assert!(max_slice_diff(&lp_ref.logprobs, &lp_res.logprobs) < 1e-6);
}

// ================================================================================================
// Section 3: Causal Attention Leakage & Label Masking Invariants
// ================================================================================================

#[test]
fn deep_12_causal_attention_no_future_leakage_full_model() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let mut tr = CausalFullTrainer::new(
        build_tiny_lm(cpu, CausalLmFamily::Qwen3, BaseQuantMode::Bf16, false, 7012),
        CausalFullConfig {
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalFullConfig::default()
        },
    )
    .unwrap();

    // Same prefix [1, 3, 5, 7, 9], totally different future suffix after index 4
    let ex_a = CausalExample {
        input_ids: vec![1, 3, 5, 7, 9, 10, 11, 12],
        targets: vec![3, 5, 7, 9, 10, 11, 12, 2],
    };
    let ex_b = CausalExample {
        input_ids: vec![1, 3, 5, 7, 9, 50, 51, 52],
        targets: vec![3, 5, 7, 9, 50, 51, 52, 2],
    };

    let out_a = tr.forward_logprobs(&ex_a).unwrap();
    let out_b = tr.forward_logprobs(&ex_b).unwrap();

    // Positions 0..4 depend only on tokens 0..=3 (predicting tokens 1..=4, which are identical)
    let prefix_diff = max_slice_diff(&out_a.logprobs[0..4], &out_b.logprobs[0..4]);
    assert!(
        prefix_diff < 1e-6,
        "CAUSAL LEAKAGE DETECTED in Full model: prefix logprobs changed by {prefix_diff:.6}"
    );
    // Future position 5..8 must differ
    let suffix_diff = max_slice_diff(&out_a.logprobs[5..8], &out_b.logprobs[5..8]);
    assert!(
        suffix_diff > 1e-3,
        "suffix logprobs should differ when future tokens change"
    );
}

#[test]
fn deep_13_causal_attention_no_future_leakage_lora_model() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Llama,
        BaseQuantMode::Bf16,
        false,
        7013,
    ));
    let mut tr = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            seed: 713,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();

    // Train a couple of steps so LoRA B is non-zero
    let train_ex = CausalExample::from_prompt_completion(&[1, 3, 5], &[7, 9, 11, 2], 64).unwrap();
    for _ in 0..3 {
        tr.zero_grad().unwrap();
        let _ = tr.forward_backward_sft(&train_ex, 1.0).unwrap();
        let _ = tr.optim_step(1e-2).unwrap();
    }

    let ex_a = CausalExample {
        input_ids: vec![1, 3, 5, 7, 9, 14, 15, 16],
        targets: vec![3, 5, 7, 9, 14, 15, 16, 2],
    };
    let ex_b = CausalExample {
        input_ids: vec![1, 3, 5, 7, 9, 44, 45, 46],
        targets: vec![3, 5, 7, 9, 44, 45, 46, 2],
    };
    let out_a = tr.forward_logprobs(&ex_a, true).unwrap();
    let out_b = tr.forward_logprobs(&ex_b, true).unwrap();

    let prefix_diff = max_slice_diff(&out_a.logprobs[0..4], &out_b.logprobs[0..4]);
    assert!(
        prefix_diff < 1e-6,
        "CAUSAL LEAKAGE DETECTED in LoRA model: prefix logprobs changed by {prefix_diff:.6}"
    );
    assert!(max_slice_diff(&out_a.logprobs[5..8], &out_b.logprobs[5..8]) > 1e-3);
}

#[test]
fn deep_14_label_masking_prompt_tokens_ignored_loss_depends_only_on_unmasked() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7014,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 714,
        ..CausalLoraConfig::default()
    };

    let ex_masked = CausalExample {
        input_ids: vec![1, 3, 5, 7, 9, 11],
        targets: vec![
            CCE_IGNORE_INDEX,
            CCE_IGNORE_INDEX,
            CCE_IGNORE_INDEX,
            9,
            11,
            2,
        ],
    };
    let ex_unmasked = CausalExample {
        input_ids: vec![1, 3, 5, 7, 9, 11],
        targets: vec![3, 5, 7, 9, 11, 2],
    };

    let mut tr1 = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let mut tr2 = CausalLoraTrainer::new(model, cfg).unwrap();

    let fwd_masked = tr1.forward_logprobs(&ex_masked, true).unwrap();
    let fwd_unmasked = tr2.forward_logprobs(&ex_unmasked, true).unwrap();
    assert_eq!(fwd_masked.supervised_tokens, 3);
    assert_eq!(fwd_unmasked.supervised_tokens, 6);

    // Exact arithmetic check: mean_nll of ex_masked equals -mean(logprobs[3..6])
    let expected_nll: f64 = -fwd_unmasked.logprobs[3..6]
        .iter()
        .map(|&v| f64::from(v))
        .sum::<f64>()
        / 3.0;
    assert!(
        (fwd_masked.mean_nll - expected_nll).abs() < 1e-5,
        "masked mean_nll ({}) != unmasked tail mean ({expected_nll})",
        fwd_masked.mean_nll
    );

    // Backward gradients on masked vs unmasked must differ because prompt tokens are excluded
    tr1.zero_grad().unwrap();
    let _ = tr1.forward_backward_sft(&ex_masked, 1.0).unwrap();
    let g_masked = tr1.read_lora_grads().unwrap();

    tr2.zero_grad().unwrap();
    let _ = tr2.forward_backward_sft(&ex_unmasked, 1.0).unwrap();
    let g_unmasked = tr2.read_lora_grads().unwrap();
    assert!(max_grad_diff(&g_masked, &g_unmasked) > 1e-5);
}

#[test]
fn deep_15_label_masking_all_masked_batch_safe_finite_zero_grad_lora_and_full() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let all_masked = CausalExample {
        input_ids: vec![1, 3, 5, 7, 9],
        targets: vec![CCE_IGNORE_INDEX; 5],
    };

    // LoRA trainer
    let model = Arc::new(build_tiny_lm(
        Arc::clone(&cpu),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7015,
    ));
    let mut tr_lora = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();
    tr_lora.zero_grad().unwrap();
    let st_lora = tr_lora.forward_backward_sft(&all_masked, 1.0).unwrap();
    assert_eq!(st_lora.supervised_tokens, 0);
    assert!(st_lora.mean_nll.is_finite() && st_lora.mean_nll == 0.0);
    for (k, g) in tr_lora.read_lora_grads().unwrap() {
        assert!(
            g.iter().all(|&v| v == 0.0),
            "all-masked LoRA grad `{k}` must be strictly zero"
        );
    }
    let opt_lora = tr_lora.optim_step(1e-3).unwrap();
    assert!(opt_lora.grad_norm.is_finite() && opt_lora.grad_norm == 0.0);

    // Full trainer
    let mut tr_full = CausalFullTrainer::new(
        build_tiny_lm(cpu, CausalLmFamily::Qwen3, BaseQuantMode::Bf16, false, 7015),
        CausalFullConfig {
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalFullConfig::default()
        },
    )
    .unwrap();
    tr_full.zero_grad().unwrap();
    let st_full = tr_full.forward_backward_sft(&all_masked, 1.0).unwrap();
    assert_eq!(st_full.supervised_tokens, 0);
    assert!(st_full.mean_nll.is_finite() && st_full.mean_nll == 0.0);
    for (k, g) in tr_full.read_grads().unwrap() {
        assert!(
            g.iter().all(|&v| v == 0.0),
            "all-masked Full grad `{k}` must be strictly zero"
        );
    }
    let opt_full = tr_full.optim_step(1e-3).unwrap();
    assert!(opt_full.grad_norm.is_finite() && opt_full.grad_norm == 0.0);
}

#[test]
fn deep_16_packed_batch_cross_sequence_attention_isolation() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7016,
    ));
    let mut tr = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();

    let ex_a = CausalExample::from_prompt_completion(&[1, 3, 5], &[10, 11, 2], 64).unwrap();
    let ex_b1 = CausalExample::from_prompt_completion(&[1, 4, 6], &[20, 21, 2], 64).unwrap();
    let ex_b2 =
        CausalExample::from_prompt_completion(&[1, 50, 51, 52], &[55, 56, 57, 2], 64).unwrap();

    tr.zero_grad().unwrap();
    let stats_1 = tr
        .forward_backward_sft_batch(&[&ex_a, &ex_b1], 1.0)
        .unwrap();
    tr.zero_grad().unwrap();
    let stats_2 = tr
        .forward_backward_sft_batch(&[&ex_a, &ex_b2], 1.0)
        .unwrap();

    assert!(
        (stats_1[0].mean_nll - stats_2[0].mean_nll).abs() < 1e-6,
        "packed varlen batch leaked sequence B into sequence A: {} vs {}",
        stats_1[0].mean_nll,
        stats_2[0].mean_nll
    );
}

// ================================================================================================
// Section 4: LoRA Structural Invariants & Disk Merge Parity
// ================================================================================================

#[test]
fn deep_17_lora_initial_zero_b_identity_and_zero_alpha_rejected() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7017,
    ));

    // alpha <= 0 or NaN must be rejected cleanly by validation
    for bad_alpha in [0.0_f32, -8.0, f32::NAN, f32::INFINITY] {
        let cfg = CausalLoraConfig {
            alpha: bad_alpha,
            ..CausalLoraConfig::default()
        };
        assert!(
            cfg.validate(2).is_err(),
            "alpha={bad_alpha} must be rejected by CausalLoraConfig::validate"
        );
    }

    // At initialization, B == 0 => scale * (B @ A) == 0 => exact identity with base model
    let mut tr = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: 4,
            alpha: 16.0,
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();
    let ex = CausalExample::from_prompt_completion(&[1, 3, 5], &[12, 14, 16, 2], 64).unwrap();
    let base_out = tr.forward_logprobs(&ex, false).unwrap();
    let lora_init_out = tr.forward_logprobs(&ex, true).unwrap();
    assert_eq!(
        max_slice_diff(&base_out.logprobs, &lora_init_out.logprobs),
        0.0,
        "initial B=0 LoRA must be bit-identical to frozen base model"
    );
}

#[test]
fn deep_18_lora_rank_sweep_2_4_8_param_counts_and_convergence() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Llama,
        BaseQuantMode::Bf16,
        false,
        7018,
    ));
    let ex = CausalExample::from_prompt_completion(&[1, 3, 5], &[15, 16, 17, 2], 64).unwrap();

    let mut counts = Vec::new();
    let mut mems = Vec::new();
    for rank in [2_usize, 4, 8] {
        let mut tr = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank,
                alpha: (rank * 2) as f32,
                targets: LoraTarget::all(),
                cce_chunk_s: 4,
                cce_chunk_v: 32,
                seed: 718,
                ..CausalLoraConfig::default()
            },
        )
        .unwrap();
        counts.push(tr.trainable_param_count());
        mems.push(tr.trainer_memory_bytes());

        let init_loss = tr.forward_logprobs(&ex, true).unwrap().mean_nll;
        for _ in 0..5 {
            tr.zero_grad().unwrap();
            let _ = tr.forward_backward_sft(&ex, 1.0).unwrap();
            let _ = tr.optim_step(2e-2).unwrap();
        }
        let final_loss = tr.forward_logprobs(&ex, true).unwrap().mean_nll;
        assert!(
            final_loss < init_loss * 0.7,
            "LoRA rank={rank} failed to converge: {init_loss:.4} -> {final_loss:.4}"
        );
    }
    assert_eq!(
        counts[1],
        counts[0] * 2,
        "param count must scale linearly with rank"
    );
    assert_eq!(
        counts[2],
        counts[0] * 4,
        "param count must scale linearly with rank"
    );
    assert!(
        mems[0] < mems[1] && mems[1] < mems[2],
        "memory must scale strictly with rank"
    );
}

#[test]
fn deep_19_lora_target_selection_qv_vs_attention_vs_mlp_vs_all_linear() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7019,
    ));

    let qv_targets = LoraTarget::parse_spec("q_proj,v_proj").unwrap();
    assert_eq!(qv_targets.len(), 2);

    let make_tr = |targets: Vec<LoraTarget>| {
        CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                targets,
                cce_chunk_s: 4,
                cce_chunk_v: 32,
                ..CausalLoraConfig::default()
            },
        )
        .unwrap()
    };

    let tr_qv = make_tr(qv_targets);
    let tr_attn = make_tr(LoraTarget::attention());
    let tr_mlp = make_tr(LoraTarget::mlp());
    let tr_all = make_tr(LoraTarget::all());

    assert!(tr_qv.trainable_param_count() < tr_attn.trainable_param_count());
    assert_eq!(
        tr_attn.trainable_param_count() + tr_mlp.trainable_param_count(),
        tr_all.trainable_param_count(),
        "attention + mlp trainable params must partition all-linear exactly"
    );

    let qv_keys: Vec<String> = tr_qv.read_lora_grads().unwrap().into_keys().collect();
    assert!(
        qv_keys
            .iter()
            .all(|k| k.contains("q_proj") || k.contains("v_proj"))
    );
    assert!(
        !qv_keys
            .iter()
            .any(|k| k.contains("k_proj") || k.contains("gate_proj"))
    );
}

#[test]
fn deep_20_lora_layer_range_subset_restricts_adapted_layers() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7020,
    ));
    let mut tr = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: LoraTarget::all(),
            layer_range: Some((1, 2)),
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();
    let keys: Vec<String> = tr.read_lora_grads().unwrap().into_keys().collect();
    assert!(!keys.is_empty());
    assert!(
        keys.iter().all(|k| k.contains("layers.1.")),
        "layer_range (1, 2) must only adapt layer 1, got keys: {keys:?}"
    );

    let ex = CausalExample::from_prompt_completion(&[1, 3], &[10, 11, 2], 64).unwrap();
    let init = tr.forward_logprobs(&ex, true).unwrap().mean_nll;
    for _ in 0..4 {
        tr.zero_grad().unwrap();
        let _ = tr.forward_backward_sft(&ex, 1.0).unwrap();
        let _ = tr.optim_step(2e-2).unwrap();
    }
    assert!(tr.forward_logprobs(&ex, true).unwrap().mean_nll < init);
}

#[test]
fn deep_21_lora_snapshot_restore_and_disk_merge_reload_exact_forward_parity() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let tmp = tempfile::tempdir().unwrap();
    let base_dir = tmp.path().join("base_ckpt");
    let adapter_dir = tmp.path().join("peft_adapter");
    let merged_dir = tmp.path().join("merged_ckpt");

    // Export a valid base HF-format checkpoint directory via CausalFullTrainer
    let base_lm = build_tiny_lm(
        Arc::clone(&cpu),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7021,
    );
    let tok_json = base_lm.tokenizer.to_string(false).unwrap();
    let hf_cfg = serde_json::json!({
        "model_type": "qwen3",
        "vocab_size": base_lm.config.vocab_size,
        "hidden_size": base_lm.config.hidden_size,
        "intermediate_size": base_lm.config.intermediate_size,
        "num_hidden_layers": base_lm.config.num_hidden_layers,
        "num_attention_heads": base_lm.config.num_attention_heads,
        "num_key_value_heads": base_lm.config.num_key_value_heads,
        "head_dim": base_lm.config.head_dim,
        "rms_norm_eps": base_lm.config.rms_norm_eps,
        "rope_theta": base_lm.config.rope_theta,
        "max_position_embeddings": base_lm.config.max_position_embeddings,
        "tie_word_embeddings": base_lm.config.tie_word_embeddings,
        "attention_bias": base_lm.config.attention_bias,
        "bos_token_id": base_lm.config.bos_token_id,
        "eos_token_id": 2
    });
    let base_tr = CausalFullTrainer::new(
        base_lm,
        CausalFullConfig {
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalFullConfig::default()
        },
    )
    .unwrap();
    base_tr.export_safetensors(&base_dir).unwrap();
    fs::write(base_dir.join("config.json"), hf_cfg.to_string()).unwrap();
    fs::write(base_dir.join("tokenizer.json"), tok_json).unwrap();

    // Load base from disk, train LoRA, test snapshot/restore exactness, then export PEFT
    let base_model = Arc::new(CausalLmModel::load(Arc::clone(&cpu), &base_dir).unwrap());
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 721,
        ..CausalLoraConfig::default()
    };
    let ex = CausalExample::from_prompt_completion(&[1, 3, 5], &[14, 15, 16, 2], 64).unwrap();
    let mut tr = CausalLoraTrainer::new(base_model, cfg.clone()).unwrap();
    for _ in 0..4 {
        tr.zero_grad().unwrap();
        let _ = tr.forward_backward_sft(&ex, 1.0).unwrap();
        let _ = tr.optim_step(1.5e-2).unwrap();
    }
    let snap = tr.snapshot().unwrap();
    let snap_lp = tr.forward_logprobs(&ex, true).unwrap();

    // Train 3 more steps so weights diverge from snapshot
    for _ in 0..3 {
        tr.zero_grad().unwrap();
        let _ = tr.forward_backward_sft(&ex, 1.0).unwrap();
        let _ = tr.optim_step(3e-2).unwrap();
    }
    let diverged_lp = tr.forward_logprobs(&ex, true).unwrap();
    assert!(max_slice_diff(&snap_lp.logprobs, &diverged_lp.logprobs) > 1e-3);

    // Restore snapshot -> exact bit-identical parity
    tr.restore_snapshot(&snap).unwrap();
    let restored_lp = tr.forward_logprobs(&ex, true).unwrap();
    assert_eq!(
        max_slice_diff(&snap_lp.logprobs, &restored_lp.logprobs),
        0.0
    );

    // Export PEFT -> streaming offline merge_peft_to_safetensors -> reload merged model from disk
    tr.export_peft(&adapter_dir, "deep-21").unwrap();
    let report = merge_peft_to_safetensors(&base_dir, &adapter_dir, &merged_dir).unwrap();
    assert_eq!(report.fused_projections, 14);
    assert_eq!(report.rank, 4);

    let merged_model = Arc::new(CausalLmModel::load(cpu, &merged_dir).unwrap());
    let mut merged_tr = CausalLoraTrainer::new(merged_model, cfg).unwrap();
    let merged_lp = merged_tr.forward_logprobs(&ex, false).unwrap();
    let merge_diff = max_slice_diff(&snap_lp.logprobs, &merged_lp.logprobs);
    assert!(
        merge_diff < 4e-2,
        "disk-merged checkpoint diverged from unmerged LoRA forward: max_diff={merge_diff:.6}"
    );
}

// ================================================================================================
// Section 5: Preference Alignment Sensitivities (DPO / SimPO / ORPO)
// ================================================================================================

#[test]
fn deep_22_dpo_beta_sensitivity_amplifies_reward_margin_and_gradient_norm() {
    let targets = vec![CCE_IGNORE_INDEX, 10, 11, 2];
    let cur_c = vec![0.0_f32, -1.0, -1.2, -0.8];
    let ref_c = vec![0.0_f32, -1.5, -1.5, -1.0];
    let cur_r = vec![0.0_f32, -2.0, -2.1, -1.9];
    let ref_r = vec![0.0_f32, -1.8, -1.9, -1.7];

    let mut margins = Vec::new();
    let mut coeff_norms = Vec::new();
    for beta in [0.05_f32, 0.2, 0.8] {
        let out = compute_dpo_token_coeffs(
            &cur_c, &ref_c, &targets, &cur_r, &ref_r, &targets, beta, 1.0,
        )
        .unwrap();
        let margin = out.chosen_reward - out.rejected_reward;
        let norm: f32 = out
            .coeffs_chosen
            .iter()
            .chain(&out.coeffs_rejected)
            .map(|c| c * c)
            .sum::<f32>()
            .sqrt();
        margins.push(margin);
        coeff_norms.push(norm);
    }

    // Implicit reward margin scales linearly with beta: margin(0.2) == 4 * margin(0.05)
    assert!((margins[1] / margins[0] - 4.0).abs() < 1e-4);
    assert!((margins[2] / margins[1] - 4.0).abs() < 1e-4);
    // Higher beta strictly amplifies gradient weight magnitude at small/moderate margin
    assert!(coeff_norms[0] < coeff_norms[1]);
}

#[test]
fn deep_23_simpo_gamma_target_margin_sensitivity_and_monotonic_loss() {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    let mut losses = Vec::new();
    for gamma in [0.0_f32, 0.5, 1.5, 3.0] {
        let chosen = Parameter::new(Tensor::from_slice_f32(&dev, &[-1.2_f32, -0.9], [2]).unwrap());
        let rejected =
            Parameter::new(Tensor::from_slice_f32(&dev, &[-1.5_f32, -1.3], [2]).unwrap());
        let loss = simpo_loss(&chosen.var(), &rejected.var(), 2.0, gamma).unwrap();
        let loss_val = loss.data().item_f32().unwrap();
        losses.push(loss_val);

        loss.backward().unwrap();
        let g_c = chosen.grad().unwrap().to_vec_f32().unwrap();
        let g_r = rejected.grad().unwrap().to_vec_f32().unwrap();
        // Minimizing loss increases chosen_logp (negative grad) and decreases rejected_logp
        // (positive grad)
        assert!(
            g_c.iter().all(|&g| g < 0.0),
            "SimPO chosen grad must be < 0"
        );
        assert!(
            g_r.iter().all(|&g| g > 0.0),
            "SimPO rejected grad must be > 0"
        );
    }
    for w in losses.windows(2) {
        assert!(
            w[0] < w[1],
            "SimPO loss must increase strictly monotonically with target margin gamma: {losses:?}"
        );
    }
}

#[test]
fn deep_24_orpo_lambda_zero_reduces_identically_to_pure_sft_nll() {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    let nll = Parameter::new(Tensor::from_slice_f32(&dev, &[2.345_f32], [1]).unwrap());
    let chosen_lp = Parameter::new(Tensor::from_slice_f32(&dev, &[-1.1_f32, -0.8], [2]).unwrap());
    let rejected_lp = Parameter::new(Tensor::from_slice_f32(&dev, &[-0.9_f32, -0.7], [2]).unwrap());

    let loss_zero = orpo_loss(&nll.var(), &chosen_lp.var(), &rejected_lp.var(), 0.0).unwrap();
    let val_zero = loss_zero.data().item_f32().unwrap();
    assert!(
        (val_zero - 2.345).abs() < 1e-6,
        "ORPO with lambda=0 must equal pure SFT NLL, got {val_zero}"
    );
    loss_zero.backward().unwrap();
    if let Some(g_rej) = rejected_lp.grad() {
        let g_vec = g_rej.to_vec_f32().unwrap();
        assert!(
            g_vec.iter().all(|&g| g == 0.0),
            "ORPO with lambda=0 must have zero gradient on rejected logprobs: {g_vec:?}"
        );
    }

    // Positive lambda adds strictly positive odds-ratio loss proportional to lambda
    let nll_a = Variable::constant(Tensor::from_slice_f32(&dev, &[2.345_f32], [1]).unwrap());
    let c_a = Variable::constant(Tensor::from_slice_f32(&dev, &[-1.1_f32, -0.8], [2]).unwrap());
    let r_a = Variable::constant(Tensor::from_slice_f32(&dev, &[-0.9_f32, -0.7], [2]).unwrap());
    let val_l1 = orpo_loss(&nll_a, &c_a, &r_a, 0.1)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let val_l2 = orpo_loss(&nll_a, &c_a, &r_a, 0.5)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!(val_zero < val_l1 && val_l1 < val_l2);
}

#[test]
fn deep_25_dpo_step_batch_empty_batch_rejected_cleanly() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        7025,
    ));
    let mut tr = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();
    assert!(dpo_step_batch(&mut tr, &[], 0.1, 1e-3).is_err());
}

// ================================================================================================
// Section 6: Tokenizer Cache Invalidation, Chat Templates, Plan Monotonicity & OOM Backoff
// ================================================================================================

#[test]
fn deep_26_tok_cache_invalidation_on_content_size_maxseq_system_and_tokenizer_change() {
    let tmp = tempfile::tempdir().unwrap();
    let src_path = tmp.path().join("train.jsonl");
    let cache_dir = tmp.path().join("cache");
    let tok = make_wordlevel_tokenizer(64);
    let tmpl = ChatTemplate::fallback_chatml();

    fs::write(
        &src_path,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"},{\"role\":\"assistant\",\"\
         content\":\"alpha\"}]}\n",
    )
    .unwrap();

    // 1. Initial build -> miss
    let (ds1, p1, hit1) = load_or_build_tokenized_dataset(
        &src_path,
        &cache_dir,
        &tok,
        "tok-v1",
        &tmpl,
        "tmpl-v1",
        Some(2),
        128,
    )
    .unwrap();
    assert!(!hit1);
    assert_eq!(ds1.len(), 1);

    // 2. Identical call -> hit
    let (_, p2, hit2) = load_or_build_tokenized_dataset(
        &src_path,
        &cache_dir,
        &tok,
        "tok-v1",
        &tmpl,
        "tmpl-v1",
        Some(2),
        128,
    )
    .unwrap();
    assert!(hit2);
    assert_eq!(p1, p2);

    // 3. Same-byte-size content modification ("alpha" -> "gamma", both 5 bytes!) -> miss
    fs::write(
        &src_path,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"},{\"role\":\"assistant\",\"\
         content\":\"gamma\"}]}\n",
    )
    .unwrap();
    let (_, p3, hit3) = load_or_build_tokenized_dataset(
        &src_path,
        &cache_dir,
        &tok,
        "tok-v1",
        &tmpl,
        "tmpl-v1",
        Some(2),
        128,
    )
    .unwrap();
    assert!(!hit3, "same-size content change must invalidate cache");
    assert_ne!(p1, p3);

    // 4. Size change (2 rows) -> miss
    fs::write(
        &src_path,
        concat!(
            r#"{"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"gamma"}]}"#,
            "\n",
            r#"{"messages":[{"role":"user","content":"world"},{"role":"assistant","content":"delta"}]}"#,
            "\n",
        ),
    )
    .unwrap();
    let (ds4, _, hit4) = load_or_build_tokenized_dataset(
        &src_path,
        &cache_dir,
        &tok,
        "tok-v1",
        &tmpl,
        "tmpl-v1",
        Some(2),
        128,
    )
    .unwrap();
    assert!(!hit4);
    assert_eq!(ds4.len(), 2);

    // 5. max_seq_len change -> miss
    let (_, _, hit5) = load_or_build_tokenized_dataset(
        &src_path,
        &cache_dir,
        &tok,
        "tok-v1",
        &tmpl,
        "tmpl-v1",
        Some(2),
        64,
    )
    .unwrap();
    assert!(!hit5, "max_seq_len change must miss");

    // 6. System prompt change on template -> miss
    let tmpl_sys = tmpl.with_system_prompt(Some("Be helpful."));
    let (_, _, hit6) = load_or_build_tokenized_dataset(
        &src_path,
        &cache_dir,
        &tok,
        "tok-v1",
        &tmpl_sys,
        "tmpl-v1",
        Some(2),
        128,
    )
    .unwrap();
    assert!(!hit6, "system prompt change must miss");

    // 7. Tokenizer fingerprint change -> miss
    let (_, _, hit7) = load_or_build_tokenized_dataset(
        &src_path,
        &cache_dir,
        &tok,
        "tok-v2",
        &tmpl,
        "tmpl-v1",
        Some(2),
        128,
    )
    .unwrap();
    assert!(!hit7, "tokenizer fingerprint change must miss");
}

#[test]
fn deep_27_chat_template_edge_cases_empty_system_multiturn_cjk_emoji_and_tool_roles() {
    let tok = make_wordlevel_tokenizer(64);
    let tmpl = ChatTemplate::fallback_chatml();

    // 1. Empty system prompt vs None
    let msgs_empty_sys = vec![
        ChatMessage {
            role: "system".to_owned(),
            content: String::new(),
        },
        ChatMessage {
            role: "user".to_owned(),
            content: "hello".to_owned(),
        },
        ChatMessage {
            role: "assistant".to_owned(),
            content: "world".to_owned(),
        },
    ];
    let ex_empty_sys = tmpl
        .tokenize_messages_with_mask(&tok, &msgs_empty_sys, 128)
        .unwrap();
    assert!(supervised_count(&ex_empty_sys) > 0);

    // 2. 6-turn alternating user/assistant with Unicode CJK, emoji, and tool role
    let multi = vec![
        ChatMessage {
            role: "user".to_owned(),
            content: "你好世界 🚀🔥".to_owned(),
        },
        ChatMessage {
            role: "assistant".to_owned(),
            content: "alpha".to_owned(),
        },
        ChatMessage {
            role: "tool".to_owned(),
            content: "result".to_owned(),
        },
        ChatMessage {
            role: "assistant".to_owned(),
            content: "beta".to_owned(),
        },
        ChatMessage {
            role: "user".to_owned(),
            content: "gamma".to_owned(),
        },
        ChatMessage {
            role: "assistant".to_owned(),
            content: "delta".to_owned(),
        },
    ];
    let rendered = tmpl.render(&multi, false).unwrap();
    assert!(rendered.contains("你好世界 🚀🔥"));
    assert!(rendered.contains("tool"));
    let ex_multi = tmpl.tokenize_messages_with_mask(&tok, &multi, 256).unwrap();
    let sup = supervised_count(&ex_multi);
    assert!(
        sup > 0 && sup < ex_multi.targets.len(),
        "multi-turn masking must supervise assistant turns while masking user/tool turns: \
         sup={sup}, total={}",
        ex_multi.targets.len()
    );

    // 3. Zero assistant turns must be cleanly rejected
    let no_asst = vec![ChatMessage {
        role: "user".to_owned(),
        content: "hello".to_owned(),
    }];
    assert!(
        tmpl.tokenize_messages_with_mask(&tok, &no_asst, 128)
            .is_err()
    );

    // 4. Empty message list must be rejected
    assert!(tmpl.tokenize_messages_with_mask(&tok, &[], 128).is_err());
    assert!(tmpl.encode_generation_prompt(&tok, &[]).is_err());
}

#[test]
fn deep_28_plan_vram_monotonicity_batch_seqlen_hidden_layers_and_rank() {
    let make_cfg = |hidden: usize, layers: usize| CausalLmConfig {
        family: CausalLmFamily::Qwen3,
        model_type: "qwen3".to_owned(),
        vocab_size: 32_000,
        hidden_size: hidden,
        intermediate_size: hidden * 3,
        num_hidden_layers: layers,
        num_attention_heads: hidden / 64,
        num_key_value_heads: (hidden / 64).max(2) / 2,
        head_dim: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 4096,
        tie_word_embeddings: false,
        attention_bias: false,
        has_qk_norm: true,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };
    let base_req = TrainPlanRequest {
        mode: TrainPlanMode::Sft,
        quant: BaseQuantMode::Bf16,
        rank: 16,
        targets: LoraTarget::all(),
        layer_range: None,
        batch_size: 8,
        micro_batch: 1,
        max_seq_len: 512,
        optim_8bit: false,
        local_vram_budget_bytes: 64 * 1024 * 1024 * 1024,
        num_examples: 1000,
        epochs: 1,
        group_size: 1,
        cartridge_slots: 0,
        router_layers: 0,
    };
    let base_cfg = make_cfg(512, 8);

    // Axis 1: micro_batch 1 < 2 < 4 < 8
    let mb_bytes: Vec<usize> = [1, 2, 4, 8]
        .iter()
        .map(|&mb| {
            let mut r = base_req.clone();
            r.micro_batch = mb;
            estimate_training_plan(&base_cfg, &r)
                .unwrap()
                .peak_vram_bytes
        })
        .collect();
    assert!(
        mb_bytes.windows(2).all(|w| w[0] < w[1]),
        "micro_batch not monotonic: {mb_bytes:?}"
    );

    // Axis 2: max_seq_len 256 < 512 < 1024 < 2048
    let seq_bytes: Vec<usize> = [256, 512, 1024, 2048]
        .iter()
        .map(|&s| {
            let mut r = base_req.clone();
            r.max_seq_len = s;
            estimate_training_plan(&base_cfg, &r)
                .unwrap()
                .peak_vram_bytes
        })
        .collect();
    assert!(
        seq_bytes.windows(2).all(|w| w[0] < w[1]),
        "max_seq_len not monotonic: {seq_bytes:?}"
    );

    // Axis 3: hidden_size 256 < 512 < 1024
    let hid_bytes: Vec<usize> = [256, 512, 1024]
        .iter()
        .map(|&h| {
            estimate_training_plan(&make_cfg(h, 8), &base_req)
                .unwrap()
                .peak_vram_bytes
        })
        .collect();
    assert!(
        hid_bytes.windows(2).all(|w| w[0] < w[1]),
        "hidden_size not monotonic: {hid_bytes:?}"
    );

    // Axis 4: num_hidden_layers 4 < 8 < 16
    let lay_bytes: Vec<usize> = [4, 8, 16]
        .iter()
        .map(|&l| {
            estimate_training_plan(&make_cfg(512, l), &base_req)
                .unwrap()
                .peak_vram_bytes
        })
        .collect();
    assert!(
        lay_bytes.windows(2).all(|w| w[0] < w[1]),
        "layers not monotonic: {lay_bytes:?}"
    );

    // Axis 5: rank 4 < 16 < 64
    let rank_bytes: Vec<usize> = [4, 16, 64]
        .iter()
        .map(|&rk| {
            let mut r = base_req.clone();
            r.rank = rk;
            estimate_training_plan(&base_cfg, &r)
                .unwrap()
                .peak_vram_bytes
        })
        .collect();
    assert!(
        rank_bytes.windows(2).all(|w| w[0] < w[1]),
        "rank not monotonic: {rank_bytes:?}"
    );
}

#[test]
fn deep_29_plan_router_cartridge_and_quant_ordering() {
    let cfg = CausalLmConfig {
        family: CausalLmFamily::Qwen3,
        model_type: "qwen3".to_owned(),
        vocab_size: 32_000,
        hidden_size: 1024,
        intermediate_size: 3072,
        num_hidden_layers: 16,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        head_dim: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 4096,
        tie_word_embeddings: false,
        attention_bias: false,
        has_qk_norm: true,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };
    let req_with = |mode, quant, optim_8bit, router_layers, cartridge_slots| TrainPlanRequest {
        mode,
        quant,
        rank: 16,
        targets: LoraTarget::all(),
        layer_range: None,
        batch_size: 4,
        micro_batch: 1,
        max_seq_len: 512,
        optim_8bit,
        local_vram_budget_bytes: 32 * 1024 * 1024 * 1024,
        num_examples: 500,
        epochs: 1,
        group_size: 1,
        cartridge_slots,
        router_layers,
    };

    // Quantization ordering: Q4 < Q8 < BF16
    let p_q4 = estimate_training_plan(
        &cfg,
        &req_with(
            TrainPlanMode::Sft,
            BaseQuantMode::Q4 { group_size: 64 },
            false,
            0,
            0,
        ),
    )
    .unwrap();
    let p_q8 = estimate_training_plan(
        &cfg,
        &req_with(
            TrainPlanMode::Sft,
            BaseQuantMode::Q8 { group_size: 64 },
            false,
            0,
            0,
        ),
    )
    .unwrap();
    let p_bf16 = estimate_training_plan(
        &cfg,
        &req_with(TrainPlanMode::Sft, BaseQuantMode::Bf16, false, 0, 0),
    )
    .unwrap();
    assert!(p_q4.base_model_bytes < p_q8.base_model_bytes);
    assert!(p_q8.base_model_bytes < p_bf16.base_model_bytes);

    // 8-bit AdamW < FP32 AdamW optimizer bytes
    let p_8bit = estimate_training_plan(
        &cfg,
        &req_with(TrainPlanMode::Sft, BaseQuantMode::Bf16, true, 0, 0),
    )
    .unwrap();
    assert!(p_8bit.optimizer_state_bytes < p_bf16.optimizer_state_bytes);

    // Router depth truncation: 4 layers < 16 layers
    let r4 = estimate_training_plan(
        &cfg,
        &req_with(TrainPlanMode::Router, BaseQuantMode::Bf16, false, 4, 0),
    )
    .unwrap();
    let r16 = estimate_training_plan(
        &cfg,
        &req_with(TrainPlanMode::Router, BaseQuantMode::Bf16, false, 16, 0),
    )
    .unwrap();
    assert!(r4.base_model_bytes < r16.base_model_bytes);

    // Cartridge trainable params scale strictly with slot count
    let c16 = estimate_training_plan(
        &cfg,
        &req_with(TrainPlanMode::Cartridge, BaseQuantMode::Bf16, false, 0, 16),
    )
    .unwrap();
    let c64 = estimate_training_plan(
        &cfg,
        &req_with(TrainPlanMode::Cartridge, BaseQuantMode::Bf16, false, 0, 64),
    )
    .unwrap();
    assert_eq!(c64.trainable_params, c16.trainable_params * 4);
}

#[test]
fn deep_30_oom_backoff_exhaustion_and_atomic_dir_clean_replacement() {
    // 1. OOM backoff exhausting from 16 -> 8 -> 4 -> 2 -> 1 -> Err(OutOfMemory)
    let mut seq = Vec::new();
    let err: tensa_lm_train::Result<((), usize)> = run_with_oom_backoff(16, |mb| {
        seq.push(mb);
        Err(tensa_lm_train::LmTrainError::OutOfMemory(format!(
            "oom at {mb}"
        )))
    });
    assert!(err.is_err());
    assert_eq!(seq, vec![16, 8, 4, 2, 1]);

    // 2. OOM backoff recovering at mb=1
    let mut seq2 = Vec::new();
    let (val, used) = run_with_oom_backoff(4, |mb| {
        seq2.push(mb);
        if mb > 1 {
            Err(tensa_lm_train::LmTrainError::OutOfMemory("oom".to_owned()))
        } else {
            Ok("ok")
        }
    })
    .unwrap();
    assert_eq!(val, "ok");
    assert_eq!(used, 1);
    assert_eq!(seq2, vec![4, 2, 1]);

    // 3. Repeated write_atomic_dir leaves zero stale .tmp / .old directories
    let tmp = tempfile::tempdir().unwrap();
    let target = tmp.path().join("ckpt_atomic");
    for round in 0..5_u32 {
        let payload = format!("round-{round}");
        write_atomic_dir(&target, &[("state.bin", payload.as_bytes())]).unwrap();
        assert_eq!(
            fs::read_to_string(target.join("state.bin")).unwrap(),
            payload
        );
    }
    let entries: Vec<String> = fs::read_dir(tmp.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(
        entries,
        vec!["ckpt_atomic".to_owned()],
        "atomic dir replacement leaked sibling temp/backup dirs: {entries:?}"
    );
}
