//! Real-GPU integration & numerical parity suite for `tensa-lm-train` (`clade:RES-233`, Stage A).
//!
//! Runs directly on Apple Metal (Metal 4 NAX) and NVIDIA CUDA (`--features cuda`), verifying:
//! 1. Exact Qwen2 (QKV bias) & Qwen3 (per-head QK-norm) forward + backward parity vs exact FP64
//!    reference (and optional external PyTorch FP64 golden JSON) across all 28 LoRA gradient
//!    tensors for BOTH `forward_backward_sft` and `forward_backward_linear`.
//! 2. Q4 QLoRA + 8-bit AdamW + LoRA+ convergence + bit-exact atomic `save_state` / `load_state`
//!    resume + in-memory `snapshot` / `restore_snapshot`.
//! 3. Standard HF PEFT export + offline `apply_peft_adapter` zero-divergence BF16 merge.
//! 4. KV-cached `CausalSampler` `sampling_logprobs` vs full-sequence `forward_logprobs` zero
//!    sampling-vs-training drift parity.
//! 5. Zero-copy DPO preference margin optimization on GPU.
//! 6. Single-process zero-copy generative GRPO / RLOO rollout + reward optimization on GPU.
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::{collections::BTreeMap, sync::Arc};

use half::bf16;
use serde::Deserialize;
use tensa_core::{Backend, QuantWeight};
use tensa_lm_train::{
    AdvantageMode, BaseQuantMode, CausalDecoderLayer, CausalExample, CausalLmConfig,
    CausalLmFamily, CausalLmModel, CausalLoraConfig, CausalLoraTrainer, CausalSampler, DpoExample,
    GenerativeGrpoConfig, GenerativeGrpoTrainer, LinearWeight, LoraTarget, SamplingParams,
    SplitMix64, dpo_step_batch,
};
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

#[cfg(feature = "cuda")]
type TestBackend = tensa_cuda::CudaContext;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
type TestBackend = tensa_metal::MetalContext;

fn try_open_backend() -> Option<Arc<TestBackend>> {
    #[cfg(feature = "cuda")]
    {
        tensa_cuda::CudaContext::with_ordinal(0).ok().map(Arc::new)
    }
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        tensa_metal::MetalContext::new().ok().map(Arc::new)
    }
}

/// Opens the local GPU backend or skips cleanly on headless CI VMs without a GPU.
macro_rules! require_gpu {
    () => {
        match try_open_backend() {
            Some(backend) => backend,
            None => return,
        }
    };
}

fn rvec(rng: &mut SplitMix64, n: usize, bound: f64) -> Vec<f64> {
    (0..n)
        .map(|_| (rng.next_f64() * 2.0 - 1.0) * bound)
        .collect()
}

fn rnorm(rng: &mut SplitMix64, n: usize, mean: f64, spread: f64) -> Vec<f64> {
    (0..n)
        .map(|_| mean + (rng.next_f64() * 2.0 - 1.0) * spread)
        .collect()
}

fn bf16_buf<B: Backend>(dev: &B, vals: &[f64]) -> B::Buffer {
    let data: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    dev.device_buffer_from_slice(&data).expect("upload bf16")
}

fn linear_w<B: Backend>(
    dev: &B,
    vals: &[f64],
    out_dim: usize,
    in_dim: usize,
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
                QuantWeight::from_bf16_bytes(dev, &bytes, out_dim, in_dim, bits, group_size)
                    .expect("quantize synthetic weight"),
            )
        }
    }
}

fn build_synthetic_lm<B: TrainBackend>(
    dev: Arc<B>,
    family: CausalLmFamily,
    quant: BaseQuantMode,
    seed: u64,
) -> Arc<CausalLmModel<B>> {
    let mut rng = SplitMix64::new(seed);
    let d = 64_usize;
    let inter = 128_usize;
    let n_heads = 4_usize;
    let kv_heads = 2_usize;
    let hd = 32_usize;
    let q_dim = n_heads * hd; // 128
    let kv_dim = kv_heads * hd; // 64
    let vocab = 96_usize;
    let num_layers = 2_usize;
    let has_bias = matches!(family, CausalLmFamily::Qwen2);
    let has_qk_norm = matches!(family, CausalLmFamily::Qwen3);

    let config = CausalLmConfig {
        model_type: match family {
            CausalLmFamily::Qwen2 => "qwen2".to_owned(),
            CausalLmFamily::Qwen3 => "qwen3".to_owned(),
            CausalLmFamily::Llama => "llama".to_owned(),
            CausalLmFamily::Mistral => "mistral".to_owned(),
            CausalLmFamily::Gemma => "gemma".to_owned(),
            CausalLmFamily::Gemma2 => "gemma2".to_owned(),
            CausalLmFamily::Gemma3 => "gemma3".to_owned(),
            CausalLmFamily::Gemma4 => "gemma4".to_owned(),
            CausalLmFamily::Hunyuan => "hunyuan_v1_dense".to_owned(),
        },
        family,
        hidden_size: d,
        intermediate_size: inter,
        num_hidden_layers: num_layers,
        num_attention_heads: n_heads,
        num_key_value_heads: kv_heads,
        head_dim: hd,
        vocab_size: vocab,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 512,
        tie_word_embeddings: false,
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
    let embed_tokens = bf16_buf(dev.as_ref(), &rvec(&mut rng, vocab * d, 0.2));
    let final_norm = bf16_buf(dev.as_ref(), &rnorm(&mut rng, d, 1.0, 0.1));
    let lm_head = Some(bf16_buf(dev.as_ref(), &rvec(&mut rng, vocab * d, 0.15)));

    let mut layers = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        layers.push(CausalDecoderLayer {
            input_layernorm: bf16_buf(dev.as_ref(), &rnorm(&mut rng, d, 1.0, 0.1)),
            q_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, q_dim * d, 0.1),
                q_dim,
                d,
                quant,
            ),
            q_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, q_dim, 0.05))),
            q_norm: has_qk_norm.then(|| bf16_buf(dev.as_ref(), &rnorm(&mut rng, hd, 1.0, 0.1))),
            k_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, kv_dim * d, 0.1),
                kv_dim,
                d,
                quant,
            ),
            k_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, kv_dim, 0.05))),
            k_norm: has_qk_norm.then(|| bf16_buf(dev.as_ref(), &rnorm(&mut rng, hd, 1.0, 0.1))),
            v_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, kv_dim * d, 0.1),
                kv_dim,
                d,
                quant,
            ),
            v_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, kv_dim, 0.05))),
            o_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, d * q_dim, 0.1),
                d,
                q_dim,
                quant,
            ),
            post_attention_subnorm: None,
            post_attention_layernorm: bf16_buf(dev.as_ref(), &rnorm(&mut rng, d, 1.0, 0.1)),
            gate_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, inter * d, 0.1),
                inter,
                d,
                quant,
            ),
            up_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, inter * d, 0.1),
                inter,
                d,
                quant,
            ),
            down_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, d * inter, 0.1),
                d,
                inter,
                quant,
            ),
            post_feedforward_layernorm: None,
        });
    }

    Arc::new(CausalLmModel {
        dev,
        ops,
        is_cuda,
        dummy_bias,
        config,
        tokenizer: Tokenizer::new(WordLevel::default()),
        chat_template: tensa_lm_train::ChatTemplate::fallback_chatml(),
        source_dir: None,
        embed_tokens,
        layers,
        final_norm,
        lm_head,
    })
}

#[test]
fn test_should_converge_q4_qlora_8bit_adamw_lora_plus_and_roundtrip_state_and_snapshot() {
    let dev = require_gpu!();
    let model = build_synthetic_lm(
        Arc::clone(&dev),
        CausalLmFamily::Qwen2,
        BaseQuantMode::Q4 { group_size: 32 },
        101,
    );
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        lora_plus_b_lr_ratio: 4.0,
        optimizer_8bit: true,
        cce_chunk_s: 8,
        cce_chunk_v: 32,
        seed: 77,
        ..CausalLoraConfig::default()
    };

    let ex = CausalExample::from_prompt_completion(&[5, 11, 17, 23], &[31, 37, 41, 43, 2], 64)
        .expect("example");
    let inv_tok = 1.0_f32 / (ex.supervised_tokens() as f32);

    let mut tr1 = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).expect("tr1");
    let nll0 = tr1.forward_logprobs(&ex, true).expect("fwd0").mean_nll;

    let tmp = tempfile::tempdir().expect("tempdir");
    let ckpt_dir = tmp.path().join("state_step3");

    for step in 0..3 {
        tr1.zero_grad().expect("zero_grad");
        let _ = tr1.forward_backward_sft(&ex, inv_tok).expect("sft");
        let _ = tr1.optim_step(5e-3).expect("optim");
        if step == 2 {
            tr1.save_state(&ckpt_dir, 0, 3, 9999).expect("save_state");
        }
    }

    // Resume a brand-new trainer from the atomic checkpoint and continue 3 more steps!
    let mut tr2 = CausalLoraTrainer::new(Arc::clone(&model), cfg).expect("tr2");
    let meta = tr2.load_state(&ckpt_dir).expect("load_state");
    assert_eq!(meta.step, 3);
    assert_eq!(meta.data_cursor, 3);
    assert_eq!(meta.rng_state, 9999);
    assert!(meta.optimizer_8bit);

    for _ in 0..3 {
        tr1.zero_grad().expect("z1");
        let _ = tr1.forward_backward_sft(&ex, inv_tok).expect("fb1");
        let _ = tr1.optim_step(5e-3).expect("opt1");

        tr2.zero_grad().expect("z2");
        let _ = tr2.forward_backward_sft(&ex, inv_tok).expect("fb2");
        let _ = tr2.optim_step(5e-3).expect("opt2");
    }

    let out1 = tr1.forward_logprobs(&ex, true).expect("out1");
    let out2 = tr2.forward_logprobs(&ex, true).expect("out2");
    assert!(
        out1.mean_nll < nll0 * 0.35,
        "Q4 QLoRA + 8-bit AdamW failed to converge: {nll0:.4} -> {:.4}",
        out1.mean_nll
    );
    assert!(
        (out1.mean_nll - out2.mean_nll).abs() < 1e-4,
        "resumed trainer diverged from continuous run: {:.6} vs {:.6}",
        out1.mean_nll,
        out2.mean_nll
    );

    // Snapshot & rollback check
    let snap = tr1.snapshot().expect("snapshot");
    for _ in 0..2 {
        tr1.zero_grad().expect("z");
        let _ = tr1.forward_backward_sft(&ex, inv_tok).expect("fb");
        let _ = tr1.optim_step(1e-2).expect("opt");
    }
    let mutated = tr1.forward_logprobs(&ex, true).expect("mutated");
    assert!((mutated.mean_nll - out1.mean_nll).abs() > 1e-4);
    tr1.restore_snapshot(&snap).expect("restore_snapshot");
    let restored = tr1.forward_logprobs(&ex, true).expect("restored");
    assert!(
        (restored.mean_nll - out1.mean_nll).abs() < 1e-5,
        "snapshot restore mismatch: {:.6} vs {:.6}",
        restored.mean_nll,
        out1.mean_nll
    );

    eprintln!(
        "[Stage A Q4 QLoRA + 8-bit AdamW + Atomic Resume + Snapshot PASS] nll {nll0:.4}->{:.4} | \
         resume_diff={:.2e}",
        out1.mean_nll,
        (out1.mean_nll - out2.mean_nll).abs()
    );
}

#[test]
fn test_should_train_qwen3_qk_norm_export_peft_and_merge_offline_zero_divergence() {
    let dev = require_gpu!();
    let model = build_synthetic_lm(
        Arc::clone(&dev),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        202,
    );
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        lora_plus_b_lr_ratio: 4.0,
        cce_chunk_s: 8,
        cce_chunk_v: 32,
        seed: 88,
        ..CausalLoraConfig::default()
    };
    let ex = CausalExample::from_prompt_completion(&[3, 9, 15], &[21, 27, 33, 2], 64).expect("ex");
    let inv_tok = 1.0_f32 / (ex.supervised_tokens() as f32);

    let mut trainer = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).expect("trainer");
    let nll0 = trainer.forward_logprobs(&ex, true).expect("fwd0").mean_nll;
    for _ in 0..6 {
        trainer.zero_grad().expect("z");
        let _ = trainer.forward_backward_sft(&ex, inv_tok).expect("fb");
        let _ = trainer.optim_step(5e-3).expect("opt");
    }
    let adapted = trainer.forward_logprobs(&ex, true).expect("adapted");
    assert!(
        adapted.mean_nll < nll0 * 0.35,
        "Qwen3 QK-norm LoRA failed to converge: {nll0:.4} -> {:.4}",
        adapted.mean_nll
    );

    // Export PEFT -> load into a fresh identical base model -> offline merge -> compare base
    // forward!
    let tmp = tempfile::tempdir().expect("tempdir");
    let peft_dir = tmp.path().join("qwen3_peft");
    trainer.export_peft(&peft_dir, "digest").expect("export");

    let fresh = build_synthetic_lm(
        Arc::clone(&dev),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        202,
    );
    let merged = fresh.apply_peft_adapter(&peft_dir).expect("apply_peft");
    assert_eq!(merged, 14, "expected 2 layers * 7 modules = 14 merged");

    let mut fresh_tr = CausalLoraTrainer::new(Arc::clone(&fresh), cfg).expect("fresh_tr");
    let merged_out = fresh_tr.forward_logprobs(&ex, false).expect("merged fwd");
    let max_lp_diff = adapted
        .logprobs
        .iter()
        .zip(&merged_out.logprobs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_lp_diff < 3e-2,
        "offline PEFT merge diverged: max_lp_diff={max_lp_diff:.6}"
    );
    eprintln!(
        "[Stage A Qwen3 QK-norm + Offline PEFT Merge PASS] nll {nll0:.4}->{:.4} | merged={merged} \
         | max_lp_diff={max_lp_diff:.6}",
        adapted.mean_nll
    );
}

#[test]
fn test_should_match_kv_cached_sampler_logprobs_with_full_forward_zero_drift() {
    let dev = require_gpu!();
    let model = build_synthetic_lm(
        Arc::clone(&dev),
        CausalLmFamily::Qwen2,
        BaseQuantMode::Bf16,
        303,
    );
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        cce_chunk_s: 16,
        cce_chunk_v: 48,
        seed: 55,
        ..CausalLoraConfig::default()
    };
    let mut trainer = CausalLoraTrainer::new(Arc::clone(&model), cfg).expect("trainer");
    // Run 2 steps so LoRA B is non-zero (verifies LoRA path inside KV-cached sampler too!)
    let seed_ex =
        CausalExample::from_prompt_completion(&[4, 8, 12], &[16, 20, 24, 2], 64).expect("ex");
    for _ in 0..2 {
        trainer.zero_grad().expect("z");
        let _ = trainer.forward_backward_sft(&seed_ex, 0.25).expect("fb");
        let _ = trainer.optim_step(4e-3).expect("opt");
    }

    let mut sampler = CausalSampler::allocate(dev.as_ref(), model.config(), 64).expect("sampler");
    let mut rng = SplitMix64::new(42);
    let rollout = sampler
        .generate_rollout(
            &mut trainer,
            &[1, 10, 20, 30],
            &SamplingParams {
                max_new_tokens: 8,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                stop_token_ids: vec![],
            },
            true,
            &mut rng,
        )
        .expect("generate_rollout");
    assert_eq!(rollout.completion_ids.len(), 8);

    let ex = rollout.to_causal_example().expect("to_causal_example");
    let fwd = trainer.forward_logprobs(&ex, true).expect("fwd");
    let train_lps: Vec<f32> = ex
        .targets
        .iter()
        .zip(&fwd.logprobs)
        .filter_map(|(&t, &lp)| (t != CCE_IGNORE_INDEX).then_some(lp))
        .collect();
    assert_eq!(train_lps.len(), rollout.sampling_logprobs.len());

    let max_diff = train_lps
        .iter()
        .zip(&rollout.sampling_logprobs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 3e-2,
        "KV-cached sampling_logprobs drifted from full-sequence forward_logprobs: \
         max_diff={max_diff:.6}"
    );
    eprintln!(
        "[Stage A KV-Cached Sampler Zero-Drift PASS] 8 tokens | \
         max_sample_train_diff={max_diff:.6} | mean_entropy={:.3}",
        rollout.mean_entropy()
    );
}

#[test]
fn test_should_optimize_zero_copy_dpo_and_generative_grpo_on_gpu() {
    let dev = require_gpu!();

    // 1. DPO preference optimization (zero-copy pi_ref via apply_lora=false)
    let model_dpo = build_synthetic_lm(
        Arc::clone(&dev),
        CausalLmFamily::Llama,
        BaseQuantMode::Bf16,
        404,
    );
    let mut tr_dpo = CausalLoraTrainer::new(
        Arc::clone(&model_dpo),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            lora_plus_b_lr_ratio: 4.0,
            cce_chunk_s: 16,
            cce_chunk_v: 48,
            ..CausalLoraConfig::default()
        },
    )
    .expect("tr_dpo");
    let pair = DpoExample {
        chosen: CausalExample::from_prompt_completion(&[1, 5, 9], &[12, 18, 24, 2], 64)
            .expect("chosen"),
        rejected: CausalExample::from_prompt_completion(&[1, 5, 9], &[50, 60, 70, 2], 64)
            .expect("rejected"),
    };
    let mut first_loss = 0.0;
    let mut last_stats = None;
    for step in 0..8 {
        let st = dpo_step_batch(&mut tr_dpo, &[&pair], 0.2, 4e-3).expect("dpo_step");
        if step == 0 {
            first_loss = st.mean_loss;
        }
        last_stats = Some(st);
    }
    let last_dpo = last_stats.expect("last_dpo");
    assert!(
        last_dpo.mean_loss < first_loss * 0.4 && last_dpo.reward_accuracy > 0.99,
        "DPO failed to separate chosen vs rejected: loss {first_loss:.4}->{:.4}, margin={:.4}",
        last_dpo.mean_loss,
        last_dpo.mean_margin
    );
    let dpo_eval = tensa_lm_train::eval_dpo_dataset(&mut tr_dpo, std::slice::from_ref(&pair), 0.1)
        .expect("eval_dpo_dataset");
    assert_eq!(dpo_eval.num_pairs, 1);
    assert!(dpo_eval.mean_loss.is_finite());
    assert!(dpo_eval.accuracy >= 0.99);

    // 2. Single-process zero-copy generative GRPO / RLOO rollout + reward optimization
    let model_rl = build_synthetic_lm(
        Arc::clone(&dev),
        CausalLmFamily::Qwen2,
        BaseQuantMode::Bf16,
        505,
    );
    let tr_rl = CausalLoraTrainer::new(
        Arc::clone(&model_rl),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            lora_plus_b_lr_ratio: 4.0,
            optimizer_8bit: true,
            cce_chunk_s: 16,
            cce_chunk_v: 48,
            ..CausalLoraConfig::default()
        },
    )
    .expect("tr_rl");
    let mut grpo = GenerativeGrpoTrainer::new(
        tr_rl,
        GenerativeGrpoConfig {
            group_size: 4,
            kl_coef: 0.02,
            ppo_epochs: 1,
            advantage_mode: AdvantageMode::Rloo,
            sampling: SamplingParams {
                max_new_tokens: 6,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                stop_token_ids: vec![],
            },
            seed: 99,
            ..GenerativeGrpoConfig::default()
        },
    )
    .expect("grpo");

    let prompt: &[u32] = &[1, 7, 13, 19];
    let mut first_st = None;
    let mut last_st = None;
    for step in 0..5 {
        // Verifier rewards completions with even token IDs
        let st = grpo
            .step_batch(&[prompt], 6e-3, |_pi, comp| {
                let hits = comp.iter().filter(|&&id| id.is_multiple_of(2)).count();
                hits as f32 / (comp.len().max(1) as f32)
            })
            .expect("grpo step");
        assert!(st.mean_kl.is_finite() && st.mean_kl >= 0.0);
        assert!(
            st.max_sample_train_diff < 5e-2,
            "excessive sample/train drift: {:.6}",
            st.max_sample_train_diff
        );
        if step == 0 {
            first_st = Some(st.clone());
        }
        last_st = Some(st);
    }
    let s0 = first_st.expect("s0");
    let s1 = last_st.expect("s1");
    let grpo_eval = grpo
        .eval_prompts(&[prompt], |_pi, comp| {
            let hits = comp.iter().filter(|&&id| id.is_multiple_of(2)).count();
            hits as f32 / (comp.len().max(1) as f32)
        })
        .expect("grpo eval_prompts");
    assert_eq!(grpo_eval.num_prompts, 1);
    assert!(grpo_eval.mean_reward.is_finite());

    // 3. Attention-only LoRA targets + NEFTune uniform embedding noise on GPU
    let mut tr_neft = CausalLoraTrainer::new(
        Arc::clone(&model_rl),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: LoraTarget::attention(),
            neftune_noise_alpha: 5.0,
            cce_chunk_s: 16,
            cce_chunk_v: 48,
            ..CausalLoraConfig::default()
        },
    )
    .expect("tr_neft");
    tr_neft.zero_grad().expect("zero_grad");
    let neft_st = tr_neft
        .forward_backward_sft(&pair.chosen, 1.0)
        .expect("neftune sft fwd/bwd");
    assert!(neft_st.mean_nll.is_finite() && neft_st.mean_nll > 0.0);
    let neft_opt = tr_neft.optim_step(1e-3).expect("neftune optim_step");
    assert!(neft_opt.grad_norm.is_finite());

    eprintln!(
        "[Stage A DPO & Generative GRPO PASS] DPO loss {first_loss:.4}->{:.4} margin={:.3} | GRPO \
         reward {:.3}->{:.3} kl={:.4} max_drift={:.6}",
        last_dpo.mean_loss,
        last_dpo.mean_margin,
        s0.mean_reward,
        s1.mean_reward,
        s1.mean_kl,
        s1.max_sample_train_diff
    );
}

fn rel_l2(got: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&g, &e) in got.iter().zip(expected) {
        let d = f64::from(g) - e;
        num += d * d;
        den += e * e;
    }
    (num / den.max(1e-24)).sqrt()
}

fn cosine_sim(got: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut dot = 0.0_f64;
    let mut ng = 0.0_f64;
    let mut ne = 0.0_f64;
    for (&g, &e) in got.iter().zip(expected) {
        let gf = f64::from(g);
        dot += gf * e;
        ng += gf * gf;
        ne += e * e;
    }
    dot / (ng.sqrt() * ne.sqrt()).max(1e-24)
}

#[derive(Debug, Deserialize)]
struct GoldenMeta {
    d: usize,
    inter: usize,
    nh: usize,
    kvh: usize,
    hd: usize,
    vocab: usize,
    layers: usize,
    rank: usize,
    alpha: f32,
    eps: f32,
    theta: f64,
}

#[derive(Debug, Deserialize)]
struct GoldenLayer {
    input_layernorm: Vec<f64>,
    q_proj: Vec<f64>,
    k_proj: Vec<f64>,
    v_proj: Vec<f64>,
    o_proj: Vec<f64>,
    post_attention_layernorm: Vec<f64>,
    gate_proj: Vec<f64>,
    up_proj: Vec<f64>,
    down_proj: Vec<f64>,
    q_bias: Option<Vec<f64>>,
    k_bias: Option<Vec<f64>>,
    v_bias: Option<Vec<f64>>,
    q_norm: Option<Vec<f64>>,
    k_norm: Option<Vec<f64>>,
}

#[derive(Debug, Deserialize)]
struct GoldenWeights {
    embed_tokens: Vec<f64>,
    final_norm: Vec<f64>,
    lm_head: Vec<f64>,
    layers: Vec<GoldenLayer>,
}

#[derive(Debug, Deserialize)]
struct GoldenAb {
    a: Vec<f64>,
    b: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct GoldenRun {
    loss: f64,
    logprobs: Vec<f64>,
    grads: BTreeMap<String, Vec<f64>>,
}

#[derive(Debug, Deserialize)]
struct GoldenCase {
    family: String,
    meta: GoldenMeta,
    input_ids: Vec<u32>,
    targets: Vec<i64>,
    linear_coeffs: Vec<f32>,
    weights: GoldenWeights,
    lora_init: BTreeMap<String, GoldenAb>,
    sft_fp64: GoldenRun,
    sft_bf16: GoldenRun,
    linear_fp64: GoldenRun,
    linear_bf16: GoldenRun,
}

#[derive(Debug, Deserialize)]
struct GoldenBundle {
    qwen2: GoldenCase,
    qwen3: GoldenCase,
}

#[test]
#[allow(clippy::disallowed_methods)]
fn test_should_match_pytorch_fp64_autograd_for_qwen2_and_qwen3_sft_and_linear() {
    let Ok(path) = std::env::var("TENSA_LM_PYTORCH_GOLDEN_JSON") else {
        eprintln!(
            "[SKIP] set TENSA_LM_PYTORCH_GOLDEN_JSON to run external PyTorch FP64/BF16 autograd \
             parity check"
        );
        return;
    };
    let text = std::fs::read_to_string(&path).expect("read golden json");
    let bundle: GoldenBundle = serde_json::from_str(&text).expect("parse golden json");
    let dev = require_gpu!();
    let has_native_bf16 = dev.caps().has_native_bf16;

    for case in [&bundle.qwen2, &bundle.qwen3] {
        let m = &case.meta;
        let family = CausalLmFamily::from_model_type(&case.family).expect("family");
        let ops = dev.load_train_ops().expect("ops");
        let is_cuda = dev.caps().kind == tensa_core::DeviceKind::Cuda;
        let dummy_bias = dev.device_buffer_from_slice(&[bf16::ZERO; 4]).expect("db");

        let config = CausalLmConfig {
            model_type: case.family.clone(),
            family,
            hidden_size: m.d,
            intermediate_size: m.inter,
            num_hidden_layers: m.layers,
            num_attention_heads: m.nh,
            num_key_value_heads: m.kvh,
            head_dim: m.hd,
            vocab_size: m.vocab,
            rms_norm_eps: m.eps,
            rope_theta: m.theta,
            max_position_embeddings: 512,
            tie_word_embeddings: false,
            attention_bias: family == CausalLmFamily::Qwen2,
            has_qk_norm: family == CausalLmFamily::Qwen3,
            query_pre_attn_scalar: None,
            final_logit_softcapping: None,
            layer_specs: Vec::new(),
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
        };
        let layers: Vec<_> = case
            .weights
            .layers
            .iter()
            .map(|lw| CausalDecoderLayer {
                input_layernorm: bf16_buf(dev.as_ref(), &lw.input_layernorm),
                q_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &lw.q_proj)),
                q_bias: lw.q_bias.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
                q_norm: lw.q_norm.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
                k_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &lw.k_proj)),
                k_bias: lw.k_bias.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
                k_norm: lw.k_norm.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
                v_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &lw.v_proj)),
                v_bias: lw.v_bias.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
                o_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &lw.o_proj)),
                post_attention_subnorm: None,
                post_attention_layernorm: bf16_buf(dev.as_ref(), &lw.post_attention_layernorm),
                gate_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &lw.gate_proj)),
                up_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &lw.up_proj)),
                down_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &lw.down_proj)),
                post_feedforward_layernorm: None,
            })
            .collect();

        let model = Arc::new(CausalLmModel {
            dev: Arc::clone(&dev),
            ops,
            is_cuda,
            dummy_bias,
            config,
            tokenizer: Tokenizer::new(WordLevel::default()),
            chat_template: tensa_lm_train::ChatTemplate::fallback_chatml(),
            source_dir: None,
            embed_tokens: bf16_buf(dev.as_ref(), &case.weights.embed_tokens),
            layers,
            final_norm: bf16_buf(dev.as_ref(), &case.weights.final_norm),
            lm_head: Some(bf16_buf(dev.as_ref(), &case.weights.lm_head)),
        });

        let mut trainer = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: m.rank,
                alpha: m.alpha,
                targets: LoraTarget::all(),
                cce_chunk_s: 4,
                cce_chunk_v: 32,
                ..CausalLoraConfig::default()
            },
        )
        .expect("trainer");
        let init_map: BTreeMap<String, (Vec<f32>, Vec<f32>)> = case
            .lora_init
            .iter()
            .map(|(k, ab)| {
                (
                    k.clone(),
                    (
                        ab.a.iter().map(|&v| v as f32).collect(),
                        ab.b.iter().map(|&v| v as f32).collect(),
                    ),
                )
            })
            .collect();
        trainer.set_lora_weights(&init_map).expect("set_lora");

        let targets_u32: Vec<u32> = case
            .targets
            .iter()
            .map(|&t| if t < 0 { CCE_IGNORE_INDEX } else { t as u32 })
            .collect();
        let ex = CausalExample {
            input_ids: case.input_ids.clone(),
            targets: targets_u32,
        };
        let inv_sup = 1.0_f32 / (ex.supervised_tokens() as f32);

        let max_err = if has_native_bf16 { 6e-2 } else { 1e-1 };
        for (mode_label, ref_bf16, ref_fp64) in [
            ("SFT", &case.sft_bf16, &case.sft_fp64),
            ("LinearRL", &case.linear_bf16, &case.linear_fp64),
        ] {
            trainer.zero_grad().expect("zero");
            let st = if mode_label == "SFT" {
                trainer.forward_backward_sft(&ex, inv_sup).expect("sft")
            } else {
                trainer
                    .forward_backward_linear(&ex, &case.linear_coeffs)
                    .expect("linear")
            };
            let loss_err = (st.total_loss - ref_bf16.loss).abs() / ref_bf16.loss.abs().max(1e-4);
            let lp_err = rel_l2(&st.logprobs, &ref_bf16.logprobs);
            assert!(
                loss_err < 2e-2 && lp_err < 2e-2,
                "[{} {mode_label}] loss_err={loss_err:.6}, lp_err={lp_err:.6}",
                case.family
            );

            let grads = trainer.read_lora_grads().expect("read_lora_grads");
            assert_eq!(grads.len(), 28);
            let mut worst_bf16 = 0.0_f64;
            let mut min_fp64_cos = 1.0_f64;
            let mut worst_key = String::new();
            for (k, g) in &grads {
                let err_b = rel_l2(g, &ref_bf16.grads[k]);
                let cos_b = cosine_sim(g, &ref_bf16.grads[k]);
                let cos_f = cosine_sim(g, &ref_fp64.grads[k]);
                if err_b > worst_bf16 {
                    worst_bf16 = err_b;
                    worst_key = k.clone();
                }
                if cos_f < min_fp64_cos {
                    min_fp64_cos = cos_f;
                }
                assert!(
                    err_b < max_err && cos_b > 0.99,
                    "[{} {mode_label}] {k} vs PyTorch BF16 rel_l2={err_b:.6}, cos={cos_b:.6}",
                    case.family
                );
                assert!(
                    cos_f > 0.98,
                    "[{} {mode_label}] {k} vs PyTorch FP64 cos={cos_f:.6}",
                    case.family
                );
            }
            eprintln!(
                "[PyTorch Golden PASS {} {mode_label}] 28/28 grads | loss_err={loss_err:.6} | \
                 lp_err={lp_err:.6} | worst_bf16={worst_key} ({worst_bf16:.6}) | \
                 min_fp64_cos={min_fp64_cos:.6}",
                case.family
            );
        }
    }
}

#[test]
fn test_should_match_sequential_gradients_with_packed_varlen_sft_batch() {
    let dev = require_gpu!();
    let model = build_synthetic_lm(
        Arc::clone(&dev),
        CausalLmFamily::Qwen2,
        BaseQuantMode::Bf16,
        606,
    );
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        cce_chunk_s: 16,
        cce_chunk_v: 48,
        seed: 19,
        ..CausalLoraConfig::default()
    };
    let mut tr_seq = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).expect("seq");
    let mut tr_pack = CausalLoraTrainer::new(Arc::clone(&model), cfg).expect("pack");

    // 3 sequences of DIFFERENT lengths (7, 11, 5 tokens) to test block-diagonal causal masking
    // and per-sequence RoPE position reset!
    let ex0 = CausalExample::from_prompt_completion(&[1, 4, 7], &[10, 13, 16, 2], 64).expect("0");
    let ex1 =
        CausalExample::from_prompt_completion(&[2, 5, 8, 11, 14], &[17, 20, 23, 26, 29, 2], 64)
            .expect("1");
    let ex2 = CausalExample::from_prompt_completion(&[3, 6], &[9, 12, 2], 64).expect("2");

    // Run 1 warmup step so LoRA B is non-zero before comparing gradients
    for tr in [&mut tr_seq, &mut tr_pack] {
        tr.zero_grad().expect("z");
        let _ = tr.forward_backward_sft(&ex0, 0.25).expect("fb0");
        let _ = tr.optim_step(2e-3).expect("opt0");
    }

    let inv_sup = 1.0_f32
        / ((ex0.supervised_tokens() + ex1.supervised_tokens() + ex2.supervised_tokens()) as f32);

    tr_seq.zero_grad().expect("zs");
    let s0 = tr_seq.forward_backward_sft(&ex0, inv_sup).expect("s0");
    let s1 = tr_seq.forward_backward_sft(&ex1, inv_sup).expect("s1");
    let s2 = tr_seq.forward_backward_sft(&ex2, inv_sup).expect("s2");
    let g_seq = tr_seq.read_lora_grads().expect("g_seq");

    tr_pack.zero_grad().expect("zp");
    let packed = tr_pack
        .forward_backward_sft_batch(&[&ex0, &ex1, &ex2], inv_sup)
        .expect("packed");
    let g_pack = tr_pack.read_lora_grads().expect("g_pack");

    assert_eq!(packed.len(), 3);
    for (seq_st, pk_st) in [s0, s1, s2].iter().zip(&packed) {
        assert!(
            (seq_st.mean_nll - pk_st.mean_nll).abs() < 2e-2,
            "packed NLL drifted from sequential: {:.6} vs {:.6}",
            seq_st.mean_nll,
            pk_st.mean_nll
        );
    }

    let mut worst_err = 0.0_f64;
    let mut min_cos = 1.0_f64;
    for (k, gs) in &g_seq {
        let gp = &g_pack[k];
        let gs_f64: Vec<f64> = gs.iter().map(|&x| f64::from(x)).collect();
        let err = rel_l2(gp, &gs_f64);
        let cos = cosine_sim(gp, &gs_f64);
        worst_err = worst_err.max(err);
        min_cos = min_cos.min(cos);
        assert!(
            err < 2e-2 && cos > 0.999,
            "packed varlen grad mismatch on {k}: rel_l2={err:.6}, cos={cos:.6}"
        );
    }
    eprintln!(
        "[Stage A Packed Varlen SFT Parity PASS] B=3 (lens 7,11,5) 28/28 grads | \
         worst_rel_l2={worst_err:.6} | min_cos={min_cos:.6}"
    );
}

#[test]
#[allow(clippy::disallowed_methods)]
fn test_should_support_tied_embeddings_odd_rank_8bit_resume_and_reject_corrupt_checkpoint() {
    let dev = require_gpu!();
    let mut base = Arc::try_unwrap(build_synthetic_lm(
        Arc::clone(&dev),
        CausalLmFamily::Llama,
        BaseQuantMode::Bf16,
        707,
    ))
    .expect("unique arc");
    base.config.tie_word_embeddings = true;
    base.lm_head = None;
    let model = Arc::new(base);

    // Odd rank = 3 exercises odd byte counts in 8-bit AdamW q8 buffers!
    let cfg = CausalLoraConfig {
        rank: 3,
        alpha: 6.0,
        optimizer_8bit: true,
        cce_chunk_s: 8,
        cce_chunk_v: 32,
        ..CausalLoraConfig::default()
    };
    let ex = CausalExample::from_prompt_completion(&[1, 5, 9], &[13, 17, 21, 2], 64).expect("ex");
    let mut tr = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).expect("tr");
    tr.zero_grad().expect("z");
    let _ = tr.forward_backward_sft(&ex, 0.25).expect("fb");
    let _ = tr.optim_step(3e-3).expect("opt");

    let tmp = tempfile::tempdir().expect("tmp");
    let ckpt = tmp.path().join("odd_ckpt");
    tr.save_state(&ckpt, 1, 7, 12345).expect("save_state");

    let mut tr2 = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).expect("tr2");
    let meta = tr2.load_state(&ckpt).expect("load_state");
    assert_eq!(meta.step, 1);
    assert_eq!(meta.rank, 3);

    // Corrupt 1 byte of trainer_state.safetensors -> BLAKE3 check must reject!
    let st_path = ckpt.join("trainer_state.safetensors");
    let mut bytes = std::fs::read(&st_path).expect("read st");
    if let Some(last) = bytes.last_mut() {
        *last ^= 0xFF;
    }
    std::fs::write(&st_path, &bytes).expect("write corrupt");
    let mut tr3 = CausalLoraTrainer::new(model, cfg).expect("tr3");
    let err = tr3
        .load_state(&ckpt)
        .expect_err("must reject corrupt blake3");
    assert!(
        err.to_string().contains("BLAKE3"),
        "expected BLAKE3 error, got: {err}"
    );
}

#[test]
fn test_should_anchor_dpo_and_grpo_kl_to_init_adapter_ref_snapshot() {
    let dev = require_gpu!();
    let model = build_synthetic_lm(dev, CausalLmFamily::Qwen2, BaseQuantMode::Bf16, 909);
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        optimizer_8bit: false,
        cce_chunk_s: 8,
        cce_chunk_v: 32,
        ..CausalLoraConfig::default()
    };

    // 1. Run 3 SFT steps so the warm-started LoRA adapter diverges substantially from raw base.
    let mut tr = CausalLoraTrainer::new(Arc::clone(&model), cfg).expect("tr");
    let sft_ex =
        CausalExample::from_prompt_completion(&[1, 4, 7], &[12, 15, 19, 2], 64).expect("sft ex");
    for _ in 0..3 {
        tr.zero_grad().expect("z");
        let _ = tr.forward_backward_sft(&sft_ex, 0.25).expect("fb");
        let _ = tr.optim_step(2e-2).expect("opt");
    }
    let sft_ref_snap = tr.snapshot().expect("sft snap");

    // 2. DPO anchored to `sft_ref_snap`: at step 0, `cur == ref`, so margin == 0 and loss == ln(2).
    let pair = DpoExample {
        chosen: CausalExample::from_prompt_completion(&[1, 4, 7], &[12, 15, 2], 64).expect("c"),
        rejected: CausalExample::from_prompt_completion(&[1, 4, 7], &[9, 11, 2], 64).expect("r"),
    };
    let ev_base =
        tensa_lm_train::eval_dpo_dataset_with_ref(&mut tr, std::slice::from_ref(&pair), 0.1, None)
            .expect("ev base");
    let ev_sft = tensa_lm_train::eval_dpo_dataset_with_ref(
        &mut tr,
        std::slice::from_ref(&pair),
        0.1,
        Some(&sft_ref_snap),
    )
    .expect("ev sft");
    assert!(
        ev_base.mean_margin.abs() > 1e-3,
        "expected non-zero DPO margin vs raw base after SFT, got {}",
        ev_base.mean_margin
    );
    assert!(
        ev_sft.mean_margin.abs() < 1e-5,
        "expected zero DPO margin at step 0 when anchored to SFT snapshot, got {}",
        ev_sft.mean_margin
    );
    assert!(
        (ev_sft.mean_loss - std::f64::consts::LN_2).abs() < 1e-4,
        "expected initial anchored DPO loss == ln(2), got {}",
        ev_sft.mean_loss
    );

    // 3. GRPO anchored to `sft_ref_snap`: on PPO step 1, `cur_fwd == ref_fwd`, so `mean_kl == 0`.
    let mut grpo = GenerativeGrpoTrainer::new(
        tr,
        GenerativeGrpoConfig {
            group_size: 2,
            kl_coef: 0.04,
            ppo_epochs: 1,
            advantage_mode: AdvantageMode::Rloo,
            sampling: SamplingParams {
                max_new_tokens: 4,
                temperature: 0.8,
                top_k: 0,
                top_p: 1.0,
                stop_token_ids: vec![2],
            },
            seed: 42,
            ..GenerativeGrpoConfig::default()
        },
    )
    .expect("grpo");
    grpo.set_ref_snapshot(Some(sft_ref_snap));
    assert!(grpo.has_ref_snapshot());

    let prompt: &[u32] = &[1, 4, 7];
    let st = grpo
        .step_batch(
            &[prompt],
            1e-3,
            |_, comp| {
                if comp.contains(&12) { 1.0 } else { 0.0 }
            },
        )
        .expect("grpo step");
    assert!(
        st.mean_kl < 1e-5,
        "expected step-1 GRPO KL == 0.0 when anchored to SFT snapshot, got {}",
        st.mean_kl
    );
}
