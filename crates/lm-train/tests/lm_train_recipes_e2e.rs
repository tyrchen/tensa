//! Orthogonal End-to-End Integration Suite for `tensa-lm-train` (D8).
//!
//! Strictly deterministic, zero-network E2E tests covering:
//! - Full-parameter SFT (untied & tied embeddings, 8-bit AdamW, Safetensors export)
//! - LoRA SFT (target filtering, Q4 QLoRA + LoRA+, PEFT export/load & offline merge parity)
//! - DoRA SFT (frozen base weights + trainable low-rank & magnitude factors)
//! - Preference alignment: DPO (zero-copy & explicit ref snapshot), SimPO, ORPO, KTO
//! - RL / Reward / Distillation: GRPO/RLOO/Dr.GRPO advantage normalization & token coeffs,
//!   generative GRPO/RLOO rollouts, Bradley-Terry Reward Model + clipped PPO, Knowledge
//!   Distillation (KL + CE + feature MSE)
//! - Sparse Top-K MoE fine-tuning (aux load-balancing loss, routed expert grads, checkpointing
//!   parity)
//! - Atomic checkpoint save & exact mid-training resume + in-memory snapshot rollback
//! - `inspect` dataset audit (length distribution, truncation, exact/near duplicates, train/eval
//!   leakage, `--fix` cleaned export, malformed JSONL rejection)
//! - `plan` VRAM budget scaling & config validation (invalid lr/rank/seq_len/batch/sweep rejected)
//! - `eval` benchmark scoring, verifiers, position-swapped judge de-biasing, failure export
//! - `template` rendering & assistant-only masking (ChatML, Llama 3, Qwen)
//! - `tok_cache` mmap build/hit/source-invalidation & corrupt cache rejection
//! - Data detection, token-budget packing, train/val split, SFT job runner & telemetry
//! - CPU vs Apple Metal numerical parity (`#[cfg(target_os = "macos")]`).
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::{
    fs,
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
};

use half::bf16;
use safetensors::SafeTensors;
use tensa_autograd::Variable;
use tensa_core::{Backend, QuantWeight};
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    AdvantageMode, BaseQuantMode, CausalDecoderLayer, CausalExample, CausalFullConfig,
    CausalFullTrainer, CausalLmConfig, CausalLmFamily, CausalLmModel, CausalLoraConfig,
    CausalLoraTrainer, ChatMessage, ChatTemplate, DetectedDatasetKind, DistillationConfig,
    DoraLinearLayer, DpoExample, EvalCandidateSpec, GenerativeGrpoConfig, GenerativeGrpoTrainer,
    JudgeChoice, JudgePairOutcome, JudgeVerdict, LinearWeight, LoraTarget, MetricRecord,
    MetricsWriter, ModelCardSpec, MoeCausalLm, MoeLmConfig, RecommendedTarget, RewardModel,
    RewardVerifier, RlCollapseMonitor, SamplingParams, SftDataset, SftJobConfig, SplitMix64,
    SweepGrid, TokenizedDataset, TrainJobEvent, TrainPlanMode, TrainPlanRequest, TrainRecipeConfig,
    aggregate_judge_verdict, analyze_tokenized_examples, bradley_terry_reward_loss,
    build_judge_prompt, check_train_eval_leakage, clean_sft_dataset_to_jsonl, compute_advantages,
    compute_dpo_token_coeffs, compute_grpo_token_coeffs, compute_source_fingerprint,
    count_jsonl_examples, dedup_jsonl_file, detect_dataset_kind, distillation_loss, dpo_step_batch,
    dpo_step_batch_with_ref, estimate_training_plan, eval_dpo_dataset, eval_dpo_dataset_with_ref,
    inspect_sft_dataset_with_eval_from_model_dir, kto_loss, load_or_build_tokenized_dataset,
    load_sft_jsonl, orpo_loss, pack_examples_by_token_budget, pack_sft_dataset_from_model_dir,
    parse_judge_response, ppo_actor_critic_loss, run_eval_suite, run_eval_suite_with_baseline,
    run_sft_job_dataset, simpo_loss, split_train_val, summarize_judge_outcomes, write_model_card,
};
use tensa_nn::{Linear, Module, Parameter};
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};
use tensa_optim::{AdamW, Optimizer, ParamGroup};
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

fn make_wordlevel_tokenizer(vocab_size: usize) -> Tokenizer {
    let vocab = (0..vocab_size)
        .map(|i| (format!("tok{i}"), i as u32))
        .collect();
    let wl = WordLevel::builder()
        .vocab(vocab)
        .unk_token("tok0".to_owned())
        .build()
        .expect("build wordlevel");
    let mut tok = Tokenizer::new(wl);
    tok.with_pre_tokenizer(Some(Whitespace));
    tok
}

fn make_rich_wordlevel_tokenizer() -> Tokenizer {
    let words = [
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "<|begin_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "system",
        "user",
        "assistant",
        "hello",
        "world",
        "Hello",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "question",
        "answer",
        "yes",
        "no",
        "Paris",
        "Tokyo",
        "concise",
        "helper",
        "extra",
        "long",
        "token",
        "reply",
        "ok",
    ];
    let vocab = words
        .iter()
        .enumerate()
        .map(|(i, w)| ((*w).to_owned(), i as u32))
        .collect();
    let wl = WordLevel::builder()
        .vocab(vocab)
        .unk_token("<unk>".to_owned())
        .build()
        .expect("build rich wordlevel");
    let mut tok = Tokenizer::new(wl);
    tok.with_pre_tokenizer(Some(Whitespace));
    tok
}

fn build_tiny_lm<B: TrainBackend>(
    dev: Arc<B>,
    family: CausalLmFamily,
    quant: BaseQuantMode,
    tied: bool,
    seed: u64,
) -> CausalLmModel<B> {
    let has_bias = matches!(family, CausalLmFamily::Qwen2);
    let has_qk_norm = matches!(family, CausalLmFamily::Qwen3);
    let cfg = CausalLmConfig {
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
        family,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        vocab_size: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 256,
        tie_word_embeddings: tied,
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

    let mut rng = SplitMix64::new(seed);
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let hd = cfg.head_dim;

    let embed_tokens = bf16_buf(dev.as_ref(), &rvec(&mut rng, cfg.vocab_size * d, 0.2));
    let final_norm = bf16_buf(dev.as_ref(), &rnorm(&mut rng, d));
    let lm_head = (!tied).then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, cfg.vocab_size * d, 0.2)));

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for _ in 0..cfg.num_hidden_layers {
        layers.push(CausalDecoderLayer {
            input_layernorm: bf16_buf(dev.as_ref(), &rnorm(&mut rng, d)),
            q_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, q_dim * d, 0.15),
                q_dim,
                d,
                quant,
            ),
            q_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, q_dim, 0.05))),
            q_norm: has_qk_norm.then(|| bf16_buf(dev.as_ref(), &rnorm(&mut rng, hd))),
            k_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, kv_dim * d, 0.15),
                kv_dim,
                d,
                quant,
            ),
            k_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, kv_dim, 0.05))),
            k_norm: has_qk_norm.then(|| bf16_buf(dev.as_ref(), &rnorm(&mut rng, hd))),
            v_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, kv_dim * d, 0.15),
                kv_dim,
                d,
                quant,
            ),
            v_bias: has_bias.then(|| bf16_buf(dev.as_ref(), &rvec(&mut rng, kv_dim, 0.05))),
            o_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, d * q_dim, 0.15),
                d,
                q_dim,
                quant,
            ),
            post_attention_subnorm: None,
            post_attention_layernorm: bf16_buf(dev.as_ref(), &rnorm(&mut rng, d)),
            gate_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, inter * d, 0.15),
                inter,
                d,
                quant,
            ),
            up_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, inter * d, 0.15),
                inter,
                d,
                quant,
            ),
            down_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, d * inter, 0.15),
                d,
                inter,
                quant,
            ),
            post_feedforward_layernorm: None,
        });
    }

    let tokenizer = make_wordlevel_tokenizer(cfg.vocab_size);
    CausalLmModel {
        dev,
        ops,
        is_cuda,
        dummy_bias,
        config: cfg,
        tokenizer,
        chat_template: ChatTemplate::fallback_chatml(),
        source_dir: None,
        embed_tokens,
        layers,
        final_norm,
        lm_head,
    }
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-24)
}

// ================================================================================================
// 1. Full-Parameter SFT (Tests 1-2)
// ================================================================================================

#[test]
fn e2e_01_full_sft_convergence_and_finite_grads_cpu() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = build_tiny_lm(cpu, CausalLmFamily::Llama, BaseQuantMode::Bf16, false, 1001);
    let cfg = CausalFullConfig {
        optimizer_8bit: false,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        ..CausalFullConfig::default()
    };
    let mut trainer = CausalFullTrainer::new(model, cfg).unwrap();
    assert!(trainer.trainable_param_count() > 0);
    assert!(trainer.trainer_memory_bytes() > 0);

    let ex = CausalExample::from_prompt_completion(&[1, 4, 8], &[12, 16, 20, 24, 2], 64).unwrap();
    let init_nll = trainer.forward_logprobs(&ex).unwrap().mean_nll;
    assert!(init_nll.is_finite() && init_nll > 0.0);

    for step in 0..7 {
        trainer.zero_grad().unwrap();
        let st = trainer.forward_backward_sft(&ex, 1.0).unwrap();
        assert!(st.mean_nll.is_finite());
        if step == 0 {
            let grads = trainer.read_grads().unwrap();
            assert!(!grads.is_empty());
            assert!(grads.contains_key("lm_head.weight"));
            for (name, g) in &grads {
                assert!(g.iter().all(|v| v.is_finite()), "non-finite grad in {name}");
            }
            let any_nonzero = grads.values().any(|g| g.iter().any(|&v| v.abs() > 1e-7));
            assert!(any_nonzero, "full SFT produced all-zero gradients");
        }
        let opt = trainer.optim_step(1.5e-2).unwrap();
        assert!(opt.grad_norm.is_finite() && opt.grad_norm > 0.0);
    }

    let final_nll = trainer.forward_logprobs(&ex).unwrap().mean_nll;
    assert!(
        final_nll < init_nll * 0.4,
        "full SFT did not converge: {init_nll:.4} -> {final_nll:.4}"
    );
}

#[test]
fn e2e_02_full_sft_tied_8bit_adamw_and_safetensors_export() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = build_tiny_lm(cpu, CausalLmFamily::Qwen3, BaseQuantMode::Bf16, true, 1002);
    let cfg = CausalFullConfig {
        optimizer_8bit: true,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        ..CausalFullConfig::default()
    };
    let mut trainer = CausalFullTrainer::new(model, cfg).unwrap();

    let ex1 = CausalExample::from_prompt_completion(&[1, 5, 10], &[15, 20, 25, 2], 64).unwrap();
    let ex2 = CausalExample::from_prompt_completion(&[1, 6, 11], &[16, 21, 26, 2], 64).unwrap();
    let init_nll = trainer.forward_logprobs(&ex1).unwrap().mean_nll;

    for _ in 0..7 {
        let _ = trainer
            .forward_backward_sft_batch(&[&ex1, &ex2], 1.0)
            .unwrap();
        let opt = trainer.optim_step(1.5e-2).unwrap();
        assert!(opt.grad_norm.is_finite());
    }
    let final_nll = trainer.forward_logprobs(&ex1).unwrap().mean_nll;
    assert!(
        final_nll < init_nll * 0.45,
        "tied 8-bit full SFT failed: {init_nll:.4} -> {final_nll:.4}"
    );

    let tmp = tempfile::tempdir().unwrap();
    trainer.export_safetensors(tmp.path()).unwrap();
    let bytes = fs::read(tmp.path().join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    assert!(st.tensor("model.embed_tokens.weight").is_ok());
    assert!(st.tensor("model.layers.0.self_attn.q_norm.weight").is_ok());
    assert!(
        st.tensor("lm_head.weight").is_err(),
        "tied model must not export duplicate lm_head"
    );
}

// ================================================================================================
// 2. LoRA / QLoRA / DoRA + Adapter Save/Load/Merge Parity (Tests 3-6)
// ================================================================================================

#[test]
fn e2e_03_lora_sft_convergence_and_target_spec_filtering() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen2,
        BaseQuantMode::Bf16,
        false,
        1003,
    ));

    let t_attn = LoraTarget::parse_spec("attn").unwrap();
    let t_mlp = LoraTarget::parse_spec("mlp").unwrap();
    let t_all = LoraTarget::parse_spec("all").unwrap();
    assert!(LoraTarget::parse_spec("nonexistent_module").is_err());

    let mk = |targets: Vec<LoraTarget>| {
        CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                targets,
                cce_chunk_s: 4,
                cce_chunk_v: 32,
                seed: 11,
                ..CausalLoraConfig::default()
            },
        )
        .unwrap()
    };
    let tr_attn = mk(t_attn);
    let tr_mlp = mk(t_mlp);
    let mut tr_all = mk(t_all);
    assert_eq!(
        tr_attn.trainable_param_count() + tr_mlp.trainable_param_count(),
        tr_all.trainable_param_count(),
        "attn + mlp trainable params must equal all"
    );

    let ex = CausalExample::from_prompt_completion(&[1, 7, 14], &[21, 28, 35, 2], 64).unwrap();
    let nll0 = tr_all.forward_logprobs(&ex, true).unwrap().mean_nll;
    for _ in 0..8 {
        tr_all.zero_grad().unwrap();
        let st = tr_all.forward_backward_sft(&ex, 1.0).unwrap();
        assert!(st.mean_nll.is_finite());
        let opt = tr_all.optim_step(2e-2).unwrap();
        assert!(opt.grad_norm.is_finite() && opt.grad_norm > 0.0);
    }
    let nll_end = tr_all.forward_logprobs(&ex, true).unwrap().mean_nll;
    assert!(
        nll_end < nll0 * 0.45,
        "LoRA SFT failed to converge: {nll0:.4} -> {nll_end:.4}"
    );
}

#[test]
fn e2e_04_lora_adapter_export_load_and_merge_forward_parity() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        Arc::clone(&cpu),
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        1004,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        lora_plus_b_lr_ratio: 4.0,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 44,
        ..CausalLoraConfig::default()
    };
    let ex = CausalExample::from_prompt_completion(&[1, 3, 9], &[15, 21, 27, 2], 64).unwrap();

    let mut tr = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    let base_out = tr.forward_logprobs(&ex, false).unwrap();
    for _ in 0..6 {
        tr.zero_grad().unwrap();
        let _ = tr.forward_backward_sft(&ex, 1.0).unwrap();
        let _ = tr.optim_step(1.5e-2).unwrap();
    }
    let unmerged_out = tr.forward_logprobs(&ex, true).unwrap();
    assert!(unmerged_out.mean_nll < base_out.mean_nll * 0.5);

    // 1. Export PEFT and reload into a fresh trainer -> exact logprob parity
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("adapter");
    tr.export_peft(&peft_dir, "e2e-digest").unwrap();

    let mut reloaded = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    reloaded.load_peft(&peft_dir).unwrap();
    let reloaded_out = reloaded.forward_logprobs(&ex, true).unwrap();
    let reload_diff = unmerged_out
        .logprobs
        .iter()
        .zip(&reloaded_out.logprobs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        reload_diff < 1e-4,
        "PEFT reload logprob mismatch: {reload_diff:.6}"
    );

    // 2. Merge PEFT offline into an identical fresh base model -> base forward matches unmerged
    //    LoRA
    let fresh_base = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        1004,
    ));
    let merged_count = fresh_base.apply_peft_adapter(&peft_dir).unwrap();
    assert_eq!(merged_count, 14, "expected 2 layers * 7 modules merged");
    let mut merged_tr = CausalLoraTrainer::new(fresh_base, cfg).unwrap();
    let merged_out = merged_tr.forward_logprobs(&ex, false).unwrap();
    let merge_diff = unmerged_out
        .logprobs
        .iter()
        .zip(&merged_out.logprobs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        merge_diff < 4e-2,
        "merged base forward diverged from unmerged LoRA: max_diff={merge_diff:.6}"
    );
}

#[test]
fn e2e_05_dora_sft_convergence_frozen_base_and_magnitude_update() {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    dev.manual_seed(1005);

    let w_base = Tensor::randn(&dev, [12, 16]).unwrap();
    let w_base_before = w_base.to_vec_f32().unwrap();
    let dora = DoraLinearLayer::from_base_weight(w_base, 4, 8.0).unwrap();
    let mag_before = dora.magnitude.data().to_vec_f32().unwrap();

    let x = Variable::constant(Tensor::randn(&dev, [8, 16]).unwrap());
    let y = Variable::constant(Tensor::randn(&dev, [8, 12]).unwrap());
    let mut opt = AdamW::new(vec![ParamGroup::new(dora.parameters(), 4e-2, 0.0)]);

    let loss0 = dora
        .forward(&x)
        .unwrap()
        .mse_loss(&y)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    for _ in 0..25 {
        opt.zero_grad();
        let loss = dora.forward(&x).unwrap().mse_loss(&y).unwrap();
        loss.backward().unwrap();
        assert!(dora.lora_a.grad().is_some());
        assert!(dora.lora_b.grad().is_some());
        assert!(dora.magnitude.grad().is_some());
        opt.step().unwrap();
    }
    let loss_end = dora
        .forward(&x)
        .unwrap()
        .mse_loss(&y)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!(
        loss_end < loss0 * 0.55,
        "DoRA failed to converge: {loss0:.4} -> {loss_end:.4}"
    );
    assert_eq!(
        dora.w_base.data().to_vec_f32().unwrap(),
        w_base_before,
        "DoRA w_base must stay strictly frozen"
    );
    let mag_after = dora.magnitude.data().to_vec_f32().unwrap();
    assert_ne!(mag_after, mag_before, "DoRA magnitude vector must update");
}

#[test]
fn e2e_06_q4_qlora_lora_plus_8bit_adamw_convergence_cpu() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Llama,
        BaseQuantMode::Q4 { group_size: 32 },
        false,
        1006,
    ));
    let cfg = CausalLoraConfig {
        rank: 8,
        alpha: 16.0,
        targets: LoraTarget::all(),
        lora_plus_b_lr_ratio: 4.0,
        optimizer_8bit: true,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 77,
        ..CausalLoraConfig::default()
    };
    let mut tr = CausalLoraTrainer::new(model, cfg).unwrap();
    let ex = CausalExample::from_prompt_completion(&[1, 8, 12], &[16, 20, 24, 28, 2], 64).unwrap();
    let inv_tok = 1.0_f32 / (ex.supervised_tokens() as f32);
    let nll0 = tr.forward_logprobs(&ex, true).unwrap().mean_nll;
    for _ in 0..8 {
        tr.zero_grad().unwrap();
        let _ = tr.forward_backward_sft(&ex, inv_tok).unwrap();
        let opt = tr.optim_step(6e-3).unwrap();
        assert!(opt.grad_norm.is_finite() && opt.grad_norm > 0.0);
    }
    let nll_end = tr.forward_logprobs(&ex, true).unwrap().mean_nll;
    assert!(
        nll_end < nll0 * 0.45,
        "Q4 QLoRA + LoRA+ + 8-bit AdamW failed to converge: {nll0:.4} -> {nll_end:.4}"
    );
}

// ================================================================================================
// 3. Preference Alignment: DPO, SimPO, ORPO, KTO (Tests 7-11)
// ================================================================================================

#[test]
fn e2e_07_dpo_zero_copy_preference_margin_and_eval_cpu() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Llama,
        BaseQuantMode::Bf16,
        false,
        1007,
    ));
    let mut tr = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            lora_plus_b_lr_ratio: 4.0,
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();

    let pair = DpoExample {
        chosen: CausalExample::from_prompt_completion(&[1, 5, 9], &[10, 12, 14, 2], 64).unwrap(),
        rejected: CausalExample::from_prompt_completion(&[1, 5, 9], &[40, 44, 48, 2], 64).unwrap(),
    };
    let mut first_loss = 0.0;
    let mut first_margin = 0.0;
    let mut last_loss = 0.0;
    let mut last_margin = 0.0;
    for step in 0..8 {
        let st = dpo_step_batch(&mut tr, &[&pair], 0.2, 1e-2).unwrap();
        assert!(st.mean_loss.is_finite() && st.mean_margin.is_finite());
        if step == 0 {
            first_loss = st.mean_loss;
            first_margin = st.mean_margin;
        }
        last_loss = st.mean_loss;
        last_margin = st.mean_margin;
    }
    assert!(
        last_loss < first_loss * 0.4 && last_margin > first_margin + 0.5,
        "DPO failed to separate chosen vs rejected: loss {first_loss:.4}->{last_loss:.4}, margin \
         {first_margin:.4}->{last_margin:.4}"
    );
    let eval = eval_dpo_dataset(&mut tr, std::slice::from_ref(&pair), 0.2).unwrap();
    assert_eq!(eval.num_pairs, 1);
    assert!(eval.accuracy >= 0.99);

    // Invalid beta rejected by analytical DPO coeff helper
    assert!(
        compute_dpo_token_coeffs(&[-1.0], &[-1.0], &[1], &[-1.0], &[-1.0], &[2], 0.0, 1.0).is_err()
    );
    assert!(
        compute_dpo_token_coeffs(&[-1.0], &[-1.0], &[1], &[-1.0], &[-1.0], &[2], -0.1, 1.0)
            .is_err()
    );
}

#[test]
fn e2e_08_dpo_with_explicit_sft_ref_snapshot_cpu() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        1008,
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

    // Stage 1: brief SFT warm-start, then freeze an in-RAM snapshot as pi_ref
    let sft_ex = CausalExample::from_prompt_completion(&[1, 6, 8], &[14, 18, 22, 2], 64).unwrap();
    for _ in 0..3 {
        tr.zero_grad().unwrap();
        let _ = tr.forward_backward_sft(&sft_ex, 1.0).unwrap();
        let _ = tr.optim_step(1e-2).unwrap();
    }
    let ref_snap = tr.snapshot().unwrap();

    // Stage 2: DPO anchored strictly to `pi_SFT` (`ref_snap`)
    let pair = DpoExample {
        chosen: sft_ex,
        rejected: CausalExample::from_prompt_completion(&[1, 6, 8], &[50, 52, 54, 2], 64).unwrap(),
    };
    let ev0 = eval_dpo_dataset_with_ref(&mut tr, std::slice::from_ref(&pair), 0.2, Some(&ref_snap))
        .unwrap();
    assert!(
        ev0.mean_margin.abs() < 1e-4,
        "at step 0 policy == ref_snap so margin must be ~0, got {}",
        ev0.mean_margin
    );

    for _ in 0..6 {
        let st = dpo_step_batch_with_ref(&mut tr, &[&pair], 0.2, 1e-2, Some(&ref_snap)).unwrap();
        assert!(st.mean_loss.is_finite());
    }
    let ev1 = eval_dpo_dataset_with_ref(&mut tr, std::slice::from_ref(&pair), 0.2, Some(&ref_snap))
        .unwrap();
    assert!(
        ev1.mean_margin > 0.4 && ev1.accuracy >= 0.99,
        "DPO with explicit ref snapshot failed: margin={:.4}, acc={:.2}",
        ev1.mean_margin,
        ev1.accuracy
    );
}

#[test]
fn e2e_09_simpo_preference_optimization_margin_increases() {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    dev.manual_seed(1009);

    let head = Linear::new(&dev, 8, 1, true).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(head.parameters(), 8e-2, 0.0)]);
    let h_chosen = Variable::constant(Tensor::from_slice_f32(&dev, &[0.6; 4 * 8], [4, 8]).unwrap());
    let h_rejected =
        Variable::constant(Tensor::from_slice_f32(&dev, &[-0.6; 4 * 8], [4, 8]).unwrap());

    let score_margin = || {
        let lc = head.forward(&h_chosen).unwrap().squeeze(Some(-1)).unwrap();
        let lr = head
            .forward(&h_rejected)
            .unwrap()
            .squeeze(Some(-1))
            .unwrap();
        let margin = lc
            .sub(&lr)
            .unwrap()
            .mean_all()
            .unwrap()
            .data()
            .item_f32()
            .unwrap();
        let loss = simpo_loss(&lc, &lr, 2.0, 0.5).unwrap();
        (loss, margin)
    };

    let (l0_var, m0) = score_margin();
    let l0 = l0_var.data().item_f32().unwrap();
    for _ in 0..15 {
        opt.zero_grad();
        let (loss, _) = score_margin();
        loss.backward().unwrap();
        assert!(head.weight.grad().is_some());
        opt.step().unwrap();
    }
    let (l1_var, m1) = score_margin();
    let l1 = l1_var.data().item_f32().unwrap();
    assert!(l1 < l0 * 0.2, "SimPO loss must drop: {l0:.4} -> {l1:.4}");
    assert!(
        m1 > m0 + 1.0,
        "SimPO chosen-rejected margin must increase: {m0:.4} -> {m1:.4}"
    );
}

#[test]
fn e2e_10_orpo_monolithic_sft_plus_odds_ratio_convergence() {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    dev.manual_seed(1010);

    // Parameterize log-probs cleanly in (-inf, 0) via `-softplus(raw)`
    let raw_c = Parameter::new(Tensor::from_slice_f32(&dev, &[1.5, 1.2, 1.8], [3]).unwrap());
    let raw_r = Parameter::new(Tensor::from_slice_f32(&dev, &[0.4, 0.5, 0.3], [3]).unwrap());
    let mut opt = AdamW::new(vec![ParamGroup::new(
        vec![raw_c.clone(), raw_r.clone()],
        8e-2,
        0.0,
    )]);

    let eval_step = || {
        let lp_c = raw_c.var().softplus().unwrap().neg().unwrap();
        let lp_r = raw_r.var().softplus().unwrap().neg().unwrap();
        let nll_c = lp_c.neg().unwrap().mean_all().unwrap();
        let loss = orpo_loss(&nll_c, &lp_c, &lp_r, 0.5).unwrap();
        let margin = lp_c
            .sub(&lp_r)
            .unwrap()
            .mean_all()
            .unwrap()
            .data()
            .item_f32()
            .unwrap();
        (loss, nll_c.data().item_f32().unwrap(), margin)
    };

    let (l0_v, nll0, m0) = eval_step();
    let l0 = l0_v.data().item_f32().unwrap();
    for _ in 0..20 {
        opt.zero_grad();
        let (loss, _, _) = eval_step();
        loss.backward().unwrap();
        assert!(raw_c.grad().is_some() && raw_r.grad().is_some());
        opt.step().unwrap();
    }
    let (l1_v, nll1, m1) = eval_step();
    let l1 = l1_v.data().item_f32().unwrap();
    assert!(
        l1 < l0 * 0.5,
        "ORPO total loss must drop: {l0:.4} -> {l1:.4}"
    );
    assert!(
        nll1 < nll0,
        "ORPO chosen NLL must drop: {nll0:.4} -> {nll1:.4}"
    );
    assert!(
        m1 > m0 + 0.5,
        "ORPO preference margin must rise: {m0:.4} -> {m1:.4}"
    );
}

#[test]
fn e2e_11_kto_unpaired_desirable_undesirable_separation() {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    dev.manual_seed(1011);

    let policy_lp =
        Parameter::new(Tensor::from_slice_f32(&dev, &[-1.5, -1.5, -1.5, -1.5], [4]).unwrap());
    let ref_lp =
        Variable::constant(Tensor::from_slice_f32(&dev, &[-1.5, -1.5, -1.5, -1.5], [4]).unwrap());
    let is_desirable = Tensor::from_slice_f32(&dev, &[1.0, 0.0, 1.0, 0.0], [4]).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(vec![policy_lp.clone()], 8e-2, 0.0)]);

    let l0 = kto_loss(&policy_lp.var(), &ref_lp, &is_desirable, 1.0, 1.0, 1.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    for _ in 0..25 {
        opt.zero_grad();
        let loss = kto_loss(&policy_lp.var(), &ref_lp, &is_desirable, 1.0, 1.0, 1.0).unwrap();
        loss.backward().unwrap();
        assert!(policy_lp.grad().is_some());
        opt.step().unwrap();
    }
    let l1 = kto_loss(&policy_lp.var(), &ref_lp, &is_desirable, 1.0, 1.0, 1.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let vals = policy_lp.data().to_vec_f32().unwrap();
    assert!(l1 < l0 * 0.5, "KTO loss must drop: {l0:.4} -> {l1:.4}");
    assert!(
        vals[0] > -1.5 && vals[2] > -1.5 && vals[1] < -1.5 && vals[3] < -1.5,
        "KTO must raise desirable logps and lower undesirable logps: {vals:?}"
    );
}

// ================================================================================================
// 4. RL / Reward / Distillation Recipes (Tests 12-15)
// ================================================================================================

#[test]
fn e2e_12_grpo_rloo_dr_grpo_advantage_normalization_and_clipping() {
    let rewards = [1.0_f32, 0.0, 0.5, 0.5];

    // GRPO normalized: zero mean, unit std
    let grpo = compute_advantages(&rewards, AdvantageMode::GrpoNormalized);
    let mean: f32 = grpo.iter().sum::<f32>() / grpo.len() as f32;
    let var: f32 = grpo.iter().map(|&a| (a - mean).powi(2)).sum::<f32>() / grpo.len() as f32;
    assert!(mean.abs() < 1e-5, "GRPO mean should be 0, got {mean}");
    assert!((var.sqrt() - 1.0).abs() < 1e-4, "GRPO std should be 1");

    // Unanimous group -> all zeros (no NaN divide-by-zero)
    let flat = compute_advantages(&[0.7, 0.7, 0.7], AdvantageMode::GrpoNormalized);
    assert!(flat.iter().all(|&a| a == 0.0));

    // RLOO: G/(G-1) * (r_g - mean); G=1 -> [0.0]
    let rloo = compute_advantages(&rewards, AdvantageMode::Rloo);
    assert!((rloo[0] - (4.0 / 3.0) * 0.5).abs() < 1e-5);
    assert_eq!(compute_advantages(&[1.0], AdvantageMode::Rloo), vec![0.0]);

    // Dr. GRPO centered: r_g - mean
    let dr = compute_advantages(&rewards, AdvantageMode::DrGrpoCentered);
    assert!((dr[0] - 0.5).abs() < 1e-5 && (dr[1] + 0.5).abs() < 1e-5);

    // Token coeffs: importance ratio above (1 + clip_eps_high) with positive advantage clips!
    let cur_lps = [-1.0, -1.0, -0.2, -0.2];
    let sample_lps = [-1.0, -1.0]; // ratio = exp(0.8) ~= 2.225 > 1.2
    let ref_lps = [-1.0, -1.0, -1.0, -1.0];
    let targets = [CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 10, 11];
    let grad = compute_grpo_token_coeffs(
        &cur_lps,
        &sample_lps,
        &ref_lps,
        &targets,
        1.5,
        0.2,
        0.2,
        0.04,
        0.5,
    )
    .unwrap();
    assert_eq!(grad.num_tokens, 2);
    assert_eq!(grad.token_coeffs[0], 0.0);
    assert_eq!(grad.token_coeffs[1], 0.0);
    assert!(grad.clip_fraction > 0.99, "expected clipped surrogate");
    assert!(grad.mean_kl >= 0.0 && grad.mean_kl.is_finite());
    assert!(grad.total_loss.is_finite());
}

#[test]
fn e2e_13_generative_grpo_rloo_rollout_and_policy_update_cpu() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen2,
        BaseQuantMode::Bf16,
        false,
        1013,
    ));
    let trainer = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            cce_chunk_s: 8,
            cce_chunk_v: 32,
            seed: 33,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();
    let mut grpo = GenerativeGrpoTrainer::new(
        trainer,
        GenerativeGrpoConfig {
            group_size: 4,
            kl_coef: 0.02,
            ppo_epochs: 1,
            advantage_mode: AdvantageMode::Rloo,
            sampling: SamplingParams {
                max_new_tokens: 5,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                stop_token_ids: vec![],
            },
            seed: 91,
            ..GenerativeGrpoConfig::default()
        },
    )
    .unwrap();

    let prompt: &[u32] = &[1, 4, 8, 12];
    for _ in 0..3 {
        let st = grpo
            .step_batch(&[prompt], 4e-3, |_pi, comp| {
                let evens = comp.iter().filter(|&&id| id.is_multiple_of(2)).count();
                evens as f32 / comp.len().max(1) as f32
            })
            .unwrap();
        assert!(st.mean_kl.is_finite() && st.mean_kl >= 0.0);
        assert!(st.mean_reward.is_finite());
        assert!(
            st.max_sample_train_diff < 5e-2,
            "sampling/training drift too large: {}",
            st.max_sample_train_diff
        );
    }
    let eval = grpo
        .eval_prompts(&[prompt], |_pi, comp| {
            let evens = comp.iter().filter(|&&id| id.is_multiple_of(2)).count();
            evens as f32 / comp.len().max(1) as f32
        })
        .unwrap();
    assert_eq!(eval.num_prompts, 1);
    assert!(eval.mean_reward.is_finite());
}

#[test]
fn e2e_14_reward_model_bradley_terry_and_ppo_clipped_step() {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    dev.manual_seed(1014);

    // 1. Reward Model Bradley-Terry training
    let rm = RewardModel::new(&dev, 12).unwrap();
    let mut rm_opt = AdamW::new(vec![ParamGroup::new(rm.parameters(), 6e-2, 0.0)]);
    let h_good = Variable::constant(Tensor::from_slice_f32(&dev, &[0.8; 4 * 12], [4, 12]).unwrap());
    let h_bad = Variable::constant(Tensor::from_slice_f32(&dev, &[-0.8; 4 * 12], [4, 12]).unwrap());

    let l0 = bradley_terry_reward_loss(
        &rm.forward(&h_good).unwrap(),
        &rm.forward(&h_bad).unwrap(),
        0.2,
    )
    .unwrap()
    .data()
    .item_f32()
    .unwrap();
    for _ in 0..18 {
        rm_opt.zero_grad();
        let l = bradley_terry_reward_loss(
            &rm.forward(&h_good).unwrap(),
            &rm.forward(&h_bad).unwrap(),
            0.2,
        )
        .unwrap();
        l.backward().unwrap();
        rm_opt.step().unwrap();
    }
    let r_good = rm.forward(&h_good).unwrap();
    let r_bad = rm.forward(&h_bad).unwrap();
    let l1 = bradley_terry_reward_loss(&r_good, &r_bad, 0.2)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!(
        l1 < l0 * 0.2,
        "RewardModel BT loss must drop: {l0:.4} -> {l1:.4}"
    );
    assert!(
        r_good.mean_all().unwrap().data().item_f32().unwrap()
            > r_bad.mean_all().unwrap().data().item_f32().unwrap() + 1.0
    );

    // 2. Clipped PPO Actor-Critic update loop
    let actor_lp =
        Parameter::new(Tensor::from_slice_f32(&dev, &[-0.7, -0.7, -0.7, -0.7], [4]).unwrap());
    let old_lp =
        Variable::constant(Tensor::from_slice_f32(&dev, &[-0.7, -0.7, -0.7, -0.7], [4]).unwrap());
    let adv =
        Variable::constant(Tensor::from_slice_f32(&dev, &[1.2, -1.0, 0.8, -0.6], [4]).unwrap());
    let critic_v =
        Parameter::new(Tensor::from_slice_f32(&dev, &[0.0, 0.0, 0.0, 0.0], [4]).unwrap());
    let returns =
        Variable::constant(Tensor::from_slice_f32(&dev, &[1.0, -0.8, 0.6, -0.5], [4]).unwrap());
    let ent = Variable::constant(Tensor::from_slice_f32(&dev, &[0.3, 0.3, 0.3, 0.3], [4]).unwrap());
    let mut ppo_opt = AdamW::new(vec![ParamGroup::new(
        vec![actor_lp.clone(), critic_v.clone()],
        8e-2,
        0.0,
    )]);

    let p0 = ppo_actor_critic_loss(
        &actor_lp.var(),
        &old_lp,
        &adv,
        &critic_v.var(),
        &returns,
        &ent,
        0.2,
        0.5,
        0.01,
    )
    .unwrap();
    let v0 = p0.value_loss;
    let t0 = p0.total_loss.data().item_f32().unwrap();
    for _ in 0..15 {
        ppo_opt.zero_grad();
        let m = ppo_actor_critic_loss(
            &actor_lp.var(),
            &old_lp,
            &adv,
            &critic_v.var(),
            &returns,
            &ent,
            0.2,
            0.5,
            0.01,
        )
        .unwrap();
        m.total_loss.backward().unwrap();
        assert!(actor_lp.grad().is_some() && critic_v.grad().is_some());
        ppo_opt.step().unwrap();
    }
    let p1 = ppo_actor_critic_loss(
        &actor_lp.var(),
        &old_lp,
        &adv,
        &critic_v.var(),
        &returns,
        &ent,
        0.2,
        0.5,
        0.01,
    )
    .unwrap();
    assert!(p1.value_loss < v0 * 0.25, "PPO value critic must converge");
    assert!(
        p1.total_loss.data().item_f32().unwrap() < t0,
        "PPO total loss must decrease"
    );
}

#[test]
fn e2e_15_knowledge_distillation_kl_ce_and_feature_alignment() {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    dev.manual_seed(1015);

    let student_head = Linear::new(&dev, 8, 6, true).unwrap();
    let student_feat = Linear::new(&dev, 8, 8, false).unwrap();
    let mut params = student_head.parameters();
    params.extend(student_feat.parameters());
    let mut opt = AdamW::new(vec![ParamGroup::new(params, 8e-2, 0.0)]);

    let x = Variable::constant(Tensor::randn(&dev, [4, 8]).unwrap());
    let teacher_logits = Tensor::from_slice_f32(
        &dev,
        &[
            3.0, 0.1, -1.0, 0.0, 0.2, -0.5, // target 0
            -0.5, 3.2, 0.2, -0.4, 0.1, 0.0, // target 1
            0.0, -0.2, 3.1, 0.3, -0.5, 0.1, // target 2
            -0.3, 0.1, 0.0, 3.4, -0.1, 0.2, // target 3
        ],
        [4, 6],
    )
    .unwrap();
    let teacher_hidden = Tensor::randn(&dev, [4, 8]).unwrap();
    let targets = Tensor::from_slice_i32(&dev, &[0, 1, 2, 3], [4]).unwrap();
    let cfg = DistillationConfig {
        temperature: 2.0,
        alpha_kl: 0.7,
        alpha_ce: 0.3,
        alpha_feat: 0.2,
    };

    let l0 = distillation_loss(
        &student_head.forward(&x).unwrap(),
        &teacher_logits,
        &targets,
        Some(&student_feat.forward(&x).unwrap()),
        Some(&teacher_hidden),
        cfg,
    )
    .unwrap()
    .data()
    .item_f32()
    .unwrap();

    for _ in 0..25 {
        opt.zero_grad();
        let s_logits = student_head.forward(&x).unwrap();
        let s_hid = student_feat.forward(&x).unwrap();
        let loss = distillation_loss(
            &s_logits,
            &teacher_logits,
            &targets,
            Some(&s_hid),
            Some(&teacher_hidden),
            cfg,
        )
        .unwrap();
        loss.backward().unwrap();
        assert!(student_head.weight.grad().is_some());
        assert!(student_feat.weight.grad().is_some());
        opt.step().unwrap();
    }

    let l1 = distillation_loss(
        &student_head.forward(&x).unwrap(),
        &teacher_logits,
        &targets,
        Some(&student_feat.forward(&x).unwrap()),
        Some(&teacher_hidden),
        cfg,
    )
    .unwrap()
    .data()
    .item_f32()
    .unwrap();
    assert!(
        l1 < l0 * 0.25,
        "Knowledge distillation loss failed to drop: {l0:.4} -> {l1:.4}"
    );
}

// ================================================================================================
// 5. MoE Top-K Router Fine-Tuning (Tests 16-17)
// ================================================================================================

#[test]
fn e2e_16_moe_topk_router_aux_loss_and_routed_expert_grads() {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    dev.manual_seed(1016);

    let cfg = MoeLmConfig {
        vocab_size: 24,
        hidden_size: 16,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        expert_intermediate_size: 24,
        num_experts: 4,
        top_k: 2,
        aux_loss_coef: 0.05,
        rms_norm_eps: 1e-5,
        gradient_checkpointing: false,
    };
    let model = MoeCausalLm::new(&dev, cfg).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(model.parameters(), 3e-2, 0.0)]);

    let input_ids = Tensor::from_slice_i32(
        &dev,
        &[1, 2, 3, 4, 5, 6, 7, 8, 2, 4, 6, 8, 1, 3, 5, 7],
        [2, 8],
    )
    .unwrap();
    let target_ids = Tensor::from_slice_i32(
        &dev,
        &[2, 3, 4, 5, 6, 7, 8, 9, 4, 6, 8, 10, 3, 5, 7, 9],
        [2, 8],
    )
    .unwrap();

    let mut ce0 = 0.0_f32;
    let mut ce_last = 0.0_f32;
    for step in 0..14 {
        opt.zero_grad();
        let (total, ce, out) = model.causal_lm_loss(&input_ids, &target_ids).unwrap();
        let aux_v = out.aux_loss.data().item_f32().unwrap();
        let ce_v = ce.data().item_f32().unwrap();
        assert!(
            aux_v.is_finite() && aux_v > 0.0,
            "aux_loss must be > 0: {aux_v}"
        );
        if step == 0 {
            ce0 = ce_v;
        }
        ce_last = ce_v;
        total.backward().unwrap();
        if step == 0 {
            // Router and at least top_k routed experts must receive finite non-zero gradients
            assert!(model.layers[0].router.weight.grad().is_some());
            let routed_with_grad = model.layers[0]
                .experts_w1
                .iter()
                .filter(|w| {
                    w.grad()
                        .and_then(|g| g.to_vec_f32().ok())
                        .is_some_and(|vals| vals.iter().any(|&v| v.abs() > 1e-8))
                })
                .count();
            assert!(
                routed_with_grad >= 2,
                "expected >= top_k=2 experts with non-zero grads, got {routed_with_grad}"
            );
        }
        opt.step().unwrap();
    }
    assert!(
        ce_last < ce0 * 0.5,
        "MoE Top-K CE failed to converge: {ce0:.4} -> {ce_last:.4}"
    );
}

#[test]
fn e2e_17_moe_gradient_checkpointing_parity_with_uncheckpointed() {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    let cfg_plain = MoeLmConfig {
        vocab_size: 20,
        hidden_size: 16,
        num_layers: 1,
        num_heads: 4,
        num_kv_heads: 2,
        expert_intermediate_size: 24,
        num_experts: 4,
        top_k: 2,
        aux_loss_coef: 0.02,
        rms_norm_eps: 1e-5,
        gradient_checkpointing: false,
    };
    let mut cfg_ckpt = cfg_plain.clone();
    cfg_ckpt.gradient_checkpointing = true;

    dev.manual_seed(1017);
    let m_plain = MoeCausalLm::new(&dev, cfg_plain).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("moe.safetensors");
    m_plain.save_safetensors(&path).unwrap();

    let m_ckpt = MoeCausalLm::new(&dev, cfg_ckpt).unwrap();
    m_ckpt.load_safetensors(&dev, &path, true).unwrap();

    let inp = Tensor::from_slice_i32(&dev, &[1, 3, 5, 7, 2, 4, 6, 8], [2, 4]).unwrap();
    let tgt = Tensor::from_slice_i32(&dev, &[3, 5, 7, 9, 4, 6, 8, 10], [2, 4]).unwrap();

    let (tot_p, ce_p, _) = m_plain.causal_lm_loss(&inp, &tgt).unwrap();
    let (tot_c, ce_c, _) = m_ckpt.causal_lm_loss(&inp, &tgt).unwrap();
    assert!((ce_p.data().item_f32().unwrap() - ce_c.data().item_f32().unwrap()).abs() < 1e-5);

    tot_p.backward().unwrap();
    tot_c.backward().unwrap();
    let gp = m_plain.layers[0]
        .attn
        .q_proj
        .weight
        .grad()
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let gc = m_ckpt.layers[0]
        .attn
        .q_proj
        .weight
        .grad()
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert!(
        cosine_sim_f32(&gp, &gc) > 0.9999,
        "checkpointed MoE attention grad diverged from uncheckpointed"
    );
}

// ================================================================================================
// 6. Checkpoint Save & Exact Mid-Training Resume (Test 18)
// ================================================================================================

#[test]
fn e2e_18_checkpoint_atomic_save_exact_mid_training_resume_and_snapshot() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        1018,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        optimizer_8bit: true,
        lora_plus_b_lr_ratio: 4.0,
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 88,
        ..CausalLoraConfig::default()
    };
    let ex = CausalExample::from_prompt_completion(&[1, 3, 7], &[11, 15, 19, 2], 64).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let ckpt_dir = tmp.path().join("ckpt_step3");

    let mut tr_cont = CausalLoraTrainer::new(Arc::clone(&model), cfg.clone()).unwrap();
    for step in 1..=3_u64 {
        tr_cont.zero_grad().unwrap();
        let _ = tr_cont.forward_backward_sft(&ex, 1.0).unwrap();
        let _ = tr_cont.optim_step(1e-2).unwrap();
        if step == 3 {
            tr_cont.save_state(&ckpt_dir, 1, 3, 777_777).unwrap();
        }
    }

    let mut tr_resumed = CausalLoraTrainer::new(Arc::clone(&model), cfg).unwrap();
    let meta = tr_resumed.load_state(&ckpt_dir).unwrap();
    assert_eq!(meta.epoch, 1);
    assert_eq!(meta.step, 3);
    assert_eq!(meta.data_cursor, 3);
    assert_eq!(meta.rng_state, 777_777);
    assert!(meta.optimizer_8bit);

    // Continue both trainers 4 more steps -> loss continuity & exact parity
    for _ in 0..4 {
        tr_cont.zero_grad().unwrap();
        let st1 = tr_cont.forward_backward_sft(&ex, 1.0).unwrap();
        let _ = tr_cont.optim_step(1e-2).unwrap();

        tr_resumed.zero_grad().unwrap();
        let st2 = tr_resumed.forward_backward_sft(&ex, 1.0).unwrap();
        let _ = tr_resumed.optim_step(1e-2).unwrap();

        assert!(
            (st1.mean_nll - st2.mean_nll).abs() < 1e-4,
            "mid-training resume NLL diverged: {:.6} vs {:.6}",
            st1.mean_nll,
            st2.mean_nll
        );
    }

    let out_cont = tr_cont.forward_logprobs(&ex, true).unwrap();
    let out_res = tr_resumed.forward_logprobs(&ex, true).unwrap();
    let lp_diff = out_cont
        .logprobs
        .iter()
        .zip(&out_res.logprobs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(lp_diff < 1e-4, "resumed logprobs diverged: {lp_diff:.6}");

    // Snapshot & rollback check
    let snap = tr_cont.snapshot().unwrap();
    tr_cont.zero_grad().unwrap();
    let _ = tr_cont.forward_backward_sft(&ex, 1.0).unwrap();
    let _ = tr_cont.optim_step(5e-2).unwrap();
    let mutated = tr_cont.forward_logprobs(&ex, true).unwrap();
    assert!((mutated.mean_nll - out_cont.mean_nll).abs() > 1e-4);

    tr_cont.restore_snapshot(&snap).unwrap();
    let restored = tr_cont.forward_logprobs(&ex, true).unwrap();
    assert!((restored.mean_nll - out_cont.mean_nll).abs() < 1e-5);
}

// ================================================================================================
// 7. `inspect` Dataset Audit & Cleaning (Tests 19-21)
// ================================================================================================

#[test]
fn e2e_19_inspect_length_distribution_truncation_and_wiped_assistant() {
    let short_a = CausalExample::from_prompt_completion(&[1, 2, 3], &[4, 5, 6], 0).unwrap(); // len 6
    let medium =
        CausalExample::from_prompt_completion(&[1, 2, 3, 4, 5, 6], &[7, 8, 9, 10], 0).unwrap(); // len 10
    let long_prompt: Vec<u32> = (1..=30).collect();
    let wiped = CausalExample::from_prompt_completion(&long_prompt, &[40, 41, 42, 43], 0).unwrap(); // len 34

    let examples = vec![short_a.clone(), short_a, medium, wiped];
    let rep = analyze_tokenized_examples(DetectedDatasetKind::Sft, &examples, 24);

    assert_eq!(rep.valid_examples, 4);
    assert_eq!(rep.min_len, 6);
    assert_eq!(rep.max_len, 34);
    assert!(rep.p50_len >= 6 && rep.p95_len >= rep.p50_len);
    assert_eq!(rep.duplicate_examples, 1);
    assert_eq!(rep.truncated_examples, 1);
    assert!((rep.truncated_ratio - 0.25).abs() < 1e-6);
    assert_eq!(rep.wiped_supervised_on_truncate, 1);
    assert!(rep.recommended_max_seq_len >= 128);

    let hist_total: usize = rep.length_histogram.iter().map(|(_, c)| *c).sum();
    assert_eq!(hist_total, rep.valid_examples);
    assert!(rep.warnings.iter().any(|w| w.contains("100%")));
    assert!(rep.format_report().contains("Length histogram:"));
}

#[test]
fn e2e_20_inspect_duplicates_train_eval_leakage_and_json_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join("model");
    fs::create_dir_all(&model_dir).unwrap();
    let tok = make_rich_wordlevel_tokenizer();
    tok.save(model_dir.join("tokenizer.json"), false).unwrap();

    let train_path = dir.path().join("train.jsonl");
    let eval_path = dir.path().join("eval.jsonl");
    fs::write(
        &train_path,
        concat!(
            "{\"prompt\":\"hello world\",\"completion\":\"yes\"}\n",
            "{\"prompt\":\"hello world\",\"completion\":\"yes\"}\n",
            "{\"prompt\":\"alpha beta\",\"completion\":\"no\"}\n"
        ),
    )
    .unwrap();
    fs::write(
        &eval_path,
        concat!(
            "{\"prompt\":\"hello world\",\"completion\":\"yes\"}\n",
            "{\"prompt\":\"Hello   world\",\"completion\":\"yes\"}\n",
            "{\"prompt\":\"gamma delta\",\"completion\":\"no\"}\n"
        ),
    )
    .unwrap();

    let rep =
        inspect_sft_dataset_with_eval_from_model_dir(&train_path, Some(&eval_path), &model_dir, 64)
            .unwrap();
    assert_eq!(rep.valid_examples, 3);
    assert_eq!(rep.duplicate_examples, 1);
    let leak = rep.leakage.as_ref().expect("leakage report attached");
    assert_eq!(leak.eval_examples, 3);
    assert_eq!(leak.exact_prompt_overlaps, 1);
    assert_eq!(leak.normalized_prompt_overlaps, 2);
    assert!((leak.overlap_ratio - (2.0 / 3.0)).abs() < 1e-6);
    assert!(rep.warnings.iter().any(|w| w.contains("DATA LEAKAGE")));

    // Direct `check_train_eval_leakage` + JSON serialization roundtrip
    let train_exs = vec![CausalExample::from_prompt_completion(&[10, 11], &[19], 0).unwrap()];
    let eval_exs = vec![CausalExample::from_prompt_completion(&[12, 11], &[19], 0).unwrap()];
    let direct_leak = check_train_eval_leakage(&train_exs, &eval_exs, &tok);
    assert_eq!(direct_leak.exact_prompt_overlaps, 0);
    assert_eq!(direct_leak.normalized_prompt_overlaps, 1);

    let json = serde_json::to_string(&rep).unwrap();
    let parsed: tensa_lm_train::DatasetInspectionReport = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.duplicate_examples, 1);
    assert_eq!(parsed.leakage.unwrap().normalized_prompt_overlaps, 2);
}

#[test]
fn e2e_21_inspect_fix_cleaned_export_and_malformed_jsonl_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join("model");
    fs::create_dir_all(&model_dir).unwrap();
    let tok = make_rich_wordlevel_tokenizer();
    tok.save(model_dir.join("tokenizer.json"), false).unwrap();

    let raw_jsonl = dir.path().join("dirty.jsonl");
    let dedup_out = dir.path().join("dedup.jsonl");
    let fixed_out = dir.path().join("fixed.jsonl");
    let long_prompt = "extra ".repeat(40);
    fs::write(
        &raw_jsonl,
        format!(
            concat!(
                "{{\"prompt\":\"hello world\",\"completion\":\"yes\"}}\n",
                "{{\"completion\":\"yes\",\"prompt\":\"hello world\"}}\n",
                "NOT VALID JSON {{{{\n",
                "[1, 2, 3]\n",
                "{{\"prompt\":\"{lp}\",\"completion\":\"no\"}}\n",
                "{{\"prompt\":\"alpha beta\",\"completion\":\"ok\"}}\n"
            ),
            lp = long_prompt.trim()
        ),
    )
    .unwrap();

    // 1. `dedup_jsonl_file`: removes canonical duplicate + 2 malformed lines
    let d_sum = dedup_jsonl_file(&raw_jsonl, &dedup_out).unwrap();
    assert_eq!(d_sum.input_rows, 6);
    assert_eq!(d_sum.removed_duplicates, 1);
    assert_eq!(d_sum.removed_malformed, 2);
    assert_eq!(d_sum.kept_rows, 3);

    // 2. `clean_sft_dataset_to_jsonl` with `--drop-truncated` (`max_seq_len = 16`)
    let c_sum = clean_sft_dataset_to_jsonl(&raw_jsonl, &fixed_out, Some((16, &model_dir))).unwrap();
    assert_eq!(c_sum.removed_duplicates, 1);
    assert_eq!(c_sum.removed_malformed, 2);
    assert_eq!(c_sum.removed_truncated, 1);
    assert_eq!(c_sum.kept_rows, 2);

    // Cleaned file loads cleanly via `load_sft_jsonl`
    let loaded = load_sft_jsonl(&fixed_out, &tok, Some(2), 64).unwrap();
    assert_eq!(loaded.len(), 2);

    // Purely malformed JSONL file is rejected by `load_sft_jsonl`
    let bad_only = dir.path().join("broken.jsonl");
    fs::write(&bad_only, "{bad json\n{still broken\n").unwrap();
    assert!(load_sft_jsonl(&bad_only, &tok, Some(2), 64).is_err());
}

// ================================================================================================
// 8. `plan` Memory Budget & Config Validation (Tests 22-23)
// ================================================================================================

#[test]
fn e2e_22_plan_memory_budget_quant_scaling_and_target_tiers() {
    let cfg = CausalLmConfig {
        model_type: "qwen3".to_owned(),
        family: CausalLmFamily::Qwen3,
        hidden_size: 2048,
        intermediate_size: 6144,
        num_hidden_layers: 28,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 151_936,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        max_position_embeddings: 32_768,
        tie_word_embeddings: true,
        attention_bias: false,
        has_qk_norm: true,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(151_643),
        eos_token_ids: vec![151_645],
    };

    let mk_req = |mode: TrainPlanMode, quant: BaseQuantMode, optim_8bit: bool, budget: usize| {
        TrainPlanRequest {
            mode,
            quant,
            rank: 16,
            targets: LoraTarget::all(),
            layer_range: None,
            optim_8bit,
            num_examples: 200,
            epochs: 3,
            batch_size: 4,
            micro_batch: 2,
            max_seq_len: 512,
            group_size: if mode == TrainPlanMode::Grpo { 4 } else { 1 },
            cartridge_slots: if mode == TrainPlanMode::Cartridge {
                16
            } else {
                0
            },
            router_layers: if mode == TrainPlanMode::Router { 14 } else { 0 },
            local_vram_budget_bytes: budget,
        }
    };

    let p_bf16 = estimate_training_plan(
        &cfg,
        &mk_req(TrainPlanMode::Sft, BaseQuantMode::Bf16, false, 32 << 30),
    )
    .unwrap();
    let p_q8 = estimate_training_plan(
        &cfg,
        &mk_req(
            TrainPlanMode::Sft,
            BaseQuantMode::Q8 { group_size: 64 },
            true,
            32 << 30,
        ),
    )
    .unwrap();
    let p_q4 = estimate_training_plan(
        &cfg,
        &mk_req(
            TrainPlanMode::Sft,
            BaseQuantMode::Q4 { group_size: 64 },
            true,
            32 << 30,
        ),
    )
    .unwrap();

    assert!(p_bf16.linear_weight_bytes > p_q8.linear_weight_bytes);
    assert!(p_q8.linear_weight_bytes > p_q4.linear_weight_bytes);
    assert!(p_bf16.optimizer_state_bytes > p_q4.optimizer_state_bytes);
    assert!(p_q4.cce_saved_logits_bytes > 0);
    assert_eq!(p_q4.recommended_target, RecommendedTarget::Local);
    assert!(p_q4.format_table().contains("tensa train --plan"));

    // Small local budget forces cloud GPU tier selection
    let p_tiny_local = estimate_training_plan(
        &cfg,
        &mk_req(
            TrainPlanMode::Sft,
            BaseQuantMode::Q4 { group_size: 64 },
            true,
            1 << 30,
        ),
    )
    .unwrap();
    assert_ne!(p_tiny_local.recommended_target, RecommendedTarget::Local);

    // Other modes (DPO, GRPO, Cartridge, Router) compute cleanly
    for mode in [
        TrainPlanMode::Dpo,
        TrainPlanMode::Grpo,
        TrainPlanMode::Cartridge,
        TrainPlanMode::Router,
    ] {
        let p = estimate_training_plan(
            &cfg,
            &mk_req(mode, BaseQuantMode::Q4 { group_size: 64 }, true, 32 << 30),
        )
        .unwrap();
        assert!(p.peak_vram_bytes > 0);
        assert!(p.total_steps > 0);
    }
}

#[test]
fn e2e_23_plan_and_recipe_config_validation_rejects_invalid_params() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = build_tiny_lm(cpu, CausalLmFamily::Llama, BaseQuantMode::Bf16, false, 1023);
    let cfg = model.config().clone();

    let base_req = TrainPlanRequest {
        mode: TrainPlanMode::Sft,
        quant: BaseQuantMode::Bf16,
        rank: 8,
        targets: LoraTarget::all(),
        layer_range: None,
        optim_8bit: false,
        num_examples: 10,
        epochs: 1,
        batch_size: 2,
        micro_batch: 2,
        max_seq_len: 128,
        group_size: 1,
        cartridge_slots: 0,
        router_layers: 0,
        local_vram_budget_bytes: 0,
    };
    let mut bad_batch = base_req.clone();
    bad_batch.batch_size = 0;
    assert!(estimate_training_plan(&cfg, &bad_batch).is_err());

    let mut bad_mb = base_req.clone();
    bad_mb.micro_batch = 0;
    assert!(estimate_training_plan(&cfg, &bad_mb).is_err());

    let mut bad_seq = base_req;
    bad_seq.max_seq_len = 0;
    assert!(estimate_training_plan(&cfg, &bad_seq).is_err());

    // CausalLoraConfig validation
    let bad_lora = CausalLoraConfig {
        rank: 0,
        ..CausalLoraConfig::default()
    };
    assert!(bad_lora.validate(2).is_err());

    let bad_layers = CausalLoraConfig {
        layer_range: Some((2, 2)),
        ..CausalLoraConfig::default()
    };
    assert!(bad_layers.validate(2).is_err());

    // TrainRecipeConfig validation (invalid lr, rank, epochs, mode, empty data, oversized sweep)
    let mut bad_lr = TrainRecipeConfig {
        lr: -1e-4,
        ..TrainRecipeConfig::default()
    };
    assert!(bad_lr.validate().is_err());
    bad_lr.lr = f32::NAN;
    assert!(bad_lr.validate().is_err());

    let mut bad_rank = TrainRecipeConfig {
        rank: 0,
        ..TrainRecipeConfig::default()
    };
    assert!(bad_rank.validate().is_err());
    bad_rank.rank = 2048;
    assert!(bad_rank.validate().is_err());

    let bad_mode = TrainRecipeConfig {
        mode: "invalid_algo".to_owned(),
        ..TrainRecipeConfig::default()
    };
    assert!(bad_mode.validate().is_err());

    let bad_data = TrainRecipeConfig {
        data: "   ".to_owned(),
        ..TrainRecipeConfig::default()
    };
    assert!(bad_data.validate().is_err());

    let big_sweep = TrainRecipeConfig {
        sweep: Some(SweepGrid {
            lr: vec![1e-4, 2e-4, 3e-4],
            rank: vec![8, 16, 32],
            epochs: vec![1, 2],
            lora_plus: vec![1.0, 4.0],
        }),
        ..TrainRecipeConfig::default()
    };
    assert!(big_sweep.expand_sweep_trials(10).is_err());
}

// ================================================================================================
// 9. `eval` Benchmark Scoring, Verifiers & Judge De-Biasing (Tests 24-25)
// ================================================================================================

#[test]
fn e2e_24_eval_suite_base_vs_lora_adapter_nll_and_baseline_reuse() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        1024,
    ));

    let ex1 = CausalExample::from_prompt_completion(&[1, 3, 5], &[7, 9, 11, 2], 64).unwrap();
    let ex2 = CausalExample::from_prompt_completion(&[1, 4, 6], &[8, 10, 12, 2], 64).unwrap();
    let examples = vec![ex1.clone(), ex2.clone()];

    // Train a quick LoRA adapter and export it
    let mut tr = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            cce_chunk_s: 4,
            cce_chunk_v: 32,
            seed: 19,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();
    for _ in 0..8 {
        tr.zero_grad().unwrap();
        let _ = tr.forward_backward_sft_batch(&[&ex1, &ex2], 1.0).unwrap();
        let _ = tr.optim_step(2e-2).unwrap();
    }
    let tmp = tempfile::tempdir().unwrap();
    let peft_dir = tmp.path().join("tuned_v1");
    tr.export_peft(&peft_dir, "eval-test").unwrap();

    let report = run_eval_suite(
        Arc::clone(&model),
        &examples,
        &[EvalCandidateSpec {
            name: "tuned_v1".to_owned(),
            adapter_dir: Some(peft_dir.clone()),
        }],
        Some("contains"),
        true,
        4,
        1000,
        42,
    )
    .unwrap();

    assert_eq!(report.candidates.len(), 2);
    let base_sum = &report.candidates[0];
    let tuned_sum = &report.candidates[1];
    assert_eq!(base_sum.name, "base");
    assert_eq!(tuned_sum.name, "tuned_v1");
    assert!(
        tuned_sum.mean_nll < base_sum.mean_nll * 0.5,
        "trained adapter NLL ({:.4}) should beat base ({:.4})",
        tuned_sum.mean_nll,
        base_sum.mean_nll
    );
    assert!(tuned_sum.perplexity < base_sum.perplexity);
    assert!(report.format_table().contains("tuned_v1"));

    // Baseline reuse succeeds for matching length and rejects mismatched length
    let reused = run_eval_suite_with_baseline(
        Arc::clone(&model),
        &examples,
        &[EvalCandidateSpec {
            name: "tuned_v1".to_owned(),
            adapter_dir: Some(peft_dir.clone()),
        }],
        Some("contains"),
        true,
        4,
        1000,
        42,
        Some(base_sum.clone()),
    )
    .unwrap();
    assert!((reused.candidates[1].mean_nll - tuned_sum.mean_nll).abs() < 1e-5);

    assert!(
        run_eval_suite_with_baseline(
            model,
            &examples[..1],
            &[EvalCandidateSpec {
                name: "tuned_v1".to_owned(),
                adapter_dir: Some(peft_dir),
            }],
            None,
            false,
            4,
            1000,
            42,
            Some(base_sum.clone()),
        )
        .is_err()
    );
}

#[test]
fn e2e_25_eval_reward_verifiers_and_position_swapped_judge_debiasing() {
    let v_exact = RewardVerifier::from_spec("exact", 500).unwrap();
    assert_eq!(v_exact.score("q", "  42 ", "42").unwrap(), 1.0);
    assert_eq!(v_exact.score("q", "43", "42").unwrap(), 0.0);

    let v_contains = RewardVerifier::from_spec("contains", 500).unwrap();
    assert_eq!(
        v_contains
            .score("q", "The answer is Paris.", "Paris")
            .unwrap(),
        1.0
    );

    let v_regex = RewardVerifier::from_spec("regex:^\\d{4}$", 500).unwrap();
    assert_eq!(v_regex.score("q", "2026", "").unwrap(), 1.0);
    assert_eq!(v_regex.score("q", "abcd", "").unwrap(), 0.0);

    let v_json = RewardVerifier::from_spec("json-keys:name,score", 500).unwrap();
    assert_eq!(
        v_json
            .score("q", "{\"name\":\"ok\",\"score\":1}", "")
            .unwrap(),
        1.0
    );
    assert_eq!(v_json.score("q", "{\"name\":\"ok\"}", "").unwrap(), 0.0);
    assert!(RewardVerifier::from_spec("regex:[unclosed", 500).is_err());

    // Position-swapped blind judge de-biasing
    let prompt = build_judge_prompt("Capital of France?", "Paris", "Lyon", "Paris");
    assert!(prompt.contains("[Response A]") && prompt.contains("[Response B]"));

    let (c1, r1) = parse_judge_response(r#"{"winner":"B","reason":"exact match"}"#);
    assert_eq!(c1, JudgeChoice::B);
    assert_eq!(r1, "exact match");
    let (c2, _) = parse_judge_response("Winner: A");
    assert_eq!(c2, JudgeChoice::A);

    // Consistent Win: (B, A) -> (Win, true)
    assert_eq!(
        aggregate_judge_verdict(JudgeChoice::B, JudgeChoice::A),
        (JudgeVerdict::Win, true)
    );
    // Pure position bias: (A, A) -> cancelled to (Tie, false)
    assert_eq!(
        aggregate_judge_verdict(JudgeChoice::A, JudgeChoice::A),
        (JudgeVerdict::Tie, false)
    );
    // Consistent Loss: (A, B) -> (Loss, true)
    assert_eq!(
        aggregate_judge_verdict(JudgeChoice::A, JudgeChoice::B),
        (JudgeVerdict::Loss, true)
    );

    let summary = summarize_judge_outcomes(
        "local-judge".to_owned(),
        vec![
            JudgePairOutcome {
                index: 0,
                prompt: "p0".to_owned(),
                forward_choice: JudgeChoice::B,
                swapped_choice: JudgeChoice::A,
                verdict: JudgeVerdict::Win,
                position_consistent: true,
                rationale: "ok".to_owned(),
            },
            JudgePairOutcome {
                index: 1,
                prompt: "p1".to_owned(),
                forward_choice: JudgeChoice::A,
                swapped_choice: JudgeChoice::A,
                verdict: JudgeVerdict::Tie,
                position_consistent: false,
                rationale: "pos bias".to_owned(),
            },
        ],
    );
    assert_eq!(summary.wins, 1);
    assert_eq!(summary.ties, 1);
    assert!((summary.win_rate - 0.5).abs() < 1e-6);
    assert!((summary.position_consistent_rate - 0.5).abs() < 1e-6);
}

// ================================================================================================
// 10. Chat Template Rendering & Assistant-Only Masking (Test 26)
// ================================================================================================

#[test]
fn e2e_26_chat_template_chatml_llama3_qwen_rendering_and_masking() {
    let tok = make_rich_wordlevel_tokenizer();
    let msgs = vec![
        ChatMessage {
            role: "user".to_owned(),
            content: "hello world".to_owned(),
        },
        ChatMessage {
            role: "assistant".to_owned(),
            content: "Paris yes".to_owned(),
        },
    ];

    // 1. ChatML fallback
    let chatml = ChatTemplate::fallback_chatml();
    assert!(chatml.is_fallback());
    let chatml_gen = chatml.render(&msgs[..1], true).unwrap();
    assert!(
        chatml_gen.contains("<|im_start|>user") && chatml_gen.ends_with("<|im_start|>assistant")
    );
    let chatml_ex = chatml
        .tokenize_messages_with_mask(&tok, &msgs, 128)
        .unwrap();
    assert!(chatml_ex.supervised_tokens() > 0);
    assert_eq!(
        chatml_ex.targets[0], CCE_IGNORE_INDEX,
        "user prompt prefix must be masked"
    );

    // 2. Llama-3 Jinja template
    let llama3_src = concat!(
        "{{ bos_token }}",
        "{%- for m in messages -%}",
        "<|start_header_id|> {{ m.role }} <|end_header_id|> {{ m.content }} <|eot_id|> ",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}",
        "<|start_header_id|> assistant <|end_header_id|> ",
        "{%- endif -%}"
    );
    let llama3 = ChatTemplate::from_source(llama3_src, "<|begin_of_text|> ", "<|eot_id|>").unwrap();
    assert!(!llama3.is_fallback());
    let llama_gen = llama3.render(&msgs[..1], true).unwrap();
    assert!(llama_gen.starts_with("<|begin_of_text|>"));
    assert!(llama_gen.contains("<|start_header_id|> assistant <|end_header_id|>"));
    let llama_ex = llama3
        .tokenize_messages_with_mask(&tok, &msgs, 128)
        .unwrap();
    assert!(llama_ex.supervised_tokens() >= 2);
    assert_eq!(llama_ex.targets[0], CCE_IGNORE_INDEX);

    // 3. Qwen-style template with default system prompt injection
    let qwen_src = concat!(
        "{%- for m in messages -%}",
        "<|im_start|> {{ m.role }} {{ m.content }} <|im_end|> ",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}",
        "<|im_start|> assistant ",
        "{%- endif -%}"
    );
    let qwen = ChatTemplate::from_source(qwen_src, "", "<|im_end|>")
        .unwrap()
        .with_system_prompt(Some("concise helper"));
    assert_eq!(qwen.system_prompt(), Some("concise helper"));
    let qwen_rendered = qwen.render(&msgs[..1], true).unwrap();
    assert!(qwen_rendered.contains("system concise helper"));
    let qwen_ex = qwen.tokenize_messages_with_mask(&tok, &msgs, 128).unwrap();
    assert!(qwen_ex.supervised_tokens() >= 2);

    // Invalid Jinja syntax must fail eagerly
    assert!(ChatTemplate::from_source("{% if unclosed", "", "").is_err());
}

// ================================================================================================
// 11. `tok_cache` Save/Reload Hit & Invalidation on Source Change (Test 27)
// ================================================================================================

#[test]
fn e2e_27_tok_cache_build_hit_source_invalidation_and_pack_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join("model");
    let cache_dir = dir.path().join("cache");
    fs::create_dir_all(&model_dir).unwrap();

    let tok = make_rich_wordlevel_tokenizer();
    tok.save(model_dir.join("tokenizer.json"), false).unwrap();
    let tmpl = ChatTemplate::fallback_chatml();

    let src = dir.path().join("train.jsonl");
    fs::write(
        &src,
        concat!(
            "{\"prompt\":\"hello world\",\"completion\":\"yes\"}\n",
            "{\"prompt\":\"alpha beta\",\"completion\":\"no\"}\n"
        ),
    )
    .unwrap();
    let fp1 = compute_source_fingerprint(&src).unwrap();

    // 1st call -> cache miss (builds `.tok.safetensors`)
    let (ds1, path1, hit1) = load_or_build_tokenized_dataset(
        &src,
        &cache_dir,
        &tok,
        "tok_fp",
        &tmpl,
        "tpl_fp",
        Some(2),
        64,
    )
    .unwrap();
    assert!(!hit1);
    assert!(path1.is_file());
    assert_eq!(ds1.len(), 2);
    assert_eq!(ds1.meta().source_blake3, fp1);

    // 2nd identical call -> cache hit returning identical examples
    let (ds2, path2, hit2) = load_or_build_tokenized_dataset(
        &src,
        &cache_dir,
        &tok,
        "tok_fp",
        &tmpl,
        "tpl_fp",
        Some(2),
        64,
    )
    .unwrap();
    assert!(hit2);
    assert_eq!(path1, path2);
    assert_eq!(ds2.all_examples(), ds1.all_examples());
    assert_eq!(SftDataset::get_example(&ds2, 0), ds1.get(0));

    // Modify source file -> fingerprint changes -> cache invalidated & rebuilt
    fs::write(
        &src,
        concat!(
            "{\"prompt\":\"hello world\",\"completion\":\"yes\"}\n",
            "{\"prompt\":\"alpha beta\",\"completion\":\"no\"}\n",
            "{\"prompt\":\"gamma delta\",\"completion\":\"ok\"}\n"
        ),
    )
    .unwrap();
    let fp2 = compute_source_fingerprint(&src).unwrap();
    assert_ne!(fp1, fp2);

    let (ds3, path3, hit3) = load_or_build_tokenized_dataset(
        &src,
        &cache_dir,
        &tok,
        "tok_fp",
        &tmpl,
        "tpl_fp",
        Some(2),
        64,
    )
    .unwrap();
    assert!(!hit3);
    assert_ne!(path1, path3);
    assert_eq!(ds3.len(), 3);

    // Explicit portable pack + O(1) header meta read + corrupt file rejection
    let packed = dir.path().join("packed.tok.safetensors");
    let meta = pack_sft_dataset_from_model_dir(&src, &model_dir, &packed, 64).unwrap();
    assert_eq!(meta.num_examples, 3);
    assert_eq!(TokenizedDataset::read_header_meta(&packed).unwrap(), meta);
    assert_eq!(count_jsonl_examples(&packed).unwrap(), 3);

    let corrupt = dir.path().join("bad.tok.safetensors");
    fs::write(&corrupt, b"short").unwrap();
    assert!(TokenizedDataset::open_mmap(&corrupt).is_err());
}

// ================================================================================================
// 12. Data Detection, Packing & Train/Val Split (Test 28)
// ================================================================================================

#[test]
fn e2e_28_data_detection_token_budget_packing_and_train_val_split() {
    let dir = tempfile::tempdir().unwrap();
    let sft_f = dir.path().join("sft.jsonl");
    let dpo_f = dir.path().join("dpo.jsonl");
    let grpo_f = dir.path().join("grpo.jsonl");
    fs::write(&sft_f, "{\"prompt\":\"hi\",\"completion\":\"there\"}\n").unwrap();
    fs::write(
        &dpo_f,
        "{\"prompt\":\"hi\",\"chosen\":\"good\",\"rejected\":\"bad\"}\n",
    )
    .unwrap();
    fs::write(&grpo_f, "{\"prompt\":\"solve 2+2\",\"answer\":\"4\"}\n").unwrap();

    assert_eq!(
        detect_dataset_kind(&sft_f).unwrap(),
        DetectedDatasetKind::Sft
    );
    assert_eq!(
        detect_dataset_kind(&dpo_f).unwrap(),
        DetectedDatasetKind::Dpo
    );
    assert_eq!(
        detect_dataset_kind(&grpo_f).unwrap(),
        DetectedDatasetKind::Grpo
    );
    assert_eq!(count_jsonl_examples(&sft_f).unwrap(), 1);

    // Token-budget packing respects both token budget and max_seqs_per_pack
    let examples: Vec<CausalExample> = (0..10)
        .map(|i| {
            let p: Vec<u32> = (1..=(3 + (i % 4) as u32)).collect();
            let c: Vec<u32> = vec![20, 21, 22, 2];
            CausalExample::from_prompt_completion(&p, &c, 64).unwrap()
        })
        .collect();
    let idxs: Vec<usize> = (0..examples.len()).collect();
    let packs = pack_examples_by_token_budget(&idxs, &examples, 18, 3);
    let mut seen_count = 0_usize;
    for pack in &packs {
        assert!(!pack.is_empty() && pack.len() <= 3);
        let tok_sum: usize = pack.iter().map(|&i| examples[i].seq_len()).sum();
        assert!(
            tok_sum <= 18 || pack.len() == 1,
            "pack exceeded token budget: {tok_sum}"
        );
        seen_count += pack.len();
    }
    assert_eq!(seen_count, examples.len());

    // Deterministic disjoint train/val split
    let (tr1, va1) = split_train_val(&examples, 0.2, 42);
    let (tr2, va2) = split_train_val(&examples, 0.2, 42);
    assert_eq!(tr1, tr2);
    assert_eq!(va1, va2);
    assert_eq!(tr1.len() + va1.len(), examples.len());
    assert!(!va1.is_empty());
}

// ================================================================================================
// 13. Unified SFT Job Runner, Telemetry & Collapse Watchdog (Test 29)
// ================================================================================================

#[test]
fn e2e_29_sft_job_runner_metrics_watchdog_and_model_card() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        1029,
    ));

    let dataset: Vec<CausalExample> = (0..6)
        .map(|i| {
            let base = (i * 4 + 3) as u32;
            CausalExample::from_prompt_completion(
                &[1, base, base + 1],
                &[base + 2, base + 3, 2],
                64,
            )
            .unwrap()
        })
        .collect();

    let tmp = tempfile::tempdir().unwrap();
    let out_dir = tmp.path().join("job_out");
    let job_cfg = SftJobConfig {
        out_dir: out_dir.clone(),
        rank: 4,
        alpha: 8.0,
        lora_plus: 4.0,
        optim_8bit: false,
        lr: 2e-2,
        weight_decay: 0.0,
        epochs: 3,
        batch_size: 2,
        micro_batch: 2,
        pack_tokens: 0,
        checkpointing: tensa_lm_train::CheckpointingMode::Auto,
        cuda_graph: true,
        val_ratio: 0.2,
        early_stop_patience: 0,
        compare_samples: 1,
        compare_max_new_tokens: 4,
        seed: 42,
        init_adapter: None,
        checkpoint_dir: None,
        resume: None,
        targets: "all".to_owned(),
        neftune_alpha: 0.0,
        eval_every_steps: 0,
        save_every_steps: 0,
        fp8: tensa_lm_train::Fp8TrainConfig::default(),
    };

    let cancel = AtomicBool::new(false);
    let mut saw_started = false;
    let mut step_events = 0_usize;
    let report = run_sft_job_dataset(
        model,
        &dataset,
        None::<&[CausalExample]>,
        &job_cfg,
        &cancel,
        |ev| match ev {
            TrainJobEvent::Started { .. } => saw_started = true,
            TrainJobEvent::Step { .. } => step_events += 1,
            _ => {}
        },
    )
    .unwrap();

    assert!(saw_started);
    assert!(step_events > 0);
    assert!(report.final_train_nll < report.initial_train_nll);
    assert!(out_dir.join("adapter_model.safetensors").is_file());
    assert!(out_dir.join("metrics.jsonl").is_file());

    // Telemetry MetricsWriter + RlCollapseMonitor + ModelCard generation
    let tele_dir = tmp.path().join("tele");
    let writer = MetricsWriter::create(&tele_dir).unwrap();
    let mut rec = MetricRecord::new(1, 1, "grpo");
    rec.kl = Some(0.9);
    rec.entropy = Some(0.01);
    let mut mon = RlCollapseMonitor::new(32);
    let w1 = mon.check_grpo(0.9, 0.01, 31.0);
    assert!(w1.len() >= 2, "must warn on KL spike and entropy collapse");
    let _ = mon.check_grpo(0.1, 0.5, 31.0);
    let w3 = mon.check_grpo(0.1, 0.5, 31.0);
    assert!(
        w3.iter().any(|w| w.contains("saturated")),
        "3-step length saturation must trigger warning"
    );
    assert!(mon.check_dpo(-0.1).is_empty());
    assert!(mon.check_dpo(-0.2).is_empty());
    assert!(!mon.check_dpo(-0.3).is_empty());

    rec.warnings = w1;
    writer.append(&rec).unwrap();
    assert!(!fs::read_to_string(writer.path()).unwrap().trim().is_empty());

    write_model_card(
        &tele_dir,
        &ModelCardSpec {
            mode: "sft".to_owned(),
            base_model: "tiny-qwen3".to_owned(),
            quant: "bf16".to_owned(),
            rank: 4,
            alpha: 8.0,
            epochs: 3,
            steps: step_events as u64,
            lr: 2e-2,
            train_examples: 5,
            val_examples: 1,
            initial_loss: report.initial_train_nll,
            final_loss: report.final_train_nll,
            best_val_nll: report.best_val_nll,
            elapsed_secs: 0.5,
            comparisons: Vec::new(),
        },
    )
    .unwrap();
    assert!(tele_dir.join("README.md").is_file());
    assert!(tele_dir.join("train_config.json").is_file());
    let _ = PathBuf::from(&tele_dir);
}

// ================================================================================================
// 14. CPU vs Apple Metal Numerical Parity (Test 30, macOS)
// ================================================================================================

#[cfg(target_os = "macos")]
#[test]
fn e2e_30_lora_sft_cpu_vs_metal_numerical_parity() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let Ok(metal) = tensa_metal::MetalContext::new().map(Arc::new) else {
        return;
    };

    let m_cpu = Arc::new(build_tiny_lm(
        cpu,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        1030,
    ));
    let m_gpu = Arc::new(build_tiny_lm(
        metal,
        CausalLmFamily::Qwen3,
        BaseQuantMode::Bf16,
        false,
        1030,
    ));
    let cfg = CausalLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: LoraTarget::all(),
        cce_chunk_s: 4,
        cce_chunk_v: 32,
        seed: 5150,
        ..CausalLoraConfig::default()
    };
    let ex = CausalExample::from_prompt_completion(&[1, 5, 9], &[13, 17, 21, 2], 64).unwrap();

    let mut tr_cpu = CausalLoraTrainer::new(m_cpu, cfg.clone()).unwrap();
    let mut tr_gpu = CausalLoraTrainer::new(m_gpu, cfg).unwrap();

    // Run 1 step so LoRA B becomes non-zero on both devices, then compare step 2 gradients
    for _ in 0..2 {
        tr_cpu.zero_grad().unwrap();
        let st_c = tr_cpu.forward_backward_sft(&ex, 1.0).unwrap();
        tr_gpu.zero_grad().unwrap();
        let st_g = tr_gpu.forward_backward_sft(&ex, 1.0).unwrap();
        assert!(
            (st_c.mean_nll - st_g.mean_nll).abs() < 2e-2,
            "CPU vs Metal LoRA NLL mismatch: {:.5} vs {:.5}",
            st_c.mean_nll,
            st_g.mean_nll
        );
        let grads_c: std::collections::BTreeMap<String, Vec<f32>> =
            tr_cpu.read_lora_grads().unwrap();
        let grads_g: std::collections::BTreeMap<String, Vec<f32>> =
            tr_gpu.read_lora_grads().unwrap();
        assert_eq!(grads_c.len(), grads_g.len());
        for (k, gc) in &grads_c {
            let gg = &grads_g[k];
            let norm_c: f32 = gc.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm_c > 1e-6 {
                let cos = cosine_sim_f32(gc, gg);
                assert!(
                    cos > 0.99,
                    "CPU vs Metal LoRA grad mismatch on `{k}`: cos={cos:.5}"
                );
            }
        }
        let _ = tr_cpu.optim_step(1e-2).unwrap();
        let _ = tr_gpu.optim_step(1e-2).unwrap();
    }
}
