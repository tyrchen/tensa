//! Orthogonal E2E verification suite for Training P0 in `tensa-lm-train`:
//! - Deliverable 2: Varlen `cu_seqlens` zero cross-document leakage & exact gradient equivalence vs
//!   unpacked across varying segment lengths (`[11, 23, 19]` and `[5, 48]`).
//! - Deliverable 3: `CheckpointingMode` (`Full`, `Selective`, `EveryK(2)`, `Off`, `Auto`) numerical
//!   gradient/loss equivalence, memory ordering, and simulated VRAM budget selection.
//! - Deliverable 4: Batched DPO/GRPO parity vs serial reference, batched `[G]` KV-cached rollout +
//!   on-GPU Top-K/Top-P sampling determinism & logprob consistency, and full
//!   `GenerativeGrpoTrainer` E2E step convergence.
//! - Deliverable 7 (Core): Exact `config.json` parameter counting (dense, GQA, tied/untied, MoE,
//!   nested `text_config`) and `decision.rs` 12 B/param Full-FT + 8-bit AdamW VRAM math.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use std::{collections::BTreeMap, sync::Arc};

use half::bf16;
use serde_json::json;
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    AdvantageMode, CausalExample, CausalFullConfig, CausalFullTrainer, CausalLmConfig,
    CausalLmFamily, CausalLoraConfig, CausalLoraTrainer, CausalSampler, CheckpointingMode,
    ComputeAdvice, DeploymentTarget, DetectedDatasetKind, DpoExample, GenerativeGrpoConfig,
    GenerativeGrpoTrainer, RecommendedMethod, SamplingParams, SmartTrainAdvisor, SmartTrainRequest,
    SplitMix64, compute_dpo_token_coeffs, count_model_params_from_value, dpo_step_batch_with_ref,
    estimate_layer_full_activation_bytes, estimate_layer_selective_activation_bytes,
    eval_dpo_dataset_with_ref,
    model::{CausalDecoderLayer, CausalLmModel, LinearWeight},
    template::ChatTemplate,
};
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

// ===========================================================================
// Shared DRY Synthetic Model & Example Fixtures
// ===========================================================================

fn synthetic_cfg(
    num_layers: usize,
    n_heads: usize,
    kv_heads: usize,
    head_dim: usize,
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
        vocab_size: 48,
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

fn build_synthetic_model<B: TrainBackend>(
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

fn make_example(len: usize, seed: u64, prompt_mask: usize) -> CausalExample {
    let mut rng = SplitMix64::new(seed);
    let input_ids: Vec<u32> = (0..len).map(|_| 3 + (rng.next_u64() % 42) as u32).collect();
    let mut targets = Vec::with_capacity(len);
    for i in 0..len {
        if i < prompt_mask {
            targets.push(CCE_IGNORE_INDEX);
        } else {
            targets.push(3 + (rng.next_u64() % 42) as u32);
        }
    }
    CausalExample { input_ids, targets }
}

fn max_grad_map_diff(a: &BTreeMap<String, Vec<f32>>, b: &BTreeMap<String, Vec<f32>>) -> f32 {
    assert_eq!(a.len(), b.len(), "grad map key count mismatch");
    let mut max_d = 0.0_f32;
    for (k, va) in a {
        let vb = b.get(k).expect("missing grad key");
        assert_eq!(va.len(), vb.len(), "grad len mismatch for {k}");
        for (&x, &y) in va.iter().zip(vb) {
            assert!(x.is_finite() && y.is_finite(), "non-finite grad in {k}");
            let d = (x - y).abs();
            if d > max_d {
                max_d = d;
            }
        }
    }
    max_d
}

// ===========================================================================
// E2E 2: Varlen `cu_seqlens` Zero Cross-Doc Leakage & Gradient Equivalence
// ===========================================================================

fn verify_varlen_packed_vs_unpacked<B: TrainBackend>(dev: Arc<B>, label: &str) {
    let cfg = synthetic_cfg(2, 4, 2, 16);
    let model = Arc::new(build_synthetic_model(Arc::clone(&dev), cfg.clone(), 111));

    // Two batches with different segment layouts totaling 53 tokens -> same fixed bucket (64).
    let batch_a = [
        make_example(11, 1, 3),
        make_example(23, 2, 5),
        make_example(19, 3, 4),
    ];
    let batch_b = [make_example(5, 4, 1), make_example(48, 5, 10)];

    for (tag, exs) in [
        ("seg_11_23_19", batch_a.as_slice()),
        ("seg_5_48", batch_b.as_slice()),
    ] {
        let refs: Vec<&CausalExample> = exs.iter().collect();

        // 1. LoRA packed vs unpacked forward + backward gradient parity
        let mut t_packed = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                checkpointing: CheckpointingMode::Full,
                ..CausalLoraConfig::default()
            },
        )
        .expect("lora packed");
        let mut t_serial = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                checkpointing: CheckpointingMode::Full,
                ..CausalLoraConfig::default()
            },
        )
        .expect("lora serial");

        // Forward logprobs parity (zero cross-document leakage)
        let fwd_packed = t_packed
            .forward_logprobs_batch(&refs, true)
            .expect("fwd packed");
        for (idx, ex) in exs.iter().enumerate() {
            let fwd_one = t_serial.forward_logprobs(ex, true).expect("fwd one");
            let max_lp_diff = fwd_packed[idx]
                .logprobs
                .iter()
                .zip(&fwd_one.logprobs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_lp_diff < 2e-2,
                "{label}:{tag} cross-doc leakage in forward logprobs seg {idx}: \
                 diff={max_lp_diff:.4e}"
            );
        }

        // Backward gradient parity
        let total_sup: usize = exs.iter().map(CausalExample::supervised_tokens).sum();
        let inv_sup = 1.0_f32 / (total_sup as f32);
        t_packed.zero_grad().expect("zg");
        t_serial.zero_grad().expect("zg");
        let stats_p = t_packed
            .forward_backward_sft_batch(&refs, inv_sup)
            .expect("packed sft");
        for (idx, ex) in exs.iter().enumerate() {
            let st_s = t_serial
                .forward_backward_sft(ex, inv_sup)
                .expect("serial sft");
            assert!(
                (stats_p[idx].mean_nll - st_s.mean_nll).abs() < 2e-2,
                "{label}:{tag} nll mismatch seg {idx}: {} vs {}",
                stats_p[idx].mean_nll,
                st_s.mean_nll
            );
        }
        let g_p = t_packed.read_lora_grads().expect("g_p");
        let g_s = t_serial.read_lora_grads().expect("g_s");
        let gd = max_grad_map_diff(&g_p, &g_s);
        assert!(
            gd < 2e-2,
            "{label}:{tag} LoRA varlen packed vs serial grad mismatch: {gd:.4e}"
        );
    }

    // 2. Full-FT packed vs unpacked equivalence across steps [11, 23, 19] then [5, 48]
    let m_packed = build_synthetic_model(Arc::clone(&dev), cfg.clone(), 222);
    let m_serial = build_synthetic_model(Arc::clone(&dev), cfg, 222);
    let mut f_packed = CausalFullTrainer::new(
        m_packed,
        CausalFullConfig {
            checkpointing: CheckpointingMode::Full,
            ..CausalFullConfig::default()
        },
    )
    .expect("full packed");
    let mut f_serial = CausalFullTrainer::new(
        m_serial,
        CausalFullConfig {
            checkpointing: CheckpointingMode::Full,
            ..CausalFullConfig::default()
        },
    )
    .expect("full serial");

    let refs_a: Vec<&CausalExample> = batch_a.iter().collect();
    let total_sup_a: usize = batch_a.iter().map(CausalExample::supervised_tokens).sum();
    f_packed.zero_grad().expect("zg");
    f_serial.zero_grad().expect("zg");
    let _ = f_packed
        .forward_backward_sft_batch(&refs_a, 1.0)
        .expect("fp");
    for ex in &batch_a {
        let frac = (ex.supervised_tokens() as f32) / (total_sup_a as f32);
        let _ = f_serial.forward_backward_sft(ex, frac).expect("fs");
    }
    let _ = f_packed.optim_step(1e-3).expect("opt p");
    let _ = f_serial.optim_step(1e-3).expect("opt s");
    let snap_p = f_packed.snapshot().expect("snap p");
    let snap_s = f_serial.snapshot().expect("snap s");
    let mut max_w_diff = 0.0_f32;
    for (k, (_, wp)) in &snap_p.weights {
        let (_, ws) = snap_s.weights.get(k).expect("key");
        for (&a, &b) in wp.iter().zip(ws) {
            max_w_diff = max_w_diff.max((a - b).abs());
        }
    }
    assert!(
        max_w_diff < 5e-3,
        "{label}: Full-FT varlen packed vs serial weight update drift: {max_w_diff:.4e}"
    );
}

// ===========================================================================
// E2E 3: `CheckpointingMode` Equivalence & Memory Tradeoff
// ===========================================================================

fn verify_checkpointing_modes<B: TrainBackend>(dev: Arc<B>, label: &str) {
    let cfg = synthetic_cfg(4, 4, 2, 16);

    // 1. Verify `Auto` resolution across simulated VRAM budgets
    let layer_sel = estimate_layer_selective_activation_bytes(&cfg, 128);
    let layer_full = estimate_layer_full_activation_bytes(&cfg, 128);
    assert!(layer_sel < layer_full);
    let total_sel = layer_sel * cfg.num_hidden_layers;
    let total_full = layer_full * cfg.num_hidden_layers;
    assert_eq!(
        CheckpointingMode::Auto.resolve_for_budget(&cfg, 128, total_full + 1024),
        CheckpointingMode::Off
    );
    assert_eq!(
        CheckpointingMode::Auto.resolve_for_budget(&cfg, 128, total_sel + 64),
        CheckpointingMode::Selective
    );
    assert_eq!(
        CheckpointingMode::Auto.resolve_for_budget(&cfg, 128, 128),
        CheckpointingMode::Full
    );
    assert_eq!(
        CheckpointingMode::Auto.resolve_for_budget(&cfg, 128, 0),
        CheckpointingMode::Full
    );

    // 2. LoRA gradient & loss equivalence across Full, Selective, EveryK(2), Off, Auto
    let model = Arc::new(build_synthetic_model(Arc::clone(&dev), cfg.clone(), 333));
    let exs = [make_example(17, 10, 4), make_example(21, 11, 5)];
    let refs: Vec<&CausalExample> = exs.iter().collect();
    let modes = [
        CheckpointingMode::Full,
        CheckpointingMode::Selective,
        CheckpointingMode::EveryK(2),
        CheckpointingMode::Off,
        CheckpointingMode::Auto,
    ];

    let mut lora_ref_grads = None;
    let mut lora_ref_loss = 0.0_f64;
    let mut lora_mems: BTreeMap<String, usize> = BTreeMap::new();

    for mode in modes {
        let mut trainer = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                checkpointing: mode,
                ..CausalLoraConfig::default()
            },
        )
        .expect("lora ckpt trainer");
        lora_mems.insert(mode.to_string(), trainer.trainer_memory_bytes());
        trainer.zero_grad().expect("zg");
        let stats = trainer.forward_backward_sft_batch(&refs, 1.0).expect("sft");
        let loss: f64 = stats.iter().map(|s| s.total_loss).sum();
        let grads = trainer.read_lora_grads().expect("grads");
        if let Some(ref base_g) = lora_ref_grads {
            let diff = max_grad_map_diff(&grads, base_g);
            assert!(
                diff < 5e-3,
                "{label}: LoRA CheckpointingMode::{mode} grad diff={diff:.4e}"
            );
            assert!(
                (loss - lora_ref_loss).abs() < 1e-2,
                "{label}: LoRA CheckpointingMode::{mode} loss diff: {loss} vs {lora_ref_loss}"
            );
        } else {
            lora_ref_grads = Some(grads);
            lora_ref_loss = loss;
        }
    }
    assert!(
        lora_mems["full"] < lora_mems["selective"] && lora_mems["selective"] < lora_mems["off"],
        "{label}: expected LoRA memory Full < Selective < Off, got {lora_mems:?}"
    );
    assert!(
        lora_mems["full"] < lora_mems["every:2"] && lora_mems["every:2"] < lora_mems["off"],
        "{label}: expected LoRA memory Full < EveryK(2) < Off, got {lora_mems:?}"
    );

    // 3. Full-FT weight-step & loss equivalence across Full, Selective, EveryK(2), Off, Auto
    let mut full_ref_snap = None;
    let mut full_ref_loss = 0.0_f64;
    let mut full_mems: BTreeMap<String, usize> = BTreeMap::new();
    for mode in modes {
        let m = build_synthetic_model(Arc::clone(&dev), cfg.clone(), 444);
        let mut trainer = CausalFullTrainer::new(
            m,
            CausalFullConfig {
                checkpointing: mode,
                ..CausalFullConfig::default()
            },
        )
        .expect("full ckpt trainer");
        full_mems.insert(mode.to_string(), trainer.trainer_memory_bytes());
        trainer.zero_grad().expect("zg");
        let stats = trainer.forward_backward_sft_batch(&refs, 1.0).expect("sft");
        let loss: f64 = stats.iter().map(|s| s.total_loss).sum();
        let _ = trainer.optim_step(1e-3).expect("opt");
        let snap = trainer.snapshot().expect("snap");
        if full_ref_snap.is_none() {
            full_ref_snap = Some(snap);
            full_ref_loss = loss;
        } else if let Some(ref base_snap) = full_ref_snap {
            let mut max_d = 0.0_f32;
            for (k, (_, w)) in &snap.weights {
                let (_, bw) = base_snap.weights.get(k).expect("key");
                for (&a, &b) in w.iter().zip(bw) {
                    max_d = max_d.max((a - b).abs());
                }
            }
            assert!(
                max_d < 5e-3,
                "{label}: Full-FT CheckpointingMode::{mode} weight diff={max_d:.4e}"
            );
            assert!(
                (loss - full_ref_loss).abs() < 1e-2,
                "{label}: Full-FT CheckpointingMode::{mode} loss diff: {loss} vs {full_ref_loss}"
            );
        }
    }
    assert!(
        full_mems["full"] < full_mems["selective"] && full_mems["selective"] < full_mems["off"],
        "{label}: expected Full-FT memory Full < Selective < Off, got {full_mems:?}"
    );
}

// ===========================================================================
// E2E 4: Batched DPO/GRPO + Batched KV Rollout + GPU Top-K/Top-P Sampler
// ===========================================================================

fn verify_batched_dpo_and_grpo_with_gpu_sampler<B: TrainBackend>(dev: Arc<B>, label: &str) {
    let cfg = synthetic_cfg(2, 4, 2, 16);
    let model = Arc::new(build_synthetic_model(Arc::clone(&dev), cfg.clone(), 555));

    // 1. Batched DPO vs explicit serial per-example DPO reference
    let pairs = vec![
        DpoExample {
            chosen: make_example(14, 21, 5),
            rejected: make_example(16, 22, 5),
        },
        DpoExample {
            chosen: make_example(18, 23, 6),
            rejected: make_example(12, 24, 6),
        },
        DpoExample {
            chosen: make_example(10, 25, 3),
            rejected: make_example(15, 26, 3),
        },
    ];
    let pair_refs: Vec<&DpoExample> = pairs.iter().collect();

    let mut t_batched = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            ..CausalLoraConfig::default()
        },
    )
    .expect("dpo batched");
    let mut t_serial = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            ..CausalLoraConfig::default()
        },
    )
    .expect("dpo serial");

    // Take a non-zero initial step so LoRA weights != 0 (meaningful ref vs active policy margin)
    let warmup_ex = make_example(12, 99, 3);
    t_batched.zero_grad().expect("zg");
    t_batched
        .forward_backward_sft(&warmup_ex, 1.0)
        .expect("warm");
    t_batched.optim_step(5e-3).expect("opt warm");
    let warm_snap = t_batched.snapshot().expect("snap");
    t_serial.restore_snapshot(&warm_snap).expect("restore");

    let eval_b = eval_dpo_dataset_with_ref(&mut t_batched, &pairs, 0.1, None).expect("eval dpo");
    let step_b = dpo_step_batch_with_ref(&mut t_batched, &pair_refs, 0.1, 1e-3, None)
        .expect("dpo step batched");

    // Explicit serial reference on t_serial
    t_serial.zero_grad().expect("zg");
    let inv_b = 1.0_f32 / (pairs.len() as f32);
    let mut ref_loss = 0.0_f64;
    for pair in &pairs {
        let rc = t_serial.forward_logprobs(&pair.chosen, false).expect("rc");
        let rr = t_serial
            .forward_logprobs(&pair.rejected, false)
            .expect("rr");
        let cc = t_serial.forward_logprobs(&pair.chosen, true).expect("cc");
        let cr = t_serial.forward_logprobs(&pair.rejected, true).expect("cr");
        let g = compute_dpo_token_coeffs(
            &cc.logprobs,
            &rc.logprobs,
            &pair.chosen.targets,
            &cr.logprobs,
            &rr.logprobs,
            &pair.rejected.targets,
            0.1,
            inv_b,
        )
        .expect("dpo coeffs");
        ref_loss += g.loss;
        let _ = t_serial
            .forward_backward_linear(&pair.chosen, &g.coeffs_chosen)
            .expect("lin c");
        let _ = t_serial
            .forward_backward_linear(&pair.rejected, &g.coeffs_rejected)
            .expect("lin r");
    }
    let _ = t_serial.optim_step(1e-3).expect("opt s");
    let serial_mean_loss = ref_loss / (pairs.len() as f64);
    assert!(
        (step_b.mean_loss - serial_mean_loss).abs() < 1e-2,
        "{label}: batched DPO loss mismatch: {} vs {serial_mean_loss}",
        step_b.mean_loss
    );
    assert!(
        (eval_b.mean_loss - serial_mean_loss).abs() < 1e-2,
        "{label}: batched DPO eval mismatch: {} vs {serial_mean_loss}",
        eval_b.mean_loss
    );

    // 2. Batched `[G=4]` KV-cached rollout + on-GPU Top-K/Top-P sampling determinism & consistency
    let mut sampler = CausalSampler::allocate(dev.as_ref(), model.config(), 64).expect("sampler");
    let prompt: Vec<u32> = vec![3, 7, 11, 15, 19, 23];
    let sp = SamplingParams {
        max_new_tokens: 6,
        temperature: 0.9,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: vec![2],
    };
    let mut rng1 = SplitMix64::new(12345);
    let mut rng2 = SplitMix64::new(12345);
    let g1 = sampler
        .generate_rollout_group(&mut t_batched, &prompt, 4, &sp, true, &mut rng1)
        .expect("group 1");
    let g2 = sampler
        .generate_rollout_group(&mut t_batched, &prompt, 4, &sp, true, &mut rng2)
        .expect("group 2");
    assert_eq!(g1.len(), 4);
    for idx in 0..4 {
        assert_eq!(
            g1[idx].completion_ids, g2[idx].completion_ids,
            "{label}: non-deterministic rollout group lane {idx}"
        );
        assert!(
            g1[idx]
                .completion_ids
                .iter()
                .all(|&t| (t as usize) < cfg.vocab_size)
        );
        assert!(
            g1[idx]
                .sampling_logprobs
                .iter()
                .all(|v| v.is_finite() && *v <= 1e-4)
        );
        assert!(
            g1[idx]
                .entropies
                .iter()
                .all(|v| v.is_finite() && *v >= -1e-4)
        );

        // Verify sampling_logprobs match explicit forward_logprobs at temperature=1.0
        let sp_t1 = SamplingParams {
            max_new_tokens: 4,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            stop_token_ids: vec![],
        };
        let mut r_t1 = SplitMix64::new(777 + idx as u64);
        let rolls_t1 = sampler
            .generate_rollout_group(&mut t_batched, &prompt, 2, &sp_t1, true, &mut r_t1)
            .expect("t1 rolls");
        for roll in &rolls_t1 {
            let ex = roll.to_causal_example().expect("to ex");
            let fwd = t_batched.forward_logprobs(&ex, true).expect("fwd");
            let fwd_comp_lps: Vec<f32> = ex
                .targets
                .iter()
                .zip(&fwd.logprobs)
                .filter_map(|(&t, &lp)| (t != CCE_IGNORE_INDEX).then_some(lp))
                .collect();
            assert_eq!(fwd_comp_lps.len(), roll.sampling_logprobs.len());
            let max_drift = fwd_comp_lps
                .iter()
                .zip(&roll.sampling_logprobs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_drift < 5e-2,
                "{label}: sampling_logprobs vs forward_logprobs drift={max_drift:.4e}"
            );
        }
    }

    // Also test filtered Top-K + Top-P batched rollout
    let sp_filt = SamplingParams {
        max_new_tokens: 5,
        temperature: 0.85,
        top_k: 8,
        top_p: 0.9,
        stop_token_ids: vec![2],
    };
    let mut rng_f = SplitMix64::new(999);
    let g_filt = sampler
        .generate_rollout_group(&mut t_batched, &prompt, 4, &sp_filt, true, &mut rng_f)
        .expect("filtered group");
    assert_eq!(g_filt.len(), 4);
    for r in &g_filt {
        assert!(!r.completion_ids.is_empty());
        assert!(
            r.completion_ids
                .iter()
                .all(|&t| (t as usize) < cfg.vocab_size)
        );
        assert!(r.sampling_logprobs.iter().all(|v| v.is_finite()));
        assert!(r.entropies.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    // 3. Full synthetic `GenerativeGrpoTrainer::step_batch` E2E
    let grpo_trainer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            ..CausalLoraConfig::default()
        },
    )
    .expect("grpo lora");
    let mut grpo = GenerativeGrpoTrainer::new(
        grpo_trainer,
        GenerativeGrpoConfig {
            group_size: 4,
            kl_coef: 0.02,
            ppo_epochs: 1,
            advantage_mode: AdvantageMode::Rloo,
            dynamic_sampling: false,
            sampling: SamplingParams {
                max_new_tokens: 4,
                temperature: 0.9,
                top_k: 12,
                top_p: 0.95,
                stop_token_ids: vec![],
            },
            seed: 42,
            ..GenerativeGrpoConfig::default()
        },
    )
    .expect("grpo new");

    let prompts: Vec<&[u32]> = vec![&[3, 4, 5, 6], &[7, 8, 9, 10, 11]];
    let stats = grpo
        .step_batch(&prompts, 1e-3, |_pi, comp| {
            // Reward completions containing higher token IDs
            let sum: u32 = comp.iter().copied().sum();
            (sum as f32) / 100.0
        })
        .expect("grpo step_batch");
    assert!(stats.mean_loss.is_finite(), "{label}: non-finite GRPO loss");
    assert!(stats.mean_kl.is_finite(), "{label}: non-finite GRPO kl");
    assert!(
        stats.optim.grad_norm.is_finite() && stats.optim.grad_norm > 0.0,
        "{label}: expected positive finite grad_norm, got {}",
        stats.optim.grad_norm
    );
    assert_eq!(grpo.trainer().step(), 1);
}

// ===========================================================================
// E2E 7 (Core): Exact `config.json` Param Counting & 12 B/param VRAM Math
// ===========================================================================

#[test]
fn test_exact_config_json_param_counting_and_12b_full_ft_vram_decision() {
    // 1. Dense GQA tied embeddings (Qwen3-0.6B-like)
    let qwen3_06b = json!({
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 28,
        "vocab_size": 151936,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "tie_word_embeddings": true
    });
    let p_06b = count_model_params_from_value(&qwen3_06b).expect("qwen3-0.6b");
    // Expected: embed(151936*1024 = 155.58M) + final_norm(1024) + 28 * (
    //   q(2048*1024) + k(1024*1024) + v(1024*1024) + o(1024*2048) + norms(2048) + ffn(3*1024*3072)
    // ) = 155,582,464 + 1,024 + 28 * (6,293,504 + 9,437,184) = 596,042,752 (~0.60B)
    assert_eq!(p_06b, 596_042_752, "Qwen3-0.6B exact param count mismatch");

    // 2. Dense GQA untied embeddings (Llama-3-8B-like)
    let llama3_8b = json!({
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "vocab_size": 128256,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "tie_word_embeddings": false
    });
    let p_8b = count_model_params_from_value(&llama3_8b).expect("llama3-8b");
    // Published Llama-3-8B = 8,030,261,248 (~8.03B)
    assert_eq!(p_8b, 8_030_261_248, "Llama-3-8B exact param count mismatch");

    // 3. MoE with routed + shared experts + first_k_dense_replace
    let moe_cfg = json!({
        "hidden_size": 512,
        "intermediate_size": 1024,
        "moe_intermediate_size": 256,
        "num_hidden_layers": 4,
        "vocab_size": 1000,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "num_local_experts": 8,
        "n_shared_experts": 1,
        "first_k_dense_replace": 1,
        "tie_word_embeddings": true
    });
    let p_moe = count_model_params_from_value(&moe_cfg).expect("moe");
    // Dense layer FFN: 3 * 512 * 1024 = 1,572,864
    // MoE layer FFN: router(8*512=4096) + routed(8*3*512*256=3,145,728) + shared(3*512*256=393,216)
    // = 3,543,040 Attn per layer: q(512*512) + 2*kv(256*512) + o(512*512) + 2*512 = 787,456
    // Embed + norm: 512,000 + 512 = 512,512
    // Total = 512,512 + 4 * 787,456 + 1,572,864 + 3 * 3,543,040 = 15,864,320
    assert_eq!(p_moe, 15_864_320, "MoE exact param count mismatch");

    // 4. Nested `text_config` (Gemma 3 VLM style)
    let nested_vlm = json!({
        "model_type": "gemma3",
        "text_config": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "vocab_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "tie_word_embeddings": true
        }
    });
    assert!(count_model_params_from_value(&nested_vlm).is_some());

    // 5. `decision.rs` 12 B/param Full-FT + 8-bit AdamW VRAM math & OOM boundary test
    const GIB: u64 = 1024 * 1024 * 1024;
    let params_1b = 1_000_000_000_u64;
    // At 12 B/param: 12 GB + ~0.75 GB act_overhead ~= 12.75 GB (> 12 GiB after 15% safety margin!).
    // Under the old buggy 10 B/param estimate, 10.75 GB * 1.15 = 12.36 GB < 13 GiB would falsely
    // think Full-FT fits locally on a 13 GiB GPU!
    let rec_tight = SmartTrainAdvisor::recommend(&SmartTrainRequest {
        dataset_kind: DetectedDatasetKind::Sft,
        num_examples: 5_000,
        p95_seq_len: 1024,
        model_params: params_1b,
        local_vram_bytes: 13 * GIB,
        deployment: DeploymentTarget::CloudBf16,
        has_online_teacher: false,
        has_offline_teacher_cache: false,
        supports_fp8: false,
    });
    // Must NOT pick FullBf16 locally at 13 GiB for 1B model (needs ~12.8 GB * 1.15 > 13 GiB)!
    assert_ne!(
        rec_tight.method,
        RecommendedMethod::FullBf16,
        "12 B/param math must prevent Full-FT OOM on 13 GiB GPU for 1B model"
    );

    // At 16 GiB, EdgeQ4 forces FullQatQ4 and reports estimated_peak_vram_bytes >= 12 * params!
    let rec_qat = SmartTrainAdvisor::recommend(&SmartTrainRequest {
        dataset_kind: DetectedDatasetKind::Sft,
        num_examples: 1_000,
        p95_seq_len: 1024,
        model_params: params_1b,
        local_vram_bytes: 16 * GIB,
        deployment: DeploymentTarget::EdgeQ4,
        has_online_teacher: false,
        has_offline_teacher_cache: false,
        supports_fp8: false,
    });
    assert_eq!(rec_qat.method, RecommendedMethod::FullQatQ4);
    assert!(
        rec_qat.estimated_peak_vram_bytes >= params_1b * 12,
        "Full-FT + 8-bit AdamW must estimate >= 12 B/param, got {}",
        rec_qat.estimated_peak_vram_bytes
    );
    assert_eq!(rec_qat.compute_advice, ComputeAdvice::RunLocal);
}

#[test]
fn test_train_p0_e2e_cpu() {
    let dev = Arc::new(CpuContext::new());
    verify_varlen_packed_vs_unpacked(Arc::clone(&dev), "cpu");
    verify_checkpointing_modes(Arc::clone(&dev), "cpu");
    verify_batched_dpo_and_grpo_with_gpu_sampler(dev, "cpu");
}

#[cfg(target_os = "macos")]
#[test]
fn test_train_p0_e2e_metal() {
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_varlen_packed_vs_unpacked(Arc::clone(&dev), "metal");
    verify_checkpointing_modes(Arc::clone(&dev), "metal");
    verify_batched_dpo_and_grpo_with_gpu_sampler(dev, "metal");
}

#[cfg(feature = "cuda")]
#[test]
fn test_train_p0_e2e_cuda() {
    let cuda = match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(ctx) => ctx,
        Err(tensa_core::BackendError::NoDevice) => return,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    };
    let dev = Arc::new(cuda);
    verify_varlen_packed_vs_unpacked(Arc::clone(&dev), "cuda");
    verify_checkpointing_modes(Arc::clone(&dev), "cuda");
    verify_batched_dpo_and_grpo_with_gpu_sampler(Arc::clone(&dev), "cuda");

    // Verify Whole-Step CUDA Graph captures once and hits across varying `seg_lens` in bucket 64.
    let cfg = synthetic_cfg(2, 4, 2, 16);
    let model = Arc::new(build_synthetic_model(Arc::clone(&dev), cfg, 777));
    let mut trainer = CausalLoraTrainer::new(
        model,
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            checkpointing: CheckpointingMode::Full,
            ..CausalLoraConfig::default()
        },
    )
    .expect("lora graph trainer");
    let step1 = [
        make_example(11, 1, 3),
        make_example(23, 2, 5),
        make_example(19, 3, 4),
    ];
    let step2 = [make_example(5, 4, 1), make_example(48, 5, 10)];
    let step3 = [
        make_example(17, 6, 3),
        make_example(17, 7, 3),
        make_example(17, 8, 3),
    ];
    let step4 = [
        make_example(10, 9, 2),
        make_example(12, 10, 2),
        make_example(14, 11, 2),
        make_example(15, 12, 2),
    ];
    for batch in [
        step1.as_slice(),
        step2.as_slice(),
        step3.as_slice(),
        step4.as_slice(),
    ] {
        let refs: Vec<&CausalExample> = batch.iter().collect();
        trainer.zero_grad().expect("zg");
        let inv = 1.0
            / (batch
                .iter()
                .map(CausalExample::supervised_tokens)
                .sum::<usize>() as f32);
        let stats = trainer
            .forward_backward_sft_batch(&refs, inv)
            .expect("step graph batch");
        assert!(stats.iter().all(|s| s.mean_nll.is_finite()));
    }
    let sg = trainer.step_graph_stats();
    if sg.enabled {
        assert_eq!(
            sg.captures, 1,
            "expected exactly 1 capture across 4 varying seg_lens in bucket 64, got {sg:?}"
        );
        assert!(
            sg.hits >= 2,
            "expected >= 2 CUDA Graph replay hits across varying seg_lens in bucket 64, got {sg:?}"
        );
    }

    // Regression: SM80+ CUDA shrinks `lora_delta` to `max(max_proj, 4096)` for 8-aligned rank>=8;
    // batched rollout with G=8 and hidden=1024 (8*1024=8192 > 4096) must use fused cuBLASLt
    // `encode_lora_proj_add` instead of overflowing `lora_delta`.
    let cfg_big = synthetic_cfg(1, 16, 4, 64);
    let model_big = Arc::new(build_synthetic_model(dev, cfg_big, 888));
    let mut trainer_big = CausalLoraTrainer::new(
        Arc::clone(&model_big),
        CausalLoraConfig {
            rank: 16,
            alpha: 32.0,
            checkpointing: CheckpointingMode::Full,
            ..CausalLoraConfig::default()
        },
    )
    .expect("lora big trainer");
    let mut sampler_big =
        CausalSampler::allocate(model_big.dev.as_ref(), &model_big.config, 32).expect("sampler");
    let mut rng_big = SplitMix64::new(999);
    let sp_big = SamplingParams {
        max_new_tokens: 4,
        temperature: 0.8,
        top_k: 16,
        top_p: 0.9,
        stop_token_ids: vec![2],
    };
    let rollouts_big = sampler_big
        .generate_rollout_group(
            &mut trainer_big,
            &[1, 5, 9, 13],
            8,
            &sp_big,
            true,
            &mut rng_big,
        )
        .expect("batched rollout with SM80 shrunk lora_delta must succeed");
    assert_eq!(rollouts_big.len(), 8);
    assert!(rollouts_big.iter().all(|r| !r.completion_ids.is_empty()));
}
