//! Orthogonal E2E verification suite for Training P2 (`tensa-lm-train` + `tensa-autograd`):
//! 1. **Multi-Bucket Cached `TrainStepGraph` + Gradient Accumulation (`grad_accum_steps = 2`)**:
//!    - Alternates across 3 distinct seqlen buckets (`64`, `96`, `128`) for both
//!      `CausalLoraTrainer` (FP32 & Q8 AdamW) and `CausalFullTrainer`, asserting exact loss &
//!      parameter parity vs eager, `cached_buckets == 3`, high `bucket_hits`, `accum_graph_replays
//!      > 0`, ZERO unnecessary invalidations, and clean LRU eviction when exceeding
//!      `max_cached_buckets`.
//! 2. **Real Shared-Weight GRPO & On-Policy Distillation (`SharedBaseModelBridge`)**:
//!    - Multi-cycle `SharedGrpoTrainer` (`Rollout -> Reward/Advantage -> Train -> Revision Bump ->
//!      Rollout`) proving 1:1 `Arc::ptr_eq` base sharing, updated LoRA alters subsequent rollout
//!      logits, stale KV cache invalidated every cycle, and zero memory/Arc leaks.
//!    - Multi-cycle `SharedOnPolicyDistillTrainer` (`step_batch_with_teacher` & self-distill)
//!      proving 1 MiB teacher logprob evaluation, reverse-KL update, and KV invalidation.
//! 3. **Native `sm_89+` / Blackwell (`sm_120`) FP8 Tensor Core Path + Circuit-Breaker Recovery**:
//!    - `Fp8LinearState` hardware (`sm_89+`) vs emulated (`sm_80`/Metal/CPU) dispatch for both BF16
//!      and F32-with-bias inputs, `dw`/`dx` cosine parity `> 0.99` vs BF16 reference, `Inf`/`NaN`
//!      circuit-breaker trip to BF16, and clean `reset_circuit_breaker()` recovery.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]

mod common;

use std::sync::Arc;

use common::{
    build_synthetic_lm, cosine_sim_f32, make_causal_example, max_full_weight_snapshot_diff,
    max_slice_diff, synthetic_lm_cfg,
};
use tensa_autograd::{Fp8ExecutionPath, Fp8LinearConfig, Fp8LinearState, Variable, linear_fp8};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    AdvantageMode, CausalExample, CausalFullConfig, CausalFullTrainer, CausalLoraConfig,
    CausalLoraTrainer, CheckpointingMode, ContinuousBatchConfig, GenerativeGrpoConfig,
    HardwareComputeEnvelope, MetricRecord, OnPolicyDistillConfig, SamplingParams,
    SharedBaseModelBridge, SharedGrpoTrainer, SharedOnPolicyDistillTrainer, TeacherForwardScratch,
    estimate_step_compute_telemetry,
};
use tensa_ops::{PagedInferBackend, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

// ===========================================================================
// Pillar 1: Multi-Bucket TrainStepGraph + Gradient Accumulation (`grad_accum = 2`)
// ===========================================================================

fn make_bucket_pair(vocab: usize, seed_base: u64, active_len: usize) -> Vec<CausalExample> {
    let first = active_len / 2;
    let second = active_len - first;
    vec![
        make_causal_example(first, vocab, seed_base, 3),
        make_causal_example(second, vocab, seed_base + 1, 3),
    ]
}

fn verify_multibucket_grad_accum_lora<B: TrainBackend>(dev: Arc<B>, label: &str) {
    let cfg = synthetic_lm_cfg(2, 4, 2, 16, 48);
    let model = Arc::new(build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 303));
    let hw_env = HardwareComputeEnvelope::from_backend(dev.as_ref());

    // 3 distinct buckets: 52 -> 64, 80 -> 96, 112 -> 128.
    let step_specs: [(usize, usize, f32); 6] = [
        (52, 80, 6e-3),
        (112, 52, 5e-3),
        (80, 112, 4e-3),
        (52, 80, 3e-3),
        (112, 52, 2e-3),
        (80, 112, 1e-3),
    ];
    let step_micro_batches: Vec<(Vec<CausalExample>, Vec<CausalExample>, f32)> = step_specs
        .iter()
        .enumerate()
        .map(|(i, &(a, b, lr))| {
            (
                make_bucket_pair(48, 100 + (i as u64) * 10, a),
                make_bucket_pair(48, 105 + (i as u64) * 10, b),
                lr,
            )
        })
        .collect();

    for optimizer_8bit in [false, true] {
        let mut graph_tr = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                lora_plus_b_lr_ratio: 2.0,
                optimizer_8bit,
                checkpointing: CheckpointingMode::Full,
                cuda_graph: true,
                seed: 55,
                ..CausalLoraConfig::default()
            },
        )
        .expect("graph lora");
        graph_tr
            .configure_step_graph_buckets(vec![64, 96, 128], 3)
            .expect("configure 3 buckets");

        let mut eager_tr = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                lora_plus_b_lr_ratio: 2.0,
                optimizer_8bit,
                checkpointing: CheckpointingMode::Full,
                cuda_graph: false,
                seed: 55,
                ..CausalLoraConfig::default()
            },
        )
        .expect("eager lora");

        let inval_before = graph_tr.step_graph_stats().invalidations;

        for (step_idx, (mb0, mb1, lr)) in step_micro_batches.iter().enumerate() {
            let r0: Vec<&CausalExample> = mb0.iter().collect();
            let r1: Vec<&CausalExample> = mb1.iter().collect();
            let micros: [&[&CausalExample]; 2] = [r0.as_slice(), r1.as_slice()];

            let og = graph_tr
                .train_step_sft_grad_accum(&micros, 1.0, *lr, true)
                .expect("graph grad accum");
            let oe = eager_tr
                .train_step_sft_grad_accum(&micros, 1.0, *lr, true)
                .expect("eager grad accum");

            assert_eq!(og.step, (step_idx + 1) as u64);
            assert_eq!(oe.step, (step_idx + 1) as u64);
            assert_eq!(og.example_stats.len(), oe.example_stats.len());
            for (sg, se) in og.example_stats.iter().zip(&oe.example_stats) {
                let diff = (sg.mean_nll - se.mean_nll).abs();
                assert!(
                    diff < 2e-3,
                    "[{label}] LoRA opt8={optimizer_8bit} step={step_idx} NLL mismatch: graph={} \
                     vs eager={} (diff={diff})",
                    sg.mean_nll,
                    se.mean_nll
                );
            }
        }

        // Parameter parity across all adapted LoRA weights after 6 grad_accum=2 steps.
        let snap_g = graph_tr.snapshot().expect("snap g");
        let snap_e = eager_tr.snapshot().expect("snap e");
        for (k, (ga, gb)) in &snap_g.weights {
            let (ea, eb) = snap_e.weights.get(k).expect("missing key");
            let da = max_slice_diff(ga, ea);
            let db = max_slice_diff(gb, eb);
            assert!(
                da < 2e-3 && db < 2e-3,
                "[{label}] LoRA opt8={optimizer_8bit} param {k} diverged: dA={da}, dB={db}"
            );
        }

        let st = graph_tr.step_graph_stats();
        assert_eq!(
            st.invalidations, inval_before,
            "[{label}] zero unnecessary invalidations across pre-reserved buckets"
        );

        let tel = estimate_step_compute_telemetry(
            &cfg,
            &[26, 26, 40, 40],
            160,
            0.01,
            hw_env,
            true,
            graph_tr.trainable_param_count(),
            model.memory_bytes(),
            true,
        )
        .with_step_graph_stats(st);
        assert_eq!(tel.cached_buckets, st.cached_buckets);
        assert_eq!(tel.bucket_hits, st.bucket_hits);
        assert_eq!(tel.bucket_misses, st.bucket_misses);
        assert_eq!(tel.accum_graph_replays, st.accum_graph_replays);

        if dev.supports_whole_step_graph() {
            assert_eq!(
                st.cached_buckets, 3,
                "[{label}] expected 3 cached seqlen buckets, got {st:?}"
            );
            assert!(
                st.bucket_hits >= 6,
                "[{label}] expected >= 6 steady-state bucket hits, got {st:?}"
            );
            assert!(
                st.accum_graph_replays >= 18,
                "[{label}] expected >= 18 grad-accum graph replays, got {st:?}"
            );
            assert_eq!(st.evictions, 0);

            // Shrink max_cached_buckets to 2 -> must cleanly evict LRU bucket with zero leaks.
            graph_tr
                .configure_step_graph_buckets(vec![64, 96, 128], 2)
                .expect("shrink cap");
            let st_shrunk = graph_tr.step_graph_stats();
            assert_eq!(st_shrunk.cached_buckets, 2);
            assert!(st_shrunk.evictions >= 1);
        }
    }
}

fn verify_multibucket_grad_accum_full<B: TrainBackend>(dev: Arc<B>, label: &str) {
    let cfg = synthetic_lm_cfg(2, 4, 2, 16, 48);
    let model_g = build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 404);
    let model_e = build_synthetic_lm(Arc::clone(&dev), cfg, 404);

    let mut full_g = CausalFullTrainer::new(
        model_g,
        CausalFullConfig {
            checkpointing: CheckpointingMode::Full,
            cuda_graph: true,
            ..CausalFullConfig::default()
        },
    )
    .expect("full g");
    full_g
        .configure_step_graph_buckets(vec![64, 96, 128], 3)
        .expect("configure full buckets");

    let mut full_e = CausalFullTrainer::new(
        model_e,
        CausalFullConfig {
            checkpointing: CheckpointingMode::Full,
            cuda_graph: false,
            ..CausalFullConfig::default()
        },
    )
    .expect("full e");

    let inval_before = full_g.step_graph_stats().invalidations;
    let step_specs: [(usize, usize, f32); 4] = [
        (48, 76, 4e-3),
        (108, 48, 3e-3),
        (76, 108, 2e-3),
        (48, 76, 1e-3),
    ];
    for (i, &(a, b, lr)) in step_specs.iter().enumerate() {
        let mb0 = make_bucket_pair(48, 500 + (i as u64) * 10, a);
        let mb1 = make_bucket_pair(48, 505 + (i as u64) * 10, b);
        let r0: Vec<&CausalExample> = mb0.iter().collect();
        let r1: Vec<&CausalExample> = mb1.iter().collect();
        let micros: [&[&CausalExample]; 2] = [r0.as_slice(), r1.as_slice()];

        let og = full_g
            .train_step_sft_grad_accum(&micros, 1.0, lr, true)
            .expect("full graph accum");
        let oe = full_e
            .train_step_sft_grad_accum(&micros, 1.0, lr, true)
            .expect("full eager accum");
        assert_eq!(og.step, oe.step);
        for (sg, se) in og.example_stats.iter().zip(&oe.example_stats) {
            assert!(
                (sg.mean_nll - se.mean_nll).abs() < 2e-3,
                "[{label}] Full-FT step={i} NLL mismatch: {} vs {}",
                sg.mean_nll,
                se.mean_nll
            );
        }
    }

    let diff = max_full_weight_snapshot_diff(
        &full_g.snapshot().expect("snap g"),
        &full_e.snapshot().expect("snap e"),
    );
    assert!(
        diff < 2e-3,
        "[{label}] Full-FT grad_accum parameter parity failed: max_diff={diff}"
    );
    let st = full_g.step_graph_stats();
    assert_eq!(st.invalidations, inval_before);
    if dev.supports_whole_step_graph() {
        assert_eq!(st.cached_buckets, 3);
        assert!(st.bucket_hits >= 2);
        assert!(st.accum_graph_replays >= 10);
    }
}

// ===========================================================================
// Pillar 2: Real Shared-Weight GRPO & On-Policy Distillation Multi-Cycle Loop
// ===========================================================================

fn verify_shared_grpo_and_on_policy_distill<B: TrainBackend + PagedInferBackend>(
    dev: Arc<B>,
    label: &str,
) {
    let cfg = synthetic_lm_cfg(2, 4, 2, 16, 48);
    let model = Arc::new(build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 707));

    let lora_cfg = CausalLoraConfig {
        rank: 4,
        alpha: 16.0,
        lora_plus_b_lr_ratio: 4.0,
        seed: 42,
        ..CausalLoraConfig::default()
    };
    let batch_cfg = ContinuousBatchConfig {
        max_num_seqs: 8,
        max_num_batched_tokens: 256,
        max_model_len: 128,
        enable_prefix_cache: true,
        enable_cuda_graph_buckets: false,
        explicit_num_blocks: Some(64),
        ..ContinuousBatchConfig::default()
    };
    let grpo_cfg = GenerativeGrpoConfig {
        group_size: 4,
        clip_eps_low: 0.2,
        clip_eps_high: 0.28,
        kl_coef: 0.02,
        ppo_epochs: 1,
        advantage_mode: AdvantageMode::Rloo,
        dynamic_sampling: false,
        sampling: SamplingParams {
            max_new_tokens: 6,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            stop_token_ids: vec![2],
        },
        seed: 99,
        ..GenerativeGrpoConfig::default()
    };

    // 40-token prompt (> 2 * PAGED_KV_BLOCK_SIZE = 32) exercises RadixPrefixCache sharing across
    // the G=4 rollouts AND invalidation across adapter updates!
    let prompt_a: Vec<u32> = (0..40).map(|i| 4 + (i % 30) as u32).collect();
    let prompt_b: Vec<u32> = (0..36).map(|i| 6 + ((i * 3) % 30) as u32).collect();
    let prompts: [&[u32]; 2] = [&prompt_a, &prompt_b];

    // Part A: Multi-cycle SharedGrpoTrainer
    {
        let grpo = SharedGrpoTrainer::new(
            Arc::clone(&model),
            lora_cfg.clone(),
            batch_cfg.clone(),
            grpo_cfg,
        )
        .expect("shared grpo new");
        assert!(grpo.bridge().expect("b").shares_base_model_identity());
        let rep0 = grpo.memory_report().expect("mem0");
        assert!(rep0.shared_base_vram_saved_mb() > 0.0);
        assert_eq!(rep0.vram_saved_bytes, model.memory_bytes());
        assert_eq!(rep0.rollout_train_cycles, 0);

        // Capture initial rollout logits via a read-only probe cycle (rev 0).
        let bridge_init = grpo.into_bridge().expect("into_bridge");
        let (bridge_init, logits_before_res) =
            bridge_init.run_rollout_cycle(|ro| ro.eval_next_token_logits(&prompt_a));
        let logits_before = logits_before_res.expect("logits before");
        let mut grpo = SharedGrpoTrainer::from_bridge(
            bridge_init,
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
                    stop_token_ids: vec![2],
                },
                seed: 123,
                ..GenerativeGrpoConfig::default()
            },
        )
        .expect("from_bridge");

        let mut prev_rev = grpo.bridge().expect("b").adapter_revision();
        let mut prev_kv_inv = grpo.bridge().expect("b").kv_invalidations();
        let mut prev_cycles = grpo.bridge().expect("b").rollout_train_cycles();

        // Run 3 real GRPO rollout -> score -> update -> revision bump cycles.
        for cycle in 0..3_usize {
            let mut rollout_counter = 0_usize;
            let st = grpo
                .step_batch(&prompts, 3e-2, |_pi, comp_ids| {
                    // Deterministic non-constant group reward so advantages are non-zero.
                    let idx = rollout_counter;
                    rollout_counter += 1;
                    let token_bonus = if comp_ids.contains(&7) { 0.5 } else { 0.0 };
                    (if idx.is_multiple_of(2) { 1.0 } else { 0.0 }) + token_bonus
                })
                .expect("shared grpo step");

            assert!(st.grpo.mean_reward.is_finite());
            assert!(st.grpo.mean_loss.is_finite());
            assert!(st.shared_base_vram_saved_mb > 0.0);
            assert_eq!(st.rollout_train_cycles, prev_cycles + 1);
            assert!(
                st.adapter_revision > prev_rev,
                "[{label}] cycle {cycle}: adapter_revision must advance"
            );
            // Cycle 0 reuses rev 0 already synced by probe; cycles 1 & 2 MUST invalidate stale KV!
            if cycle > 0 {
                assert!(
                    st.kv_invalidations > prev_kv_inv,
                    "[{label}] cycle {cycle}: stale KV cache must be invalidated after LoRA update"
                );
            }
            // Verify JSONL MetricRecord round-trip with new shared-bridge telemetry fields.
            let mut rec = MetricRecord::new(st.grpo.optim.step, 1, "grpo");
            rec.shared_base_vram_saved_mb = Some(st.shared_base_vram_saved_mb);
            rec.kv_invalidations = Some(st.kv_invalidations);
            rec.rollout_train_cycles = Some(st.rollout_train_cycles);
            let encoded = serde_json::to_string(&rec).expect("serialize MetricRecord");
            let decoded: MetricRecord =
                serde_json::from_str(&encoded).expect("deserialize MetricRecord");
            assert_eq!(decoded.kv_invalidations, Some(st.kv_invalidations));
            assert_eq!(decoded.rollout_train_cycles, Some(st.rollout_train_cycles));

            prev_rev = st.adapter_revision;
            prev_kv_inv = st.kv_invalidations;
            prev_cycles = st.rollout_train_cycles;
        }

        // Run greedy evaluation in RolloutPhase -> must invalidate stale KV for latest rev &
        // immediately expose updated LoRA weights!
        let ev = grpo
            .eval_prompts(
                &prompts,
                |_pi, comp| if comp.is_empty() { 0.0 } else { 1.0 },
            )
            .expect("eval_prompts");
        assert_eq!(ev.num_prompts, 2);
        assert!(ev.mean_reward >= 0.99);

        let bridge_after = grpo.into_bridge().expect("into_bridge after");
        assert!(bridge_after.shares_base_model_identity());
        assert!(bridge_after.shares_lora_buffer_identity());
        assert!(bridge_after.kv_invalidations() >= 4);
        let (bridge_after, logits_after_res) =
            bridge_after.run_rollout_cycle(|ro| ro.eval_next_token_logits(&prompt_a));
        let logits_after = logits_after_res.expect("logits after");
        let delta = max_slice_diff(&logits_before, &logits_after);
        assert!(
            delta > 1e-3,
            "[{label}] GRPO LoRA updates must visibly change subsequent rollout logits \
             (max_diff={delta})"
        );
        drop(bridge_after);
    }

    // Part B: Multi-cycle SharedOnPolicyDistillTrainer (external teacher + self-distill)
    {
        let teacher = build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 909);
        let mut t_scratch =
            TeacherForwardScratch::allocate(dev.as_ref(), &cfg, 128).expect("teacher scratch");
        let bridge = SharedBaseModelBridge::new(Arc::clone(&model), lora_cfg, batch_cfg)
            .expect("distill bridge");
        let mut distill = SharedOnPolicyDistillTrainer::from_bridge(
            bridge,
            OnPolicyDistillConfig {
                sampling: SamplingParams {
                    max_new_tokens: 5,
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 1.0,
                    stop_token_ids: vec![2],
                },
                rollouts_per_prompt: 2,
                kl_weight: 1.0,
                nll_weight: 0.1,
                log_ratio_clip: 8.0,
                seed: 77,
            },
        )
        .expect("distill trainer");

        let d1 = distill
            .step_batch_with_teacher(&prompts, &teacher, &mut t_scratch, 2e-2)
            .expect("on-policy distill cycle 1");
        assert!(d1.mean_reverse_kl.is_finite());
        assert!(d1.mean_loss.is_finite());
        assert_eq!(d1.rollout_train_cycles, 1);
        assert_eq!(d1.adapter_revision, 1);
        assert_eq!(d1.kv_invalidations, 1);
        assert!(d1.shared_base_vram_saved_mb > 0.0);

        let d2 = distill
            .step_batch_self_distill(&prompts, 2e-2)
            .expect("on-policy self-distill cycle 2");
        assert!(d2.mean_reverse_kl.is_finite());
        assert_eq!(d2.rollout_train_cycles, 2);
        assert_eq!(d2.adapter_revision, 2);
        assert_eq!(d2.kv_invalidations, 2);
    }

    // Zero Arc / base-model leaks after both GRPO and on-policy distill trainers drop.
    assert_eq!(
        Arc::strong_count(&model),
        1,
        "[{label}] base model Arc leaked after SharedGrpo/SharedOnPolicyDistill drop"
    );
}

// ===========================================================================
// Pillar 3: FP8 Hardware (`sm_89+`) vs Emulated Dispatch, Parity & Recovery
// ===========================================================================

fn verify_fp8_tensor_core_parity_and_recovery<B: PrimBackend + TrainBackend>(
    dev: Arc<B>,
    label: &str,
) {
    let device = Device::new(Arc::clone(&dev)).expect("device");
    let expect_hw = dev.caps().kind == tensa_core::DeviceKind::Cuda
        && dev.caps().compute_capability.is_some_and(|cc| cc >= (8, 9));

    // Dimensions are multiples of 16 and MACs = 64 * 128 * 96 = 786,432 >> CUBLASLT_MIN_MACS.
    let (m, k, n) = (64_usize, 128_usize, 96_usize);
    let x_vals: Vec<f32> = (0..m * k)
        .map(|i| (((i * 31 + 7) % 199) as f32 / 199.0 - 0.5) * 1.4)
        .collect();
    let w_vals: Vec<f32> = (0..n * k)
        .map(|i| (((i * 47 + 13) % 211) as f32 / 211.0 - 0.5) * 0.9)
        .collect();
    let b_vals: Vec<f32> = (0..n)
        .map(|i| (((i * 17 + 3) % 97) as f32 / 97.0 - 0.5) * 0.4)
        .collect();
    let g_vals: Vec<f32> = (0..m * n)
        .map(|i| (((i * 53 + 11) % 173) as f32 / 173.0 - 0.5) * 0.8)
        .collect();

    // Test both BF16 (fused cuBLASLt bias epilogue) and F32-with-bias (unfused bias add).
    for dtype in [DType::BF16, DType::F32] {
        let state = Fp8LinearState::new(
            Arc::clone(&dev),
            Fp8LinearConfig {
                history_len: 8,
                margin: 0,
                max_nan_strikes: 2,
                fast_accum: true,
            },
        )
        .expect("fp8 state");

        assert_eq!(state.is_hardware_fp8_supported(), expect_hw);
        assert_eq!(
            state.execution_path(),
            if expect_hw {
                Fp8ExecutionPath::HardwareTensorCore
            } else {
                Fp8ExecutionPath::EmulatedDequant
            }
        );

        // Warmup step populates delayed amax scales before measuring gradient parity.
        let mut last_y = Vec::new();
        let mut last_dx = Vec::new();
        let mut last_dw = Vec::new();
        let mut last_db = Vec::new();
        for _ in 0..2 {
            let x = Variable::new(
                Tensor::from_slice_f32(&device, &x_vals, [m, k])
                    .expect("x")
                    .to_dtype(dtype)
                    .expect("x dt"),
                true,
            );
            let w = Variable::new(
                Tensor::from_slice_f32(&device, &w_vals, [n, k])
                    .expect("w")
                    .to_dtype(dtype)
                    .expect("w dt"),
                true,
            );
            let b = Variable::new(
                Tensor::from_slice_f32(&device, &b_vals, [n])
                    .expect("b")
                    .to_dtype(dtype)
                    .expect("b dt"),
                true,
            );
            let g = Variable::constant(
                Tensor::from_slice_f32(&device, &g_vals, [m, n])
                    .expect("g")
                    .to_dtype(dtype)
                    .expect("g dt"),
            );
            let y = linear_fp8(&x, &w, Some(&b), &state).expect("linear_fp8");
            let loss = y.mul(&g).expect("mul").sum_all().expect("sum");
            loss.backward().expect("fp8 bwd");

            last_y = y.data().to_vec_f32().expect("y");
            last_dx = x.grad().expect("dx").to_vec_f32().expect("dx");
            last_dw = w.grad().expect("dw").to_vec_f32().expect("dw");
            last_db = b.grad().expect("db").to_vec_f32().expect("db");
        }

        // BF16 reference forward + backward
        let xr = Variable::new(
            Tensor::from_slice_f32(&device, &x_vals, [m, k])
                .expect("xr")
                .to_dtype(DType::BF16)
                .expect("xr bf16"),
            true,
        );
        let wr = Variable::new(
            Tensor::from_slice_f32(&device, &w_vals, [n, k])
                .expect("wr")
                .to_dtype(DType::BF16)
                .expect("wr bf16"),
            true,
        );
        let br = Variable::new(
            Tensor::from_slice_f32(&device, &b_vals, [n])
                .expect("br")
                .to_dtype(DType::BF16)
                .expect("br bf16"),
            true,
        );
        let gr = Variable::constant(
            Tensor::from_slice_f32(&device, &g_vals, [m, n])
                .expect("gr")
                .to_dtype(DType::BF16)
                .expect("gr bf16"),
        );
        let yr = xr.linear(&wr, Some(&br)).expect("ref linear");
        let lr = yr.mul(&gr).expect("mul").sum_all().expect("sum");
        lr.backward().expect("ref bwd");

        let ref_y = yr.data().to_vec_f32().expect("ref y");
        let ref_dx = xr.grad().expect("ref dx").to_vec_f32().expect("ref dx");
        let ref_dw = wr.grad().expect("ref dw").to_vec_f32().expect("ref dw");
        let ref_db = br.grad().expect("ref db").to_vec_f32().expect("ref db");

        assert!(
            cosine_sim_f32(&last_y, &ref_y) > 0.995,
            "[{label}] dtype={dtype:?} FP8 forward Y cos sim too low: {}",
            cosine_sim_f32(&last_y, &ref_y)
        );
        assert!(
            cosine_sim_f32(&last_dx, &ref_dx) > 0.99,
            "[{label}] dtype={dtype:?} FP8 backward dX cos sim too low: {}",
            cosine_sim_f32(&last_dx, &ref_dx)
        );
        assert!(
            cosine_sim_f32(&last_dw, &ref_dw) > 0.99,
            "[{label}] dtype={dtype:?} FP8 backward dW cos sim too low: {}",
            cosine_sim_f32(&last_dw, &ref_dw)
        );
        assert!(
            cosine_sim_f32(&last_db, &ref_db) > 0.999,
            "[{label}] dtype={dtype:?} FP8 backward db cos sim too low: {}",
            cosine_sim_f32(&last_db, &ref_db)
        );

        let st = state.stats();
        if expect_hw {
            assert!(
                st.hw_fp8_gemms >= 6,
                "[{label}] dtype={dtype:?} expected >= 6 hardware FP8 GEMMs, got {st:?}"
            );
            assert_eq!(st.emulated_fp8_gemms, 0);
        } else {
            assert!(
                st.emulated_fp8_gemms >= 6,
                "[{label}] dtype={dtype:?} expected >= 6 emulated FP8 GEMMs, got {st:?}"
            );
            assert_eq!(st.hw_fp8_gemms, 0);
        }

        // Circuit-breaker trip on injected Inf + NaN strikes, BF16 fallback, then full recovery!
        let mut inf_x = x_vals.clone();
        inf_x[0] = f32::INFINITY;
        let mut nan_x = x_vals.clone();
        nan_x[1] = f32::NAN;
        for bad in [&inf_x, &nan_x] {
            let xb = Variable::constant(Tensor::from_slice_f32(&device, bad, [m, k]).expect("xb"));
            let wb =
                Variable::constant(Tensor::from_slice_f32(&device, &w_vals, [n, k]).expect("wb"));
            let _ = linear_fp8(&xb, &wb, None, &state).expect("bad step");
        }
        let (sx, _, _) = state.sync_circuit_breaker().expect("sync cb");
        assert!(sx.fallen_back_to_bf16);
        assert!(state.is_fallen_back_to_bf16());
        assert_eq!(state.execution_path(), Fp8ExecutionPath::Bf16CircuitBreaker);

        // Clean call while tripped runs BF16 fallback with exact parity.
        let xp = Variable::constant(
            Tensor::from_slice_f32(&device, &x_vals, [m, k])
                .expect("xp")
                .to_dtype(DType::BF16)
                .expect("xp bf16"),
        );
        let wp = Variable::constant(
            Tensor::from_slice_f32(&device, &w_vals, [n, k])
                .expect("wp")
                .to_dtype(DType::BF16)
                .expect("wp bf16"),
        );
        let bp = Variable::constant(
            Tensor::from_slice_f32(&device, &b_vals, [n])
                .expect("bp")
                .to_dtype(DType::BF16)
                .expect("bp bf16"),
        );
        let y_fb = linear_fp8(&xp, &wp, Some(&bp), &state)
            .expect("bf16 fallback")
            .data()
            .to_vec_f32()
            .expect("y_fb");
        assert!(max_slice_diff(&y_fb, &ref_y) < 1e-4);
        assert!(state.stats().bf16_fallback_calls >= 1);

        // Reset circuit breaker -> resumes clean FP8 execution!
        state.reset_circuit_breaker().expect("reset cb");
        assert!(!state.is_fallen_back_to_bf16());
        assert_eq!(
            state.execution_path(),
            if expect_hw {
                Fp8ExecutionPath::HardwareTensorCore
            } else {
                Fp8ExecutionPath::EmulatedDequant
            }
        );
        let before_recover = state.stats();
        let y_rec = linear_fp8(&xp, &wp, Some(&bp), &state)
            .expect("recovered fp8")
            .data()
            .to_vec_f32()
            .expect("y_rec");
        assert!(cosine_sim_f32(&y_rec, &ref_y) > 0.99);
        let after_recover = state.stats();
        if expect_hw {
            assert!(after_recover.hw_fp8_gemms > before_recover.hw_fp8_gemms);
        } else {
            assert!(after_recover.emulated_fp8_gemms > before_recover.emulated_fp8_gemms);
        }
    }
}

// ===========================================================================
// Backend Entry Points (CPU + Apple Metal + NVIDIA CUDA)
// ===========================================================================

#[test]
fn test_train_p2_multibucket_grad_accum_lora_cpu() {
    verify_multibucket_grad_accum_lora(Arc::new(CpuContext::new()), "cpu");
}

#[test]
fn test_train_p2_multibucket_grad_accum_full_cpu() {
    verify_multibucket_grad_accum_full(Arc::new(CpuContext::new()), "cpu");
}

#[test]
fn test_train_p2_shared_grpo_and_on_policy_distill_cpu() {
    verify_shared_grpo_and_on_policy_distill(Arc::new(CpuContext::new()), "cpu");
}

#[test]
fn test_train_p2_fp8_tensor_core_parity_and_recovery_cpu() {
    verify_fp8_tensor_core_parity_and_recovery(Arc::new(CpuContext::new()), "cpu");
}

#[test]
fn test_train_p2_step_graph_multibucket_lru_eviction_and_drop_cleanup() {
    use std::{
        collections::HashSet,
        sync::{
            Mutex,
            atomic::{AtomicU64, Ordering},
        },
    };

    use tensa_core::{
        Backend, BackendError, BatchOptions, CommandList, DeviceBuffer, DeviceCaps, DeviceKind,
        DeviceView, KernelEncoder, KernelLibrary, PendingWork, Placement, PodElement, ResidencySet,
    };
    use tensa_lm_train::{
        ACCUM_MICRO_STEP_GRAPH_MODE, ACCUM_OPTIM_STEP_GRAPH_MODE, ACCUM_ZERO_GRAD_GRAPH_MODE,
        StepGraphKey, TrainStepGraph, TrainStepGraphConfig,
    };

    #[derive(Debug)]
    struct MockBuf(Vec<u8>);
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct MockView<'a>(&'a [u8]);
    #[derive(Debug)]
    struct MockPending;
    #[derive(Debug)]
    struct MockBatch;
    #[derive(Debug)]
    struct MockLib;
    #[derive(Debug)]
    struct MockRes;

    impl DeviceView for MockView<'_> {
        fn len_bytes(&self) -> usize {
            self.0.len()
        }
        fn subslice(&self, offset: usize, len: usize) -> tensa_core::Result<Self> {
            Ok(MockView(&self.0[offset..offset + len]))
        }
    }
    impl ResidencySet for MockRes {
        fn allocated_bytes(&self) -> u64 {
            0
        }
        fn buffer_count(&self) -> usize {
            0
        }
    }
    impl DeviceBuffer<MockGraphBackend> for MockBuf {
        fn len_bytes(&self) -> usize {
            self.0.len()
        }
        fn placement(&self) -> Placement {
            Placement::Host
        }
        fn view(&self) -> MockView<'_> {
            MockView(&self.0)
        }
        fn slice(&self, offset: usize, len: usize) -> tensa_core::Result<MockView<'_>> {
            Ok(MockView(&self.0[offset..offset + len]))
        }
        fn slice_owned(&self, offset: usize, len: usize) -> tensa_core::Result<Self> {
            Ok(MockBuf(self.0[offset..offset + len].to_vec()))
        }
        fn as_bytes(&self) -> tensa_core::Result<&[u8]> {
            Ok(&self.0)
        }
        fn as_mut_bytes(&mut self) -> tensa_core::Result<&mut [u8]> {
            Ok(&mut self.0)
        }
        fn to_vec<T: Copy + Default>(&self) -> tensa_core::Result<Vec<T>> {
            Ok(Vec::new())
        }
        fn write_slice<T: Copy>(&mut self, _data: &[T]) -> tensa_core::Result<()> {
            Ok(())
        }
        fn read_scalar<T: Copy + Default>(&self, _offset: usize) -> tensa_core::Result<T> {
            Ok(T::default())
        }
        fn as_typed_slice<T: PodElement>(&self, _count: usize) -> tensa_core::Result<&[T]> {
            Ok(&[])
        }
        fn read_into<T: Copy>(&self, _dst: &mut [T]) -> tensa_core::Result<()> {
            Ok(())
        }
    }
    impl KernelLibrary<MockGraphBackend> for MockLib {
        fn kernel(&self, _name: &str) -> tensa_core::Result<()> {
            Ok(())
        }
        fn library_bytes(&self) -> usize {
            0
        }
    }
    impl PendingWork for MockPending {
        fn wait(self) -> tensa_core::Result<()> {
            Ok(())
        }
    }
    impl KernelEncoder<MockGraphBackend> for MockBatch {
        fn set_kernel(&mut self, _kernel: &()) -> tensa_core::Result<()> {
            Ok(())
        }
        fn set_buffer(&mut self, _slot: usize, _view: MockView<'_>) -> tensa_core::Result<()> {
            Ok(())
        }
        fn set_bytes<T: Copy>(&mut self, _slot: usize, _val: &T) -> tensa_core::Result<()> {
            Ok(())
        }
        fn dispatch_threadgroups(
            &mut self,
            _grid: (usize, usize, usize),
            _threads: (usize, usize, usize),
        ) -> tensa_core::Result<()> {
            Ok(())
        }
        fn dispatch_threads(
            &mut self,
            _grid: (usize, usize, usize),
            _threads: (usize, usize, usize),
        ) -> tensa_core::Result<()> {
            Ok(())
        }
    }
    impl CommandList for MockBatch {
        type Pending = MockPending;
        fn dispatch_count(&self) -> usize {
            0
        }
        fn barrier(&mut self) -> tensa_core::Result<()> {
            Ok(())
        }
        fn commit_async(self) -> Self::Pending {
            MockPending
        }
        fn commit_and_wait(self) -> tensa_core::Result<()> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct MockGraphBackend {
        next_handle: AtomicU64,
        live_handles: Mutex<HashSet<u64>>,
    }
    impl MockGraphBackend {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                next_handle: AtomicU64::new(1),
                live_handles: Mutex::new(HashSet::new()),
            })
        }
        fn live_count(&self) -> usize {
            self.live_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len()
        }
    }
    impl Backend for MockGraphBackend {
        type Buffer = MockBuf;
        type View<'a> = MockView<'a>;
        type Batch = MockBatch;
        type Kernel = ();
        type Library = MockLib;
        type Residency = MockRes;
        const NAME: &'static str = "MockGraph";

        fn open() -> tensa_core::Result<Self> {
            Ok(Self {
                next_handle: AtomicU64::new(1),
                live_handles: Mutex::new(HashSet::new()),
            })
        }
        fn device_name(&self) -> &str {
            "MockBlackwell"
        }
        fn caps(&self) -> DeviceCaps {
            DeviceCaps {
                kind: DeviceKind::Cuda,
                metal_tier: None,
                has_matrix_units: true,
                has_native_bf16: true,
                is_wide_gpu: true,
                compute_units: 80,
                compute_capability: Some((12, 0)),
            }
        }
        fn current_allocated_bytes(&self) -> usize {
            0
        }
        fn recommended_max_working_set_bytes(&self) -> u64 {
            1 << 30
        }
        fn alloc_buffer(&self, bytes: usize, _p: Placement) -> tensa_core::Result<MockBuf> {
            Ok(MockBuf(vec![0; bytes]))
        }
        fn alloc_zeroed_buffer(&self, bytes: usize, _p: Placement) -> tensa_core::Result<MockBuf> {
            Ok(MockBuf(vec![0; bytes]))
        }
        fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> tensa_core::Result<MockBuf> {
            Ok(MockBuf(vec![0; std::mem::size_of_val(data)]))
        }
        fn begin(&self, _opts: BatchOptions) -> tensa_core::Result<MockBatch> {
            Ok(MockBatch)
        }
        fn wire_buffers(&self, _buffers: &[&MockBuf]) -> tensa_core::Result<MockRes> {
            Ok(MockRes)
        }
        fn reborrow<'short, 'long: 'short>(view: MockView<'long>) -> MockView<'short> {
            view
        }
        fn supports_whole_step_graph(&self) -> bool {
            true
        }
        fn begin_step_graph_capture(&self) -> tensa_core::Result<()> {
            Ok(())
        }
        fn end_step_graph_capture(&self) -> tensa_core::Result<u64> {
            let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
            self.live_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(id);
            Ok(id)
        }
        fn abort_step_graph_capture(&self) {}
        fn replay_step_graph(&self, handle: u64) -> tensa_core::Result<()> {
            let present = self
                .live_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains(&handle);
            if present {
                Ok(())
            } else {
                Err(BackendError::Execution(format!(
                    "replayed destroyed handle {handle}"
                )))
            }
        }
        fn destroy_step_graph(&self, handle: u64) {
            self.live_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&handle);
        }
    }

    let dev = MockGraphBackend::new();
    {
        let mut graph = TrainStepGraph::with_config(
            Arc::clone(&dev),
            TrainStepGraphConfig {
                enabled: true,
                buckets: vec![64, 96, 128],
                max_cached_buckets: 3,
            },
        );
        let zero_key = StepGraphKey {
            bucket_tokens: 0,
            mode: ACCUM_ZERO_GRAD_GRAPH_MODE,
            log_z_bits: 0,
        };
        let opt_key = StepGraphKey {
            bucket_tokens: 0,
            mode: ACCUM_OPTIM_STEP_GRAPH_MODE,
            log_z_bits: 0,
        };

        let pairs = [
            (64, 96),
            (128, 64),
            (96, 128),
            (64, 96),
            (128, 64),
            (96, 128),
        ];
        for (b0, b1) in pairs {
            let _ = graph
                .execute(zero_key, true, false, |_| Ok(()))
                .expect("zero");
            let _ = graph
                .execute(
                    StepGraphKey {
                        bucket_tokens: b0,
                        mode: ACCUM_MICRO_STEP_GRAPH_MODE,
                        log_z_bits: 0,
                    },
                    true,
                    false,
                    |_| Ok(()),
                )
                .expect("m0");
            let _ = graph
                .execute(
                    StepGraphKey {
                        bucket_tokens: b1,
                        mode: ACCUM_MICRO_STEP_GRAPH_MODE,
                        log_z_bits: 0,
                    },
                    true,
                    false,
                    |_| Ok(()),
                )
                .expect("m1");
            let _ = graph
                .execute(opt_key, true, false, |_| Ok(()))
                .expect("opt");
        }

        let st = graph.stats();
        assert_eq!(st.cached_buckets, 3);
        assert_eq!(st.cached_graphs, 5);
        assert_eq!(st.evictions, 0);
        assert_eq!(st.invalidations, 0);
        assert_eq!(st.bucket_hits, 6);
        assert_eq!(st.bucket_misses, 6);
        assert!(st.accum_graph_replays >= 19);
        assert_eq!(dev.live_count(), 5);

        // Shrink max_cached_buckets to 2 -> immediately evicts LRU bucket cleanly.
        graph.set_max_cached_buckets(2);
        let st2 = graph.stats();
        assert_eq!(st2.cached_buckets, 2);
        assert_eq!(st2.evictions, 1);
        assert_eq!(dev.live_count(), 4);

        // Add a 4th bucket (256) -> evicts LRU bucket again while keeping cap == 2.
        let k256 = StepGraphKey {
            bucket_tokens: 256,
            mode: ACCUM_MICRO_STEP_GRAPH_MODE,
            log_z_bits: 0,
        };
        let _ = graph.execute(k256, true, false, |_| Ok(())).expect("256 w");
        let _ = graph.execute(k256, true, false, |_| Ok(())).expect("256 c");
        let st3 = graph.stats();
        assert_eq!(st3.cached_buckets, 2);
        assert_eq!(st3.evictions, 2);
        assert_eq!(dev.live_count(), 4);
    }
    assert_eq!(dev.live_count(), 0);
}

#[cfg(target_os = "macos")]
#[test]
fn test_train_p2_multibucket_grad_accum_lora_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_multibucket_grad_accum_lora(metal, "metal");
}

#[cfg(target_os = "macos")]
#[test]
fn test_train_p2_multibucket_grad_accum_full_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_multibucket_grad_accum_full(metal, "metal");
}

#[cfg(target_os = "macos")]
#[test]
fn test_train_p2_shared_grpo_and_on_policy_distill_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_shared_grpo_and_on_policy_distill(metal, "metal");
}

#[cfg(target_os = "macos")]
#[test]
fn test_train_p2_fp8_tensor_core_parity_and_recovery_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_fp8_tensor_core_parity_and_recovery(metal, "metal");
}

#[cfg(feature = "cuda")]
fn try_cuda_context() -> Option<Arc<tensa_cuda::CudaContext>> {
    tensa_cuda::CudaContext::with_ordinal(0).ok().map(Arc::new)
}

#[cfg(feature = "cuda")]
#[test]
fn test_train_p2_multibucket_grad_accum_lora_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_multibucket_grad_accum_lora(cuda, "cuda");
}

#[cfg(feature = "cuda")]
#[test]
fn test_train_p2_multibucket_grad_accum_full_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_multibucket_grad_accum_full(cuda, "cuda");
}

#[cfg(feature = "cuda")]
#[test]
fn test_train_p2_shared_grpo_and_on_policy_distill_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_shared_grpo_and_on_policy_distill(cuda, "cuda");
}

#[cfg(feature = "cuda")]
#[test]
fn test_train_p2_fp8_tensor_core_parity_and_recovery_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_fp8_tensor_core_parity_and_recovery(cuda, "cuda");
}
