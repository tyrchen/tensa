//! Orthogonal E2E verification suite for Training P1 (`tensa-lm-train` + `tensa-autograd`):
//! 1. **Full-Step Training CUDA Graph + Static Arena**:
//!    - Multi-step numerical equivalence (`train_step_sft_batch` with dynamic cosine LRs via
//!      `use_ctrl = 3` vs eager step) for LoRA (FP32 & Q8 AdamW) and Full-FT.
//!    - Lifecycle state transitions (`Uncaptured` -> `Warmup` -> `Captured` -> `Invalidated` on
//!      shape/arena growth -> re-capture, plus `set_cuda_graph_enabled(false)` -> `Fallback`).
//! 2. **Varlen Sequence Packing + Zero Cross-Document Leakage + Step Efficiency Telemetry**:
//!    - Mutating doc 2 tokens produces 0.0 / bit-exact gradient & logprob diff on doc 1 through
//!      `pack_varlen_sequences` -> `PackedVarlenBin` -> `forward_backward_packed_bin`.
//!    - Real `effective_token_ratio`, `estimated_mfu_pct`, `estimated_hbm_bw_pct`, and backwards-
//!      compatible `MetricRecord` JSONL round-trip.
//! 3. **FP8 Linear Forward/Backward Gradient Parity vs BF16 + Automatic Fallback**:
//!    - `linear_fp8` (E4M3 fwd × E5M2/E4M3 bwd with delayed scaling) gradient parity (`dX`, `dW`,
//!      `db`) vs BF16 reference, hardware vs emulated path accounting, and `max_nan_strikes`
//!      automatic BF16 circuit-breaker fallback.
//! 4. **Single-Process Shared-Weight Rollout <-> Train Bridge (`SharedBaseModelBridge`)**:
//!    - 1:1 `Arc::ptr_eq` base-model & LoRA buffer identity (zero duplicate weight VRAM).
//!    - `TrainPhase` LoRA update deterministically alters `RolloutPhase` logits/tokens.
//!    - Automatic KV-cache revision invalidation guarantees zero stale prefix KV leakage.
//!    - Clean phase-transition guards and zero-leak drop reclamation.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

mod common;

use std::sync::Arc;

use common::{
    build_synthetic_lm, cosine_sim_f32, make_causal_example, make_varlen_step_batches,
    max_full_weight_snapshot_diff, max_grad_map_diff, max_slice_diff, synthetic_lm_cfg,
};
use tensa_autograd::{Fp8ExecutionPath, Fp8LinearConfig, Fp8LinearState, Variable, linear_fp8};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    BatchRequest, CausalExample, CausalFullConfig, CausalFullTrainer, CausalLoraConfig,
    CausalLoraTrainer, CheckpointingMode, ContinuousBatchConfig, ContinuousBatchEngine,
    HardwareComputeEnvelope, MetricRecord, SamplingParams, SharedBaseModelBridge,
    TrainStepGraphState, VarlenPackConfig, estimate_step_compute_telemetry, pack_varlen_sequences,
    verify_zero_cross_doc_leakage,
};
use tensa_ops::{CCE_IGNORE_INDEX, PagedInferBackend, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

// ===========================================================================
// Pillar 1: Full-Step CUDA Graph + Dynamic LR Equivalence & Lifecycle
// ===========================================================================

fn verify_full_step_graph_equivalence_and_invalidation<B: TrainBackend>(dev: Arc<B>, label: &str) {
    let cfg = synthetic_lm_cfg(2, 4, 2, 16, 48);
    let model = Arc::new(build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 101));

    // Varying segment layouts in the same fixed token bucket (64), plus dynamic cosine LR schedule.
    let step_batches = make_varlen_step_batches(48);
    let lrs = [8e-3_f32, 6e-3, 4e-3, 2e-3, 1e-3];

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
                seed: 77,
                ..CausalLoraConfig::default()
            },
        )
        .expect("graph lora trainer");

        let mut eager_tr = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                lora_plus_b_lr_ratio: 2.0,
                optimizer_8bit,
                checkpointing: CheckpointingMode::Full,
                cuda_graph: false,
                seed: 77,
                ..CausalLoraConfig::default()
            },
        )
        .expect("eager lora trainer");

        assert!(!eager_tr.step_graph_stats().enabled);
        assert_eq!(
            eager_tr.step_graph_stats().state,
            TrainStepGraphState::Fallback
        );
        if dev.supports_whole_step_graph() {
            assert_eq!(
                graph_tr.step_graph_stats().state,
                TrainStepGraphState::Uncaptured
            );
        }

        for (step_idx, (batch, &lr)) in step_batches.iter().zip(&lrs).enumerate() {
            let refs: Vec<&CausalExample> = batch.iter().collect();
            let sup: usize = batch.iter().map(CausalExample::supervised_tokens).sum();
            let inv_sup = 1.0_f32 / (sup.max(1) as f32);

            let out_graph = graph_tr
                .train_step_sft_batch(&refs, inv_sup, lr, true)
                .expect("graph train_step");
            let out_eager = eager_tr
                .train_step_sft_batch(&refs, inv_sup, lr, true)
                .expect("eager train_step");

            assert_eq!(out_graph.step, (step_idx + 1) as u64);
            assert_eq!(out_eager.step, (step_idx + 1) as u64);
            assert_eq!(out_graph.active_tokens, 40);
            assert!(out_graph.effective_token_ratio() > 0.5);
            assert!(out_graph.effective_token_ratio() <= 1.0);

            for (sg, se) in out_graph.example_stats.iter().zip(&out_eager.example_stats) {
                let diff = (sg.mean_nll - se.mean_nll).abs();
                assert!(
                    diff < 2e-3,
                    "[{label}] opt8={optimizer_8bit} step={step_idx} NLL mismatch: graph={} vs \
                     eager={} (diff={diff})",
                    sg.mean_nll,
                    se.mean_nll
                );
            }
        }

        // Compare final adapted weights after 5 full optimizer steps with varying LRs!
        let snap_g = graph_tr.snapshot().expect("snap graph");
        let snap_e = eager_tr.snapshot().expect("snap eager");
        for (k, (ga, gb)) in &snap_g.weights {
            let (ea, eb) = snap_e.weights.get(k).expect("missing key");
            let da = max_slice_diff(ga, ea);
            let db = max_slice_diff(gb, eb);
            assert!(
                da < 2e-3 && db < 2e-3,
                "[{label}] opt8={optimizer_8bit} param {k} diverged: dA={da}, dB={db}"
            );
        }

        if dev.supports_whole_step_graph() {
            let st_before = graph_tr.step_graph_stats();
            assert_eq!(st_before.state, TrainStepGraphState::Captured);
            assert!(st_before.captures >= 1, "expected >= 1 graph capture");
            assert!(
                st_before.replays() >= 4,
                "expected >= 4 graph replays across 5 fixed-bucket steps (got {})",
                st_before.replays()
            );

            // Trigger arena resize (`needed = 300 > initial max_seq 256`) -> must invalidate &
            // cleanly re-capture with zero dangling pointers or leaks!
            let big_ex = make_causal_example(300, 48, 999, 16);
            let big_inv = 1.0_f32 / (big_ex.supervised_tokens().max(1) as f32);
            let _ = graph_tr
                .train_step_sft_batch(&[&big_ex], big_inv, 1e-3, true)
                .expect("resize warmup");
            let st_mid = graph_tr.step_graph_stats();
            assert!(
                st_mid.invalidations >= 1,
                "arena resize must increment graph invalidations"
            );
            let out_recap = graph_tr
                .train_step_sft_batch(&[&big_ex], big_inv, 9e-4, true)
                .expect("resize recapture");
            assert!(
                out_recap.graph_replayed,
                "second sighting after arena resize must capture & replay cleanly"
            );
            assert_eq!(out_recap.graph_stats.state, TrainStepGraphState::Captured);
        }

        // Dynamic disable transition must destroy cached graphs cleanly.
        graph_tr.set_cuda_graph_enabled(false);
        let st_off = graph_tr.step_graph_stats();
        assert!(!st_off.enabled);
        assert_eq!(st_off.cached_graphs, 0);
        assert_eq!(st_off.state, TrainStepGraphState::Fallback);
    }
}

/// Orthogonal E2E verification for [`CausalFullTrainer::train_step_sft_batch`]:
/// - Multi-step loss & full-parameter weight parity (graphed vs eager) across cosine-varying LRs
///   (`use_ctrl = 3`) for both FP32 AdamW and Q8 AdamW.
/// - CUDA Graph capture/replay counts (`captures >= 1`, `replays >= 1`).
/// - Shape/arena growth invalidation + re-capture (`160 > initial max_seq 128`).
/// - Checkpoint `save_state` -> `load_state` invalidation + re-capture & post-reload parity.
/// - Dynamic disable cleanup & zero leaked graph handles.
fn verify_full_trainer_step_graph_and_invalidation<B: TrainBackend>(dev: Arc<B>, label: &str) {
    let cfg = synthetic_lm_cfg(2, 4, 2, 16, 48);
    let step_batches = make_varlen_step_batches(48);
    let lrs = [6e-3_f32, 5e-3, 3.5e-3, 2e-3, 8e-4];

    for optimizer_8bit in [false, true] {
        let model_g = build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 202);
        let model_e = build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 202);
        let mut full_g = CausalFullTrainer::new(
            model_g,
            CausalFullConfig {
                optimizer_8bit,
                checkpointing: CheckpointingMode::Full,
                cuda_graph: true,
                ..CausalFullConfig::default()
            },
        )
        .expect("full graph trainer");
        let mut full_e = CausalFullTrainer::new(
            model_e,
            CausalFullConfig {
                optimizer_8bit,
                checkpointing: CheckpointingMode::Full,
                cuda_graph: false,
                ..CausalFullConfig::default()
            },
        )
        .expect("full eager trainer");

        assert!(!full_e.step_graph_stats().enabled);
        assert_eq!(
            full_e.step_graph_stats().state,
            TrainStepGraphState::Fallback
        );
        if dev.supports_whole_step_graph() {
            assert_eq!(
                full_g.step_graph_stats().state,
                TrainStepGraphState::Uncaptured
            );
        }

        // 1. Five fixed-bucket steps with changing cosine-decay LRs (`use_ctrl = 3`).
        for (step_idx, (batch, &lr)) in step_batches.iter().zip(&lrs).enumerate() {
            let refs: Vec<&CausalExample> = batch.iter().collect();
            let og = full_g
                .train_step_sft_batch(&refs, 1.0, lr, true)
                .expect("full graph step");
            let oe = full_e
                .train_step_sft_batch(&refs, 1.0, lr, true)
                .expect("full eager step");

            assert_eq!(og.step, (step_idx + 1) as u64);
            assert_eq!(oe.step, (step_idx + 1) as u64);
            assert_eq!(og.active_tokens, 40);
            assert!(og.effective_token_ratio() > 0.5 && og.effective_token_ratio() <= 1.0);

            for (a, b) in og.example_stats.iter().zip(&oe.example_stats) {
                let diff = (a.mean_nll - b.mean_nll).abs();
                // Bucketed CUDA Graph (`S=128`) vs unbucketed eager (`S=40`) execute Tensor Core
                // BF16 FA2 backward with different tile counts; across 5 high-LR (`6e-3`) Full-FT
                // steps this accumulates ~2e-3 (~0.05% relative) ULP drift while real graph/LR
                // bugs diverge by >5e-2.
                assert!(
                    diff < 5e-3,
                    "[{label}] Full-FT opt8={optimizer_8bit} step={step_idx} NLL mismatch: \
                     graph={} vs eager={} (diff={diff})",
                    a.mean_nll,
                    b.mean_nll
                );
            }
        }

        // Compare every trainable full-parameter tensor after 5 cosine-LR steps.
        let snap_g = full_g.snapshot().expect("full snap graph");
        let snap_e = full_e.snapshot().expect("full snap eager");
        let max_param_diff = max_full_weight_snapshot_diff(&snap_g, &snap_e);
        assert!(
            max_param_diff < 5e-3,
            "[{label}] Full-FT opt8={optimizer_8bit} parameter parity failed: \
             max_diff={max_param_diff}"
        );

        if dev.supports_whole_step_graph() {
            let st_before = full_g.step_graph_stats();
            assert_eq!(st_before.state, TrainStepGraphState::Captured);
            assert!(
                st_before.captures >= 1,
                "[{label}] Full-FT expected >= 1 CUDA Graph capture, got {}",
                st_before.captures
            );
            assert!(
                st_before.replays() >= 4,
                "[{label}] Full-FT expected >= 4 CUDA Graph replays across 5 steps, got {}",
                st_before.replays()
            );
        }

        // 2. Shape / arena growth invalidation (`160 > initial FullTrainScratch max_seq 128`)
        //    followed by clean re-capture and eager parity.
        let big_ex = make_causal_example(160, 48, 888, 12);
        let og_big1 = full_g
            .train_step_sft_batch(&[&big_ex], 1.0, 1.5e-3, true)
            .expect("full resize warmup");
        let oe_big1 = full_e
            .train_step_sft_batch(&[&big_ex], 1.0, 1.5e-3, true)
            .expect("full eager resize 1");
        assert!(
            (og_big1.example_stats[0].mean_nll - oe_big1.example_stats[0].mean_nll).abs() < 5e-3,
            "[{label}] Full-FT resize step 1 NLL mismatch"
        );
        if dev.supports_whole_step_graph() {
            assert!(
                full_g.step_graph_stats().invalidations >= 1,
                "[{label}] Full-FT arena growth must invalidate cached graphs"
            );
        }

        let og_big2 = full_g
            .train_step_sft_batch(&[&big_ex], 1.0, 1.2e-3, true)
            .expect("full resize recapture");
        let oe_big2 = full_e
            .train_step_sft_batch(&[&big_ex], 1.0, 1.2e-3, true)
            .expect("full eager resize 2");
        assert!(
            (og_big2.example_stats[0].mean_nll - oe_big2.example_stats[0].mean_nll).abs() < 5e-3,
            "[{label}] Full-FT resize step 2 NLL mismatch"
        );
        if dev.supports_whole_step_graph() {
            assert!(
                og_big2.graph_replayed,
                "[{label}] Full-FT 2nd sighting after arena growth must capture & replay"
            );
            assert_eq!(og_big2.graph_stats.state, TrainStepGraphState::Captured);
        }

        // 3. Checkpoint save -> mutate weights -> reload invalidation + clean re-capture & parity.
        let ckpt_dir = tempfile::tempdir().expect("tempdir");
        let _ = full_g
            .save_state(ckpt_dir.path(), 1, 7, 1234)
            .expect("full save_state");
        // Advance `full_g` by one aggressive step so `load_state` must truly roll back weights,
        // optimizer moments, and step counter back to step 7 (matching `full_e`).
        let _ = full_g
            .train_step_sft_batch(&[&big_ex], 1.0, 2.5e-2, false)
            .expect("full mutate before reload");
        let inv_before_reload = full_g.step_graph_stats().invalidations;
        let _ = full_g.load_state(ckpt_dir.path()).expect("full load_state");
        assert_eq!(full_g.step(), full_e.step());

        if dev.supports_whole_step_graph() {
            let st_reload = full_g.step_graph_stats();
            assert!(
                st_reload.invalidations > inv_before_reload,
                "[{label}] Full-FT load_state must invalidate cached graphs"
            );
            assert_eq!(st_reload.cached_graphs, 0);
            assert_eq!(st_reload.state, TrainStepGraphState::Invalidated);
        }

        // Two post-reload steps re-warm, re-capture, and stay numerically aligned with eager.
        let reload_refs: Vec<&CausalExample> = step_batches[0].iter().collect();
        for (idx, &lr) in [1.0e-3_f32, 7.5e-4].iter().enumerate() {
            let og_r = full_g
                .train_step_sft_batch(&reload_refs, 1.0, lr, true)
                .expect("full post-reload graph step");
            let oe_r = full_e
                .train_step_sft_batch(&reload_refs, 1.0, lr, true)
                .expect("full post-reload eager step");
            for (a, b) in og_r.example_stats.iter().zip(&oe_r.example_stats) {
                assert!(
                    (a.mean_nll - b.mean_nll).abs() < 5e-3,
                    "[{label}] Full-FT post-reload step {idx} NLL mismatch: {} vs {}",
                    a.mean_nll,
                    b.mean_nll
                );
            }
            if dev.supports_whole_step_graph() && idx == 1 {
                assert!(
                    og_r.graph_replayed,
                    "[{label}] Full-FT 2nd post-reload step must re-capture & replay"
                );
                assert_eq!(og_r.graph_stats.state, TrainStepGraphState::Captured);
            }
        }

        // 4. Dynamic disable cleanly destroys all resident graphs with zero leaks.
        full_g.set_cuda_graph_enabled(false);
        let st_off = full_g.step_graph_stats();
        assert!(!st_off.enabled);
        assert_eq!(st_off.cached_graphs, 0);
        assert_eq!(st_off.state, TrainStepGraphState::Fallback);
    }
}

// ===========================================================================
// Pillar 2: Varlen Packing Zero Cross-Doc Leakage + Step Telemetry
// ===========================================================================

fn verify_varlen_zero_cross_doc_leakage_and_telemetry<B: TrainBackend>(dev: Arc<B>, label: &str) {
    let cfg = synthetic_lm_cfg(2, 4, 2, 16, 48);
    let model = Arc::new(build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 303));

    // Doc 1 has supervised targets; Doc 2 has ALL targets masked to CCE_IGNORE_INDEX so ONLY
    // Doc 1 contributes loss/gradients. If attention leaks across document boundaries, mutating
    // Doc 2's tokens will perturb Doc 1's logprobs and gradients!
    let doc1 = make_causal_example(24, 48, 501, 4);
    let mut doc2_a = make_causal_example(28, 48, 601, 28);
    doc2_a.targets.fill(CCE_IGNORE_INDEX);
    let mut doc2_b = make_causal_example(28, 48, 707, 28);
    doc2_b.targets.fill(CCE_IGNORE_INDEX);
    assert_ne!(
        doc2_a.input_ids, doc2_b.input_ids,
        "doc2 variants must have distinct tokens"
    );

    let pack_cfg = VarlenPackConfig {
        pack_tokens: 64,
        pad_token_id: 0,
        max_docs_per_pack: 0,
        pad_to_multiple: 64,
    };
    let sum_a = pack_varlen_sequences(&[doc1.clone(), doc2_a], pack_cfg).expect("pack a");
    let sum_b = pack_varlen_sequences(&[doc1, doc2_b], pack_cfg).expect("pack b");
    assert_eq!(sum_a.bins.len(), 1);
    assert_eq!(sum_b.bins.len(), 1);
    verify_zero_cross_doc_leakage(&sum_a.bins[0]).expect("leakage check a");
    verify_zero_cross_doc_leakage(&sum_b.bins[0]).expect("leakage check b");
    assert!(
        (sum_a.packing_efficiency - (52.0 / 64.0)).abs() < 1e-9,
        "unexpected packing efficiency: {}",
        sum_a.packing_efficiency
    );

    let mut tr_a = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            seed: 55,
            ..CausalLoraConfig::default()
        },
    )
    .expect("tr_a");
    let mut tr_b = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            seed: 55,
            ..CausalLoraConfig::default()
        },
    )
    .expect("tr_b");

    tr_a.zero_grad().expect("zg a");
    tr_b.zero_grad().expect("zg b");
    let st_a = tr_a
        .forward_backward_packed_bin(&sum_a.bins[0], 0.05)
        .expect("fb a");
    let st_b = tr_b
        .forward_backward_packed_bin(&sum_b.bins[0], 0.05)
        .expect("fb b");

    // Find the supervised document (doc1) in each packed bin (BFD orders longer doc2 first, doc1
    // second).
    let d1_a = st_a.iter().find(|s| s.supervised_tokens > 0).expect("d1_a");
    let d1_b = st_b.iter().find(|s| s.supervised_tokens > 0).expect("d1_b");
    let lp_diff = max_slice_diff(&d1_a.logprobs, &d1_b.logprobs);
    assert!(
        lp_diff == 0.0 || lp_diff < 1e-6,
        "[{label}] cross-doc attention leaked into doc1 logprobs: max_diff={lp_diff}"
    );
    let grads_a = tr_a.read_lora_grads().expect("grads a");
    let grads_b = tr_b.read_lora_grads().expect("grads b");
    let g_diff = max_grad_map_diff(&grads_a, &grads_b);
    assert!(
        g_diff == 0.0 || g_diff < 1e-6,
        "[{label}] cross-doc attention leaked into doc1 grads: max_diff={g_diff}"
    );

    // Verify real efficiency telemetry + backwards-compatible MetricRecord schema.
    let env = HardwareComputeEnvelope::from_backend(dev.as_ref());
    let tel = estimate_step_compute_telemetry(
        &cfg,
        &[24, 28],
        64,
        0.010,
        env,
        true,
        tr_a.trainable_param_count(),
        model.memory_bytes(),
        true,
    );
    assert!((tel.effective_token_ratio - 52.0 / 64.0).abs() < 1e-9);
    assert!(tel.estimated_mfu_pct >= 0.0 && tel.estimated_mfu_pct <= 100.0);
    assert!(tel.estimated_hbm_bw_pct >= 0.0 && tel.estimated_hbm_bw_pct <= 100.0);
    assert!(tel.achieved_tflops > 0.0 && tel.achieved_hbm_gbps > 0.0);

    // Schema compatibility: legacy JSONL record without P1 fields must deserialize cleanly.
    let legacy_json = r#"{"tsMs":1700000000000,"step":1,"epoch":1,"phase":"train","nll":1.23}"#;
    let parsed_legacy: MetricRecord = serde_json::from_str(legacy_json).expect("legacy parse");
    assert!(parsed_legacy.effective_token_ratio.is_none());
    assert!(parsed_legacy.cuda_graph_replays.is_none());

    let mut rec = MetricRecord::new(2, 1, "train");
    rec.effective_token_ratio = Some(tel.effective_token_ratio);
    rec.estimated_mfu_pct = Some(tel.estimated_mfu_pct);
    rec.estimated_hbm_bw_pct = Some(tel.estimated_hbm_bw_pct);
    rec.cuda_graph_captures = Some(1);
    rec.cuda_graph_replays = Some(4);
    let ser = serde_json::to_string(&rec).expect("serialize MetricRecord");
    assert!(ser.contains("\"effectiveTokenRatio\""));
    assert!(ser.contains("\"estimatedMfuPct\""));
    assert!(ser.contains("\"estimatedHbmBwPct\""));
    assert!(ser.contains("\"cudaGraphCaptures\":1"));
    assert!(ser.contains("\"cudaGraphReplays\":4"));
}

// ===========================================================================
// Pillar 2b: FP8 Linear Gradient Parity vs BF16 + Automatic Fallback
// ===========================================================================

fn verify_fp8_linear_parity_and_fallback<B: PrimBackend + TrainBackend>(dev: Arc<B>, label: &str) {
    let device = Device::new(Arc::clone(&dev)).expect("Device::new");
    let m = 32_usize;
    let k = 64_usize;
    let n = 48_usize;

    let mk_data = |len: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut r = tensa_lm_train::SplitMix64::new(seed);
        (0..len)
            .map(|_| ((r.next_f64() * 2.0 - 1.0) as f32) * scale)
            .collect()
    };
    let x_vals = mk_data(m * k, 111, 0.8);
    let w_vals = mk_data(n * k, 222, 0.5);
    let b_vals = mk_data(n, 333, 0.2);
    let g_vals = mk_data(m * n, 444, 0.7);

    let fp8_state = Fp8LinearState::new(
        Arc::clone(&dev),
        Fp8LinearConfig {
            history_len: 8,
            margin: 0,
            max_nan_strikes: 2,
            fast_accum: true,
        },
    )
    .expect("Fp8LinearState");

    let expect_hw = fp8_state.is_hardware_fp8_supported();
    assert_eq!(
        fp8_state.execution_path(),
        if expect_hw {
            Fp8ExecutionPath::HardwareTensorCore
        } else {
            Fp8ExecutionPath::EmulatedDequant
        }
    );

    // Warm up delayed amax history (2 steps) so per-tensor E4M3/E5M2 scales converge.
    let mut fp8_y = Vec::new();
    let mut fp8_dx = Vec::new();
    let mut fp8_dw = Vec::new();
    let mut fp8_db = Vec::new();
    for _ in 0..3 {
        let x = Variable::new(
            Tensor::from_slice_f32(&device, &x_vals, [m, k])
                .expect("x")
                .to_dtype(DType::BF16)
                .expect("x bf16"),
            true,
        );
        let w = Variable::new(
            Tensor::from_slice_f32(&device, &w_vals, [n, k])
                .expect("w")
                .to_dtype(DType::BF16)
                .expect("w bf16"),
            true,
        );
        let b = Variable::new(
            Tensor::from_slice_f32(&device, &b_vals, [n])
                .expect("b")
                .to_dtype(DType::BF16)
                .expect("b bf16"),
            true,
        );
        let g = Variable::constant(
            Tensor::from_slice_f32(&device, &g_vals, [m, n])
                .expect("g")
                .to_dtype(DType::BF16)
                .expect("g bf16"),
        );

        let y = linear_fp8(&x, &w, Some(&b), &fp8_state).expect("linear_fp8");
        let loss = y.mul(&g).expect("mul").sum_all().expect("sum");
        loss.backward().expect("fp8 bwd");

        fp8_y = y.data().to_vec_f32().expect("y host");
        fp8_dx = x.grad().expect("dx").to_vec_f32().expect("dx host");
        fp8_dw = w.grad().expect("dw").to_vec_f32().expect("dw host");
        fp8_db = b.grad().expect("db").to_vec_f32().expect("db host");
    }

    // BF16 reference forward + backward.
    let x_ref = Variable::new(
        Tensor::from_slice_f32(&device, &x_vals, [m, k])
            .expect("xr")
            .to_dtype(DType::BF16)
            .expect("xr bf16"),
        true,
    );
    let w_ref = Variable::new(
        Tensor::from_slice_f32(&device, &w_vals, [n, k])
            .expect("wr")
            .to_dtype(DType::BF16)
            .expect("wr bf16"),
        true,
    );
    let b_ref = Variable::new(
        Tensor::from_slice_f32(&device, &b_vals, [n])
            .expect("br")
            .to_dtype(DType::BF16)
            .expect("br bf16"),
        true,
    );
    let g_ref = Variable::constant(
        Tensor::from_slice_f32(&device, &g_vals, [m, n])
            .expect("gr")
            .to_dtype(DType::BF16)
            .expect("gr bf16"),
    );
    let y_ref = x_ref.linear(&w_ref, Some(&b_ref)).expect("bf16 linear");
    let loss_ref = y_ref.mul(&g_ref).expect("mul").sum_all().expect("sum");
    loss_ref.backward().expect("bf16 bwd");

    let ref_y = y_ref.data().to_vec_f32().expect("ref y");
    let ref_dx = x_ref.grad().expect("ref dx").to_vec_f32().expect("ref dx");
    let ref_dw = w_ref.grad().expect("ref dw").to_vec_f32().expect("ref dw");
    let ref_db = b_ref.grad().expect("ref db").to_vec_f32().expect("ref db");

    assert!(
        cosine_sim_f32(&fp8_y, &ref_y) > 0.995,
        "[{label}] FP8 forward Y cosine sim too low: {}",
        cosine_sim_f32(&fp8_y, &ref_y)
    );
    assert!(
        cosine_sim_f32(&fp8_dx, &ref_dx) > 0.990,
        "[{label}] FP8 backward dX cosine sim too low: {}",
        cosine_sim_f32(&fp8_dx, &ref_dx)
    );
    assert!(
        cosine_sim_f32(&fp8_dw, &ref_dw) > 0.990,
        "[{label}] FP8 backward dW cosine sim too low: {}",
        cosine_sim_f32(&fp8_dw, &ref_dw)
    );
    assert!(
        cosine_sim_f32(&fp8_db, &ref_db) > 0.999,
        "[{label}] FP8 backward db cosine sim too low: {}",
        cosine_sim_f32(&fp8_db, &ref_db)
    );

    let st = fp8_state.stats();
    if expect_hw {
        assert!(
            st.hw_fp8_gemms >= 3,
            "[{label}] expected native sm_89+ hardware FP8 GEMMs, got {st:?}"
        );
    } else {
        assert!(
            st.emulated_fp8_gemms >= 3,
            "[{label}] expected emulated FP8 fallback GEMMs, got {st:?}"
        );
    }

    // Circuit breaker test: 2 NaN strikes must trip automatic BF16 fallback cleanly.
    let mut nan_x = x_vals.clone();
    nan_x[0] = f32::NAN;
    for _ in 0..2 {
        let xn = Variable::constant(Tensor::from_slice_f32(&device, &nan_x, [m, k]).expect("xn"));
        let wn = Variable::constant(Tensor::from_slice_f32(&device, &w_vals, [n, k]).expect("wn"));
        let _ = linear_fp8(&xn, &wn, None, &fp8_state).expect("nan step");
    }
    let (sx, _, _) = fp8_state.sync_circuit_breaker().expect("sync cb");
    assert!(sx.fallen_back_to_bf16);
    assert!(fp8_state.is_fallen_back_to_bf16());
    assert_eq!(
        fp8_state.execution_path(),
        Fp8ExecutionPath::Bf16CircuitBreaker
    );

    // Subsequent clean call must run on BF16 fallback with exact BF16 parity.
    let x_post = Variable::constant(
        Tensor::from_slice_f32(&device, &x_vals, [m, k])
            .expect("xp")
            .to_dtype(DType::BF16)
            .expect("xp bf16"),
    );
    let w_post = Variable::constant(
        Tensor::from_slice_f32(&device, &w_vals, [n, k])
            .expect("wp")
            .to_dtype(DType::BF16)
            .expect("wp bf16"),
    );
    let b_post = Variable::constant(
        Tensor::from_slice_f32(&device, &b_vals, [n])
            .expect("bp")
            .to_dtype(DType::BF16)
            .expect("bp bf16"),
    );
    let y_fb = linear_fp8(&x_post, &w_post, Some(&b_post), &fp8_state)
        .expect("bf16 fallback")
        .data()
        .to_vec_f32()
        .expect("y_fb");
    assert!(max_slice_diff(&y_fb, &ref_y) < 1e-4);
    assert!(fp8_state.stats().bf16_fallback_calls >= 1);
}

// ===========================================================================
// Pillar 3: Single-Process Shared-Weight Rollout <-> Train Bridge E2E
// ===========================================================================

fn verify_shared_base_model_bridge<B: TrainBackend + PagedInferBackend>(dev: Arc<B>, label: &str) {
    let cfg = synthetic_lm_cfg(2, 4, 2, 16, 48);
    let model = Arc::new(build_synthetic_lm(Arc::clone(&dev), cfg.clone(), 808));
    let other_model = Arc::new(build_synthetic_lm(Arc::clone(&dev), cfg, 909));

    let lora_cfg = CausalLoraConfig {
        rank: 4,
        alpha: 16.0,
        lora_plus_b_lr_ratio: 4.0,
        seed: 42,
        ..CausalLoraConfig::default()
    };
    let batch_cfg = ContinuousBatchConfig {
        max_num_seqs: 4,
        max_num_batched_tokens: 128,
        max_model_len: 128,
        enable_prefix_cache: true,
        enable_cuda_graph_buckets: false,
        explicit_num_blocks: Some(32),
        ..ContinuousBatchConfig::default()
    };

    // Guard check: constructing from two distinct base models MUST be rejected.
    {
        let tr = CausalLoraTrainer::new(Arc::clone(&model), lora_cfg.clone()).expect("tr");
        let ro = ContinuousBatchEngine::new(other_model, batch_cfg.clone()).expect("ro");
        assert!(
            SharedBaseModelBridge::from_parts(tr, ro).is_err(),
            "[{label}] bridge must reject unshared base models"
        );
    }

    {
        let bridge_train =
            SharedBaseModelBridge::new(Arc::clone(&model), lora_cfg, batch_cfg.clone())
                .expect("bridge new");
        // (a) Base weight GPU/CPU buffer identity is shared 1:1 with zero duplication.
        assert!(bridge_train.shares_base_model_identity());
        let rep0 = bridge_train.memory_report();
        assert!(rep0.base_model_bytes > 0);
        assert_eq!(rep0.vram_saved_bytes, rep0.base_model_bytes);
        assert_eq!(
            rep0.standalone_unshared_bytes,
            rep0.shared_total_bytes + rep0.base_model_bytes
        );
        // Local `model` + trainer's Arc + rollout's Arc == 3.
        assert_eq!(rep0.base_model_arc_strong_count, 3);
        assert_eq!(rep0.adapter_revision, 0);
        assert_eq!(rep0.synced_revision, None);

        // Enter RolloutPhase (rev 0 -> syncs zero-copy LoRA buffers and seeds KV pool).
        let mut bridge_rollout = bridge_train.into_rollout().expect("into_rollout rev0");
        assert!(bridge_rollout.shares_base_model_identity());
        assert!(
            bridge_rollout.shares_lora_buffer_identity(),
            "[{label}] LoRA A/B buffers must share exact Arc::ptr_eq identity"
        );
        assert_eq!(bridge_rollout.synced_revision(), Some(0));
        assert_eq!(bridge_rollout.kv_invalidations(), 1);

        // 40-token prompt (> 2 * PAGED_KV_BLOCK_SIZE = 32) populates RadixPrefixCache cold blocks.
        let prompt: Vec<u32> = (0..40).map(|i| 4 + (i % 35) as u32).collect();
        let greedy = SamplingParams {
            max_new_tokens: 4,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            stop_token_ids: vec![2],
        };
        let _r1 = bridge_rollout
            .run_rollouts(vec![BatchRequest {
                prompt_ids: prompt.clone(),
                params: greedy.clone(),
                seed: 1,
            }])
            .expect("rollout 1");
        assert!(
            bridge_rollout
                .rollout()
                .kv_cache()
                .stats()
                .cached_cold_blocks
                >= 2,
            "[{label}] expected >= 2 cached prefix blocks after 40-token rollout"
        );
        let r2 = bridge_rollout
            .run_rollouts(vec![BatchRequest {
                prompt_ids: prompt.clone(),
                params: greedy.clone(),
                seed: 1,
            }])
            .expect("rollout 2");
        assert!(
            r2[0].cached_prompt_tokens >= 32,
            "[{label}] second rollout must hit warm RadixPrefixCache"
        );

        let logits_rev0 = bridge_rollout
            .eval_next_token_logits(&prompt)
            .expect("logits rev0");

        // Transition guard: cannot enter TrainPhase while a request is pending.
        let pending_id = bridge_rollout
            .rollout_mut()
            .submit(BatchRequest {
                prompt_ids: prompt.clone(),
                params: greedy.clone(),
                seed: 2,
            })
            .expect("submit");
        assert!(bridge_rollout.rollout().has_pending());
        assert!(bridge_rollout.rollout_mut().cancel(pending_id));

        // Transition to TrainPhase and update LoRA weights deterministically!
        let mut bridge_train = bridge_rollout.into_train().expect("into_train");
        let mut train_targets = vec![CCE_IGNORE_INDEX; prompt.len()];
        for t in train_targets.iter_mut().skip(16) {
            *t = 7; // Strongly push logit for token 7!
        }
        let ex = CausalExample {
            input_ids: prompt.clone(),
            targets: train_targets,
        };
        let inv = 1.0_f32 / (ex.supervised_tokens().max(1) as f32);
        for _ in 0..3 {
            let _ = bridge_train
                .trainer_mut()
                .train_step_sft_batch(&[&ex], inv, 5e-2, true)
                .expect("train step");
        }
        assert_eq!(bridge_train.adapter_revision(), 3);

        // Transition back to RolloutPhase -> MUST auto-invalidate stale KV blocks & reflect new
        // LoRA!
        let mut bridge_rollout = bridge_train.into_rollout().expect("into_rollout rev3");
        assert_eq!(bridge_rollout.synced_revision(), Some(3));
        assert_eq!(bridge_rollout.kv_invalidations(), 2);
        assert!(bridge_rollout.shares_lora_buffer_identity());

        let kv_after_inval = bridge_rollout.rollout().kv_cache().stats();
        assert_eq!(
            kv_after_inval.cached_cold_blocks, 0,
            "[{label}] stale cold KV blocks leaked across LoRA revision bump!"
        );
        assert_eq!(kv_after_inval.active_blocks, 0);
        assert_eq!(kv_after_inval.free_blocks, kv_after_inval.total_blocks);

        // (b) Rollout logits MUST change deterministically after TrainPhase update!
        let logits_rev3 = bridge_rollout
            .eval_next_token_logits(&prompt)
            .expect("logits rev3");
        let delta = max_slice_diff(&logits_rev0, &logits_rev3);
        assert!(
            delta > 1e-2,
            "[{label}] LoRA update did not propagate into RolloutPhase logits (max_diff={delta})"
        );

        // Verify ZERO stale KV leakage by comparing against a brand-new cold engine with the exact
        // same synced overlay!
        let mut cold_engine =
            ContinuousBatchEngine::new(Arc::clone(&model), batch_cfg).expect("cold engine");
        let overlay = bridge_rollout
            .rollout()
            .lora_overlay()
            .cloned()
            .expect("overlay");
        cold_engine
            .sync_lora_overlay(Some(overlay))
            .expect("sync cold");
        let logits_cold = cold_engine
            .eval_next_token_logits(&prompt)
            .expect("cold logits");
        let stale_diff = max_slice_diff(&logits_rev3, &logits_cold);
        assert!(
            stale_diff < 1e-4,
            "[{label}] shared bridge logits diverged from cold engine (max_diff={stale_diff})"
        );

        // Run a post-update rollout: must have 0 cached_prompt_tokens (old prefix was
        // invalidated!).
        let r_post = bridge_rollout
            .run_rollouts(vec![BatchRequest {
                prompt_ids: prompt,
                params: greedy,
                seed: 1,
            }])
            .expect("post-update rollout");
        assert_eq!(
            r_post[0].cached_prompt_tokens, 0,
            "[{label}] stale prefix hit occurred after LoRA revision bump!"
        );
        bridge_rollout
            .rollout()
            .kv_cache()
            .assert_invariants()
            .expect("final kv invariants");
    }

    // After bridge drops, only our local `model` Arc remains (zero leaked handles).
    assert_eq!(
        Arc::strong_count(&model),
        1,
        "[{label}] base model Arc leaked after bridge drop"
    );
}

// ===========================================================================
// Backend Entry Points (CPU + Apple Metal + NVIDIA CUDA)
// ===========================================================================

#[test]
fn test_train_p1_full_step_graph_and_invalidation_cpu() {
    verify_full_step_graph_equivalence_and_invalidation(Arc::new(CpuContext::new()), "cpu");
}

#[test]
fn test_train_p1_full_trainer_step_graph_and_invalidation_cpu() {
    verify_full_trainer_step_graph_and_invalidation(Arc::new(CpuContext::new()), "cpu");
}

#[test]
fn test_train_p1_varlen_zero_leakage_and_telemetry_cpu() {
    verify_varlen_zero_cross_doc_leakage_and_telemetry(Arc::new(CpuContext::new()), "cpu");
}

#[test]
fn test_train_p1_fp8_linear_parity_and_fallback_cpu() {
    verify_fp8_linear_parity_and_fallback(Arc::new(CpuContext::new()), "cpu");
}

#[test]
fn test_train_p1_shared_weight_bridge_cpu() {
    verify_shared_base_model_bridge(Arc::new(CpuContext::new()), "cpu");
}

#[cfg(target_os = "macos")]
#[test]
fn test_train_p1_full_step_graph_and_invalidation_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_full_step_graph_equivalence_and_invalidation(metal, "metal");
}

#[cfg(target_os = "macos")]
#[test]
fn test_train_p1_full_trainer_step_graph_and_invalidation_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_full_trainer_step_graph_and_invalidation(metal, "metal");
}

#[cfg(target_os = "macos")]
#[test]
fn test_train_p1_varlen_zero_leakage_and_telemetry_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_varlen_zero_cross_doc_leakage_and_telemetry(metal, "metal");
}

#[cfg(target_os = "macos")]
#[test]
fn test_train_p1_fp8_linear_parity_and_fallback_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_fp8_linear_parity_and_fallback(metal, "metal");
}

#[cfg(target_os = "macos")]
#[test]
fn test_train_p1_shared_weight_bridge_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_shared_base_model_bridge(metal, "metal");
}

#[cfg(feature = "cuda")]
fn try_cuda_context() -> Option<Arc<tensa_cuda::CudaContext>> {
    tensa_cuda::CudaContext::with_ordinal(0).ok().map(Arc::new)
}

#[cfg(feature = "cuda")]
#[test]
fn test_train_p1_full_step_graph_and_invalidation_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_full_step_graph_equivalence_and_invalidation(cuda, "cuda");
}

#[cfg(feature = "cuda")]
#[test]
fn test_train_p1_full_trainer_step_graph_and_invalidation_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_full_trainer_step_graph_and_invalidation(cuda, "cuda");
}

#[cfg(feature = "cuda")]
#[test]
fn test_train_p1_varlen_zero_leakage_and_telemetry_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_varlen_zero_cross_doc_leakage_and_telemetry(cuda, "cuda");
}

#[cfg(feature = "cuda")]
#[test]
fn test_train_p1_fp8_linear_parity_and_fallback_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_fp8_linear_parity_and_fallback(cuda, "cuda");
}

#[cfg(feature = "cuda")]
#[test]
fn test_train_p1_shared_weight_bridge_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_shared_base_model_bridge(cuda, "cuda");
}
