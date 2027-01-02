//! Domain D28 Orthogonal E2E Matrix Suite for `tensa-lm-train` (`clade:VP-50`).
//!
//! Strictly deterministic, zero-network, `#![forbid(unsafe_code)]` tests covering:
//! - Declarative YAML/JSON `TrainRecipeConfig` serde, defaults, `deny_unknown_fields`, mode &
//!   hyperparameter validation matrix
//! - `SweepGrid` 4-axis Cartesian expansion, cap enforcement, invalid-axis rejection &
//!   `SweepReport` ranking/leaderboard formatting
//! - `RlCollapseMonitor` KL spike, entropy collapse, length saturation streak & DPO negative margin
//!   streak triggers, non-finite guards, and reset semantics
//! - `JudgeVerdict` exhaustive 3x3 `aggregate_judge_verdict` matrix, `parse_judge_response` JSON /
//!   markdown / plaintext / malformed fallbacks, `build_judge_prompt`, `summarize_judge_outcomes`,
//!   and `EvalSuiteReport` table & deduplicated failure export
//! - `ModelCardSpec` YAML frontmatter & metrics rendering, `MetricsWriter` JSONL append/flush &
//!   atomic snapshot/restore
//! - `SplitMix64` determinism, state persistence, uniform moment statistics, and shuffle bijection
//! - `SftJobConfig` cooperative `AtomicBool` pre-cancellation & mid-epoch cancellation + clean
//!   artifact export
//! - `DoraLinearLayer` zero-B exact base identity, analytical merged-weight equivalence, and frozen
//!   base weight verification
//! - Alignment (`KTO`, `PPO`, `Distillation`, `SimPO`, `ORPO`, `Bradley-Terry`) and RL advantage
//!   boundary inputs & numerical stability.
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
    collections::{BTreeMap, HashSet},
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use half::bf16;
use tensa_autograd::Variable;
use tensa_core::Backend;
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    AdvantageMode, BaseQuantMode, BeforeAfterSample, CausalDecoderLayer, CausalExample,
    CausalLmConfig, CausalLmFamily, CausalLmModel, ChatTemplate, DistillationConfig,
    DoraLinearLayer, EvalCandidateSummary, EvalRegressionItem, EvalSampleOutcome, EvalSuiteReport,
    JudgeChoice, JudgePairOutcome, JudgeSummary, JudgeVerdict, LinearWeight, MAX_SWEEP_TRIALS,
    MetricRecord, MetricsWriter, ModelCardSpec, RlCollapseMonitor, SftJobConfig, SplitMix64,
    SweepGrid, SweepReport, SweepTrialOutcome, TrainJobEvent, TrainRecipeConfig,
    aggregate_judge_verdict, bradley_terry_reward_loss, build_judge_prompt, compute_advantages,
    compute_grpo_token_coeffs, distillation_loss, kto_loss, orpo_loss, parse_judge_response,
    ppo_actor_critic_loss, run_sft_job, simpo_loss, summarize_judge_outcomes, write_model_card,
};
use tensa_nn::Module;
use tensa_ops::TrainBackend;
use tensa_optim::{AdamW, Optimizer, ParamGroup};
use tensa_tensor::{Device, Tensor};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};

// ================================================================================================
// Shared Helpers
// ================================================================================================

fn cpu_device(seed: u64) -> Device<CpuContext> {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    dev.manual_seed(seed);
    dev
}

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
    dev.device_buffer_from_slice(&data).unwrap()
}

fn make_wordlevel_tokenizer(vocab_size: usize) -> Tokenizer {
    let vocab = (0..vocab_size)
        .map(|i| (format!("tok{i}"), i as u32))
        .collect();
    let wl = WordLevel::builder()
        .vocab(vocab)
        .unk_token("tok0".to_owned())
        .build()
        .unwrap();
    let mut tok = Tokenizer::new(wl);
    tok.with_pre_tokenizer(Some(Whitespace));
    tok
}

fn build_tiny_bf16_lm(dev: Arc<CpuContext>, seed: u64) -> CausalLmModel<CpuContext> {
    let cfg = CausalLmConfig {
        model_type: "llama".to_owned(),
        family: CausalLmFamily::Llama,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 16,
        vocab_size: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        max_position_embeddings: 128,
        tie_word_embeddings: true,
        attention_bias: false,
        has_qk_norm: false,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };
    let ops = dev.load_train_ops().unwrap();
    let dummy_bias = dev.device_buffer_from_slice(&[bf16::ZERO; 4]).unwrap();
    let mut rng = SplitMix64::new(seed);
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let quant = BaseQuantMode::Bf16;
    let _ = quant;

    let embed_tokens = bf16_buf(dev.as_ref(), &rvec(&mut rng, cfg.vocab_size * d, 0.2));
    let final_norm = bf16_buf(dev.as_ref(), &rnorm(&mut rng, d));
    let layer = CausalDecoderLayer {
        input_layernorm: bf16_buf(dev.as_ref(), &rnorm(&mut rng, d)),
        q_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &rvec(&mut rng, q_dim * d, 0.15))),
        q_bias: None,
        q_norm: None,
        k_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &rvec(&mut rng, kv_dim * d, 0.15))),
        k_bias: None,
        k_norm: None,
        v_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &rvec(&mut rng, kv_dim * d, 0.15))),
        v_bias: None,
        o_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &rvec(&mut rng, d * q_dim, 0.15))),
        post_attention_subnorm: None,
        post_attention_layernorm: bf16_buf(dev.as_ref(), &rnorm(&mut rng, d)),
        gate_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &rvec(&mut rng, inter * d, 0.15))),
        up_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &rvec(&mut rng, inter * d, 0.15))),
        down_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &rvec(&mut rng, d * inter, 0.15))),
        post_feedforward_layernorm: None,
    };

    CausalLmModel {
        dev,
        ops,
        is_cuda: false,
        dummy_bias,
        config: cfg,
        tokenizer: make_wordlevel_tokenizer(32),
        chat_template: ChatTemplate::fallback_chatml(),
        source_dir: None,
        embed_tokens,
        layers: vec![layer],
        final_norm,
        lm_head: None,
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

// ================================================================================================
// 1. YAML/JSON TrainRecipeConfig Serde, Defaults, Validation & SweepGrid Matrix (Tests 1-10)
// ================================================================================================

#[test]
fn t01_recipe_config_default_invariants() {
    let cfg = TrainRecipeConfig::default();
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.mode, "auto");
    assert_eq!(cfg.model.as_deref(), Some("qwen3-1.7b"));
    assert_eq!(cfg.data, "train.jsonl");
    assert!(cfg.eval_data.is_none());
    assert!(cfg.system.is_none());
    assert_eq!(cfg.out, PathBuf::from("./peft_out"));
    assert_eq!(cfg.quant, "q4");
    assert_eq!(cfg.group_size, 64);
    assert_eq!(cfg.rank, 16);
    assert!(cfg.alpha.is_none());
    assert!((cfg.lora_plus - 4.0).abs() < 1e-6);
    assert_eq!(cfg.targets, "all");
    assert_eq!(cfg.neftune_alpha, 0.0);
    assert!(cfg.optim_8bit);
    assert_eq!(cfg.epochs, 3);
    assert_eq!(cfg.batch, 4);
    assert_eq!(cfg.micro_batch, 4);
    assert_eq!(cfg.pack_tokens, 2048);
    assert_eq!(cfg.max_seq_len, 512);
    assert!((cfg.lr - 3e-4).abs() < 1e-8);
    assert!((cfg.weight_decay - 0.01).abs() < 1e-8);
    assert_eq!(cfg.early_stop_patience, 2);
    assert_eq!(cfg.eval_every_steps, 0);
    assert_eq!(cfg.save_every_steps, 0);
    assert_eq!(cfg.algo, "rloo");
    assert_eq!(cfg.group_size_rl, 4);
    assert_eq!(cfg.max_new_tokens, 64);
    assert!((cfg.kl_coef - 0.04).abs() < 1e-6);
    assert_eq!(cfg.slots, 16);
    assert!(cfg.private);
    assert_eq!(cfg.seed, 42);
    assert!(cfg.sweep.is_none());
}

#[test]
fn t02_recipe_config_valid_modes_yaml_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let modes = [
        "auto",
        "sft",
        "dpo",
        "grpo",
        "cartridge",
        "  SFT  ",
        "DPO",
        "GrPo",
    ];
    for (idx, mode) in modes.iter().enumerate() {
        let p = dir.path().join(format!("mode_{idx}.yaml"));
        fs::write(&p, format!("mode: \"{mode}\"\ndata: corpus.jsonl\n")).unwrap();
        let parsed = TrainRecipeConfig::from_file(&p).unwrap();
        assert_eq!(parsed.mode, *mode);
        assert_eq!(parsed.data, "corpus.jsonl");
        // Unspecified keys inherit defaults
        assert_eq!(parsed.rank, 16);
        assert_eq!(parsed.epochs, 3);
    }
}

#[test]
fn t03_recipe_config_rejects_unsupported_and_non_recipe_modes() {
    let dir = tempfile::tempdir().unwrap();
    // Modes outside `auto | sft | dpo | grpo | cartridge` must fail closed.
    let rejected_modes = [
        "lora", "dora", "qlora", "simpo", "orpo", "kto", "rloo", "ppo", "distill", "moe", "",
        "   ", "unknown",
    ];
    for (idx, bad_mode) in rejected_modes.iter().enumerate() {
        let p = dir.path().join(format!("bad_{idx}.yaml"));
        fs::write(&p, format!("mode: \"{bad_mode}\"\ndata: train.jsonl\n")).unwrap();
        assert!(
            TrainRecipeConfig::from_file(&p).is_err(),
            "mode '{bad_mode}' must be rejected by TrainRecipeConfig::validate"
        );
    }
}

#[test]
fn t04_recipe_config_json_roundtrip_and_quant_algo_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let combos = [
        ("sft", "q4", 32_u32, "rloo", 5.0_f32),
        ("dpo", "q8", 64_u32, "grpo", 0.0_f32),
        ("grpo", "bf16", 128_u32, "dr_grpo", 2.5_f32),
    ];
    for (idx, &(mode, quant, gs, algo, nef)) in combos.iter().enumerate() {
        let cfg = TrainRecipeConfig {
            mode: mode.to_owned(),
            model: Some("Qwen/Qwen3-0.6B".to_owned()),
            data: format!("data_{idx}.jsonl"),
            eval_data: Some("eval.jsonl".to_owned()),
            system: Some("Be brief.".to_owned()),
            out: PathBuf::from(format!("./out_{idx}")),
            quant: quant.to_owned(),
            group_size: gs,
            rank: 8,
            alpha: Some(24.0),
            lora_plus: 2.0,
            targets: "attn".to_owned(),
            neftune_alpha: nef,
            optim_8bit: false,
            epochs: 2,
            batch: 8,
            micro_batch: 2,
            pack_tokens: 1024,
            max_seq_len: 256,
            lr: 1.5e-4,
            weight_decay: 0.05,
            early_stop_patience: 1,
            eval_every_steps: 10,
            save_every_steps: 20,
            max_examples: Some(100),
            beta: 0.25,
            algo: algo.to_owned(),
            group_size_rl: 8,
            max_new_tokens: 32,
            kl_coef: 0.08,
            reward: Some("exact".to_owned()),
            slots: 32,
            push_to_hub: Some("org/model".to_owned()),
            private: false,
            seed: 99,
            init_adapter: Some(PathBuf::from("./init")),
            checkpoint_dir: Some(PathBuf::from("./ckpt")),
            resume: Some(PathBuf::from("./resume")),
            sweep: None,
            precision: None,
            fp8: false,
            fp8_config: None,
        };
        // Note: workspace `config` crate enables YAML (JSON superset) but not `.json` extension.
        let p = dir.path().join(format!("recipe_{idx}.yaml"));
        fs::write(&p, serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
        let loaded = TrainRecipeConfig::from_file(&p).unwrap();
        assert_eq!(loaded.mode, mode);
        assert_eq!(loaded.quant, quant);
        assert_eq!(loaded.group_size, gs);
        assert_eq!(loaded.algo, algo);
        assert!((loaded.neftune_alpha - nef).abs() < 1e-6);
        assert_eq!(loaded.alpha, Some(24.0));
        assert_eq!(loaded.system.as_deref(), Some("Be brief."));
        assert_eq!(loaded.init_adapter, Some(PathBuf::from("./init")));
        assert_eq!(loaded.checkpoint_dir, Some(PathBuf::from("./ckpt")));
        assert_eq!(loaded.resume, Some(PathBuf::from("./resume")));
        assert!(!loaded.private);
    }
}

#[test]
fn t05_recipe_config_deny_unknown_fields_in_root_and_sweep() {
    let dir = tempfile::tempdir().unwrap();

    let bad_root = dir.path().join("unknown_root.yaml");
    fs::write(
        &bad_root,
        "mode: sft\ndata: train.jsonl\nnon_existent_knob: 123\n",
    )
    .unwrap();
    assert!(
        TrainRecipeConfig::from_file(&bad_root).is_err(),
        "unknown top-level YAML field must fail closed"
    );

    let bad_sweep = dir.path().join("unknown_sweep.yaml");
    fs::write(
        &bad_sweep,
        "mode: sft\ndata: train.jsonl\nsweep:\n  rank: [8]\n  bogus_axis: [1, 2]\n",
    )
    .unwrap();
    assert!(
        TrainRecipeConfig::from_file(&bad_sweep).is_err(),
        "unknown sweep field must fail closed"
    );
}

#[test]
fn t06_recipe_config_validation_boundary_errors() {
    // Valid boundary extremes
    let min_ok = TrainRecipeConfig {
        rank: 1,
        epochs: 1,
        batch: 1,
        lr: 1e-7,
        ..TrainRecipeConfig::default()
    };
    assert!(min_ok.validate().is_ok());

    let max_rank_ok = TrainRecipeConfig {
        rank: 1024,
        ..TrainRecipeConfig::default()
    };
    assert!(max_rank_ok.validate().is_ok());

    // Invalid boundaries
    let cases: Vec<TrainRecipeConfig> = vec![
        TrainRecipeConfig {
            data: "   ".to_owned(),
            ..TrainRecipeConfig::default()
        },
        TrainRecipeConfig {
            epochs: 0,
            ..TrainRecipeConfig::default()
        },
        TrainRecipeConfig {
            batch: 0,
            ..TrainRecipeConfig::default()
        },
        TrainRecipeConfig {
            rank: 0,
            ..TrainRecipeConfig::default()
        },
        TrainRecipeConfig {
            rank: 1025,
            ..TrainRecipeConfig::default()
        },
        TrainRecipeConfig {
            lr: 0.0,
            ..TrainRecipeConfig::default()
        },
        TrainRecipeConfig {
            lr: -1e-4,
            ..TrainRecipeConfig::default()
        },
        TrainRecipeConfig {
            lr: f32::NAN,
            ..TrainRecipeConfig::default()
        },
        TrainRecipeConfig {
            lr: f32::INFINITY,
            ..TrainRecipeConfig::default()
        },
    ];
    for (i, c) in cases.iter().enumerate() {
        assert!(c.validate().is_err(), "boundary case {i} should fail");
    }
}

#[test]
fn t07_sweep_grid_cartesian_expansion_order_and_naming() {
    let cfg = TrainRecipeConfig {
        out: PathBuf::from("./exp_sweep"),
        alpha: None,
        sweep: Some(SweepGrid {
            rank: vec![8, 16],
            lr: vec![1e-4, 3e-4],
            epochs: vec![2, 4],
            lora_plus: vec![1.0, 4.0],
        }),
        ..TrainRecipeConfig::default()
    };
    let trials = cfg.expand_sweep_trials(32).unwrap();
    assert_eq!(trials.len(), 16);

    // Every trial name and output dir must be unique and include multi-axis suffixes
    let names: HashSet<&str> = trials.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names.len(), 16);
    assert_eq!(trials[0].index, 1);
    assert_eq!(trials[0].rank, 8);
    assert!((trials[0].alpha - 16.0).abs() < 1e-6);
    assert!((trials[0].lr - 1e-4).abs() < 1e-8);
    assert_eq!(trials[0].epochs, 2);
    assert!((trials[0].lora_plus - 1.0).abs() < 1e-6);
    assert!(trials[0].name.contains("_e2"));
    assert!(trials[0].name.contains("_lp1.0"));
    assert_eq!(
        trials[0].out_dir,
        PathBuf::from("./exp_sweep").join(&trials[0].name)
    );

    let last = &trials[15];
    assert_eq!(last.index, 16);
    assert_eq!(last.rank, 16);
    assert!((last.alpha - 32.0).abs() < 1e-6);
    assert!((last.lr - 3e-4).abs() < 1e-8);
    assert_eq!(last.epochs, 4);
    assert!((last.lora_plus - 4.0).abs() < 1e-6);

    // Explicit alpha override must apply to every trial regardless of rank
    let cfg_alpha = TrainRecipeConfig {
        alpha: Some(64.0),
        ..cfg
    };
    let trials_alpha = cfg_alpha.expand_sweep_trials(32).unwrap();
    assert!(trials_alpha.iter().all(|t| (t.alpha - 64.0).abs() < 1e-6));
}

#[test]
fn t08_sweep_grid_omitted_axes_fallback_and_max_cap_clamping() {
    // Omitted sweep expands to 1 trial using base scalars; max_trials=0 clamps to 1
    let base = TrainRecipeConfig {
        rank: 12,
        lr: 2e-4,
        epochs: 5,
        lora_plus: 3.0,
        sweep: None,
        ..TrainRecipeConfig::default()
    };
    let single = base.expand_sweep_trials(0).unwrap();
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].rank, 12);
    assert!((single[0].lr - 2e-4).abs() < 1e-8);
    assert_eq!(single[0].epochs, 5);
    assert!((single[0].lora_plus - 3.0).abs() < 1e-6);
    assert!(!single[0].name.contains("_e5"));
    assert!(!single[0].name.contains("_lp"));

    // Exact MAX_SWEEP_TRIALS (32) succeeds; 36 exceeds hard cap even when max_trials=999
    let exact_32 = TrainRecipeConfig {
        sweep: Some(SweepGrid {
            rank: vec![4, 8, 16, 32],
            lr: vec![1e-4, 2e-4, 3e-4, 4e-4],
            epochs: vec![1, 2],
            lora_plus: vec![],
        }),
        ..TrainRecipeConfig::default()
    };
    let t32 = exact_32.expand_sweep_trials(999).unwrap();
    assert_eq!(t32.len(), MAX_SWEEP_TRIALS);

    let over_32 = TrainRecipeConfig {
        sweep: Some(SweepGrid {
            rank: vec![4, 8, 16, 32],
            lr: vec![1e-4, 2e-4, 3e-4],
            epochs: vec![1, 2, 3],
            lora_plus: vec![],
        }),
        ..TrainRecipeConfig::default()
    };
    assert!(over_32.expand_sweep_trials(999).is_err());
}

#[test]
fn t09_sweep_grid_rejects_invalid_axis_values() {
    let bad_grids = [
        SweepGrid {
            rank: vec![0],
            ..SweepGrid::default()
        },
        SweepGrid {
            rank: vec![1025],
            ..SweepGrid::default()
        },
        SweepGrid {
            lr: vec![0.0],
            ..SweepGrid::default()
        },
        SweepGrid {
            lr: vec![-1e-4],
            ..SweepGrid::default()
        },
        SweepGrid {
            lr: vec![f32::NAN],
            ..SweepGrid::default()
        },
        SweepGrid {
            epochs: vec![0],
            ..SweepGrid::default()
        },
        SweepGrid {
            lora_plus: vec![0.0],
            ..SweepGrid::default()
        },
        SweepGrid {
            lora_plus: vec![f32::INFINITY],
            ..SweepGrid::default()
        },
    ];
    for (i, grid) in bad_grids.into_iter().enumerate() {
        let cfg = TrainRecipeConfig {
            sweep: Some(grid),
            ..TrainRecipeConfig::default()
        };
        assert!(
            cfg.expand_sweep_trials(16).is_err(),
            "invalid sweep grid {i} must be rejected"
        );
    }
}

#[test]
fn t10_sweep_report_ranking_tiebreak_and_leaderboard_format() {
    let mk = |idx: usize, name: &str, train: f64, val: Option<f64>| SweepTrialOutcome {
        index: idx,
        name: name.to_owned(),
        lr: 3e-4,
        rank: 16,
        epochs: 2,
        lora_plus: 4.0,
        out_dir: PathBuf::from(format!("./out/{name}")),
        initial_train_nll: 2.5,
        final_train_nll: train,
        best_val_nll: val,
        early_stopped: false,
        elapsed_secs: 4.2,
    };

    // Empty outcomes report
    let empty = SweepReport::from_outcomes("m".to_owned(), "d".to_owned(), Vec::new());
    assert!(empty.winner.is_none());
    assert!(empty.winner_out_dir.is_none());
    assert!(empty.format_leaderboard().contains("winner=none"));

    // Mixed val/no-val + exact tie broken by lower index
    let outcomes = vec![
        mk(3, "trial_03_tie_late", 0.90, Some(0.80)),
        mk(1, "trial_01_no_val", 0.85, None),
        mk(2, "trial_02_tie_early", 1.10, Some(0.80)),
    ];
    let rep = SweepReport::from_outcomes("qwen3".to_owned(), "data.jsonl".to_owned(), outcomes);
    assert_eq!(rep.winner.as_deref(), Some("trial_02_tie_early"));
    assert_eq!(
        rep.winner_out_dir,
        Some(PathBuf::from("./out/trial_02_tie_early"))
    );
    assert_eq!(rep.trials[0].index, 2);
    assert_eq!(rep.trials[1].index, 3);
    assert_eq!(rep.trials[2].index, 1);

    let lb = rep.format_leaderboard();
    assert!(lb.contains("* #1"));
    assert!(lb.contains("—"));
    assert!(lb.contains("0.8000"));
}

// ================================================================================================
// 2. RlCollapseMonitor Triggers, Streaks, Non-Finite Guards & Resets (Tests 11-15)
// ================================================================================================

#[test]
fn t11_rl_collapse_monitor_kl_positive_and_negative_spike_threshold() {
    let mut mon = RlCollapseMonitor::new(64);
    // Exact boundary kl == 0.5 does NOT trigger (strict >)
    assert!(mon.check_grpo(0.5, 0.5, 10.0).is_empty());
    assert!(mon.check_grpo(-0.5, 0.5, 10.0).is_empty());

    // Positive & negative spikes above threshold trigger
    let wp = mon.check_grpo(0.501, 0.5, 10.0);
    assert_eq!(wp.len(), 1);
    assert!(wp[0].contains("KL divergence spike"));

    let wn = mon.check_grpo(-0.75, 0.5, 10.0);
    assert_eq!(wn.len(), 1);
    assert!(wn[0].contains("KL divergence spike"));

    // Non-finite KL is ignored without panicking; custom threshold respected
    assert!(mon.check_grpo(f64::NAN, 0.5, 10.0).is_empty());
    assert!(mon.check_grpo(f64::INFINITY, 0.5, 10.0).is_empty());

    mon.kl_warn_threshold = 0.1;
    assert_eq!(mon.check_grpo(0.15, 0.5, 10.0).len(), 1);
}

#[test]
fn t12_rl_collapse_monitor_entropy_floor_and_recovery() {
    let mut mon = RlCollapseMonitor::new(64);
    // Exact floor 0.05 is healthy (strict <)
    assert!(mon.check_grpo(0.01, 0.05, 10.0).is_empty());
    // Below floor triggers
    let w = mon.check_grpo(0.01, 0.049, 10.0);
    assert_eq!(w.len(), 1);
    assert!(w[0].contains("entropy collapsed"));
    // Zero entropy triggers
    assert_eq!(mon.check_grpo(0.01, 0.0, 10.0).len(), 1);
    // Non-finite entropy ignored
    assert!(mon.check_grpo(0.01, f64::NAN, 10.0).is_empty());
    // Recovery step clears warning immediately
    assert!(mon.check_grpo(0.01, 0.25, 10.0).is_empty());
}

#[test]
fn t13_rl_collapse_monitor_length_saturation_streak_and_reset() {
    let mut mon = RlCollapseMonitor::new(100);
    // 95% threshold = 95.0
    assert!(mon.check_grpo(0.01, 0.5, 95.0).is_empty()); // streak 1
    assert!(mon.check_grpo(0.01, 0.5, 98.0).is_empty()); // streak 2
    let w3 = mon.check_grpo(0.01, 0.5, 100.0); // streak 3 -> warns
    assert_eq!(w3.len(), 1);
    assert!(w3[0].contains("for 3 steps"));
    let w4 = mon.check_grpo(0.01, 0.5, 96.0); // streak 4 -> warns
    assert_eq!(w4.len(), 1);
    assert!(w4[0].contains("for 4 steps"));

    // One healthy step (< 95.0) resets streak to 0
    assert!(mon.check_grpo(0.01, 0.5, 94.9).is_empty());
    assert!(mon.check_grpo(0.01, 0.5, 99.0).is_empty()); // streak 1
    assert!(mon.check_grpo(0.01, 0.5, 99.0).is_empty()); // streak 2
    assert_eq!(mon.check_grpo(0.01, 0.5, 99.0).len(), 1); // streak 3

    // max_new_tokens == 0 disables length saturation detector
    let mut disabled = RlCollapseMonitor::new(0);
    for _ in 0..5 {
        assert!(disabled.check_grpo(0.01, 0.5, 100.0).is_empty());
    }
}

#[test]
fn t14_rl_collapse_monitor_dpo_negative_margin_streak_and_reset() {
    let mut mon = RlCollapseMonitor::new(64);
    // Zero and positive margins never trigger
    assert!(mon.check_dpo(0.0).is_empty());
    assert!(mon.check_dpo(0.25).is_empty());

    // Two negative steps are silent; 3rd & 4th trigger
    assert!(mon.check_dpo(-0.01).is_empty());
    assert!(mon.check_dpo(-0.05).is_empty());
    let w3 = mon.check_dpo(-0.10);
    assert_eq!(w3.len(), 1);
    assert!(w3[0].contains("for 3 consecutive steps"));
    let w4 = mon.check_dpo(-0.20);
    assert_eq!(w4.len(), 1);
    assert!(w4[0].contains("for 4 consecutive steps"));

    // Zero resets streak cleanly
    assert!(mon.check_dpo(0.0).is_empty());
    assert!(mon.check_dpo(-0.1).is_empty());
    assert!(mon.check_dpo(-0.1).is_empty());
    // NaN also resets streak (does not spuriously emit warning)
    assert!(mon.check_dpo(f64::NAN).is_empty());
    assert!(mon.check_dpo(-0.1).is_empty());
}

#[test]
fn t15_rl_collapse_monitor_simultaneous_multi_failure_warnings() {
    let mut mon = RlCollapseMonitor::new(32);
    // Prime saturation streak to 2 with healthy KL/entropy
    assert!(mon.check_grpo(0.01, 0.5, 31.0).is_empty());
    assert!(mon.check_grpo(0.01, 0.5, 31.5).is_empty());

    // 3rd step triggers KL spike + entropy collapse + saturation all at once
    let warnings = mon.check_grpo(1.25, 0.002, 32.0);
    assert_eq!(warnings.len(), 3);
    assert!(warnings.iter().any(|w| w.contains("KL divergence spike")));
    assert!(warnings.iter().any(|w| w.contains("entropy collapsed")));
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("saturated --max-new-tokens"))
    );
}

// ================================================================================================
// 3. JudgeVerdict / parse_judge_response / build_judge_prompt / EvalSuiteReport (Tests 16-21)
// ================================================================================================

#[test]
fn t16_aggregate_judge_verdict_exhaustive_3x3_matrix() {
    // Exhaustive truth table for all 9 (forward_choice, swapped_choice) pairs
    let expected = [
        // Consistent outcomes
        (JudgeChoice::B, JudgeChoice::A, JudgeVerdict::Win, true),
        (JudgeChoice::A, JudgeChoice::B, JudgeVerdict::Loss, true),
        (JudgeChoice::Tie, JudgeChoice::Tie, JudgeVerdict::Tie, true),
        // Position-bias cancellations (always picked first or always picked second)
        (JudgeChoice::A, JudgeChoice::A, JudgeVerdict::Tie, false),
        (JudgeChoice::B, JudgeChoice::B, JudgeVerdict::Tie, false),
        // One-sided win/loss + tie
        (JudgeChoice::B, JudgeChoice::Tie, JudgeVerdict::Win, false),
        (JudgeChoice::Tie, JudgeChoice::A, JudgeVerdict::Win, false),
        (JudgeChoice::A, JudgeChoice::Tie, JudgeVerdict::Loss, false),
        (JudgeChoice::Tie, JudgeChoice::B, JudgeVerdict::Loss, false),
    ];
    for (fwd, swp, exp_v, exp_c) in expected {
        let (v, c) = aggregate_judge_verdict(fwd, swp);
        assert_eq!(
            (v, c),
            (exp_v, exp_c),
            "mismatch for forward={fwd:?}, swapped={swp:?}"
        );
    }
}

#[test]
fn t17_parse_judge_response_json_variants_and_aliases() {
    let (c1, r1) = parse_judge_response(r#"{"winner": "A", "reason": "More accurate."}"#);
    assert_eq!(c1, JudgeChoice::A);
    assert_eq!(r1, "More accurate.");

    let (c2, r2) = parse_judge_response(
        "Here is my judgment:\n```json\n{\"choice\": \"Response B\", \"rationale\": \
         \"Cleaner\"}\n```",
    );
    assert_eq!(c2, JudgeChoice::B);
    assert_eq!(r2, "Cleaner");

    let (c3, r3) = parse_judge_response(r#"{"verdict": "[[A]]", "explanation": "Direct match"}"#);
    assert_eq!(c3, JudgeChoice::A);
    assert_eq!(r3, "Direct match");

    let (c4, r4) = parse_judge_response(r#"{"winner": "TIE", "reason": "Equally good"}"#);
    assert_eq!(c4, JudgeChoice::Tie);
    assert_eq!(r4, "Equally good");

    let (c5, r5) = parse_judge_response(r#"{"winner": "[[B]]"}"#);
    assert_eq!(c5, JudgeChoice::B);
    assert_eq!(r5, "");
}

#[test]
fn t18_parse_judge_response_plaintext_fallbacks_and_malformed() {
    assert_eq!(parse_judge_response("[[A]] better").0, JudgeChoice::A);
    assert_eq!(parse_judge_response("Winner: B\nBecause").0, JudgeChoice::B);
    assert_eq!(parse_judge_response("  a  ").0, JudgeChoice::A);
    assert_eq!(parse_judge_response("b").0, JudgeChoice::B);

    // Malformed JSON and empty/garbage degrade safely to Tie
    assert_eq!(parse_judge_response("{malformed: json").0, JudgeChoice::Tie);
    assert_eq!(parse_judge_response("").0, JudgeChoice::Tie);
    assert_eq!(
        parse_judge_response("Neither looks convincing").0,
        JudgeChoice::Tie
    );

    // Multibyte CJK truncation <= 160 chars & newline stripping must never panic
    let long_cjk = format!("{}\r\n{}", "中文评审理由".repeat(40), "结尾");
    let (c, r) = parse_judge_response(&long_cjk);
    assert_eq!(c, JudgeChoice::Tie);
    assert!(!r.contains('\n') && !r.contains('\r'));
    assert!(r.chars().count() <= 160);
}

#[test]
fn t19_build_judge_prompt_with_and_without_reference() {
    let p_no_ref = build_judge_prompt("What is 2+2?", "   ", "4", "Four");
    assert!(!p_no_ref.contains("[Reference Answer]"));
    assert!(p_no_ref.contains("[User Prompt]\nWhat is 2+2?"));
    assert!(p_no_ref.contains("[Response A]\n4"));
    assert!(p_no_ref.contains("[Response B]\nFour"));

    let p_with_ref = build_judge_prompt("Capital of France?", "Paris", "Paris", "Lyon");
    assert!(p_with_ref.contains("[Reference Answer]\nParis"));
}

#[test]
fn t20_summarize_judge_outcomes_empty_and_mixed_rates() {
    let empty = summarize_judge_outcomes("judge-v1".to_owned(), Vec::new());
    assert_eq!(empty.total, 0);
    assert_eq!(empty.wins, 0);
    assert_eq!(empty.ties, 0);
    assert_eq!(empty.losses, 0);
    assert_eq!(empty.win_rate, 0.0);
    assert_eq!(empty.position_consistent_rate, 0.0);

    let mk = |idx: usize, fwd: JudgeChoice, swp: JudgeChoice| {
        let (verdict, position_consistent) = aggregate_judge_verdict(fwd, swp);
        JudgePairOutcome {
            index: idx,
            prompt: format!("p{idx}"),
            forward_choice: fwd,
            swapped_choice: swp,
            verdict,
            position_consistent,
            rationale: "ok".to_owned(),
        }
    };
    let outcomes = vec![
        mk(0, JudgeChoice::B, JudgeChoice::A),   // Win, consistent
        mk(1, JudgeChoice::B, JudgeChoice::Tie), // Win, inconsistent
        mk(2, JudgeChoice::A, JudgeChoice::A),   // Tie (bias), inconsistent
        mk(3, JudgeChoice::A, JudgeChoice::B),   // Loss, consistent
    ];
    let s = summarize_judge_outcomes("local-qwen".to_owned(), outcomes);
    assert_eq!(s.total, 4);
    assert_eq!(s.wins, 2);
    assert_eq!(s.ties, 1);
    assert_eq!(s.losses, 1);
    assert!((s.win_rate - 0.5).abs() < 1e-9);
    assert!((s.position_consistent_rate - 0.5).abs() < 1e-9);
}

#[test]
fn t21_eval_suite_report_format_table_and_dedup_failure_export() {
    let dir = tempfile::tempdir().unwrap();
    let sample_ok = EvalSampleOutcome {
        index: 0,
        prompt: "Q0".to_owned(),
        expected: "A0".to_owned(),
        output: "wrong0".to_owned(),
        nll: 1.5,
        score: Some(0.0),
        passed: Some(false),
        latency_ms: 12,
    };
    let sample_empty = EvalSampleOutcome {
        index: 1,
        prompt: "  ".to_owned(),
        expected: "A1".to_owned(),
        output: "x".to_owned(),
        nll: 1.0,
        score: Some(0.0),
        passed: Some(false),
        latency_ms: 5,
    };

    let mut regressions = BTreeMap::new();
    regressions.insert(
        "lora-v1".to_owned(),
        vec![EvalRegressionItem {
            index: 0,
            prompt: "Q0".to_owned(),
            expected: "A0".to_owned(),
            base_output: "A0".to_owned(),
            candidate_output: "wrong0".to_owned(),
            base_score: 1.0,
            candidate_score: 0.0,
        }],
    );

    let mut judge_summaries = BTreeMap::new();
    judge_summaries.insert(
        "lora-v1".to_owned(),
        JudgeSummary {
            judge_model: "judge-mini".to_owned(),
            total: 1,
            wins: 0,
            ties: 0,
            losses: 1,
            win_rate: 0.0,
            position_consistent_rate: 1.0,
            outcomes: vec![JudgePairOutcome {
                index: 0,
                prompt: "Q0".to_owned(),
                forward_choice: JudgeChoice::A,
                swapped_choice: JudgeChoice::B,
                verdict: JudgeVerdict::Loss,
                position_consistent: true,
                rationale: "base better".to_owned(),
            }],
        },
    );

    let report = EvalSuiteReport {
        model_type: "qwen3".to_owned(),
        metric: Some("exact".to_owned()),
        num_examples: 2,
        candidates: vec![
            EvalCandidateSummary {
                name: "base".to_owned(),
                num_examples: 2,
                mean_nll: 1.2,
                perplexity: 1.2_f64.exp(),
                mean_score: Some(0.5),
                pass_rate: Some(0.5),
                avg_output_chars: 4.0,
                avg_latency_ms: 8.0,
                samples: vec![],
            },
            EvalCandidateSummary {
                name: "lora-v1".to_owned(),
                num_examples: 2,
                mean_nll: 1.1,
                perplexity: 1.1_f64.exp(),
                mean_score: Some(0.0),
                pass_rate: Some(0.0),
                avg_output_chars: 6.0,
                avg_latency_ms: 9.0,
                samples: vec![sample_ok, sample_empty],
            },
        ],
        regressions,
        judge_summaries,
    };

    let table = report.format_table();
    assert!(table.contains("tensa eval | model=qwen3"));
    assert!(table.contains("LLM-as-a-Judge"));
    assert!(table.contains("judge-mini"));

    let out_jsonl = dir.path().join("failures.jsonl");
    let count = report.export_failures_jsonl(&out_jsonl).unwrap();
    // index 0 appears in regressions + failed samples + judge losses -> deduplicated to 1!
    // index 1 has empty prompt -> skipped!
    assert_eq!(count, 1);
    let content = fs::read_to_string(&out_jsonl).unwrap();
    assert_eq!(content.lines().count(), 1);
    assert!(content.contains("\"prompt\":\"Q0\""));
}

// ================================================================================================
// 4. ModelCardSpec & MetricsWriter (Tests 22-26)
// ================================================================================================

#[test]
fn t22_model_card_yaml_frontmatter_and_train_config_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let spec = ModelCardSpec {
        mode: "dpo".to_owned(),
        base_model: "Qwen/Qwen3-4B".to_owned(),
        quant: "q4".to_owned(),
        rank: 32,
        alpha: 64.0,
        epochs: 2,
        steps: 120,
        lr: 1.5e-4,
        train_examples: 200,
        val_examples: 20,
        initial_loss: 1.95,
        final_loss: 0.42,
        best_val_nll: Some(0.50),
        elapsed_secs: 45.6,
        comparisons: vec![BeforeAfterSample {
            prompt: "Line1\nLine2".to_owned(),
            expected: "Good\nAns".to_owned(),
            base_output: "Old".to_owned(),
            tuned_output: "Good Ans".to_owned(),
        }],
    };
    write_model_card(dir.path(), &spec).unwrap();

    let readme = fs::read_to_string(dir.path().join("README.md")).unwrap();
    assert!(readme.starts_with("---\nlibrary_name: peft\nbase_model: Qwen/Qwen3-4B\n"));
    assert!(readme.contains("  - dpo\n---\n"));
    assert!(readme.contains("# Tensa Fine-Tuned LoRA Adapter (DPO)"));
    assert!(readme.contains("`r=32`, `alpha=64.0`"));
    let expected_ppl = format!("{:.2}", 0.50_f64.exp());
    assert!(readme.contains(&format!(
        "| Best validation NLL | `0.5000` (ppl `{expected_ppl}`) |"
    )));
    assert!(readme.contains("- **Prompt**: Line1 Line2"));
    assert!(readme.contains("tensa chat --lm-model Qwen/Qwen3-4B --adapter ."));

    let cfg_json = fs::read_to_string(dir.path().join("train_config.json")).unwrap();
    let parsed: ModelCardSpec = serde_json::from_str(&cfg_json).unwrap();
    assert_eq!(parsed.mode, "dpo");
    assert_eq!(parsed.rank, 32);
    assert_eq!(parsed.best_val_nll, Some(0.50));
    assert_eq!(parsed.comparisons.len(), 1);
}

#[test]
fn t23_model_card_without_val_or_comparisons_omits_optional_sections() {
    let dir = tempfile::tempdir().unwrap();
    let spec = ModelCardSpec {
        mode: "grpo".to_owned(),
        base_model: "meta-llama/Llama-3.2-1B".to_owned(),
        quant: "bf16".to_owned(),
        rank: 8,
        alpha: 16.0,
        epochs: 1,
        steps: 10,
        lr: 5e-5,
        train_examples: 16,
        val_examples: 0,
        initial_loss: 1.0,
        final_loss: 0.8,
        best_val_nll: None,
        elapsed_secs: 3.1,
        comparisons: Vec::new(),
    };
    write_model_card(dir.path(), &spec).unwrap();
    let readme = fs::read_to_string(dir.path().join("README.md")).unwrap();
    assert!(!readme.contains("Best validation NLL"));
    assert!(!readme.contains("Before vs After"));
    assert!(readme.contains("16 train / 0 val"));
}

#[test]
fn t24_metrics_writer_append_flush_jsonl_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let writer = MetricsWriter::create(dir.path()).unwrap();

    let mut r1 = MetricRecord::new(1, 1, "train");
    r1.nll = Some(2.15);
    r1.lr = Some(3e-4);
    r1.grad_norm = Some(0.85);
    r1.tok_per_sec = Some(1250.0);

    let mut r2 = MetricRecord::new(2, 1, "grpo");
    r2.reward_mean = Some(0.75);
    r2.kl = Some(0.03);
    r2.entropy = Some(0.42);
    r2.mean_gen_len = Some(18.5);
    r2.warnings = vec!["test warning".to_owned()];

    let mut r3 = MetricRecord::new(3, 1, "dpo");
    r3.reward_margin = Some(0.64);

    writer.append(&r1).unwrap();
    writer.append(&r2).unwrap();
    writer.append(&r3).unwrap();

    let raw = fs::read_to_string(writer.path()).unwrap();
    let lines: Vec<&str> = raw.lines().collect();
    assert_eq!(lines.len(), 3);
    // Optional empty fields must be skipped on line 1
    assert!(!lines[0].contains("warnings"));
    assert!(!lines[0].contains("rewardMean"));

    let p1: MetricRecord = serde_json::from_str(lines[0]).unwrap();
    let p2: MetricRecord = serde_json::from_str(lines[1]).unwrap();
    let p3: MetricRecord = serde_json::from_str(lines[2]).unwrap();
    assert_eq!(p1.phase, "train");
    assert_eq!(p1.nll, Some(2.15));
    assert_eq!(p2.phase, "grpo");
    assert_eq!(p2.warnings, vec!["test warning".to_owned()]);
    assert_eq!(p3.phase, "dpo");
    assert_eq!(p3.reward_margin, Some(0.64));
}

#[test]
fn t25_metrics_writer_snapshot_and_restore_across_dir_replacement() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("adapter_out");
    let writer = MetricsWriter::create(&out).unwrap();
    let mut r1 = MetricRecord::new(1, 1, "train");
    r1.nll = Some(1.5);
    writer.append(&r1).unwrap();

    let snap = writer.snapshot_bytes().unwrap();
    // Simulate atomic directory wipe/replacement
    fs::remove_dir_all(&out).unwrap();
    assert!(!writer.path().exists());

    writer.restore_bytes(&snap).unwrap();
    let mut r2 = MetricRecord::new(2, 1, "eval");
    r2.nll = Some(1.2);
    writer.append(&r2).unwrap();

    let content = fs::read_to_string(writer.path()).unwrap();
    assert_eq!(content.lines().count(), 2);
    assert!(content.contains("\"step\":1"));
    assert!(content.contains("\"step\":2"));
}

#[test]
fn t26_metrics_writer_create_truncates_stale_file_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let w1 = MetricsWriter::create(dir.path()).unwrap();
    w1.append(&MetricRecord::new(1, 1, "train")).unwrap();
    assert_eq!(fs::read_to_string(w1.path()).unwrap().lines().count(), 1);

    // Re-creating resets metrics.jsonl to empty
    let w2 = MetricsWriter::create(dir.path()).unwrap();
    assert_eq!(fs::read_to_string(w2.path()).unwrap().len(), 0);
}

// ================================================================================================
// 5. SplitMix64 Determinism, State Persistence & Statistics (Tests 27-29)
// ================================================================================================

#[test]
fn t27_splitmix64_determinism_state_checkpoint_and_distinct_seeds() {
    let mut a = SplitMix64::new(12345);
    let mut b = SplitMix64::new(12345);
    for _ in 0..32 {
        assert_eq!(a.next_u64(), b.next_u64());
    }
    let saved = a.state();
    let mut restored = SplitMix64::from_state(saved);
    for _ in 0..64 {
        assert_eq!(a.next_u64(), restored.next_u64());
    }

    let first_vals: HashSet<u64> = [0_u64, 1, 42, 999_999, u64::MAX]
        .into_iter()
        .map(|s| SplitMix64::new(s).next_u64())
        .collect();
    assert_eq!(first_vals.len(), 5, "distinct seeds must diverge");
}

#[test]
fn t28_splitmix64_uniform_f64_bounds_and_moment_statistics() {
    let mut rng = SplitMix64::new(2026_1225);
    let n = 20_000_usize;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut bins = [0_usize; 10];
    for _ in 0..n {
        let u = rng.next_f64();
        assert!((0.0..1.0).contains(&u), "out-of-range sample {u}");
        sum += u;
        sum_sq += u * u;
        let bin = ((u * 10.0) as usize).min(9);
        bins[bin] += 1;
    }
    let mean = sum / (n as f64);
    let var = sum_sq / (n as f64) - mean * mean;
    assert!((0.48..=0.52).contains(&mean), "mean={mean}");
    assert!((0.075..=0.092).contains(&var), "var={var}");
    for (b, &cnt) in bins.iter().enumerate() {
        assert!(
            (1750..=2250).contains(&cnt),
            "histogram bin {b} unbalanced: {cnt}"
        );
    }
}

#[test]
fn t29_splitmix64_shuffle_permutation_invariant_and_edge_lengths() {
    let mut rng = SplitMix64::new(77);
    let mut empty: Vec<usize> = Vec::new();
    rng.shuffle(&mut empty);
    assert!(empty.is_empty());

    let mut one = vec![99_usize];
    rng.shuffle(&mut one);
    assert_eq!(one, vec![99]);

    let mut s1: Vec<usize> = (0..64).collect();
    let mut s2 = s1.clone();
    SplitMix64::new(42).shuffle(&mut s1);
    SplitMix64::new(42).shuffle(&mut s2);
    assert_eq!(s1, s2, "shuffle must be deterministic");
    assert_ne!(s1, (0..64).collect::<Vec<_>>(), "shuffle must permute");
    let mut sorted = s1;
    sorted.sort_unstable();
    assert_eq!(sorted, (0..64).collect::<Vec<_>>(), "must be a bijection");
}

// ================================================================================================
// 6. SftJobConfig Cooperative AtomicBool Cancellation & Clean State (Tests 30-32)
// ================================================================================================

fn make_sft_examples(n: usize) -> Vec<CausalExample> {
    (0..n)
        .map(|i| {
            let p = [1_u32, 3 + (i % 10) as u32, 4, 5];
            let c = [6 + (i % 8) as u32, 7, 2];
            CausalExample::from_prompt_completion(&p, &c, 0).unwrap()
        })
        .collect()
}

fn minimal_job_cfg(out_dir: PathBuf, epochs: usize, batch_size: usize) -> SftJobConfig {
    SftJobConfig {
        out_dir,
        rank: 4,
        alpha: 8.0,
        lora_plus: 2.0,
        optim_8bit: false,
        lr: 1e-3,
        weight_decay: 0.0,
        epochs,
        batch_size,
        micro_batch: 2,
        pack_tokens: 0,
        checkpointing: tensa_lm_train::CheckpointingMode::Auto,
        cuda_graph: true,
        val_ratio: 0.0,
        early_stop_patience: 0,
        compare_samples: 0,
        compare_max_new_tokens: 8,
        seed: 123,
        init_adapter: None,
        checkpoint_dir: None,
        resume: None,
        targets: "attn".to_owned(),
        neftune_alpha: 0.0,
        eval_every_steps: 0,
        save_every_steps: 0,
        fp8: tensa_lm_train::Fp8TrainConfig::default(),
    }
}

#[test]
fn t30_sft_job_pre_cancelled_atomic_bool_completes_zero_steps_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_bf16_lm(cpu, 3030));
    let examples = make_sft_examples(4);
    let cfg = minimal_job_cfg(dir.path().join("out_precancel"), 2, 2);
    let cancel = AtomicBool::new(true);

    let mut step_events = 0_usize;
    let mut saw_completed = false;
    let report = run_sft_job(model, &examples, None, &cfg, &cancel, |ev| match ev {
        TrainJobEvent::Step { .. } => step_events += 1,
        TrainJobEvent::Completed { .. } => saw_completed = true,
        _ => {}
    })
    .unwrap();

    assert!(report.cancelled);
    assert_eq!(report.steps_completed, 0);
    assert_eq!(report.epochs_completed, 0);
    assert_eq!(step_events, 0);
    assert!(saw_completed);
    assert!(cfg.out_dir.join("adapter_model.safetensors").is_file());
    assert!(cfg.out_dir.join("eval_report.json").is_file());
    assert!(cfg.out_dir.join("README.md").is_file());
}

#[test]
fn t31_sft_job_mid_epoch_cancellation_stops_after_second_step() {
    let dir = tempfile::tempdir().unwrap();
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_bf16_lm(cpu, 3031));
    // 8 examples, batch_size=2 => 4 steps/epoch * 3 epochs = 12 planned steps
    let examples = make_sft_examples(8);
    let cfg = minimal_job_cfg(dir.path().join("out_midcancel"), 3, 2);
    let cancel = AtomicBool::new(false);

    let mut observed_steps = Vec::new();
    let report = run_sft_job(model, &examples, None, &cfg, &cancel, |ev| {
        if let TrainJobEvent::Step { step, .. } = ev {
            observed_steps.push(step);
            if step == 2 {
                cancel.store(true, Ordering::Release);
            }
        }
    })
    .unwrap();

    assert!(report.cancelled);
    assert_eq!(observed_steps, vec![1, 2]);
    assert_eq!(report.steps_completed, 2);
    assert_eq!(report.epochs_completed, 0);
    assert!(report.final_train_nll.is_finite());

    let metrics_raw = fs::read_to_string(cfg.out_dir.join("metrics.jsonl")).unwrap();
    assert_eq!(metrics_raw.lines().count(), 2);
    let eval_raw = fs::read_to_string(cfg.out_dir.join("eval_report.json")).unwrap();
    assert!(eval_raw.contains("\"cancelled\": true"));
}

#[test]
fn t32_sft_job_rejects_empty_dataset_and_zero_epochs() {
    let dir = tempfile::tempdir().unwrap();
    let cpu = Arc::new(CpuContext::open().unwrap());
    let model = Arc::new(build_tiny_bf16_lm(cpu, 3032));
    let cancel = AtomicBool::new(false);

    let cfg = minimal_job_cfg(dir.path().join("e1"), 1, 2);
    assert!(run_sft_job(Arc::clone(&model), &[], None, &cfg, &cancel, |_| {}).is_err());

    let examples = make_sft_examples(2);
    let cfg_zero_ep = minimal_job_cfg(dir.path().join("e2"), 0, 2);
    assert!(run_sft_job(model, &examples, None, &cfg_zero_ep, &cancel, |_| {}).is_err());
}

// ================================================================================================
// 7. DoraLinearLayer Zero-B Identity, Merge Equivalence & Frozen Base (Tests 33-35)
// ================================================================================================

#[test]
fn t33_dora_zero_b_init_exact_base_weight_identity() {
    let dev = cpu_device(3033);
    let w_base = Tensor::randn(&dev, [12, 8]).unwrap();
    let x = Variable::constant(Tensor::randn(&dev, [4, 8]).unwrap());
    let base_out = x
        .linear(&Variable::constant(w_base.clone()), None)
        .unwrap()
        .data()
        .to_vec_f32()
        .unwrap();

    for rank in [1_usize, 4, 8] {
        let dora =
            DoraLinearLayer::from_base_weight(w_base.clone(), rank, (rank * 2) as f32).unwrap();
        let b_vals = dora.lora_b.data().to_vec_f32().unwrap();
        assert!(b_vals.iter().all(|&v| v == 0.0));
        let dora_out = dora.forward(&x).unwrap().data().to_vec_f32().unwrap();
        let diff = max_abs_diff(&base_out, &dora_out);
        assert!(
            diff < 1e-5,
            "DoRA zero-B output drifted from base linear at rank={rank}: max_diff={diff}"
        );
    }
}

#[test]
fn t34_dora_effective_merged_weight_equivalence_after_updates() {
    let dev = cpu_device(3034);
    let w_base = Tensor::randn(&dev, [10, 6]).unwrap();
    let dora = DoraLinearLayer::from_base_weight(w_base, 4, 12.0).unwrap();
    let params = dora.parameters();
    let mut opt = AdamW::new(vec![ParamGroup::new(params, 5e-2, 0.0)]);

    let x_train = Variable::constant(Tensor::randn(&dev, [5, 6]).unwrap());
    let target = Variable::constant(Tensor::randn(&dev, [5, 10]).unwrap());
    for _ in 0..8 {
        opt.zero_grad();
        let loss = dora.forward(&x_train).unwrap().mse_loss(&target).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
    }

    // Analytically compute W_eff = m * (W_base + s * B @ A) / ||W_base + s * B @ A||_row
    let w_eff = {
        let ba = dora
            .lora_b
            .data()
            .matmul(&dora.lora_a.data())
            .unwrap()
            .mul_scalar(dora.scaling)
            .unwrap();
        let w_comb = dora.w_base.data().add(&ba).unwrap();
        let row_norm = w_comb
            .square()
            .unwrap()
            .sum_dim(1, true)
            .unwrap()
            .add_scalar(1e-8)
            .unwrap()
            .sqrt()
            .unwrap();
        let dir = w_comb.div(&row_norm).unwrap();
        dir.mul(&dora.magnitude.data()).unwrap()
    };

    let x_test = Variable::constant(Tensor::randn(&dev, [7, 6]).unwrap());
    let dora_out = dora.forward(&x_test).unwrap().data().to_vec_f32().unwrap();
    let merged_out = x_test
        .linear(&Variable::constant(w_eff), None)
        .unwrap()
        .data()
        .to_vec_f32()
        .unwrap();
    let diff = max_abs_diff(&dora_out, &merged_out);
    assert!(
        diff < 1e-5,
        "DoRA forward vs merged W_eff mismatch: max_diff={diff}"
    );
}

#[test]
fn t35_dora_base_weight_frozen_and_trainable_param_gradients() {
    let dev = cpu_device(3035);
    let w_base = Tensor::randn(&dev, [8, 6]).unwrap();
    let w_base_before = w_base.to_vec_f32().unwrap();
    let dora = DoraLinearLayer::from_base_weight(w_base, 3, 6.0).unwrap();
    assert!(!dora.w_base.requires_grad());
    assert!(dora.lora_a.requires_grad());
    assert!(dora.lora_b.requires_grad());
    assert!(dora.magnitude.requires_grad());

    let mut opt = AdamW::new(vec![ParamGroup::new(dora.parameters(), 2e-2, 0.0)]);
    let x = Variable::constant(Tensor::randn(&dev, [4, 6]).unwrap());
    let target = Variable::constant(Tensor::randn(&dev, [4, 8]).unwrap());

    // Step 0 updates lora_b & magnitude; steps 1..3 also flow finite non-zero grads into lora_a
    let lora_a_before = dora.lora_a.data().to_vec_f32().unwrap();
    for step in 0..3 {
        opt.zero_grad();
        let loss = dora.forward(&x).unwrap().mse_loss(&target).unwrap();
        loss.backward().unwrap();
        assert!(dora.w_base.grad().is_none());
        assert!(dora.lora_b.grad().is_some());
        assert!(dora.magnitude.grad().is_some());
        if step >= 1 {
            let ga = dora
                .lora_a
                .grad()
                .expect("lora_a must receive grad once lora_b != 0");
            let ga_vals = ga.to_vec_f32().unwrap();
            assert!(ga_vals.iter().all(|v| v.is_finite()));
            assert!(ga_vals.iter().any(|&v| v.abs() > 1e-7));
        }
        opt.step().unwrap();
    }
    assert!(
        max_abs_diff(&dora.lora_a.data().to_vec_f32().unwrap(), &lora_a_before) > 1e-5,
        "lora_a weights must update"
    );
    assert_eq!(
        dora.w_base.data().to_vec_f32().unwrap(),
        w_base_before,
        "frozen base weight must remain bit-exact"
    );
}

// ================================================================================================
// 8. KTO / PPO / Distillation / SimPO / ORPO / RL Boundary Inputs (Tests 36-40)
// ================================================================================================

#[test]
fn t36_kto_all_desirable_all_undesirable_and_zero_kl_boundary() {
    let dev = cpu_device(3036);
    let ref_t = Tensor::from_slice_f32(&dev, &[-2.0, -3.0, -1.5, -4.0], [4]).unwrap();
    let pol_v = Variable::new(ref_t.clone(), true);
    let ref_v = Variable::constant(ref_t);

    // Zero KL (policy == ref): log_ratio = 0, z_ref = 0, sigmoid(0) = 0.5
    // => loss_d = 0.5 * lambda_d, loss_u = 0.5 * lambda_u
    let all_d = Tensor::from_slice_f32(&dev, &[1.0, 1.0, 1.0, 1.0], [4]).unwrap();
    let l_d = kto_loss(&pol_v, &ref_v, &all_d, 0.2, 1.4, 0.8).unwrap();
    assert!((l_d.data().item_f32().unwrap() - 0.7).abs() < 1e-5);

    let all_u = Tensor::from_slice_f32(&dev, &[0.0, 0.0, 0.0, 0.0], [4]).unwrap();
    let l_u = kto_loss(&pol_v, &ref_v, &all_u, 0.2, 1.4, 0.8).unwrap();
    assert!((l_u.data().item_f32().unwrap() - 0.4).abs() < 1e-5);

    let half = Tensor::from_slice_f32(&dev, &[1.0, 1.0, 0.0, 0.0], [4]).unwrap();
    let l_mix = kto_loss(&pol_v, &ref_v, &half, 0.2, 1.4, 0.8).unwrap();
    assert!((l_mix.data().item_f32().unwrap() - 0.55).abs() < 1e-5);
    l_mix.backward().unwrap();
    let g = pol_v.grad().unwrap().to_vec_f32().unwrap();
    assert!(g.iter().all(|v| v.is_finite()));
    // Desirable examples have negative grad (increase logp), undesirable have positive grad
    assert!(g[0] < 0.0 && g[1] < 0.0 && g[2] > 0.0 && g[3] > 0.0);
}

#[test]
fn t37_ppo_extreme_clip_ratio_and_zero_advantage_boundary() {
    let dev = cpu_device(3037);
    // Extreme log-prob delta (+50, -50) must clamp cleanly without exp overflow / NaN
    let new_lp = Variable::new(
        Tensor::from_slice_f32(&dev, &[50.0, -50.0, 0.0, 0.0], [4]).unwrap(),
        true,
    );
    let old_lp = Variable::constant(Tensor::zeros(&dev, [4], tensa_core::DType::F32).unwrap());
    let adv =
        Variable::constant(Tensor::from_slice_f32(&dev, &[1.0, -1.0, 1.0, -1.0], [4]).unwrap());
    let vals = Variable::new(
        Tensor::from_slice_f32(&dev, &[2.0, 2.0, 2.0, 2.0], [4]).unwrap(),
        true,
    );
    let rets =
        Variable::constant(Tensor::from_slice_f32(&dev, &[1.0, 1.0, 1.0, 1.0], [4]).unwrap());
    let ent = Variable::constant(Tensor::from_slice_f32(&dev, &[0.5, 0.5, 0.5, 0.5], [4]).unwrap());

    let m =
        ppo_actor_critic_loss(&new_lp, &old_lp, &adv, &vals, &rets, &ent, 0.2, 0.5, 0.1).unwrap();
    assert!(m.policy_loss.is_finite());
    assert!((m.value_loss - 1.0).abs() < 1e-5);
    let tot = m.total_loss.data().item_f32().unwrap();
    assert!((tot - (m.policy_loss + 0.5 * m.value_loss - 0.1 * 0.5)).abs() < 1e-5);
    m.total_loss.backward().unwrap();
    assert!(
        new_lp
            .grad()
            .unwrap()
            .to_vec_f32()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    // Zero advantage => policy_loss == 0.0 exactly
    let zero_adv = Variable::constant(Tensor::zeros(&dev, [4], tensa_core::DType::F32).unwrap());
    let m0 = ppo_actor_critic_loss(
        &new_lp, &old_lp, &zero_adv, &vals, &rets, &ent, 0.2, 0.5, 0.0,
    )
    .unwrap();
    assert!(m0.policy_loss.abs() < 1e-6);
}

#[test]
fn t38_distillation_zero_kl_identical_logits_and_temperature_clamping() {
    let dev = cpu_device(3038);
    let teacher = Tensor::from_slice_f32(&dev, &[1.0, 2.5, -0.5, 0.2, -1.0, 3.0], [2, 3]).unwrap();
    let student = Variable::new(teacher.clone(), true);
    let targets = Tensor::from_slice_i32(&dev, &[1, 2], [2]).unwrap();

    // Pure KL with identical student & teacher logits -> near-zero loss
    let kl_only = distillation_loss(
        &student,
        &teacher,
        &targets,
        None,
        None,
        DistillationConfig {
            temperature: 2.0,
            alpha_kl: 1.0,
            alpha_ce: 0.0,
            alpha_feat: 0.0,
        },
    )
    .unwrap();
    assert!(
        kl_only.data().item_f32().unwrap().abs() < 1e-4,
        "identical logits should yield ~0 KL"
    );

    // Feature MSE ignored when alpha_feat == 0.0, added when alpha_feat > 0.0
    let sh = Variable::constant(Tensor::ones(&dev, [2, 4], tensa_core::DType::F32).unwrap());
    let th = Tensor::zeros(&dev, [2, 4], tensa_core::DType::F32).unwrap();
    let l_no_feat = distillation_loss(
        &student,
        &teacher,
        &targets,
        Some(&sh),
        Some(&th),
        DistillationConfig {
            temperature: 2.0,
            alpha_kl: 0.5,
            alpha_ce: 0.5,
            alpha_feat: 0.0,
        },
    )
    .unwrap()
    .data()
    .item_f32()
    .unwrap();
    let l_with_feat = distillation_loss(
        &student,
        &teacher,
        &targets,
        Some(&sh),
        Some(&th),
        DistillationConfig {
            temperature: 2.0,
            alpha_kl: 0.5,
            alpha_ce: 0.5,
            alpha_feat: 0.25,
        },
    )
    .unwrap()
    .data()
    .item_f32()
    .unwrap();
    // MSE(ones, zeros) == 1.0 => exact +0.25 increase
    assert!((l_with_feat - l_no_feat - 0.25).abs() < 1e-5);

    // Temperature == 0.0 clamps safely to 1e-4 without NaN
    let l_zero_t = distillation_loss(
        &student,
        &teacher,
        &targets,
        None,
        None,
        DistillationConfig {
            temperature: 0.0,
            alpha_kl: 0.5,
            alpha_ce: 0.5,
            alpha_feat: 0.0,
        },
    )
    .unwrap();
    assert!(l_zero_t.data().item_f32().unwrap().is_finite());
}

#[test]
fn t39_simpo_and_orpo_margin_and_extreme_logp_stability() {
    let dev = cpu_device(3039);
    let c = Variable::new(
        Tensor::from_slice_f32(&dev, &[-1.5, -2.0], [2]).unwrap(),
        true,
    );
    let r = Variable::new(
        Tensor::from_slice_f32(&dev, &[-1.5, -2.0], [2]).unwrap(),
        true,
    );
    // Equal logps and gamma=0 => softplus(0) = ln(2)
    let sim = simpo_loss(&c, &r, 2.0, 0.0).unwrap();
    assert!((sim.data().item_f32().unwrap() - 2.0_f32.ln()).abs() < 1e-5);

    // ORPO with lambda_or = 0.0 equals nll_chosen exactly, and extreme logps stay finite
    let nll = Variable::constant(Tensor::from_slice_f32(&dev, &[1.25], []).unwrap());
    let ext_c = Variable::new(
        Tensor::from_slice_f32(&dev, &[-100.0, -1e-9], [2]).unwrap(),
        true,
    );
    let ext_r = Variable::new(
        Tensor::from_slice_f32(&dev, &[-1e-9, -100.0], [2]).unwrap(),
        true,
    );
    let orpo_zero = orpo_loss(&nll, &ext_c, &ext_r, 0.0).unwrap();
    assert!((orpo_zero.data().item_f32().unwrap() - 1.25).abs() < 1e-5);

    let orpo_pos = orpo_loss(&nll, &ext_c, &ext_r, 0.5).unwrap();
    assert!(orpo_pos.data().item_f32().unwrap().is_finite());
    orpo_pos.backward().unwrap();
    assert!(
        ext_c
            .grad()
            .unwrap()
            .to_vec_f32()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn t40_rl_empty_and_degenerate_rollout_boundaries() {
    for mode in [
        AdvantageMode::GrpoNormalized,
        AdvantageMode::Rloo,
        AdvantageMode::DrGrpoCentered,
    ] {
        assert!(compute_advantages(&[], mode).is_empty());
        let single = compute_advantages(&[3.5], mode);
        assert_eq!(single, vec![0.0]);
        let flat = compute_advantages(&[2.0, 2.0, 2.0, 2.0], mode);
        assert!(flat.iter().all(|&a| a.abs() < 1e-6));
    }

    // Empty rollout returns zero tokens, empty coeffs, and zero KL
    let empty_grad =
        compute_grpo_token_coeffs(&[], &[], &[], &[], 1.0, 0.2, 0.2, 0.04, 1.0).unwrap();
    assert!(empty_grad.token_coeffs.is_empty());
    assert_eq!(empty_grad.num_tokens, 0);
    assert_eq!(empty_grad.mean_kl, 0.0);

    // Mismatched slice lengths return Err(InvalidInput)
    assert!(
        compute_grpo_token_coeffs(
            &[-1.0],
            &[-1.0],
            &[-1.0, -2.0],
            &[5, 6],
            1.0,
            0.2,
            0.2,
            0.04,
            0.5
        )
        .is_err()
    );

    // Zero KL coefficient & extreme logp ratio (+50.0) clips cleanly with clip_fraction == 1.0
    let clipped = compute_grpo_token_coeffs(
        &[50.0, 50.0],
        &[0.0, 0.0],
        &[50.0, 50.0],
        &[5, 6],
        1.0,
        0.2,
        0.2,
        0.0,
        0.5,
    )
    .unwrap();
    assert_eq!(clipped.num_tokens, 2);
    assert!((clipped.clip_fraction - 1.0).abs() < 1e-6);
    assert!(clipped.mean_kl.abs() < 1e-6);
    assert!(clipped.token_coeffs.iter().all(|v| v.is_finite()));

    // Bradley-Terry equal rewards with margin=0 => ln(2)
    let dev = cpu_device(3040);
    let rc = Variable::constant(Tensor::from_slice_f32(&dev, &[0.7, -0.3], [2]).unwrap());
    let rr = Variable::constant(Tensor::from_slice_f32(&dev, &[0.7, -0.3], [2]).unwrap());
    let bt = bradley_terry_reward_loss(&rc, &rr, 0.0).unwrap();
    assert!((bt.data().item_f32().unwrap() - 2.0_f32.ln()).abs() < 1e-5);
}
