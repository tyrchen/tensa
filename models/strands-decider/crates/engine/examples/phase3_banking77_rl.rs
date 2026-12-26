//! Phase 3 real-hardware benchmark (`clade:DES-466`): Single-process zero-copy RL / GRPO / RLOO
//! on Gemma 4 E2B (`StrandsAgents/strands-decider-E2B-gemma4-v2-2611`) for a high-stakes
//! **asymmetric fraud/security cost matrix** on Banking77 (77 classes, `train=1,232`, `test=385`).
//!
//! Demonstrates on ONE GPU-resident model (zero duplicate reference VRAM, 0.0 ms weight sync):
//! 1. Zero-Shot E2B baseline on asymmetric business utility & security triage recall.
//! 2. Phase 2 CE-trained `LoRA top20` and `LoRA all` baselines on the same asymmetric cost matrix.
//! 3. Phase 3A: Pure-RL **Sampled RLOO (`G=8`)** from base E2B (all 8 rollouts folded into ONE
//!    backward pass via `RlTrainer::step_batch`).
//! 4. Phase 3B: **SFT -> Exact Expected-Reward RL** (`RlTrainer::step_batch_exact`, zero-variance
//!    analytical $G \to \infty$ limit) warm-started from Phase 2 CE LoRA with exact analytical KL
//!    regularization to the zero-copy base E2B reference policy.
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(
    clippy::disallowed_methods,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stdout,
    clippy::cast_precision_loss
)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use serde::Deserialize;
use tensa_strands_decider::{
    AdvantageMode, CriteriaValue, DecideRequest, LoraConfig, LoraExample, LoraTarget, LoraTrainer,
    OrderedMap, QuestionKind, QuestionSpec, RlConfig, RlTrainer, StrandsDeciderModel,
    rl_train::policy_log_probs_f64,
};

/// 10 high-stakes fraud / security / compromised-card Banking77 classes (exact IDs from
/// labels.jsonl).
const SECURITY_CLASSES: [usize; 10] = [
    16, // card_payment_not_recognised
    18, // card_swallowed
    20, // cash_withdrawal_not_recognised
    22, // compromised_card
    28, // direct_debit_payment_not_recognised
    41, // lost_or_stolen_card
    42, // lost_or_stolen_phone
    49, // pin_blocked
    55, // terminate_account
    63, // transaction_charged_twice
];

fn is_security_class(c: usize) -> bool {
    SECURITY_CLASSES.contains(&c)
}

/// Realistic asymmetric banking triage utility reward `R(truth, pred)`:
/// - High-stakes security ticket (`truth in S`):
///   - exact match: `+5.0`
///   - routed to another security workflow (`pred in S`): `+0.5`
///   - dropped into routine queue (`pred not in S`): `-5.0` (catastrophic fraud miss)
/// - Routine ticket (`truth not in S`):
///   - exact match: `+1.0`
///   - false security escalation (`pred in S`): `-1.5`
///   - routine misclassification: `-0.5`
fn asymmetric_reward(truth: usize, pred: usize) -> f32 {
    if is_security_class(truth) {
        if pred == truth {
            5.0
        } else if is_security_class(pred) {
            0.5
        } else {
            -5.0
        }
    } else if pred == truth {
        1.0
    } else if is_security_class(pred) {
        -1.5
    } else {
        -0.5
    }
}

#[derive(Debug, Deserialize)]
struct LabelRow {
    label: usize,
    label_text: String,
}

#[derive(Debug, Deserialize)]
struct DataRow {
    text: String,
    label: usize,
}

#[derive(Debug, Clone)]
struct UtilityReport {
    greedy_utility: f64,
    expected_utility: f64,
    overall_acc: f64,
    sec_exact_recall: f64,
    sec_triage_recall: f64,
    sec_misses: usize,
    sec_total: usize,
    false_alarm_rate: f64,
    false_alarms: usize,
    routine_total: usize,
    mean_kl: f64,
    mean_entropy: f64,
    elapsed_s: f64,
}

fn find_hf_snapshot(repo_slug: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let snaps = Path::new(&home)
        .join(".cache/huggingface/hub")
        .join(format!("models--{repo_slug}"))
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snaps)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.pop()
}

#[cfg(feature = "cuda")]
fn open_backend() -> (Arc<tensa_cuda::CudaContext>, &'static str) {
    (
        Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("CudaContext")),
        "CUDA SM80+",
    )
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
fn open_backend() -> (Arc<tensa_metal::MetalContext>, &'static str) {
    (
        Arc::new(tensa_metal::MetalContext::new().expect("MetalContext")),
        "Apple Metal 4 NAX",
    )
}

fn load_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Vec<T> {
    std::fs::read_to_string(path)
        .expect("read jsonl")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<T>(l).expect("parse jsonl row"))
        .collect()
}

fn build_request(text: &str, labels: &[String]) -> DecideRequest {
    let mut criteria = OrderedMap::new();
    for name in labels {
        criteria.push(name.clone(), None);
    }
    let mut questions = OrderedMap::new();
    questions.push(
        "intent".to_owned(),
        QuestionSpec {
            kind: Some(QuestionKind::Choice),
            instructions: serde_json::Value::String(
                "Identify the customer's exact banking support intent.".to_owned(),
            ),
            criteria: Some(CriteriaValue::Map(criteria)),
        },
    );
    DecideRequest {
        model: None,
        state: serde_json::Value::String(text.to_owned()),
        questions,
        images: Vec::new(),
    }
}

fn shuffle_indices(indices: &mut [usize], seed: u64) {
    let mut state = seed;
    for i in (1..indices.len()).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z as usize) % (i + 1);
        indices.swap(i, j);
    }
}

fn cosine_lr(step: usize, total_steps: usize, warmup_steps: usize, peak_lr: f32) -> f32 {
    let min_lr = peak_lr * 0.1;
    if step < warmup_steps {
        return peak_lr * ((step + 1) as f32 / warmup_steps.max(1) as f32);
    }
    let progress =
        ((step - warmup_steps) as f64 / (total_steps - warmup_steps).max(1) as f64).clamp(0.0, 1.0);
    let cos = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    min_lr + (peak_lr - min_lr) * (cos as f32)
}

fn eval_utility<B: tensa_strands_decider::StrandsDeciderBackend>(
    trainer: &mut LoraTrainer<B>,
    examples: &[LoraExample],
    ref_log_probs: Option<&[Vec<f32>]>,
    use_base_only: bool,
) -> (UtilityReport, Vec<Vec<f32>>) {
    let t0 = Instant::now();
    let dec = &trainer.model().config().decision;
    let softcap = dec.final_logit_softcapping;
    let temp = dec.temperature;

    let mut greedy_u = 0.0_f64;
    let mut exp_u = 0.0_f64;
    let mut correct = 0_usize;
    let mut sec_exact = 0_usize;
    let mut sec_triage = 0_usize;
    let mut sec_misses = 0_usize;
    let mut sec_total = 0_usize;
    let mut false_alarms = 0_usize;
    let mut routine_total = 0_usize;
    let mut kl_sum = 0.0_f64;
    let mut ent_sum = 0.0_f64;
    let mut collected_lps = Vec::with_capacity(examples.len());

    for (idx, ex) in examples.iter().enumerate() {
        let ev = if use_base_only {
            trainer.forward_base_reference(ex).expect("ref fwd")
        } else {
            trainer.forward_example(ex).expect("fwd")
        };
        let (probs, lps, _) = policy_log_probs_f64(&ev.raw_logits, softcap, temp).expect("lps");
        let pred = ev.predicted;
        let truth = ex.target;
        greedy_u += f64::from(asymmetric_reward(truth, pred));
        for (a, &p) in probs.iter().enumerate() {
            exp_u += p * f64::from(asymmetric_reward(truth, a));
            ent_sum -= p * lps[a];
        }
        if let Some(refs) = ref_log_probs {
            for (a, &p) in probs.iter().enumerate() {
                kl_sum += p * (lps[a] - f64::from(refs[idx][a]));
            }
        }
        if pred == truth {
            correct += 1;
        }
        if is_security_class(truth) {
            sec_total += 1;
            if pred == truth {
                sec_exact += 1;
                sec_triage += 1;
            } else if is_security_class(pred) {
                sec_triage += 1;
            } else {
                sec_misses += 1;
            }
        } else {
            routine_total += 1;
            if is_security_class(pred) {
                false_alarms += 1;
            }
        }
        collected_lps.push(lps.into_iter().map(|v| v as f32).collect());
    }

    let n = examples.len() as f64;
    let report = UtilityReport {
        greedy_utility: greedy_u / n,
        expected_utility: exp_u / n,
        overall_acc: (correct as f64) / n,
        sec_exact_recall: (sec_exact as f64) / (sec_total.max(1) as f64),
        sec_triage_recall: (sec_triage as f64) / (sec_total.max(1) as f64),
        sec_misses,
        sec_total,
        false_alarm_rate: (false_alarms as f64) / (routine_total.max(1) as f64),
        false_alarms,
        routine_total,
        mean_kl: kl_sum / n,
        mean_entropy: ent_sum / n,
        elapsed_s: t0.elapsed().as_secs_f64(),
    };
    (report, collected_lps)
}

fn print_report(tag: &str, r: &UtilityReport) {
    println!(
        "  [{tag:28}] GreedyUtil={:+.4} ExpUtil={:+.4} | Acc={:5.2}% | SecExact={:5.1}% \
         SecTriage={:5.1}% (misses={:2}/{}) | FalseAlarm={:4.2}% ({:2}/{}) | KL={:.4} H={:.3} \
         ({:.1}s)",
        r.greedy_utility,
        r.expected_utility,
        r.overall_acc * 100.0,
        r.sec_exact_recall * 100.0,
        r.sec_triage_recall * 100.0,
        r.sec_misses,
        r.sec_total,
        r.false_alarm_rate * 100.0,
        r.false_alarms,
        r.routine_total,
        r.mean_kl,
        r.mean_entropy,
        r.elapsed_s,
    );
}

fn main() {
    let data_dir = std::env::var("BANKING77_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("data/banking77"));
    let model_dir = std::env::var("STRANDS_DECIDER_DIR")
        .map(PathBuf::from)
        .ok()
        .or_else(|| find_hf_snapshot("StrandsAgents--strands-decider-E2B-gemma4-v2-2611"))
        .expect("strands-decider-E2B-gemma4-v2-2611 not found");

    let mut label_rows: Vec<LabelRow> = load_jsonl(&data_dir.join("labels.jsonl"));
    label_rows.sort_by_key(|r| r.label);
    let labels: Vec<String> = label_rows.into_iter().map(|r| r.label_text).collect();
    assert_eq!(labels.len(), 77);
    println!("Security/Fraud High-Stakes Tier (10/77 classes):");
    for &cid in &SECURITY_CLASSES {
        println!("  [{cid:2}] {}", labels[cid]);
    }

    let train_rows: Vec<DataRow> = load_jsonl(&data_dir.join("train_1540.jsonl"));
    let test_rows: Vec<DataRow> = load_jsonl(&data_dir.join("test_385.jsonl"));

    let (dev, backend_label) = open_backend();
    let t_load = Instant::now();
    let model = Arc::new(StrandsDeciderModel::load(dev, &model_dir).expect("load E2B"));
    let num_layers = model.config().text.num_hidden_layers;
    let first_shared = model.config().text.first_kv_shared_layer();
    println!(
        "\n[{backend_label}] Loaded Gemma 4 E2B in {:.2}s | base_mem={:.2} GiB | layers={} \
         (kv_shared={first_shared}..{num_layers})",
        t_load.elapsed().as_secs_f64(),
        model.memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        num_layers,
    );

    let to_examples = |rows: &[DataRow]| -> Vec<LoraExample> {
        rows.iter()
            .map(|r| {
                let req = build_request(&r.text, &labels);
                LoraExample::from_request(&model, &req, r.label).expect("tokenize")
            })
            .collect()
    };
    let train_ex = to_examples(&train_rows[..16 * 77]);
    let select_ex = to_examples(&train_rows[16 * 77..20 * 77]);
    let test_ex = to_examples(&test_rows);
    println!(
        "Split: train={} select={} test={} (security in test: {})\n",
        train_ex.len(),
        select_ex.len(),
        test_ex.len(),
        test_ex
            .iter()
            .filter(|e| is_security_class(e.target))
            .count(),
    );

    let top20_cfg = LoraConfig {
        rank: 16,
        alpha: 32.0,
        targets: LoraTarget::all(),
        layer_range: Some((first_shared, num_layers)),
        seed: 42,
        weight_decay: 0.01,
        grad_clip_norm: 1.0,
        ..LoraConfig::default()
    };
    let mut trainer_top20 = LoraTrainer::new(Arc::clone(&model), top20_cfg.clone()).expect("top20");
    println!(
        "Single-process zero-copy RL VRAM: base={:.2} GiB + top20_lora={:.1} MiB + ref_copy=0.0 \
         MiB => total={:.2} GiB (weight_sync=0.0 ms)\n",
        model.memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        trainer_top20.trainer_memory_bytes() as f64 / (1024.0 * 1024.0),
        (model.memory_bytes() + trainer_top20.trainer_memory_bytes()) as f64
            / (1024.0 * 1024.0 * 1024.0),
    );

    // 1. Evaluate Zero-Shot base E2B & capture test ref log_probs (zero-copy!)
    println!("=== Baselines on Held-Out Banking77 test_385 ===");
    let (zs_rep, test_ref_lps) = eval_utility(&mut trainer_top20, &test_ex, None, true);
    print_report("Zero-Shot E2B (Base Ref)", &zs_rep);

    // 2. Evaluate Phase 2 CE-trained LoRA top20 & LoRA all (if saved on disk)
    let p2_top20_dir = data_dir.join("lora_e2b_top20_r16_best");
    if p2_top20_dir.exists() {
        trainer_top20
            .load_peft(&p2_top20_dir)
            .expect("load p2 top20");
        let (p2_top20_rep, _) =
            eval_utility(&mut trainer_top20, &test_ex, Some(&test_ref_lps), false);
        print_report("Phase 2 CE LoRA top20", &p2_top20_rep);
    }
    let p2_all_dir = data_dir.join("lora_e2b_all_r16_best");
    if p2_all_dir.exists() {
        let mut trainer_all = LoraTrainer::new(
            Arc::clone(&model),
            LoraConfig {
                rank: 16,
                alpha: 32.0,
                targets: LoraTarget::all(),
                layer_range: None,
                ..LoraConfig::default()
            },
        )
        .expect("all");
        trainer_all.load_peft(&p2_all_dir).expect("load p2 all");
        let (p2_all_rep, _) = eval_utility(&mut trainer_all, &test_ex, Some(&test_ref_lps), false);
        print_report("Phase 2 CE LoRA all (35L)", &p2_all_rep);
    }

    // Precompute zero-copy base reference log-probs on train_1232 ONCE
    let t_ref = Instant::now();
    let mut rl_ref_helper = RlTrainer::new(
        LoraTrainer::new(Arc::clone(&model), top20_cfg.clone()).expect("fresh top20"),
        RlConfig::default(),
    )
    .expect("rl");
    let train_ref_lps = rl_ref_helper
        .precompute_ref_logprobs(&train_ex)
        .expect("precompute train ref lps");
    println!(
        "\nPrecomputed zero-copy base reference log_probs for {} train prompts in {:.1}s ({:.1} \
         ms/ex)",
        train_ex.len(),
        t_ref.elapsed().as_secs_f64(),
        t_ref.elapsed().as_secs_f64() * 1000.0 / (train_ex.len() as f64),
    );

    // =========================================================================
    // Phase 3A: Pure-RL Sampled RLOO (G=8, 1 epoch, from Base E2B — ZERO SFT!)
    // =========================================================================
    println!(
        "\n=== Phase 3A: Pure-RL Sampled RLOO (G=8, 1 backward/prompt, from Zero-Shot Base) ==="
    );
    let rloo_batch_size = 8_usize;
    let rloo_epochs = 1_usize;
    let rloo_peak_lr = 1.5e-4_f32;
    let mut rl_rloo = RlTrainer::new(
        rl_ref_helper.into_trainer(),
        RlConfig {
            group_size: 8,
            clip_eps_low: 0.2,
            clip_eps_high: 0.2,
            kl_coef: 0.04,
            entropy_coef: 0.0,
            ppo_epochs: 1,
            advantage_mode: AdvantageMode::Rloo,
            policy_temperature: None,
            seed: 2026,
        },
    )
    .expect("init rloo");

    let steps_per_ep = train_ex.len().div_ceil(rloo_batch_size);
    let total_rloo_steps = steps_per_ep * rloo_epochs;
    let mut order: Vec<usize> = (0..train_ex.len()).collect();
    let t_rloo = Instant::now();
    let mut global_step = 0_usize;
    for ep in 0..rloo_epochs {
        shuffle_indices(&mut order, 700 + ep as u64);
        let mut rew_sum = 0.0_f64;
        let mut kl_sum = 0.0_f64;
        let mut n_batches = 0_usize;
        for chunk in order.chunks(rloo_batch_size) {
            let batch_ex: Vec<&LoraExample> = chunk.iter().map(|&i| &train_ex[i]).collect();
            let batch_ref: Vec<&[f32]> =
                chunk.iter().map(|&i| train_ref_lps[i].as_slice()).collect();
            let lr = cosine_lr(global_step, total_rloo_steps, 8, rloo_peak_lr);
            let st = rl_rloo
                .step_batch(&batch_ex, Some(&batch_ref), lr, |bi, action| {
                    asymmetric_reward(batch_ex[bi].target, action)
                })
                .expect("rloo step");
            rew_sum += st.mean_reward;
            kl_sum += st.mean_kl;
            n_batches += 1;
            global_step += 1;
        }
        let elapsed = t_rloo.elapsed().as_secs_f64();
        let ms_per_prompt = elapsed * 1000.0 / (train_ex.len() as f64);
        println!(
            "  RLOO Ep {}/{rloo_epochs} ({elapsed:.1}s, {ms_per_prompt:.1} ms/prompt = {:.1} \
             ms/rollout): train_reward={:+.4} mean_kl={:.4}",
            ep + 1,
            ms_per_prompt / 8.0,
            rew_sum / (n_batches as f64),
            kl_sum / (n_batches as f64),
        );
        let (rep, _) = eval_utility(rl_rloo.trainer_mut(), &test_ex, Some(&test_ref_lps), false);
        print_report("Phase 3A RLOO G=8 (test)", &rep);
    }
    let rloo_out = data_dir.join("lora_e2b_top20_rloo_g8");
    rl_rloo
        .trainer()
        .export_peft(&rloo_out, "banking77-asymmetric-rloo-g8")
        .expect("export rloo");

    // =========================================================================
    // Phase 3B: SFT -> Exact Expected-Reward RL (G->inf zero-variance, 2 epochs)
    // =========================================================================
    println!(
        "\n=== Phase 3B: SFT (Phase 2 CE top20) -> Exact Expected-Reward RL (kl=0.04, 2 epochs) \
         ==="
    );
    let mut sft_trainer = LoraTrainer::new(Arc::clone(&model), top20_cfg).expect("sft trainer");
    if p2_top20_dir.exists() {
        sft_trainer
            .load_peft(&p2_top20_dir)
            .expect("warm-start from p2 top20");
    }
    let exact_batch_size = 8_usize;
    let exact_epochs = 2_usize;
    let exact_peak_lr = 1.0e-4_f32;
    let mut rl_exact = RlTrainer::new(
        sft_trainer,
        RlConfig {
            group_size: 8,
            kl_coef: 0.04,
            entropy_coef: 0.0,
            ..RlConfig::default()
        },
    )
    .expect("init exact rl");

    let total_exact_steps = steps_per_ep * exact_epochs;
    let mut exact_step = 0_usize;
    let mut best_sel_util = f64::NEG_INFINITY;
    let best_exact_dir = data_dir.join("lora_e2b_top20_sft_exact_rl_best");

    for ep in 0..exact_epochs {
        shuffle_indices(&mut order, 900 + ep as u64);
        let t_ep = Instant::now();
        let mut rew_sum = 0.0_f64;
        let mut kl_sum = 0.0_f64;
        let mut n_batches = 0_usize;
        for chunk in order.chunks(exact_batch_size) {
            let batch_ex: Vec<&LoraExample> = chunk.iter().map(|&i| &train_ex[i]).collect();
            let batch_ref: Vec<&[f32]> =
                chunk.iter().map(|&i| train_ref_lps[i].as_slice()).collect();
            let lr = cosine_lr(exact_step, total_exact_steps, 8, exact_peak_lr);
            let st = rl_exact
                .step_batch_exact(&batch_ex, Some(&batch_ref), lr, |bi, num_opts| {
                    let truth = batch_ex[bi].target;
                    (0..num_opts).map(|a| asymmetric_reward(truth, a)).collect()
                })
                .expect("exact rl step");
            rew_sum += st.mean_reward;
            kl_sum += st.mean_kl;
            n_batches += 1;
            exact_step += 1;
        }
        let ep_s = t_ep.elapsed().as_secs_f64();
        println!(
            "  ExactRL Ep {}/{exact_epochs} ({ep_s:.1}s, {:.1} ms/prompt): train_exp_util={:+.4} \
             mean_kl={:.4}",
            ep + 1,
            ep_s * 1000.0 / (train_ex.len() as f64),
            rew_sum / (n_batches as f64),
            kl_sum / (n_batches as f64),
        );
        let (sel_rep, _) = eval_utility(rl_exact.trainer_mut(), &select_ex, None, false);
        let (test_rep, _) =
            eval_utility(rl_exact.trainer_mut(), &test_ex, Some(&test_ref_lps), false);
        print_report(&format!("Phase 3B ExactRL Ep{} (sel)", ep + 1), &sel_rep);
        print_report(&format!("Phase 3B ExactRL Ep{} (test)", ep + 1), &test_rep);
        if sel_rep.greedy_utility > best_sel_util {
            best_sel_util = sel_rep.greedy_utility;
            rl_exact
                .trainer()
                .export_peft(&best_exact_dir, "banking77-asymmetric-sft-exact-rl")
                .expect("export exact rl");
        }
    }
    println!(
        "\nSaved best SFT+ExactRL PEFT adapter to {}",
        best_exact_dir.display()
    );
}
