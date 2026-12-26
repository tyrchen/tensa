//! Phase 2 real-hardware benchmark (`clade:DES-466`): Pure-Rust zero-PyTorch 35-layer static LoRA
//! training on Gemma 4 E2B (`StrandsAgents/strands-decider-E2B-gemma4-v2-2611`) for Banking77
//! (77 classes, `train=1,232`, `select=308`, fixed held-out `test=385`).
//!
//! Uses the exact same prompt template, stratified data split, and calibration metrics
//! (`Accuracy`, `Macro-F1`, `NLL`, `Brier`, `ECE`) as Phase 0 (`phase0_banking77_bench.rs`) for a
//! direct apples-to-apples comparison on Apple Silicon Metal 4 NAX / NVIDIA CUDA SM80+.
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
    BaseQuantMode, CriteriaValue, DecideRequest, EvalMetrics, HeadArch, HeadExample, HeadTarget,
    HeadTrainConfig, LoraConfig, LoraExample, LoraTarget, LoraTrainer, OrderedMap, QuestionKind,
    QuestionSpec, StrandsDeciderModel, compute_metrics, fit_head,
};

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
fn open_backend() -> (Arc<tensa_cuda::CudaContext>, String) {
    use tensa_core::Backend as _;
    let ctx = Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("CudaContext"));
    let label = format!("CUDA ({})", ctx.device_name());
    (ctx, label)
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
fn open_backend() -> (Arc<tensa_metal::MetalContext>, String) {
    (
        Arc::new(tensa_metal::MetalContext::new().expect("MetalContext")),
        "Apple Metal 4 NAX".to_string(),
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

fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse::<T>().ok())
        .unwrap_or(default)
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

fn eval_split_with_logits<B: tensa_strands_decider::StrandsDeciderBackend>(
    trainer: &mut LoraTrainer<B>,
    examples: &[LoraExample],
    softcap: f32,
) -> (EvalMetrics, Vec<HeadExample>, f64) {
    let t0 = Instant::now();
    let mut all_probs = Vec::with_capacity(examples.len());
    let mut all_targets = Vec::with_capacity(examples.len());
    let mut head_ex = Vec::with_capacity(examples.len());
    for ex in examples {
        let out = trainer.forward_example(ex).expect("forward_example");
        let capped: Vec<f32> = out
            .raw_logits
            .iter()
            .map(|&z| (z / softcap).tanh() * softcap)
            .collect();
        all_probs.push(out.probs);
        all_targets.push(HeadTarget::Class(ex.target));
        head_ex.push(HeadExample {
            hidden: vec![0.0_f32; 1],
            capped_logits: capped,
            target: HeadTarget::Class(ex.target),
        });
    }
    let m = compute_metrics(QuestionKind::Choice, 77, &all_probs, &all_targets);
    (m, head_ex, t0.elapsed().as_secs_f64())
}

fn calibrate_temp_on_select(
    labels: &[String],
    base_temp: f32,
    sel_ex: &[HeadExample],
    test_ex: &[HeadExample],
) -> (EvalMetrics, f32) {
    let mut cfg = HeadTrainConfig::default_for(QuestionKind::Choice, labels.to_vec(), base_temp);
    cfg.candidates = vec![HeadArch::TempOnly];
    let (cal_head, _) =
        fit_head("intent", sel_ex, Some(sel_ex), &cfg).expect("fit post-LoRA TempOnly");
    let cal_probs: Vec<Vec<f64>> = test_ex
        .iter()
        .map(|e| {
            cal_head
                .predict_probs(&e.hidden, &e.capped_logits)
                .expect("cal pred")
        })
        .collect();
    let cal_targets: Vec<HeadTarget> = test_ex.iter().map(|e| e.target).collect();
    (
        compute_metrics(QuestionKind::Choice, 77, &cal_probs, &cal_targets),
        cal_head.temperature,
    )
}

fn eval_split<B: tensa_strands_decider::StrandsDeciderBackend>(
    trainer: &mut LoraTrainer<B>,
    examples: &[LoraExample],
) -> (EvalMetrics, f64) {
    let t0 = Instant::now();
    let mut all_probs = Vec::with_capacity(examples.len());
    let mut all_targets = Vec::with_capacity(examples.len());
    for ex in examples {
        let out = trainer.forward_example(ex).expect("forward_example");
        all_probs.push(out.probs);
        all_targets.push(HeadTarget::Class(ex.target));
    }
    let m = compute_metrics(QuestionKind::Choice, 77, &all_probs, &all_targets);
    (m, t0.elapsed().as_secs_f64())
}

fn main() {
    let data_dir = std::env::var("BANKING77_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("data/banking77"));
    let model_dir = std::env::var("STRANDS_DECIDER_DIR")
        .map(PathBuf::from)
        .ok()
        .or_else(|| find_hf_snapshot("StrandsAgents--strands-decider-E2B-gemma4-v2-2611"))
        .expect("strands-decider-E2B-gemma4-v2-2611 not found in HF cache");

    let rank: usize = env_parse("LORA_RANK", 16);
    let alpha: f32 = env_parse("LORA_ALPHA", (rank * 2) as f32);
    let epochs: usize = env_parse("LORA_EPOCHS", 3);
    let grad_accum: usize = env_parse("LORA_BATCH", 8);
    let micro_batch: usize = env_parse("LORA_MICRO_BATCH", 1).max(1);
    let ckpt_seq: usize = env_parse("LORA_CKPT_SEQ", 1024);
    let peak_lr: f32 = env_parse("LORA_LR", 1.5e-4);
    let weight_decay: f32 = env_parse("LORA_WD", 0.01);
    let max_examples: usize = env_parse("LORA_MAX_EXAMPLES", 0);
    let layer_mode = std::env::var("LORA_LAYERS").unwrap_or_else(|_| "all".to_owned());
    let quant_str = std::env::var("LORA_QUANT").unwrap_or_else(|_| "bf16".to_owned());
    let group_size: u32 = env_parse("LORA_GROUP_SIZE", 64);
    let quant_mode = match quant_str.as_str() {
        "q4" | "Q4" => BaseQuantMode::Q4 { group_size },
        "q8" | "Q8" => BaseQuantMode::Q8 { group_size },
        _ => BaseQuantMode::Bf16,
    };

    let mut label_rows: Vec<LabelRow> = load_jsonl(&data_dir.join("labels.jsonl"));
    label_rows.sort_by_key(|r| r.label);
    let labels: Vec<String> = label_rows.into_iter().map(|r| r.label_text).collect();
    assert_eq!(labels.len(), 77);

    let train_rows: Vec<DataRow> = load_jsonl(&data_dir.join("train_1540.jsonl"));
    let test_rows: Vec<DataRow> = load_jsonl(&data_dir.join("test_385.jsonl"));

    let (dev, backend_label) = open_backend();
    let t_load = Instant::now();
    let model = Arc::new(
        StrandsDeciderModel::load_with_quant(dev, &model_dir, quant_mode).expect("load E2B"),
    );
    let num_layers = model.config().text.num_hidden_layers;
    let first_shared = model.config().text.first_kv_shared_layer();
    println!(
        "[{backend_label}] Loaded Gemma 4 E2B ({quant_mode:?}) in {:.2}s | base_mem={:.2} GiB \
         (linear_mem={:.2} GiB) | layers={} (kv_shared={first_shared}..{num_layers})",
        t_load.elapsed().as_secs_f64(),
        model.memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        model.linear_memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        num_layers,
    );

    // Pre-tokenize all splits (exact Phase 0 N=1,540 split: 16/class train, 4/class select, 5/class
    // test)
    let t_tok = Instant::now();
    let to_examples = |rows: &[DataRow]| -> Vec<LoraExample> {
        rows.iter()
            .map(|r| {
                let req = build_request(&r.text, &labels);
                LoraExample::from_request(&model, &req, r.label).expect("tokenize example")
            })
            .collect()
    };
    let mut train_ex = to_examples(&train_rows[..16 * 77]);
    let select_ex = to_examples(&train_rows[16 * 77..20 * 77]);
    let test_ex = to_examples(&test_rows);
    if max_examples > 0 && max_examples < train_ex.len() {
        train_ex.truncate(max_examples);
    }
    let avg_seq: f64 =
        train_ex.iter().map(|e| e.seq_len() as f64).sum::<f64>() / (train_ex.len() as f64);
    let max_seq: usize = train_ex.iter().map(LoraExample::seq_len).max().unwrap_or(0);
    println!(
        "Tokenized in {:.2}s | train={} select={} test={} | avg_seq={avg_seq:.1} \
         max_seq={max_seq} (state~{:.1}, q~{:.1})",
        t_tok.elapsed().as_secs_f64(),
        train_ex.len(),
        select_ex.len(),
        test_ex.len(),
        train_ex
            .iter()
            .map(|e| e.state_ids.len() as f64)
            .sum::<f64>()
            / (train_ex.len() as f64),
        train_ex
            .iter()
            .map(|e| e.question_ids.len() as f64)
            .sum::<f64>()
            / (train_ex.len() as f64),
    );

    let layer_range = match layer_mode.as_str() {
        "top20" | "shared" => Some((first_shared, num_layers)),
        "bottom15" | "non_shared" => Some((0, first_shared)),
        _ => None,
    };
    let lora_plus_ratio: f32 = std::env::var("LORA_PLUS_B_LR_RATIO")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let lora_cfg = LoraConfig {
        rank,
        alpha,
        targets: LoraTarget::all(),
        layer_range,
        seed: 42,
        weight_decay,
        grad_clip_norm: 1.0,
        checkpoint_threshold_seq: ckpt_seq,
        lora_plus_b_lr_ratio: lora_plus_ratio,
        ..LoraConfig::default()
    };
    let mut trainer = LoraTrainer::new(Arc::clone(&model), lora_cfg).expect("init LoraTrainer");
    println!(
        "Initialized LoraTrainer | layers={layer_mode} rank={rank} alpha={alpha} \
         lora_plus={lora_plus_ratio:.1}x | trainable_params={:.2}M | trainer_mem={:.1} MiB | \
         total_mem={:.2} GiB",
        trainer.trainable_param_count() as f64 / 1e6,
        trainer.trainer_memory_bytes() as f64 / (1024.0 * 1024.0),
        (model.memory_bytes() + trainer.trainer_memory_bytes()) as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    // Level 2 sanity check: Step-0 LoRA (B=0) must match StrandsDeciderModel::forward_token_ids
    let ex0 = &test_ex[0];
    let zs_ref = model
        .forward_token_ids(
            &ex0.state_ids,
            &[ex0.question_ids.as_slice()],
            &[ex0.num_options],
        )
        .expect("zs_ref");
    let step0 = trainer.forward_example(ex0).expect("step0");
    let max_prob_diff = step0
        .probs
        .iter()
        .zip(&zs_ref[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!("Level-2 Step-0 parity vs zero-shot E2B: max_prob_diff={max_prob_diff:.6}");
    assert!(
        max_prob_diff < 1e-3,
        "Step-0 LoRA drifted from zero-shot E2B: max_prob_diff={max_prob_diff}"
    );

    // Zero-shot baseline on select (skip full 385 eval if smoke test)
    if max_examples == 0 {
        let (zs_sel, zs_sec) = eval_split(&mut trainer, &select_ex);
        println!(
            "Step-0 Select ({}): Acc={:.1}% Macro-F1={:.1}% NLL={:.4} Brier={:.4} ECE={:.4} \
             ({:.1} ms/ex)",
            select_ex.len(),
            zs_sel.accuracy * 100.0,
            zs_sel.macro_f1 * 100.0,
            zs_sel.nll,
            zs_sel.brier,
            zs_sel.ece,
            (zs_sec * 1000.0) / (select_ex.len() as f64),
        );
    }

    let steps_per_epoch = train_ex.len().div_ceil(grad_accum);
    let total_steps = steps_per_epoch * epochs;
    let warmup_steps = (total_steps / 10).max(1);
    let best_dir = if matches!(quant_mode, BaseQuantMode::Bf16) {
        data_dir.join(format!("lora_e2b_{layer_mode}_r{rank}_best"))
    } else {
        data_dir.join(format!("lora_e2b_{layer_mode}_{quant_str}_r{rank}_best"))
    };
    let eval_only: usize = env_parse("LORA_EVAL_ONLY", 0);
    let softcap = model.config().decision.final_logit_softcapping;
    let base_temp = model.config().decision.temperature;

    if eval_only != 0 {
        trainer
            .load_peft(&best_dir)
            .expect("load existing best peft");
        let (sel_m, sel_head_ex, sel_sec) =
            eval_split_with_logits(&mut trainer, &select_ex, softcap);
        let (test_m, test_head_ex, test_sec) =
            eval_split_with_logits(&mut trainer, &test_ex, softcap);
        let (cal_test_m, cal_t) =
            calibrate_temp_on_select(&labels, base_temp, &sel_head_ex, &test_head_ex);
        println!(
            "Reloaded {best_dir:?} | Select ({:.1}s): Acc={:.1}% NLL={:.4} ECE={:.4}",
            sel_sec,
            sel_m.accuracy * 100.0,
            sel_m.nll,
            sel_m.ece,
        );
        println!(
            "  Held-out Test Raw ({:.1}s):       Acc={:.1}% | Macro-F1={:.1}% | NLL={:.4} | \
             Brier={:.4} | ECE={:.4}",
            test_sec,
            test_m.accuracy * 100.0,
            test_m.macro_f1 * 100.0,
            test_m.nll,
            test_m.brier,
            test_m.ece,
        );
        println!(
            "  Held-out Test +MAP Temp ({cal_t:.3}): Acc={:.1}% | Macro-F1={:.1}% | NLL={:.4} | \
             Brier={:.4} | ECE={:.4}",
            cal_test_m.accuracy * 100.0,
            cal_test_m.macro_f1 * 100.0,
            cal_test_m.nll,
            cal_test_m.brier,
            cal_test_m.ece,
        );
        return;
    }

    println!(
        "\nStarting training: epochs={epochs} batch={grad_accum} micro_batch={micro_batch} \
         ckpt_seq={ckpt_seq} steps/ep={steps_per_epoch} total_steps={total_steps} \
         warmup={warmup_steps} peak_lr={peak_lr:.1e} wd={weight_decay}"
    );

    let mut order: Vec<usize> = (0..train_ex.len()).collect();
    let mut global_step = 0_usize;
    let mut best_sel_nll = f64::INFINITY;
    let mut best_epoch = 0_usize;
    let t_train_start = Instant::now();
    let mut total_tokens_trained = 0_usize;
    let mut total_examples_trained = 0_usize;

    for ep in 1..=epochs {
        shuffle_indices(&mut order, 1000 + ep as u64);
        let t_ep = Instant::now();
        let mut ep_loss_sum = 0.0_f64;
        let mut ep_correct = 0_usize;
        let mut ep_tokens = 0_usize;
        let mut n_done = 0_usize;

        for step_chunk in order.chunks(grad_accum) {
            let step_bs = step_chunk.len();
            let w = 1.0 / (step_bs as f32);
            for mb in step_chunk.chunks(micro_batch) {
                let batch_refs: Vec<&LoraExample> = mb.iter().map(|&idx| &train_ex[idx]).collect();
                let weights = vec![w; batch_refs.len()];
                let stats = trainer
                    .forward_backward_batch(&batch_refs, &weights)
                    .expect("forward_backward_batch");
                for (st, &ex) in stats.iter().zip(&batch_refs) {
                    assert!(
                        st.loss.is_finite(),
                        "non-finite loss at ep={ep} ex={n_done}: {}",
                        st.loss
                    );
                    ep_loss_sum += f64::from(st.loss) * (step_bs as f64);
                    if st.correct {
                        ep_correct += 1;
                    }
                    ep_tokens += ex.seq_len();
                    total_tokens_trained += ex.seq_len();
                    total_examples_trained += 1;
                    n_done += 1;
                }
            }

            let lr = cosine_lr(global_step, total_steps, warmup_steps, peak_lr);
            let opt = trainer.optim_step(lr).expect("optim_step");
            assert!(
                opt.grad_norm.is_finite(),
                "non-finite grad_norm at step {}",
                opt.step
            );
            global_step += 1;

            if global_step == 1 || global_step.is_multiple_of(25) || n_done == order.len() {
                let el = t_ep.elapsed().as_secs_f64();
                println!(
                    "  [ep {ep}/{epochs} step {global_step:>3}/{total_steps}] ex={n_done:>4}/{} \
                     train_loss={:.4} train_acc={:.1}% gnorm={:.2} lr={:.2e} | {:.1} ms/ex ({:.0} \
                     tok/s)",
                    order.len(),
                    ep_loss_sum / (n_done as f64),
                    (ep_correct as f64) * 100.0 / (n_done as f64),
                    opt.grad_norm,
                    lr,
                    (el * 1000.0) / (n_done as f64),
                    (ep_tokens as f64) / el.max(1e-6),
                );
            }
        }

        let ep_sec = t_ep.elapsed().as_secs_f64();
        if max_examples == 0 {
            let (sel_m, sel_sec) = eval_split(&mut trainer, &select_ex);
            let is_best = sel_m.nll < best_sel_nll;
            if is_best {
                best_sel_nll = sel_m.nll;
                best_epoch = ep;
                trainer
                    .export_peft(&best_dir, "banking77-v1")
                    .expect("export best peft");
            }
            println!(
                "==> Epoch {ep} done in {:.1}s ({:.1} ms/ex, {:.0} tok/s) | Select ({}): \
                 Acc={:.1}% Macro-F1={:.1}% NLL={:.4} Brier={:.4} ECE={:.4} ({:.1}s){}",
                ep_sec,
                (ep_sec * 1000.0) / (order.len() as f64),
                (ep_tokens as f64) / ep_sec.max(1e-6),
                select_ex.len(),
                sel_m.accuracy * 100.0,
                sel_m.macro_f1 * 100.0,
                sel_m.nll,
                sel_m.brier,
                sel_m.ece,
                sel_sec,
                if is_best { "  [BEST -> SAVED]" } else { "" },
            );
        } else {
            println!(
                "==> Smoke Epoch {ep} done in {:.2}s ({:.1} ms/ex, {:.0} tok/s)",
                ep_sec,
                (ep_sec * 1000.0) / (order.len() as f64),
                (ep_tokens as f64) / ep_sec.max(1e-6),
            );
        }
    }

    let train_total_sec = t_train_start.elapsed().as_secs_f64();
    println!(
        "\nTraining finished in {:.1}s ({:.1} ms/ex avg, {:.0} tok/s avg, trainer_mem={:.1} MiB)",
        train_total_sec,
        (train_total_sec * 1000.0) / (total_examples_trained.max(1) as f64),
        (total_tokens_trained as f64) / train_total_sec.max(1e-6),
        trainer.trainer_memory_bytes() as f64 / (1024.0 * 1024.0),
    );

    if max_examples == 0 {
        // Reload best-select PEFT checkpoint and evaluate on strictly held-out test_385
        // (both raw LoRA temperature and 1-parameter Bayesian MAP TempOnly fitted on select)!
        trainer.load_peft(&best_dir).expect("reload best peft");
        let (_, sel_head_ex, _) = eval_split_with_logits(&mut trainer, &select_ex, softcap);
        let (test_m, test_head_ex, test_sec) =
            eval_split_with_logits(&mut trainer, &test_ex, softcap);
        let (cal_test_m, cal_t) =
            calibrate_temp_on_select(&labels, base_temp, &sel_head_ex, &test_head_ex);
        println!(
            "\n====================================================================================="
        );
        println!(
            "HELD-OUT BANKING77 TEST ({}) | Best Epoch={best_epoch} (Select NLL={best_sel_nll:.4})",
            test_ex.len()
        );
        println!(
            "  Phase 2 LoRA raw ({layer_mode}, r={rank}):   Acc={:.1}% | Macro-F1={:.1}% | \
             NLL={:.4} | Brier={:.4} | ECE={:.4} (eval {:.1}s)",
            test_m.accuracy * 100.0,
            test_m.macro_f1 * 100.0,
            test_m.nll,
            test_m.brier,
            test_m.ece,
            test_sec,
        );
        println!(
            "  Phase 2 LoRA +MAP Temp ({cal_t:.3}): Acc={:.1}% | Macro-F1={:.1}% | NLL={:.4} | \
             Brier={:.4} | ECE={:.4}",
            cal_test_m.accuracy * 100.0,
            cal_test_m.macro_f1 * 100.0,
            cal_test_m.nll,
            cal_test_m.brier,
            cal_test_m.ece,
        );
        println!(
            "  [Compare Phase 0 Zero-Shot]     Acc=83.9% | Macro-F1=83.4% | NLL=0.5448 | \
             Brier=0.2285 | ECE=0.0546"
        );
        println!(
            "  [Compare Phase 0 AutoSelect]    Acc=88.1% | Macro-F1=87.8% | NLL=0.4035 | \
             Brier=0.1782 | ECE=0.0291"
        );
        println!(
            "  [Compare Phase 0 MlpRes H=256]  Acc=88.6% | Macro-F1=88.4% | NLL=0.4084 | \
             Brier=0.1803 | ECE=0.0295"
        );
        println!(
            "====================================================================================="
        );
    }
}
