//! Phase 0 medium-scale benchmark (`clade:DES-466`): Banking77 (77 real banking support intent
//! classes, 1,540 stratified train + 385 stratified held-out test) on Apple Silicon / CUDA.
//!
//! Measures the exact sample-size phase transition (`N = 231 -> 616 -> 1,540`) across:
//! - Zero-Shot E2B
//! - TempOnly (1 param, Bayesian MAP calibrated)
//! - LinearResidual (`~118K` params)
//! - MlpResidual `H=64` (`~103K` params)
//! - MlpResidual `H=256` (`~413K` params, `grad` `decision_heads.py` recipe)
//! - AutoSelect (1-SE paired-difference guarded)
//!
//! Caches extracted `(h, capped_logits)` features to `BANKING77_DIR/e2b_features_cache.bin` so
//! re-running head ablations takes seconds.
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(
    clippy::disallowed_methods,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stdout
)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use serde::Deserialize;
use tensa_strands_decider::{
    CriteriaValue, DecideRequest, EvalMetrics, HeadArch, HeadExample, HeadInit, HeadTarget,
    HeadTrainConfig, OrderedMap, QuestionKind, QuestionSpec, StrandsDeciderModel,
    evaluate_zero_shot, fit_head,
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

fn write_cache(path: &Path, base_t: f32, d: usize, k: usize, examples: &[HeadExample]) {
    let mut buf = Vec::with_capacity(16 + examples.len() * (4 + (d + k) * 4));
    buf.extend_from_slice(&(examples.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(d as u32).to_le_bytes());
    buf.extend_from_slice(&(k as u32).to_le_bytes());
    buf.extend_from_slice(&base_t.to_le_bytes());
    for ex in examples {
        let cls = match ex.target {
            HeadTarget::Class(c) => c as u32,
            HeadTarget::Noul(_) => 0,
        };
        buf.extend_from_slice(&cls.to_le_bytes());
        for &v in &ex.hidden {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &ex.capped_logits {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, buf).expect("write feature cache");
}

fn read_cache(path: &Path) -> Option<(f32, Vec<HeadExample>)> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 16 {
        return None;
    }
    let n = u32::from_le_bytes(bytes[0..4].try_into().ok()?) as usize;
    let d = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
    let k = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    let base_t = f32::from_le_bytes(bytes[12..16].try_into().ok()?);
    let stride = 4 + (d + k) * 4;
    if bytes.len() != 16 + n * stride {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    let mut off = 16;
    for _ in 0..n {
        let cls = u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?) as usize;
        off += 4;
        let mut hidden = Vec::with_capacity(d);
        for _ in 0..d {
            hidden.push(f32::from_le_bytes(bytes[off..off + 4].try_into().ok()?));
            off += 4;
        }
        let mut capped_logits = Vec::with_capacity(k);
        for _ in 0..k {
            capped_logits.push(f32::from_le_bytes(bytes[off..off + 4].try_into().ok()?));
            off += 4;
        }
        out.push(HeadExample {
            hidden,
            capped_logits,
            target: HeadTarget::Class(cls),
        });
    }
    Some((base_t, out))
}

fn extract_or_load(
    data_dir: &Path,
    labels: &[String],
    train_rows: &[DataRow],
    test_rows: &[DataRow],
) -> (f32, Vec<HeadExample>, Vec<HeadExample>) {
    let cache_tr = data_dir.join("e2b_train_1540.bin");
    let cache_te = data_dir.join("e2b_test_385.bin");
    if let (Some((bt, tr)), Some((_, te))) = (read_cache(&cache_tr), read_cache(&cache_te))
        && tr.len() == train_rows.len()
        && te.len() == test_rows.len()
    {
        println!(
            "Loaded cached E2B features ({} train + {} test, base_temp={bt:.4})",
            tr.len(),
            te.len()
        );
        return (bt, tr, te);
    }

    let model_dir = std::env::var("STRANDS_DECIDER_DIR")
        .map(PathBuf::from)
        .ok()
        .or_else(|| find_hf_snapshot("StrandsAgents--strands-decider-E2B-gemma4-v2-2611"))
        .expect("strands-decider-E2B-gemma4-v2-2611 not found in HF cache");
    let (dev, backend_label) = open_backend();
    let t_load = Instant::now();
    let model = StrandsDeciderModel::load(dev, &model_dir).expect("load E2B");
    let base_t = model.config().decision.temperature;
    let d = model.config().text.hidden_size;
    println!(
        "[{backend_label}] Loaded E2B in {:.2}s ({:.2} GiB, D={d}, K={})",
        t_load.elapsed().as_secs_f64(),
        model.memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        labels.len()
    );

    let extract_split = |name: &str, rows: &[DataRow]| -> Vec<HeadExample> {
        let t0 = Instant::now();
        let mut out = Vec::with_capacity(rows.len());
        for (idx, row) in rows.iter().enumerate() {
            let req = build_request(&row.text, labels);
            let feats = model.extract_features(&req).expect("extract_features");
            let f = &feats[0];
            out.push(HeadExample {
                hidden: f.hidden.clone(),
                capped_logits: f.capped_logits.clone(),
                target: HeadTarget::Class(row.label),
            });
            if (idx + 1) % 250 == 0 || idx + 1 == rows.len() {
                let elapsed = t0.elapsed().as_secs_f64();
                println!(
                    "  [{name}] {}/{} ({:.1} ms/item, {:.1}s elapsed)",
                    idx + 1,
                    rows.len(),
                    (elapsed * 1000.0) / ((idx + 1) as f64),
                    elapsed
                );
            }
        }
        out
    };

    let tr = extract_split("train", train_rows);
    let te = extract_split("test", test_rows);
    write_cache(&cache_tr, base_t, d, labels.len(), &tr);
    write_cache(&cache_te, base_t, d, labels.len(), &te);
    (base_t, tr, te)
}

fn print_row(name: &str, m: EvalMetrics, fit_ms: f64, note: &str) {
    println!(
        "{:<26} | {:>6.1}% | {:>7.1}% | {:>7.4} | {:>7.4} | {:>7.4} | {:>8.1} | {}",
        name,
        m.accuracy * 100.0,
        m.macro_f1 * 100.0,
        m.nll,
        m.brier,
        m.ece,
        fit_ms,
        note,
    );
}

fn main() {
    let data_dir = std::env::var("BANKING77_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("data/banking77"));
    let mut label_rows: Vec<LabelRow> = load_jsonl(&data_dir.join("labels.jsonl"));
    label_rows.sort_by_key(|r| r.label);
    let labels: Vec<String> = label_rows.into_iter().map(|r| r.label_text).collect();
    assert_eq!(labels.len(), 77);

    let train_rows: Vec<DataRow> = load_jsonl(&data_dir.join("train_1540.jsonl"));
    let test_rows: Vec<DataRow> = load_jsonl(&data_dir.join("test_385.jsonl"));
    let (base_t, all_train, test_ex) = extract_or_load(&data_dir, &labels, &train_rows, &test_rows);

    let zs_test = evaluate_zero_shot(QuestionKind::Choice, 77, base_t, &test_ex).expect("zs");

    // `train_1540.jsonl` is ordered by `(rn, label)` (rn = 1..=20, label = 0..77).
    // Taking `per_class * 77` gives an exact balanced stratified subset!
    // Within each tier, reserve the last `sel_per_class` rows per class as the stratified selection
    // fold (strictly disjoint from train and strictly disjoint from the fixed 385-item test set).
    let tiers: [(usize, usize); 3] = [(3, 1), (8, 2), (20, 4)];

    for (total_per_cls, sel_per_cls) in tiers {
        let train_per_cls = total_per_cls - sel_per_cls;
        let train_slice = &all_train[..train_per_cls * 77];
        let sel_slice = &all_train[train_per_cls * 77..total_per_cls * 77];

        println!(
            "\n========================================================================================================="
        );
        println!(
            "BANKING77 (77 classes) | N_total={} (train={}, select={}) -> Held-Out Test N={}",
            total_per_cls * 77,
            train_slice.len(),
            sel_slice.len(),
            test_ex.len()
        );
        println!(
            "========================================================================================================="
        );
        println!(
            "{:<26} | {:>7} | {:>8} | {:>7} | {:>7} | {:>7} | {:>8} | Detail",
            "Method", "Acc", "MacroF1", "NLL", "Brier", "ECE", "Fit ms"
        );
        println!("{}", "-".repeat(105));
        print_row("Zero-Shot E2B", zs_test, 0.0, "baseline");

        let specs: [(&str, Vec<HeadArch>, Vec<f32>, f32); 5] = [
            ("TempOnly (1 param)", vec![HeadArch::TempOnly], vec![], 0.0),
            (
                "LinearResidual (~118K)",
                vec![HeadArch::LinearResidual],
                vec![1e-3, 3e-3],
                2e-2,
            ),
            (
                "MlpResidual H=64 (~103K)",
                vec![HeadArch::MlpResidual {
                    hidden_dim: 64,
                    dropout: 0.20,
                    init: HeadInit::Residual,
                }],
                vec![1e-3, 3e-3],
                2e-2,
            ),
            (
                "MlpResidual H=256 (grad)",
                vec![
                    HeadArch::MlpResidual {
                        hidden_dim: 256,
                        dropout: 0.15,
                        init: HeadInit::Residual,
                    },
                    HeadArch::MlpResidual {
                        hidden_dim: 256,
                        dropout: 0.15,
                        init: HeadInit::Cold,
                    },
                ],
                vec![3e-4, 1e-3],
                1e-2,
            ),
            (
                "AutoSelect (1-SE guard)",
                vec![
                    HeadArch::TempOnly,
                    HeadArch::LinearResidual,
                    HeadArch::MlpResidual {
                        hidden_dim: 64,
                        dropout: 0.20,
                        init: HeadInit::Residual,
                    },
                    HeadArch::MlpResidual {
                        hidden_dim: 256,
                        dropout: 0.15,
                        init: HeadInit::Residual,
                    },
                ],
                vec![1e-3, 3e-3],
                2e-2,
            ),
        ];

        for (name, archs, lrs, wd) in specs {
            let mut cfg =
                HeadTrainConfig::default_for(QuestionKind::Choice, labels.clone(), base_t);
            cfg.candidates = archs;
            cfg.lrs = lrs;
            cfg.weight_decay = wd;
            cfg.batch_size = 64;
            cfg.max_epochs = 60;
            cfg.patience = 10;
            cfg.seed = 42;
            let (head, rep) =
                fit_head("intent", train_slice, Some(sel_slice), &cfg).expect("fit_head");
            let test_m = head.evaluate(&test_ex).expect("evaluate");
            let note = format!(
                "{:?}@e{}/T={:.2}",
                rep.best_arch, rep.best_epoch, rep.fitted_temperature
            );
            print_row(name, test_m, rep.elapsed_ms, &note);
        }
    }
}
