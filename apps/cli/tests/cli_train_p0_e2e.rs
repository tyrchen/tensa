//! End-to-End CLI tests for Training P0 Deliverable 7 (`tensa train full` full parity with
//! `tensa train sft` & `tensa train auto` exact `config.json` param counting + auto flags).
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_possible_truncation
)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};
use serde_json::json;
use tempfile::TempDir;

const TENSA_BIN: &str = env!("CARGO_BIN_EXE_tensa");

fn run_tensa(home: &Path, args: &[&str]) -> Output {
    let mut cmd = Command::new(TENSA_BIN);
    cmd.env("HOME", home)
        .env("HF_HOME", home.join("hf_home"))
        .env("HF_HUB_CACHE", home.join("hf_home").join("hub"))
        .env("HF_HUB_OFFLINE", "1")
        .env("TENSA_TRAIN_DB", home.join("train_runs.db"))
        .env("NO_COLOR", "1")
        .env_remove("HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN")
        .env_remove("TENSA_URL")
        .env_remove("TENSA_DECIDER_ADAPTERS")
        .args(args);
    cmd.output().expect("spawn tensa")
}

fn bf16_bytes(n: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        let v = bf16::from_f32((u * 2.0 - 1.0) * scale);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_ones_bytes(n: usize) -> Vec<u8> {
    let one = bf16::from_f32(1.0).to_le_bytes();
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        out.extend_from_slice(&one);
    }
    out
}

/// Builds a tiny, complete, valid offline HuggingFace Causal LM directory (`config.json`,
/// `tokenizer.json`, `model.safetensors`) with 2 layers, D=32, inter=64, H=4:2, V=64.
fn write_full_synthetic_hf_model(root: &Path) -> PathBuf {
    let dir = root.join("tiny_qwen3");
    fs::create_dir_all(&dir).expect("mkdir model");

    let vocab_size = 64usize;
    let d = 32usize;
    let inter = 64usize;
    let n_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 8usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let num_layers = 2usize;

    let mut vocab = BTreeMap::new();
    let base_tokens = [
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "system",
        "user",
        "assistant",
        "hello",
        "world",
        "rust",
        "tensa",
        "fast",
        "gpu",
        "train",
        "full",
        "answer",
        "yes",
        "no",
        "ok",
    ];
    for (idx, tok) in base_tokens.iter().enumerate() {
        vocab.insert((*tok).to_owned(), idx as u32);
    }
    for i in base_tokens.len()..vocab_size {
        vocab.insert(format!("tok_{i}"), i as u32);
    }

    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string_pretty(&tok_json).unwrap(),
    )
    .expect("write tokenizer.json");

    let cfg_json = json!({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": d,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 256,
        "tie_word_embeddings": false,
        "bos_token_id": 1,
        "eos_token_id": 2
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_json).unwrap(),
    )
    .expect("write config.json");

    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".to_owned(),
            vec![vocab_size, d],
            bf16_bytes(vocab_size * d, 1, 0.15),
        ),
        ("model.norm.weight".to_owned(), vec![d], bf16_ones_bytes(d)),
        (
            "lm_head.weight".to_owned(),
            vec![vocab_size, d],
            bf16_bytes(vocab_size * d, 2, 0.15),
        ),
    ];
    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        let seed_base = (l as u64 + 1) * 100;
        owned.push((
            format!("{p}.input_layernorm.weight"),
            vec![d],
            bf16_ones_bytes(d),
        ));
        owned.push((
            format!("{p}.self_attn.q_proj.weight"),
            vec![q_dim, d],
            bf16_bytes(q_dim * d, seed_base + 1, 0.12),
        ));
        owned.push((
            format!("{p}.self_attn.k_proj.weight"),
            vec![kv_dim, d],
            bf16_bytes(kv_dim * d, seed_base + 2, 0.12),
        ));
        owned.push((
            format!("{p}.self_attn.v_proj.weight"),
            vec![kv_dim, d],
            bf16_bytes(kv_dim * d, seed_base + 3, 0.12),
        ));
        owned.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![d, q_dim],
            bf16_bytes(d * q_dim, seed_base + 4, 0.12),
        ));
        owned.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![d],
            bf16_ones_bytes(d),
        ));
        owned.push((
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter, d],
            bf16_bytes(inter * d, seed_base + 5, 0.12),
        ));
        owned.push((
            format!("{p}.mlp.up_proj.weight"),
            vec![inter, d],
            bf16_bytes(inter * d, seed_base + 6, 0.12),
        ));
        owned.push((
            format!("{p}.mlp.down_proj.weight"),
            vec![d, inter],
            bf16_bytes(d * inter, seed_base + 7, 0.12),
        ));
    }

    let mut views = BTreeMap::new();
    for (name, shape, bytes) in &owned {
        views.insert(
            name.as_str(),
            TensorView::new(StDtype::BF16, shape.clone(), bytes).expect("view"),
        );
    }
    let st_bytes = safetensors::serialize(&views, None).expect("serialize");
    fs::write(dir.join("model.safetensors"), st_bytes).expect("write model.safetensors");
    dir
}

fn write_sft_jsonl(path: &Path, count: usize) {
    let mut lines = String::new();
    for i in 0..count {
        let row = json!({
            "messages": [
                {"role": "user", "content": format!("hello rust tensa tok_{}", 20 + (i % 10))},
                {"role": "assistant", "content": format!("fast gpu train full answer yes tok_{}", 30 + (i % 10))}
            ]
        });
        lines.push_str(&row.to_string());
        lines.push('\n');
    }
    fs::write(path, lines).expect("write sft jsonl");
}

#[test]
fn test_cli_train_full_parity_and_train_auto_flags_e2e() {
    let tmp = TempDir::new().expect("tempdir");
    let model_dir = write_full_synthetic_hf_model(tmp.path());
    let train_jsonl = tmp.path().join("train.jsonl");
    let eval_jsonl = tmp.path().join("eval.jsonl");
    write_sft_jsonl(&train_jsonl, 6);
    write_sft_jsonl(&eval_jsonl, 2);

    // 1. `tensa train auto --dry-run` with new auto flags + local model config.json
    let auto_out = tmp.path().join("auto_out");
    let res_auto = run_tensa(
        tmp.path(),
        &[
            "train",
            "auto",
            "--data",
            &train_jsonl.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--out",
            &auto_out.to_string_lossy(),
            "--micro-batch",
            "auto",
            "--pack-tokens",
            "auto",
            "--checkpointing",
            "auto",
            "--dry-run",
        ],
    );
    let auto_stdout = String::from_utf8_lossy(&res_auto.stdout);
    let auto_stderr = String::from_utf8_lossy(&res_auto.stderr);
    assert!(
        res_auto.status.success(),
        "train auto --dry-run failed:\nstdout={auto_stdout}\nstderr={auto_stderr}"
    );
    assert!(
        auto_stdout.contains("tensa train auto"),
        "stdout={auto_stdout}"
    );

    // 2. End-to-end synthetic `tensa train full` exercising full SFT feature parity:
    //    `--micro-batch`, `--pack-tokens`, `--checkpointing selective`, `--eval-data`,
    //    `MetricsWriter` (`metrics.jsonl`), `TrainRunStore`, and intra-epoch tok/s + TF/s + ETA.
    let full_out = tmp.path().join("full_out");
    let res_full = run_tensa(
        tmp.path(),
        &[
            "train",
            "full",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &train_jsonl.to_string_lossy(),
            "--eval-data",
            &eval_jsonl.to_string_lossy(),
            "--out",
            &full_out.to_string_lossy(),
            "--epochs",
            "2",
            "--batch",
            "4",
            "--micro-batch",
            "2",
            "--pack-tokens",
            "128",
            "--checkpointing",
            "selective",
            "--optim-8bit",
            "--max-seq-len",
            "64",
            "--lr",
            "1e-4",
        ],
    );
    let full_stdout = String::from_utf8_lossy(&res_full.stdout);
    let full_stderr = String::from_utf8_lossy(&res_full.stderr);
    // On headless Linux CI runners compiled with `--features cuda` but no physical NVIDIA GPU,
    // `tensa train full` returns a clean NoDevice error after `train auto --dry-run` succeeds.
    if !res_full.status.success()
        && !cfg!(target_os = "macos")
        && full_stderr.contains("failed to initialize default GPU backend")
    {
        return;
    }
    assert!(
        res_full.status.success(),
        "train full failed:\nstdout={full_stdout}\nstderr={full_stderr}"
    );
    assert!(
        full_stdout.contains("ckpt=selective (resolved=selective)"),
        "expected selective checkpointing banner, got:\n{full_stdout}"
    );
    assert!(
        full_stdout.contains("tok/s")
            && full_stdout.contains("TF/s")
            && full_stdout.contains("eta="),
        "expected intra-epoch progress with tok/s, TF/s, and eta, got:\n{full_stdout}"
    );
    assert!(
        full_stdout.contains("initial eval") && full_stdout.contains("[val epoch"),
        "expected initial and epoch eval logs, got:\n{full_stdout}"
    );

    // Verify exported safetensors checkpoint & preserved `metrics.jsonl`
    assert!(full_out.join("config.json").exists(), "missing config.json");
    let metrics_path = full_out.join("metrics.jsonl");
    assert!(metrics_path.exists(), "missing metrics.jsonl in full_out");
    let metrics_txt = fs::read_to_string(&metrics_path).expect("read metrics.jsonl");
    assert!(
        metrics_txt.contains("\"phase\":\"train\"") && metrics_txt.contains("\"phase\":\"eval\""),
        "expected both train and eval records in metrics.jsonl, got:\n{metrics_txt}"
    );

    // Verify `TrainRunStore` recorded the `full` run cleanly
    let runs_res = run_tensa(tmp.path(), &["train", "runs", "--json"]);
    let runs_stdout = String::from_utf8_lossy(&runs_res.stdout);
    assert!(
        runs_res.status.success(),
        "train runs failed: {}",
        String::from_utf8_lossy(&runs_res.stderr)
    );
    assert!(
        runs_stdout.contains("\"full\"") && runs_stdout.contains("succeeded"),
        "expected succeeded `full` run in TrainRunStore, got:\n{runs_stdout}"
    );
}
