//! End-to-End Compiled Binary Test Suite for the `tensa` CLI (`apps/cli`).
//!
//! Invokes the real compiled binary `env!("CARGO_BIN_EXE_tensa")` via `std::process::Command`
//! with isolated `tempfile::tempdir()` home/cache/output directories and `HF_HUB_OFFLINE=1`
//! (zero network, deterministic, zero lingering background daemons).
//!
//! Orthogonal coverage matrix (36 E2E tests):
//! 1. CLI surface (`--version`, `--help`, subcommand `--help`, unknown subcommands, missing/bad
//!    arguments, offline `pull --list`).
//! 2. Local hardware & train scaffolding (`hardware`, `train init`, `train runs` SQLite).
//! 3. `tensa data inspect` & `tensa data pack` (SFT messages, prompt/completion, Alpaca, DPO
//!    behavior, empty/malformed JSONL, duplicates & `--fix-out`, truncation/wiped-assistant &
//!    `--drop-truncated`, exact + normalized train/eval leakage, `.tok.safetensors` roundtrip).
//! 4. `tensa audio-verify` on programmatically generated PCM16 WAVs (clean speech-like harmonic
//!    wave, pure silence, clipped + metallic spike, DC offset, ultra-short + choppy pauses,
//!    missing/empty/corrupt WAV errors, `--gold-dir` duration ratio + `--manifest` speech rate,
//!    multi-directory comparison JSON report).
//! 5. `tensa import-train` on real PyTorch ATen Core IR JSON graphs (CPU MLP convergence +
//!    Safetensors export, warm-start reload & SGD/Lion/Muon optimizers, malformed IR / unsupported
//!    op / missing file / invalid steps rejection, deterministic seed reproducibility).
//! 6. Daemon client (`models`, `ps`, `jobs`, `unload`) unreachable fast-fail & `tensa serve`
//!    pre-bind validation rejections (invalid `--bind`, `--decider-adapter`, `--lm-model`,
//!    `--data-dir`, `--dense-bits`, `--config`).
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

use std::{
    f32::consts::PI,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use serde_json::{Value, json};
use tempfile::TempDir;

const TENSA_BIN: &str = env!("CARGO_BIN_EXE_tensa");

// ===========================================================================
// Test Helpers: Isolated CLI Runner, Synthetic Model Dir, WAV & ATen IR Gen
// ===========================================================================

fn tensa_cmd(home: &Path) -> Command {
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
        .env_remove("TENSA_DECIDER_ADAPTERS");
    cmd
}

fn run_tensa(home: &Path, args: &[&str]) -> Output {
    tensa_cmd(home)
        .args(args)
        .output()
        .expect("failed to spawn tensa binary")
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Builds a tiny self-contained offline Causal LM directory (`config.json` + `tokenizer.json`)
/// using a WordLevel WhitespaceSplit tokenizer so `tensa data inspect` and `tensa data pack` run
/// deterministically with zero network access.
fn write_synthetic_model_dir(root: &Path) -> PathBuf {
    let dir = root.join("synthetic_lm");
    fs::create_dir_all(&dir).expect("create synthetic model dir");

    let mut vocab_words: Vec<String> = vec![
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "system",
        "user",
        "assistant",
        "hello",
        "Hello",
        "world",
        "WORLD",
        "rust",
        "tensa",
        "fast",
        "gpu",
        "answer",
        "yes",
        "no",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "summarize",
        "translate",
        "compute",
        "explain",
        "clean",
        "prompt",
        "reply",
        "ok",
        "done",
        "cat",
        "dog",
        "bird",
        "fish",
        "one",
        "two",
        "three",
        "four",
        "five",
        "question",
        "unique",
        "eval",
        "only",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    for i in 0..80 {
        vocab_words.push(format!("tok{i}"));
    }

    let vocab_size = vocab_words.len();
    let vocab_map: serde_json::Map<String, Value> = vocab_words
        .into_iter()
        .enumerate()
        .map(|(idx, word)| (word, json!(idx)))
        .collect();

    let cfg = json!({
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 2
    });

    let tok_json = json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": vocab_map,
            "unk_token": "<unk>"
        },
        "pre_tokenizer": { "type": "WhitespaceSplit" }
    });

    fs::write(dir.join("config.json"), cfg.to_string()).expect("write config.json");
    fs::write(dir.join("tokenizer.json"), tok_json.to_string()).expect("write tokenizer.json");
    dir
}

/// Writes a valid 16-bit PCM mono WAV file directly with a standard 44-byte RIFF/WAVE header.
fn write_pcm16_wav(path: &Path, sample_rate: u32, samples: &[f32]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create wav parent dir");
    }
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let byte_rate: u32 = sample_rate * u32::from(num_channels) * u32::from(bits_per_sample / 8);
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let data_bytes: u32 = u32::try_from(samples.len() * 2).expect("wav length fits u32");
    let riff_chunk_size: u32 = 36 + data_bytes;

    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_chunk_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes()); // PCM fmt chunk size
    buf.extend_from_slice(&1_u16.to_le_bytes()); // PCM audio format
    buf.extend_from_slice(&num_channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let pcm = (clamped * 32_767.0).round() as i16;
        buf.extend_from_slice(&pcm.to_le_bytes());
    }
    fs::write(path, buf).expect("write wav file");
}

/// Generates a clean speech-like voiced harmonic signal (~150 Hz fundamental + decaying harmonics
/// with gentle prosodic FM modulation and smooth fade-in/out).
fn synth_clean_speech_like(sample_rate: u32, duration_s: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * duration_s) as usize;
    let mut out = Vec::with_capacity(n);
    let mut phase = 0.0_f32;
    for i in 0..n {
        let t = i as f32 / sample_rate as f32;
        // Natural slight pitch contour around 150 Hz (+/- 6 Hz).
        let f0 = 150.0 + 6.0 * (2.0 * PI * 1.3 * t).sin();
        phase += 2.0 * PI * f0 / sample_rate as f32;
        let mut val = 0.0_f32;
        for h in 1..=6 {
            let amp = 0.45 / (h as f32).powf(1.3);
            val += amp * (phase * h as f32).sin();
        }
        // Smooth 20ms fade in/out to avoid click artifacts.
        let fade = (t / 0.02)
            .min(1.0)
            .min(((duration_s - t) / 0.02).clamp(0.0, 1.0));
        out.push((val * 0.55 * fade).clamp(-0.95, 0.95));
    }
    out
}

/// Minimal valid PyTorch ATen Core IR v1 JSON for a 2-layer GELU MLP (`[4, 8] -> [16] -> [4]`).
fn minimal_mlp_ir_json() -> Value {
    json!({
        "formatVersion": 1,
        "modelName": "cli_e2e_mlp",
        "inputs": [
            { "name": "x", "shape": [4, 8], "dtype": "f32" }
        ],
        "params": [
            { "name": "w1", "safetensorsKey": "fc1.weight", "shape": [16, 8], "requiresGrad": true },
            { "name": "b1", "safetensorsKey": "fc1.bias", "shape": [16], "requiresGrad": true },
            { "name": "w2", "safetensorsKey": "fc2.weight", "shape": [4, 16], "requiresGrad": true },
            { "name": "b2", "safetensorsKey": "fc2.bias", "shape": [4], "requiresGrad": true }
        ],
        "buffers": [],
        "nodes": [
            {
                "name": "h1",
                "op": "aten.linear.default",
                "args": [
                    { "kind": "node", "value": "x" },
                    { "kind": "node", "value": "w1" },
                    { "kind": "node", "value": "b1" }
                ],
                "attrs": {}
            },
            {
                "name": "act",
                "op": "aten.gelu.default",
                "args": [ { "kind": "node", "value": "h1" } ],
                "attrs": {}
            },
            {
                "name": "out",
                "op": "aten.linear.default",
                "args": [
                    { "kind": "node", "value": "act" },
                    { "kind": "node", "value": "w2" },
                    { "kind": "node", "value": "b2" }
                ],
                "attrs": {}
            }
        ],
        "outputs": ["out"]
    })
}

// ===========================================================================
// Group 1: Top-level & Subcommand CLI Surface (8 tests)
// ===========================================================================

#[test]
fn test_cli_version_flag_prints_semver() {
    let tmp = TempDir::new().unwrap();
    let out = run_tensa(tmp.path(), &["--version"]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let text = stdout_str(&out);
    assert!(
        text.contains(&format!("tensa {}", env!("CARGO_PKG_VERSION"))),
        "unexpected --version output: {text}"
    );
}

#[test]
fn test_cli_top_level_help_lists_core_subcommands() {
    let tmp = TempDir::new().unwrap();
    let out = run_tensa(tmp.path(), &["--help"]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let help = stdout_str(&out);
    for cmd in [
        "hardware",
        "serve",
        "ps",
        "models",
        "jobs",
        "pull",
        "chat",
        "tts",
        "asr",
        "decide",
        "train",
        "data",
        "audio-verify",
        "import-train",
        "eval",
    ] {
        assert!(
            help.contains(cmd),
            "top-level --help missing `{cmd}`:\n{help}"
        );
    }
}

#[test]
fn test_cli_inference_subcommand_helps() {
    let tmp = TempDir::new().unwrap();
    let cases: &[(&[&str], &str)] = &[
        (&["serve", "--help"], "--bind"),
        (&["chat", "--help"], "--max-tokens"),
        (&["tts", "--help"], "--voice"),
        (&["asr", "--help"], "--format"),
        (&["decide", "--help"], "--noul"),
        (&["models", "--help"], "List all registered models"),
        (&["ps", "--help"], "GPU memory"),
        (&["jobs", "--help"], "--cancel"),
        (&["pull", "--help"], "--list"),
    ];
    for (args, expected) in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(
            out.status.success(),
            "{args:?} failed: {}",
            stderr_str(&out)
        );
        let txt = stdout_str(&out);
        assert!(
            txt.contains(expected),
            "{args:?} help missing `{expected}`:\n{txt}"
        );
    }
}

#[test]
fn test_cli_training_and_data_subcommand_helps() {
    let tmp = TempDir::new().unwrap();
    let cases: &[(&[&str], &str)] = &[
        (&["train", "--help"], "sft"),
        (&["train", "sft", "--help"], "--max-seq-len"),
        (&["train", "dpo", "--help"], "--beta"),
        (&["train", "grpo", "--help"], "--group-size"),
        (&["data", "--help"], "inspect"),
        (&["data", "inspect", "--help"], "--fix-out"),
        (&["data", "pack", "--help"], "--max-seq-len"),
        (&["audio-verify", "--help"], "--max-spike-db"),
        (&["import-train", "--help"], "--out-weights"),
        (&["eval", "--help"], "--min-pass-rate"),
        (&["hardware", "--help"], "hardware"),
    ];
    for (args, expected) in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(
            out.status.success(),
            "{args:?} failed: {}",
            stderr_str(&out)
        );
        let txt = stdout_str(&out);
        assert!(
            txt.contains(expected),
            "{args:?} help missing `{expected}`:\n{txt}"
        );
    }
}

#[test]
fn test_cli_unknown_subcommand_exits_nonzero_with_clear_stderr() {
    let tmp = TempDir::new().unwrap();
    for bad in ["plugins", "nonexistent-subcommand"] {
        let out = run_tensa(tmp.path(), &[bad]);
        assert!(!out.status.success(), "`tensa {bad}` must exit non-zero");
        let err = stderr_str(&out);
        assert!(
            err.contains("unrecognized subcommand") || err.contains("error:"),
            "expected clear clap error for `{bad}`, got: {err}"
        );
    }
}

#[test]
fn test_cli_missing_required_args_exits_nonzero() {
    let tmp = TempDir::new().unwrap();
    let cases: &[&[&str]] = &[
        &["audio-verify"],
        &["data", "inspect"],
        &["import-train"],
        &["load"],
        &["eval"],
        &["asr"],
    ];
    for args in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(
            !out.status.success(),
            "{args:?} must fail when required args omitted"
        );
        let err = stderr_str(&out);
        assert!(
            err.contains("required") || err.contains("Usage:"),
            "missing clear required-arg stderr for {args:?}: {err}"
        );
    }
}

#[test]
fn test_cli_invalid_flag_types_and_unknown_flags_rejected() {
    let tmp = TempDir::new().unwrap();
    let cases: &[&[&str]] = &[
        &["serve", "--bind", "not-a-socket-addr"],
        &["import-train", "--ir", "x.json", "--steps", "not-a-number"],
        &["hardware", "--unknown-flag-xyz"],
        &[
            "data",
            "inspect",
            "--data",
            "x.jsonl",
            "--max-seq-len",
            "-5",
        ],
    ];
    for args in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(!out.status.success(), "{args:?} must exit non-zero");
        assert!(
            !stderr_str(&out).trim().is_empty(),
            "{args:?} must write diagnostic to stderr"
        );
    }
}

#[test]
fn test_cli_pull_list_prints_builtin_presets_offline() {
    let tmp = TempDir::new().unwrap();
    let out = run_tensa(tmp.path(), &["pull", "--list"]);
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let txt = stdout_str(&out);
    for expected in [
        "PRESET",
        "oq4e-mtp",
        "cohere-asr",
        "voxcpm",
        "qwen3-1.7b",
        "gemma4-e2b-4bit",
    ] {
        assert!(
            txt.contains(expected),
            "pull --list missing `{expected}`:\n{txt}"
        );
    }
}

// ===========================================================================
// Group 2: Hardware & Local Train Scaffolding (4 tests)
// ===========================================================================

fn is_gpuless_host_err(err: &str) -> bool {
    !cfg!(target_os = "macos")
        && (err.contains("no GPU device available")
            || err.contains("failed to open default GPU backend"))
}

#[test]
fn test_cli_hardware_reports_backend_device_and_budget() {
    let tmp = TempDir::new().unwrap();
    let out = run_tensa(tmp.path(), &["hardware"]);
    if !out.status.success() {
        let err = stderr_str(&out);
        assert!(
            is_gpuless_host_err(&err),
            "tensa hardware failed unexpectedly: {err}"
        );
        return;
    }
    let txt = stdout_str(&out);
    for field in [
        "tensa hardware (v",
        "Backend",
        "Device",
        "Features",
        "Working set",
        "Allocated now",
        "Studio UI",
    ] {
        assert!(
            txt.contains(field),
            "hardware output missing `{field}`:\n{txt}"
        );
    }
}

#[test]
fn test_cli_train_init_creates_recipe_and_protects_overwrite() {
    let tmp = TempDir::new().unwrap();
    let recipe = tmp.path().join("nested").join("train.yaml");
    let recipe_s = recipe.to_string_lossy().into_owned();

    let first = run_tensa(tmp.path(), &["train", "init", "--out", &recipe_s]);
    assert!(first.status.success(), "stderr: {}", stderr_str(&first));
    assert!(recipe.is_file());
    let yaml = fs::read_to_string(&recipe).unwrap();
    assert!(yaml.contains("mode:") || yaml.contains("data:"));

    // Second invocation without --force must refuse overwrite.
    let second = run_tensa(tmp.path(), &["train", "init", "--out", &recipe_s]);
    assert!(!second.status.success());
    assert!(stderr_str(&second).contains("already exists"));

    // With --force it must succeed.
    let third = run_tensa(
        tmp.path(),
        &["train", "init", "--out", &recipe_s, "--force"],
    );
    assert!(third.status.success(), "stderr: {}", stderr_str(&third));
}

#[test]
fn test_cli_train_runs_empty_and_json_on_isolated_sqlite() {
    let tmp = TempDir::new().unwrap();

    let text_out = run_tensa(tmp.path(), &["train", "runs"]);
    assert!(
        text_out.status.success(),
        "stderr: {}",
        stderr_str(&text_out)
    );
    assert!(stdout_str(&text_out).contains("No training runs recorded yet."));

    let json_out = run_tensa(tmp.path(), &["train", "runs", "--json"]);
    assert!(
        json_out.status.success(),
        "stderr: {}",
        stderr_str(&json_out)
    );
    let parsed: Value = serde_json::from_str(&stdout_str(&json_out)).expect("valid JSON array");
    assert_eq!(parsed, json!([]));
}

#[test]
fn test_cli_train_runs_displays_prepopulated_sqlite_history_as_table_and_json() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("train_runs.db");
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE train_runs (
                 run_id TEXT PRIMARY KEY,
                 mode TEXT NOT NULL,
                 target TEXT NOT NULL,
                 model TEXT NOT NULL,
                 quant TEXT NOT NULL,
                 rank INTEGER NOT NULL,
                 status TEXT NOT NULL,
                 out_dir TEXT NOT NULL,
                 metrics_json TEXT NOT NULL,
                 started_at INTEGER NOT NULL,
                 finished_at INTEGER
             );",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO train_runs VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
            rusqlite::params![
                "run_e2e_001",
                "sft",
                "local",
                "qwen3-0.6b",
                "q4",
                16_i64,
                "succeeded",
                "/tmp/out_sft",
                r#"{"bestValNll":0.1234,"finalTrainNll":0.0987,"elapsedSecs":4.2}"#,
                1_750_000_000_i64,
                1_750_000_004_i64,
            ],
        )
        .unwrap();
    }

    let tbl = run_tensa(tmp.path(), &["train", "runs", "--limit", "5"]);
    assert!(tbl.status.success(), "stderr: {}", stderr_str(&tbl));
    let tbl_s = stdout_str(&tbl);
    assert!(tbl_s.contains("run_e2e_001"));
    assert!(tbl_s.contains("succeeded"));
    assert!(tbl_s.contains("0.1234"));

    let js = run_tensa(tmp.path(), &["train", "runs", "--json"]);
    assert!(js.status.success(), "stderr: {}", stderr_str(&js));
    let arr: Value = serde_json::from_str(&stdout_str(&js)).unwrap();
    assert_eq!(arr.as_array().unwrap().len(), 1);
    assert_eq!(arr[0]["runId"], "run_e2e_001");
    assert_eq!(arr[0]["mode"], "sft");
    assert_eq!(arr[0]["rank"], 16);
}

// ===========================================================================
// Group 3: `tensa data inspect` & `tensa data pack` Offline E2E (9 tests)
// ===========================================================================

#[test]
fn test_cli_data_inspect_sft_messages_jsonl_text_and_json() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let data = tmp.path().join("sft_messages.jsonl");
    fs::write(
        &data,
        concat!(
            r#"{"messages":[{"role":"user","content":"hello world"},{"role":"assistant","content":"rust tensa fast"}]}"#, "\n",
            r#"{"messages":[{"role":"user","content":"explain alpha"},{"role":"assistant","content":"alpha beta gamma"}]}"#, "\n",
            r#"{"messages":[{"role":"user","content":"compute delta"},{"role":"assistant","content":"delta epsilon ok"}]}"#, "\n",
            r#"{"messages":[{"role":"user","content":"summarize cat"},{"role":"assistant","content":"cat dog bird done"}]}"#, "\n",
        ),
    )
    .unwrap();

    let model_s = model_dir.to_string_lossy().into_owned();
    let data_s = data.to_string_lossy().into_owned();

    let text_out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &data_s,
            "--model",
            &model_s,
            "--max-seq-len",
            "128",
        ],
    );
    assert!(
        text_out.status.success(),
        "stderr: {}",
        stderr_str(&text_out)
    );
    let txt = stdout_str(&text_out);
    assert!(txt.contains("tensa data inspect"));
    assert!(txt.contains("Length histogram:"));

    let json_out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &data_s,
            "--model",
            &model_s,
            "--max-seq-len",
            "128",
            "--json",
        ],
    );
    assert!(
        json_out.status.success(),
        "stderr: {}",
        stderr_str(&json_out)
    );
    let rep: Value = serde_json::from_str(&stdout_str(&json_out)).expect("valid JSON report");
    assert_eq!(rep["detectedKind"], "sft");
    assert_eq!(rep["validExamples"], 4);
    assert_eq!(rep["duplicateExamples"], 0);
    assert_eq!(rep["truncatedExamples"], 0);
    assert!(rep["totalSupervisedTokens"].as_u64().unwrap() > 0);
    assert!(rep["supervisedRatio"].as_f64().unwrap() > 0.0);
}

#[test]
fn test_cli_data_inspect_prompt_completion_and_alpaca_formats() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let data = tmp.path().join("mixed_sft.jsonl");
    fs::write(
        &data,
        concat!(
            r#"{"prompt":"hello world","completion":"rust gpu fast"}"#,
            "\n",
            r#"{"instruction":"translate","input":"alpha beta","output":"gamma delta"}"#,
            "\n",
            r#"{"question":"compute one","answer":"two three four"}"#,
            "\n",
        ),
    )
    .unwrap();

    let out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &data.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--json",
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let rep: Value = serde_json::from_str(&stdout_str(&out)).unwrap();
    assert_eq!(rep["validExamples"], 3);
    assert!(rep["minLen"].as_u64().unwrap() >= 2);
    assert!(rep["maxLen"].as_u64().unwrap() >= rep["minLen"].as_u64().unwrap());
}

#[test]
fn test_cli_data_inspect_dpo_pairs_rejected_by_sft_loader() {
    // Note: `detect_dataset_kind` classifies `{prompt, chosen, rejected}` as `dpo`, but
    // `inspect_sft_dataset_with_eval_from_model_dir` currently parses rows via `load_sft_dataset`
    // (`RawSftRow` lacks a `chosen` alias), so `tensa data inspect` exits non-zero cleanly.
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let data = tmp.path().join("dpo.jsonl");
    fs::write(
        &data,
        r#"{"prompt":"explain rust","chosen":"rust tensa fast","rejected":"no"}"#,
    )
    .unwrap();

    let out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &data.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--json",
        ],
    );
    assert!(!out.status.success());
    assert!(
        stderr_str(&out).contains("SFT JSONL line 1"),
        "unexpected stderr: {}",
        stderr_str(&out)
    );
}

#[test]
fn test_cli_data_inspect_empty_file_fails_gracefully() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let empty = tmp.path().join("empty.jsonl");
    fs::write(&empty, "\n   \n").unwrap();

    let out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &empty.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
        ],
    );
    assert!(!out.status.success());
    assert!(!stderr_str(&out).trim().is_empty());
}

#[test]
fn test_cli_data_inspect_malformed_json_fails_gracefully() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let bad = tmp.path().join("malformed.jsonl");
    fs::write(
        &bad,
        concat!(
            r#"{"prompt":"hello","completion":"world"}"#,
            "\n",
            "{not valid json at all\n",
        ),
    )
    .unwrap();

    let out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &bad.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
        ],
    );
    assert!(!out.status.success());
    let err = stderr_str(&out);
    assert!(
        err.contains("line 2") || err.contains("JSON") || err.contains("key must be a string"),
        "expected line-level JSON error on stderr, got: {err}"
    );
}

#[test]
fn test_cli_data_inspect_duplicate_detection_and_fix_out_dedup() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let raw = tmp.path().join("dups.jsonl");
    let fixed = tmp.path().join("cleaned.jsonl");
    fs::write(
        &raw,
        concat!(
            r#"{"prompt":"hello world","completion":"rust fast"}"#,
            "\n",
            r#"{"completion":"rust fast","prompt":"hello world"}"#,
            "\n",
            r#"{"prompt":"hello world","completion":"rust fast"}"#,
            "\n",
            r#"{"prompt":"alpha beta","completion":"gamma delta"}"#,
            "\n",
        ),
    )
    .unwrap();

    let out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &raw.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--fix-out",
            &fixed.to_string_lossy(),
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let txt = stdout_str(&out);
    assert!(
        txt.contains("2 exact duplicate"),
        "expected 2 duplicates in stdout:\n{txt}"
    );
    assert!(
        txt.contains("kept 2/4, removed 2 duplicate"),
        "unexpected clean summary:\n{txt}"
    );

    let cleaned_lines: Vec<String> = fs::read_to_string(&fixed)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_owned)
        .collect();
    assert_eq!(cleaned_lines.len(), 2);
    for line in &cleaned_lines {
        let _: Value = serde_json::from_str(line).expect("cleaned line must be valid JSON");
    }
}

#[test]
fn test_cli_data_inspect_truncation_wiped_assistant_and_drop_truncated() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let raw = tmp.path().join("trunc.jsonl");
    let fixed = tmp.path().join("no_trunc.jsonl");

    let long_prompt = (0..35)
        .map(|i| format!("tok{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    fs::write(
        &raw,
        format!(
            "{}\n{}\n",
            json!({"prompt": "hello world", "completion": "rust ok"}),
            json!({"prompt": long_prompt, "completion": "yes done"}),
        ),
    )
    .unwrap();

    // First verify JSON metrics for wiped assistant reply at max_seq_len=24.
    let json_out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &raw.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--max-seq-len",
            "24",
            "--json",
        ],
    );
    assert!(
        json_out.status.success(),
        "stderr: {}",
        stderr_str(&json_out)
    );
    let rep: Value = serde_json::from_str(&stdout_str(&json_out)).unwrap();
    assert_eq!(rep["validExamples"], 2);
    assert_eq!(rep["truncatedExamples"], 1);
    assert_eq!(rep["wipedSupervisedOnTruncate"], 1);

    // Now run with --fix-out --drop-truncated to verify overlong row removal.
    let fix_out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &raw.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--max-seq-len",
            "24",
            "--fix-out",
            &fixed.to_string_lossy(),
            "--drop-truncated",
        ],
    );
    assert!(fix_out.status.success(), "stderr: {}", stderr_str(&fix_out));
    let fixed_text = fs::read_to_string(&fixed).unwrap();
    let lines: Vec<_> = fixed_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert_eq!(
        lines.len(),
        1,
        "overlong row must be dropped when --drop-truncated is set"
    );
}

#[test]
fn test_cli_data_inspect_train_eval_leakage_exact_and_normalized() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let train = tmp.path().join("train.jsonl");
    let eval = tmp.path().join("eval.jsonl");

    fs::write(
        &train,
        concat!(
            r#"{"prompt":"hello world","completion":"rust ok"}"#,
            "\n",
            r#"{"prompt":"alpha beta","completion":"gamma done"}"#,
            "\n",
        ),
    )
    .unwrap();
    // Eval contains: 1 exact match ("hello world"), 1 case/spacing normalized match
    // ("Hello   WORLD"), and 1 clean eval-only prompt ("unique eval only").
    fs::write(
        &eval,
        concat!(
            r#"{"prompt":"hello world","completion":"rust ok"}"#,
            "\n",
            r#"{"prompt":"Hello   WORLD","completion":"rust ok"}"#,
            "\n",
            r#"{"prompt":"unique eval only","completion":"yes done"}"#,
            "\n",
        ),
    )
    .unwrap();

    let out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &train.to_string_lossy(),
            "--eval-data",
            &eval.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--json",
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let rep: Value = serde_json::from_str(&stdout_str(&out)).unwrap();
    let leak = &rep["leakage"];
    assert_eq!(leak["evalExamples"], 3);
    assert_eq!(leak["exactPromptOverlaps"], 1);
    assert_eq!(leak["normalizedPromptOverlaps"], 2);
    assert!(leak["overlapRatio"].as_f64().unwrap() > 0.6);
    assert!(
        rep["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("DATA LEAKAGE")),
        "expected DATA LEAKAGE warning in report: {rep}"
    );
}

#[test]
fn test_cli_data_inspect_nonexistent_file_and_data_pack_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());

    // Non-existent input file must exit non-zero cleanly.
    let missing = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &tmp.path().join("missing.jsonl").to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
        ],
    );
    assert!(!missing.status.success());

    // Pack valid JSONL -> `.tok.safetensors` -> re-inspect the packed archive.
    let src = tmp.path().join("pack_src.jsonl");
    let packed = tmp.path().join("packed.tok.safetensors");
    fs::write(
        &src,
        concat!(
            r#"{"prompt":"hello world","completion":"rust fast"}"#,
            "\n",
            r#"{"prompt":"alpha beta","completion":"gamma delta"}"#,
            "\n",
        ),
    )
    .unwrap();

    let pack_out = run_tensa(
        tmp.path(),
        &[
            "data",
            "pack",
            "--data",
            &src.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--out",
            &packed.to_string_lossy(),
            "--max-seq-len",
            "128",
        ],
    );
    assert!(
        pack_out.status.success(),
        "stderr: {}",
        stderr_str(&pack_out)
    );
    assert!(packed.is_file());

    let reinspect = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &packed.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--json",
        ],
    );
    assert!(
        reinspect.status.success(),
        "stderr: {}",
        stderr_str(&reinspect)
    );
    let rep: Value = serde_json::from_str(&stdout_str(&reinspect)).unwrap();
    assert_eq!(rep["validExamples"], 2);
}

// ===========================================================================
// Group 4: `tensa audio-verify` on Synthetic PCM16 WAV Files (8 tests)
// ===========================================================================

#[test]
fn test_cli_audio_verify_clean_harmonic_speech_like_wav_passes() {
    let tmp = TempDir::new().unwrap();
    let wav = tmp.path().join("clean_voice.wav");
    let report_json = tmp.path().join("clean_report.json");
    let samples = synth_clean_speech_like(24_000, 1.5);
    write_pcm16_wav(&wav, 24_000, &samples);

    // Pure harmonic synthesis has narrowband harmonics at 1.2+ kHz; set explicit gate bounds to
    // assert the full CLI PASS path and exact DSP/YIN F0 measurements.
    let out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &wav.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
            "--max-spike-db",
            "80.0",
            "--min-df-sharp",
            "0.1",
            "--json",
            &report_json.to_string_lossy(),
        ],
    );
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        stdout_str(&out),
        stderr_str(&out)
    );
    assert!(stdout_str(&out).contains("PASS"));

    let reports: Value = serde_json::from_str(&fs::read_to_string(&report_json).unwrap()).unwrap();
    let r = &reports[0];
    assert_eq!(r["passed"], true);
    assert!(r["failed_gates"].as_array().unwrap().is_empty());
    let clip = &r["clips"][0];
    let dur = clip["spectral"]["dur_s"].as_f64().unwrap();
    assert!((dur - 1.5).abs() < 0.05, "expected ~1.5s dur, got {dur}");
    assert!(clip["spectral"]["rms"].as_f64().unwrap() > 0.05);
    assert!(clip["spectral"]["peak"].as_f64().unwrap() < 0.99);
    let f0 = clip["prosody"]["f0_med_hz"].as_f64().unwrap();
    assert!(
        (f0 - 150.0).abs() < 15.0,
        "YIN F0 should track ~150 Hz, got {f0}"
    );
    assert!(clip["prosody"]["inner_sil_ratio"].as_f64().unwrap() < 0.15);
}

#[test]
fn test_cli_audio_verify_pure_silence_wav_detected() {
    let tmp = TempDir::new().unwrap();
    let wav = tmp.path().join("silence.wav");
    let report_json = tmp.path().join("silence_report.json");
    write_pcm16_wav(&wav, 16_000, &vec![0.0_f32; 24_000]);

    // Without --no-fail, pure silence violates inner_sil_ratio & df_sharp gates -> non-zero exit.
    let fail_out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &wav.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
            "--json",
            &report_json.to_string_lossy(),
        ],
    );
    assert!(
        !fail_out.status.success(),
        "pure silence must fail hard gates"
    );

    let reports: Value = serde_json::from_str(&fs::read_to_string(&report_json).unwrap()).unwrap();
    let r = &reports[0];
    assert_eq!(r["passed"], false);
    assert!(!r["failed_gates"].as_array().unwrap().is_empty());
    assert_eq!(r["clips"][0]["spectral"]["rms"].as_f64().unwrap(), 0.0);
    assert_eq!(r["clips"][0]["spectral"]["peak"].as_f64().unwrap(), 0.0);
    assert!(
        (r["clips"][0]["prosody"]["inner_sil_ratio"]
            .as_f64()
            .unwrap()
            - 1.0)
            .abs()
            < 1e-4
    );

    // With --no-fail, same silence WAV exits 0 while still reporting FAIL in stdout/JSON.
    let no_fail_out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &wav.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
            "--no-fail",
        ],
    );
    assert!(
        no_fail_out.status.success(),
        "stderr: {}",
        stderr_str(&no_fail_out)
    );
    assert!(stdout_str(&no_fail_out).contains("FAIL"));
}

#[test]
fn test_cli_audio_verify_clipped_waveform_and_metallic_spike_fails_gate() {
    let tmp = TempDir::new().unwrap();
    let wav = tmp.path().join("clipped_spike.wav");
    let report_json = tmp.path().join("clipped_report.json");

    // Hard-clipped waveform mixed with a piercing 5 kHz metallic sine spike.
    let sr = 24_000_u32;
    let samples: Vec<f32> = (0..36_000)
        .map(|i| {
            let t = i as f32 / sr as f32;
            let raw = 3.0 * (2.0 * PI * 140.0 * t).sin() + 1.5 * (2.0 * PI * 5000.0 * t).sin();
            raw.clamp(-1.0, 1.0)
        })
        .collect();
    write_pcm16_wav(&wav, sr, &samples);

    let out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &wav.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
            "--json",
            &report_json.to_string_lossy(),
        ],
    );
    assert!(
        !out.status.success(),
        "clipped metallic spike must fail spike gate"
    );

    let reports: Value = serde_json::from_str(&fs::read_to_string(&report_json).unwrap()).unwrap();
    let r = &reports[0];
    assert_eq!(r["passed"], false);
    assert!(r["clips"][0]["spectral"]["peak"].as_f64().unwrap() >= 0.99);
    assert!(r["spike_db_mean"].as_f64().unwrap() > 8.2);
}

#[test]
fn test_cli_audio_verify_dc_offset_waveform_handled_cleanly() {
    let tmp = TempDir::new().unwrap();
    let wav = tmp.path().join("dc_offset.wav");
    let report_json = tmp.path().join("dc_report.json");
    write_pcm16_wav(&wav, 16_000, &vec![0.5_f32; 24_000]);

    let out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &wav.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
            "--no-fail",
            "--json",
            &report_json.to_string_lossy(),
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));

    let reports: Value = serde_json::from_str(&fs::read_to_string(&report_json).unwrap()).unwrap();
    let clip = &reports[0]["clips"][0];
    let rms = clip["spectral"]["rms"].as_f64().unwrap();
    let cent = clip["spectral"]["cent_hz"].as_f64().unwrap();
    assert!(
        (rms - 0.5).abs() < 0.01,
        "DC +0.5 RMS should be ~0.5, got {rms}"
    );
    assert!(cent.is_finite(), "centroid must remain finite on DC offset");
    assert_eq!(clip["prosody"]["f0_med_hz"].as_f64().unwrap(), 0.0);
    assert_eq!(reports[0]["passed"], false);
}

#[test]
fn test_cli_audio_verify_very_short_and_choppy_paused_wav() {
    let tmp = TempDir::new().unwrap();

    // 1. Ultra-short WAV (50 samples < 1024 FFT floor) must not panic and must emit valid JSON.
    let short_wav = tmp.path().join("tiny.wav");
    let short_json = tmp.path().join("tiny.json");
    write_pcm16_wav(&short_wav, 16_000, &[0.25_f32; 50]);
    let short_out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &short_wav.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
            "--no-fail",
            "--json",
            &short_json.to_string_lossy(),
        ],
    );
    assert!(
        short_out.status.success(),
        "stderr: {}",
        stderr_str(&short_out)
    );
    let short_rep: Value = serde_json::from_str(&fs::read_to_string(&short_json).unwrap()).unwrap();
    assert!(
        short_rep[0]["clips"][0]["spectral"]["dur_s"]
            .as_f64()
            .unwrap()
            < 0.01
    );

    // 2. Choppy WAV with 4 distinct 250ms voiced bursts separated by 150ms silence gaps -> must
    //    detect >= 3 intra-sentence pauses and fail `--max-inner-pauses 2.0`.
    let choppy_wav = tmp.path().join("choppy.wav");
    let choppy_json = tmp.path().join("choppy.json");
    let sr = 16_000_u32;
    let mut choppy = Vec::new();
    for burst in 0..4 {
        choppy.extend(synth_clean_speech_like(sr, 0.25));
        if burst < 3 {
            choppy.extend(std::iter::repeat_n(0.0_f32, 2_400)); // 150ms silence gap
        }
    }
    write_pcm16_wav(&choppy_wav, sr, &choppy);
    let choppy_out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &choppy_wav.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
            "--max-inner-pauses",
            "2.0",
            "--json",
            &choppy_json.to_string_lossy(),
        ],
    );
    assert!(
        !choppy_out.status.success(),
        "choppy paused clip must fail pause gate"
    );
    let choppy_rep: Value =
        serde_json::from_str(&fs::read_to_string(&choppy_json).unwrap()).unwrap();
    assert!(
        choppy_rep[0]["clips"][0]["prosody"]["inner_pauses"]
            .as_u64()
            .unwrap()
            >= 3,
        "expected >= 3 inner pauses, got {}",
        choppy_rep[0]["clips"][0]["prosody"]["inner_pauses"]
    );
}

#[test]
fn test_cli_audio_verify_missing_file_empty_dir_and_corrupt_wav_rejected() {
    let tmp = TempDir::new().unwrap();

    // Missing path.
    let missing = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &tmp.path().join("does_not_exist.wav").to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
        ],
    );
    assert!(!missing.status.success());

    // Empty directory.
    let empty_dir = tmp.path().join("empty_wavs");
    fs::create_dir_all(&empty_dir).unwrap();
    let empty_out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &empty_dir.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
        ],
    );
    assert!(!empty_out.status.success());
    assert!(stderr_str(&empty_out).contains("no audio clips found"));

    // Corrupted WAV bytes.
    let corrupt = tmp.path().join("corrupt.wav");
    fs::write(&corrupt, b"NOT_A_RIFF_WAV_HEADER_0123456789").unwrap();
    let corrupt_out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &corrupt.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
        ],
    );
    assert!(!corrupt_out.status.success());
}

#[test]
fn test_cli_audio_verify_gold_dir_duration_ratio_and_manifest_speech_rate() {
    let tmp = TempDir::new().unwrap();
    let cand_dir = tmp.path().join("cand");
    let gold_dir = tmp.path().join("gold");
    let manifest = tmp.path().join("manifest.json");
    let report_json = tmp.path().join("ref_report.json");

    write_pcm16_wav(
        &cand_dir.join("clip1.wav"),
        16_000,
        &synth_clean_speech_like(16_000, 1.0),
    );
    write_pcm16_wav(
        &gold_dir.join("clip1.wav"),
        16_000,
        &synth_clean_speech_like(16_000, 2.0),
    );
    fs::write(&manifest, r#"{"clip1": "hello world speech rate test"}"#).unwrap();

    let out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &cand_dir.to_string_lossy(),
            "--gold-dir",
            &gold_dir.to_string_lossy(),
            "--manifest",
            &manifest.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
            "--no-fail",
            "--json",
            &report_json.to_string_lossy(),
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));

    let reports: Value = serde_json::from_str(&fs::read_to_string(&report_json).unwrap()).unwrap();
    let r = &reports[0];
    let ratio = r["gold_dur_ratio_mean"]
        .as_f64()
        .expect("gold_dur_ratio_mean must be present");
    assert!(
        (ratio - 0.5).abs() < 0.1,
        "expected ~0.5 gold duration ratio, got {ratio}"
    );
    let rate = r["speech_rate_mean"]
        .as_f64()
        .expect("speech_rate_mean must be present");
    assert!(
        rate > 15.0 && rate < 35.0,
        "expected ~24 chars/s rate, got {rate}"
    );
}

#[test]
fn test_cli_audio_verify_multi_directory_comparison_and_json_report_schema() {
    let tmp = TempDir::new().unwrap();
    let dir_a = tmp.path().join("exp_a");
    let dir_b = tmp.path().join("exp_b");
    let report_json = tmp.path().join("compare.json");

    write_pcm16_wav(
        &dir_a.join("s1.wav"),
        16_000,
        &synth_clean_speech_like(16_000, 1.0),
    );
    write_pcm16_wav(&dir_b.join("s1.wav"), 16_000, &vec![0.0_f32; 16_000]);

    let out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &dir_a.to_string_lossy(),
            &dir_b.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
            "--no-fail",
            "--json",
            &report_json.to_string_lossy(),
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let reports: Value = serde_json::from_str(&fs::read_to_string(&report_json).unwrap()).unwrap();
    let arr = reports
        .as_array()
        .expect("multi-target report must be JSON array");
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["label"], "exp_a");
    assert_eq!(arr[1]["label"], "exp_b");
    assert!(arr[0]["f0_med_mean"].as_f64().unwrap() > 100.0);
    assert_eq!(arr[1]["f0_med_mean"].as_f64().unwrap(), 0.0);
}

// ===========================================================================
// Group 5: `tensa import-train` on Real PyTorch ATen Core IR JSON (4 tests)
// ===========================================================================

#[test]
fn test_cli_import_train_cpu_mlp_converges_and_saves_safetensors() {
    let tmp = TempDir::new().unwrap();
    let ir_path = tmp.path().join("mlp.tensa_ir.json");
    let out_weights = tmp.path().join("trained.safetensors");
    fs::write(
        &ir_path,
        serde_json::to_string_pretty(&minimal_mlp_ir_json()).unwrap(),
    )
    .unwrap();

    let out = run_tensa(
        tmp.path(),
        &[
            "import-train",
            "--ir",
            &ir_path.to_string_lossy(),
            "--out-weights",
            &out_weights.to_string_lossy(),
            "--device",
            "cpu",
            "--optimizer",
            "adamw",
            "--steps",
            "25",
            "--lr",
            "0.05",
            "--seed",
            "42",
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));

    let rep: Value = serde_json::from_str(&stdout_str(&out)).expect("import-train emits JSON");
    assert_eq!(rep["modelName"], "cli_e2e_mlp");
    assert_eq!(rep["backend"], "cpu");
    assert_eq!(rep["steps"], 25);
    assert_eq!(rep["numParameterTensors"], 4);
    assert_eq!(rep["totalParameters"], 16 * 8 + 16 + 4 * 16 + 4);

    let init_loss = rep["initialLoss"].as_f64().unwrap();
    let final_loss = rep["finalLoss"].as_f64().unwrap();
    assert!(
        final_loss < init_loss * 0.5,
        "MLP training must converge: {init_loss} -> {final_loss}"
    );
    assert!(out_weights.is_file());

    // Validate exported safetensors checkpoint contains all expected parameter keys.
    let raw = fs::read(&out_weights).unwrap();
    let st = safetensors::SafeTensors::deserialize(&raw).expect("valid safetensors export");
    for key in ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"] {
        assert!(
            st.tensor(key).is_ok(),
            "exported safetensors missing `{key}`"
        );
    }
}

#[test]
fn test_cli_import_train_warm_start_from_saved_weights_and_optimizers() {
    let tmp = TempDir::new().unwrap();
    let ir_path = tmp.path().join("mlp.tensa_ir.json");
    let w1 = tmp.path().join("stage1.safetensors");
    fs::write(
        &ir_path,
        serde_json::to_string_pretty(&minimal_mlp_ir_json()).unwrap(),
    )
    .unwrap();

    // Stage 1: train 15 steps with AdamW and save weights.
    let s1 = run_tensa(
        tmp.path(),
        &[
            "import-train",
            "--ir",
            &ir_path.to_string_lossy(),
            "--out-weights",
            &w1.to_string_lossy(),
            "--device",
            "cpu",
            "--optimizer",
            "adamw",
            "--steps",
            "15",
            "--lr",
            "0.05",
            "--seed",
            "7",
        ],
    );
    assert!(s1.status.success(), "stage1 stderr: {}", stderr_str(&s1));
    let w1_bytes = fs::read(&w1).unwrap();

    // Stage 2: warm-start from stage1 weights using SGD, Lion, and Muon and verify each
    // optimizer converges on the imported graph and updates weights on disk.
    for opt in ["sgd", "lion", "muon"] {
        let out_w = tmp.path().join(format!("stage2_{opt}.safetensors"));
        let s2 = run_tensa(
            tmp.path(),
            &[
                "import-train",
                "--ir",
                &ir_path.to_string_lossy(),
                "--weights",
                &w1.to_string_lossy(),
                "--out-weights",
                &out_w.to_string_lossy(),
                "--device",
                "cpu",
                "--optimizer",
                opt,
                "--steps",
                "12",
                "--lr",
                "0.03",
                "--seed",
                "7",
            ],
        );
        assert!(
            s2.status.success(),
            "warm-start `{opt}` failed: {}",
            stderr_str(&s2)
        );
        let r2: Value = serde_json::from_str(&stdout_str(&s2)).unwrap();
        let init_l = r2["initialLoss"].as_f64().unwrap();
        let final_l = r2["finalLoss"].as_f64().unwrap();
        assert!(
            final_l < init_l,
            "warm-start `{opt}` must reduce loss: {init_l} -> {final_l}"
        );
        assert!(r2["meanStepMs"].as_f64().unwrap() >= 0.0);
        let w2_bytes = fs::read(&out_w).unwrap();
        assert_ne!(w2_bytes, w1_bytes, "`{opt}` must update saved weights");
        assert!(safetensors::SafeTensors::deserialize(&w2_bytes).is_ok());
    }
}

#[test]
fn test_cli_import_train_rejects_malformed_ir_unsupported_op_and_missing_file() {
    let tmp = TempDir::new().unwrap();

    // 1. Missing IR file.
    let missing = run_tensa(
        tmp.path(),
        &[
            "import-train",
            "--ir",
            &tmp.path().join("nope.json").to_string_lossy(),
            "--device",
            "cpu",
        ],
    );
    assert!(!missing.status.success());

    // 2. Malformed JSON IR.
    let bad_json = tmp.path().join("bad.json");
    fs::write(&bad_json, "{not-valid-ir").unwrap();
    let bad_out = run_tensa(
        tmp.path(),
        &[
            "import-train",
            "--ir",
            &bad_json.to_string_lossy(),
            "--device",
            "cpu",
        ],
    );
    assert!(!bad_out.status.success());

    // 3. Unsupported ATen op in otherwise well-formed IR.
    let bad_op = tmp.path().join("bad_op.json");
    let mut prog = minimal_mlp_ir_json();
    prog["nodes"][1]["op"] = json!("aten.totally_unsupported_op.default");
    fs::write(&bad_op, prog.to_string()).unwrap();
    let op_out = run_tensa(
        tmp.path(),
        &[
            "import-train",
            "--ir",
            &bad_op.to_string_lossy(),
            "--device",
            "cpu",
        ],
    );
    assert!(!op_out.status.success());
    let op_err = stderr_str(&op_out);
    assert!(
        op_err.contains("totally_unsupported_op") || op_err.contains("unsupported"),
        "expected unsupported op error, got: {op_err}"
    );

    // 4. Invalid steps=0 rejected before execution.
    let valid_ir = tmp.path().join("valid.json");
    fs::write(&valid_ir, minimal_mlp_ir_json().to_string()).unwrap();
    let zero_steps = run_tensa(
        tmp.path(),
        &[
            "import-train",
            "--ir",
            &valid_ir.to_string_lossy(),
            "--device",
            "cpu",
            "--steps",
            "0",
        ],
    );
    assert!(!zero_steps.status.success());
    assert!(stderr_str(&zero_steps).contains("steps=0"));
}

#[test]
fn test_cli_import_train_deterministic_seed_reproducibility() {
    let tmp = TempDir::new().unwrap();
    let ir_path = tmp.path().join("det.tensa_ir.json");
    fs::write(&ir_path, minimal_mlp_ir_json().to_string()).unwrap();

    let run = || {
        let out = run_tensa(
            tmp.path(),
            &[
                "import-train",
                "--ir",
                &ir_path.to_string_lossy(),
                "--device",
                "cpu",
                "--optimizer",
                "adamw",
                "--steps",
                "8",
                "--lr",
                "0.03",
                "--seed",
                "2026",
            ],
        );
        assert!(out.status.success(), "stderr: {}", stderr_str(&out));
        serde_json::from_str::<Value>(&stdout_str(&out)).unwrap()
    };

    let r1 = run();
    let r2 = run();
    assert!(
        (r1["initialLoss"].as_f64().unwrap() - r2["initialLoss"].as_f64().unwrap()).abs() < 1e-6
    );
    assert!((r1["finalLoss"].as_f64().unwrap() - r2["finalLoss"].as_f64().unwrap()).abs() < 1e-6);
}

// ===========================================================================
// Group 6: Daemon Client Fast-Fail & `tensa serve` Pre-Bind Rejections (3)
// ===========================================================================

#[test]
fn test_cli_daemon_client_commands_fail_cleanly_when_server_unreachable() {
    let tmp = TempDir::new().unwrap();
    // Port 1 on loopback immediately returns ECONNREFUSED with zero external traffic.
    let unreachable = "http://127.0.0.1:1";
    let cases: &[&[&str]] = &[
        &["--url", unreachable, "models"],
        &["--url", unreachable, "ps"],
        &["--url", unreachable, "jobs"],
        &["--url", unreachable, "unload", "--all"],
    ];
    for args in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(
            !out.status.success(),
            "{args:?} must fail when daemon is not running"
        );
        assert!(!stderr_str(&out).trim().is_empty());
    }
}

#[test]
fn test_cli_serve_fast_fail_rejects_invalid_decider_adapter_and_lm_specs() {
    let tmp = TempDir::new().unwrap();

    // 1. Malformed --decider-adapter fails at the very top of cmd_serve before GPU/socket init.
    let bad_adapter = run_tensa(
        tmp.path(),
        &[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--decider-adapter",
            "malformed-missing-equals",
        ],
    );
    assert!(!bad_adapter.status.success());
    assert!(!stderr_str(&bad_adapter).trim().is_empty());

    // 2. --data-dir pointing to an existing regular file fails in ArtifactStore::open before bind.
    let blocker_file = tmp.path().join("not_a_dir");
    fs::write(&blocker_file, b"file").unwrap();
    let bad_data_dir = run_tensa(
        tmp.path(),
        &[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--data-dir",
            &blocker_file.to_string_lossy(),
        ],
    );
    assert!(!bad_data_dir.status.success());
    let err_data = stderr_str(&bad_data_dir);
    assert!(
        err_data.contains("artifact store") || is_gpuless_host_err(&err_data),
        "unexpected stderr: {err_data}"
    );

    // 3. Unknown --lm-model preset fails in resolve_causal_lm_dir before binding TCP.
    let bad_lm = run_tensa(
        tmp.path(),
        &[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--data-dir",
            &tmp.path().join("data_lm").to_string_lossy(),
            "--lm-model",
            "nonexistent-local-preset-xyz",
        ],
    );
    assert!(!bad_lm.status.success());
    let err_lm = stderr_str(&bad_lm);
    assert!(
        err_lm.contains("nonexistent-local-preset-xyz") || is_gpuless_host_err(&err_lm),
        "unexpected stderr: {err_lm}"
    );
}

#[test]
fn test_cli_serve_rejects_bad_qwen4_config_or_dense_bits_without_binding() {
    let tmp = TempDir::new().unwrap();
    let fake_model_dir = tmp.path().join("fake_qwen4");
    fs::create_dir_all(&fake_model_dir).unwrap();

    // 1. Invalid --dense-bits fails inside Qwen4Plugin::register before binding TCP.
    let bad_bits = run_tensa(
        tmp.path(),
        &[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--data-dir",
            &tmp.path().join("data_q1").to_string_lossy(),
            "--qwen4-model-dir",
            &fake_model_dir.to_string_lossy(),
            "--dense-bits",
            "invalid99",
        ],
    );
    assert!(!bad_bits.status.success());
    let err_bits = stderr_str(&bad_bits);
    assert!(
        err_bits.contains("dense-bits") || is_gpuless_host_err(&err_bits),
        "unexpected stderr: {err_bits}"
    );

    // 2. Missing --config YAML file fails inside Qwen4Plugin::register before binding TCP.
    let bad_cfg = run_tensa(
        tmp.path(),
        &[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--data-dir",
            &tmp.path().join("data_q2").to_string_lossy(),
            "--config",
            &tmp.path()
                .join("missing_serve_config.yaml")
                .to_string_lossy(),
            "--qwen4-model-dir",
            &fake_model_dir.to_string_lossy(),
        ],
    );
    assert!(!bad_cfg.status.success());
    let err_cfg = stderr_str(&bad_cfg);
    assert!(
        err_cfg.contains("failed to load config") || is_gpuless_host_err(&err_cfg),
        "unexpected stderr: {err_cfg}"
    );
}

#[test]
fn test_cli_serve_kv_cache_flag_help_and_validation() {
    let tmp = TempDir::new().unwrap();

    // 1. `tensa serve --help` documents `--kv-cache` and `TENSA_KV_CACHE`.
    let help = run_tensa(tmp.path(), &["serve", "--help"]);
    assert!(help.status.success(), "stderr: {}", stderr_str(&help));
    let help_out = stdout_str(&help);
    assert!(
        help_out.contains("--kv-cache") && help_out.contains("TENSA_KV_CACHE"),
        "expected --kv-cache / TENSA_KV_CACHE in help:\n{help_out}"
    );

    // 2. Invalid `--kv-cache` value fails fast before binding TCP.
    let bad_kv = run_tensa(
        tmp.path(),
        &["serve", "--bind", "127.0.0.1:0", "--kv-cache", "bogus_kv"],
    );
    assert!(!bad_kv.status.success());
    let err_kv = stderr_str(&bad_kv);
    assert!(
        err_kv.contains("invalid --kv-cache") && err_kv.contains("rotq4"),
        "unexpected stderr for bad --kv-cache: {err_kv}"
    );

    // 3. Invalid `TENSA_KV_CACHE` env var fallback also fails fast before binding TCP.
    let bad_env = tensa_cmd(tmp.path())
        .env("TENSA_KV_CACHE", "not_a_mode")
        .args(["serve", "--bind", "127.0.0.1:0"])
        .output()
        .expect("spawn tensa");
    assert!(!bad_env.status.success());
    let err_env = stderr_str(&bad_env);
    assert!(
        err_env.contains("invalid --kv-cache"),
        "unexpected stderr for bad TENSA_KV_CACHE: {err_env}"
    );
}
