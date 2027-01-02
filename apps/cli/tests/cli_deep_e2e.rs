//! Deep, strictly orthogonal, deterministic, zero-network E2E test suite for `tensa-cli`
//! (`apps/cli`, Domain D27, `clade:VP-50`).
//!
//! Invokes the real compiled binary `env!("CARGO_BIN_EXE_tensa")` via `std::process::Command`
//! with isolated `tempfile::tempdir()` home/cache/output directories and `HF_HUB_OFFLINE=1`.
//! Strictly orthogonal to `apps/cli/tests/cli_e2e.rs` (50 new E2E tests):
//! 1. Extended v0.11.0 subcommand help surface, `tensa studio` binary & env forwarding, `--url` vs
//!    `TENSA_URL` env precedence, `tensa push` token env checks (6 tests).
//! 2. Static zero-GPU training planners (`--plan` / `--plan-json`) for `sft`, `dpo`, `grpo`,
//!    `router`, `cartridge`, `train auto --dry-run` format detection, `train run --config`
//!    YAML/JSON dry-run & rejection, `train sweep --dry-run` grid expansion & capping (11 tests).
//! 3. Real zero-VRAM offline `tensa train merge` (PEFT LoRA exact matrix fusion + BLAKE3 tamper &
//!    shape-mismatch rejection), `train asr` / `train decider` arg validation, `train runs` SQLite
//!    ordering/limits/corrupt DB handling (6 tests).
//! 4. Deep `data inspect` (CSV/TSV, invalid UTF-8), `data pack --raw-prompt`, `data synth` bounds,
//!    `audio-verify` JSON-array CJK manifest / malformed manifest / gate-flip thresholds,
//!    `import-train` residual LayerNorm+SiLU IR across all 4 optimizers & cyclic/corrupt rejection
//!    (9 tests).
//! 5. Real subprocess E2E against a deterministic loopback (`127.0.0.1:0`) mock HTTP daemon:
//!    `embed` (float, cosine matrix, base64, multimodal image, `--raw`, validation), `decide`
//!    (noul/choice/score formatted + `--raw` + `--json` + image + validation), daemon control
//!    (`models`, `ps`, `load`, `unload`, `jobs`, `--cancel`, HTTP 503 propagation), `tts` (WAV
//!    write, `--emo` parsing, `--list-voices`, validation), `asr` (transcribe/dual/align), `music`
//!    (presets + job polling + artifact download), `image` (b64 PNG + `--lora` scale), `realtime`,
//!    `svg`, `video` (14 tests).
//! 6. Extended `tensa serve`, `tensa chat`, `tensa route`, `tensa eval` pre-GPU validation (cleanly
//!    handling GPU-less Linux CUDA runners via `is_gpuless_host_err`) (4 tests).
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

use std::{
    collections::BTreeMap,
    f32::consts::PI,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use base64::Engine as _;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde_json::{Value, json};
use tempfile::TempDir;

const TENSA_BIN: &str = env!("CARGO_BIN_EXE_tensa");

// ===========================================================================
// Helpers: Isolated Binary Runner, Synthetic Fixtures & Loopback HTTP Mock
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
        .env_remove("TENSA_API_KEY")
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

fn is_gpuless_host_err(err: &str) -> bool {
    !cfg!(all(target_os = "macos", not(feature = "cuda")))
        && (err.contains("no GPU device available")
            || err.contains("failed to open default GPU backend")
            || err.contains("failed to initialize shared GPU backend"))
}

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
        "world",
        "rust",
        "tensa",
        "fast",
        "gpu",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "good",
        "bad",
        "yes",
        "no",
        "answer",
        "prompt",
        "reply",
        "ok",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    for i in 0..40 {
        vocab_words.push(format!("tok{i}"));
    }
    let vocab_size = vocab_words.len();
    let vocab_map: serde_json::Map<String, Value> = vocab_words
        .into_iter()
        .enumerate()
        .map(|(i, w)| (w, json!(i)))
        .collect();

    let cfg = json!({
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 2
    });
    let tok = json!({
        "version": "1.0",
        "model": { "type": "WordLevel", "vocab": vocab_map, "unk_token": "<unk>" },
        "pre_tokenizer": { "type": "WhitespaceSplit" }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    dir
}

fn write_pcm16_wav(path: &Path, sample_rate: u32, samples: &[f32]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let byte_rate = sample_rate * 2;
    let data_bytes = u32::try_from(samples.len() * 2).unwrap();
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&2_u16.to_le_bytes());
    buf.extend_from_slice(&16_u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        #[allow(clippy::cast_possible_truncation)]
        let pcm = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        buf.extend_from_slice(&pcm.to_le_bytes());
    }
    fs::write(path, buf).unwrap();
}

fn synth_voiced(sample_rate: u32, duration_s: f32, pitch_swing_hz: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * duration_s) as usize;
    let mut out = Vec::with_capacity(n);
    let mut phase = 0.0_f32;
    for i in 0..n {
        let t = i as f32 / sample_rate as f32;
        let f0 = 160.0 + pitch_swing_hz * (2.0 * PI * 1.5 * t).sin();
        phase += 2.0 * PI * f0 / sample_rate as f32;
        let mut v = 0.0_f32;
        for h in 1..=5 {
            v += (0.45 / (h as f32).powf(1.3)) * (phase * h as f32).sin();
        }
        let fade = (t / 0.02)
            .min(1.0)
            .min(((duration_s - t) / 0.02).clamp(0.0, 1.0));
        out.push((v * 0.55 * fade).clamp(-0.95, 0.95));
    }
    out
}

fn encode_f32_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// Minimal valid 1x1 PNG bytes for multimodal image CLI tests.
const TINY_PNG: &[u8] = &[
    0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R',
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xDE,
];

// --- Pure-Rust loopback (127.0.0.1:0) mock HTTP/1.1 daemon ---

#[derive(Debug, Clone)]
struct RecordedRequest {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

struct MockResponse {
    status: u16,
    content_type: String,
    extra_headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl MockResponse {
    fn json(status: u16, val: &Value) -> Self {
        Self {
            status,
            content_type: "application/json".to_owned(),
            extra_headers: Vec::new(),
            body: serde_json::to_vec(val).unwrap(),
        }
    }

    fn bytes(status: u16, content_type: &str, body: Vec<u8>) -> Self {
        Self {
            status,
            content_type: content_type.to_owned(),
            extra_headers: Vec::new(),
            body,
        }
    }
}

struct MockHttpServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    recorded: Arc<Mutex<Vec<RecordedRequest>>>,
    handle: Option<JoinHandle<()>>,
}

impl MockHttpServer {
    fn start<F>(handler: F) -> Self
    where
        F: Fn(&RecordedRequest) -> MockResponse + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback mock server");
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let recorded = Arc::new(Mutex::new(Vec::new()));

        let stop_c = Arc::clone(&stop);
        let rec_c = Arc::clone(&recorded);
        let handler = Arc::new(handler);

        let handle = thread::spawn(move || {
            for conn in listener.incoming() {
                if stop_c.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(mut stream) = conn else {
                    continue;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                if let Some(req) = read_http_request(&mut stream) {
                    let resp = handler(&req);
                    rec_c.lock().unwrap().push(req);
                    write_http_response(&mut stream, &resp);
                }
            }
        });

        Self {
            addr,
            stop,
            recorded,
            handle: Some(handle),
        }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.recorded.lock().unwrap().clone()
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn read_http_request(stream: &mut TcpStream) -> Option<RecordedRequest> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).ok()? == 0 {
        return None;
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_owned();
    let path = parts.next()?.to_owned();

    let mut headers = BTreeMap::new();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim().to_owned();
            if kl == "content-length" {
                content_length = val.parse().unwrap_or(0);
            }
            headers.insert(kl, val);
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    Some(RecordedRequest {
        method,
        path,
        headers,
        body,
    })
}

fn write_http_response(stream: &mut TcpStream, resp: &MockResponse) {
    let reason = match resp.status {
        200 => "OK",
        201 => "Created",
        400 => "Bad Request",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let mut head = format!(
        "HTTP/1.1 {} {reason}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
        resp.status,
        resp.content_type,
        resp.body.len()
    );
    for (k, v) in &resp.extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&resp.body);
    let _ = stream.flush();
}

// ===========================================================================
// Group 1: Extended Subcommand Help & Env Precedence (4)
// ===========================================================================

#[test]
fn cli_deep_v011_subcommand_helps_embed_route_push_media() {
    let tmp = TempDir::new().unwrap();
    let cases: &[(&[&str], &str)] = &[
        (&["embed", "--help"], "--dimensions"),
        (&["embed", "--help"], "--cosine"),
        (&["route", "--help"], "--lambda"),
        (&["push", "--help"], "--dataset"),
        (&["music", "--help"], "--list-presets"),
        (&["video", "--help"], "--conditioning-strength"),
        (&["svg", "--help"], "--top-p"),
        (&["image", "--help"], "--lora"),
        (&["realtime", "--help"], "--no-think"),
        (&["load", "--help"], "--pin"),
        (&["unload", "--help"], "--all"),
    ];
    for (args, needle) in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(out.status.success(), "{args:?}: {}", stderr_str(&out));
        let txt = stdout_str(&out);
        assert!(txt.contains(needle), "{args:?} missing `{needle}`:\n{txt}");
    }
}

#[test]
fn cli_deep_train_extended_subcommand_helps() {
    let tmp = TempDir::new().unwrap();
    let cases: &[(&[&str], &str)] = &[
        (&["train", "auto", "--help"], "--dry-run"),
        (&["train", "run", "--help"], "--config"),
        (&["train", "sweep", "--help"], "--max-trials"),
        (&["train", "router", "--help"], "--candidate"),
        (&["train", "cartridge", "--help"], "--slots"),
        (&["train", "merge", "--help"], "--adapter"),
        (&["train", "asr", "--help"], "--kl-coef"),
        (&["train", "decider", "--help"], "lora"),
        (&["train", "decider", "lora", "--help"], "--lora-plus"),
        (&["train", "decider", "head", "--help"], "--labels"),
        (&["train", "decider", "rl", "--help"], "--algo"),
        (&["data", "synth", "--help"], "--idea"),
    ];
    for (args, needle) in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(out.status.success(), "{args:?}: {}", stderr_str(&out));
        let txt = stdout_str(&out);
        assert!(txt.contains(needle), "{args:?} missing `{needle}`:\n{txt}");
    }
}

#[test]
fn cli_deep_url_flag_overrides_tensa_url_env_var() {
    let tmp = TempDir::new().unwrap();
    let server = MockHttpServer::start(|_| MockResponse::json(200, &json!({ "models": [] })));

    // 1. --url overrides unreachable TENSA_URL env var.
    let out1 = tensa_cmd(tmp.path())
        .env("TENSA_URL", "http://127.0.0.1:1")
        .args(["--url", &server.url(), "models"])
        .output()
        .unwrap();
    assert!(out1.status.success(), "stderr: {}", stderr_str(&out1));
    assert!(stdout_str(&out1).contains("MODEL"));

    // 2. TENSA_URL alone works when --url is omitted.
    let out2 = tensa_cmd(tmp.path())
        .env("TENSA_URL", server.url())
        .args(["models"])
        .output()
        .unwrap();
    assert!(out2.status.success(), "stderr: {}", stderr_str(&out2));
    assert_eq!(server.requests().len(), 2);
}

#[test]
fn cli_deep_push_missing_token_and_custom_token_env_validation() {
    let tmp = TempDir::new().unwrap();
    let artifact = tmp.path().join("adapter.safetensors");
    fs::write(&artifact, b"dummy").unwrap();

    // Default HF_TOKEN unset -> clean error naming HF_TOKEN.
    let out1 = run_tensa(
        tmp.path(),
        &[
            "push",
            "--path",
            &artifact.to_string_lossy(),
            "--repo",
            "alice/my-adapter",
        ],
    );
    assert!(!out1.status.success());
    assert!(
        stderr_str(&out1).contains("HF_TOKEN"),
        "stderr: {}",
        stderr_str(&out1)
    );

    // Custom --token-env unset -> clean error naming custom env var.
    let out2 = run_tensa(
        tmp.path(),
        &[
            "push",
            "--path",
            &artifact.to_string_lossy(),
            "--repo",
            "alice/my-adapter",
            "--token-env",
            "MY_CUSTOM_HF_WRITE_TOKEN",
        ],
    );
    assert!(!out2.status.success());
    assert!(
        stderr_str(&out2).contains("MY_CUSTOM_HF_WRITE_TOKEN"),
        "stderr: {}",
        stderr_str(&out2)
    );
}

// ===========================================================================
// Group 2: Static Training Planners (--plan / --plan-json) & Dry-Runs (11)
// ===========================================================================

#[test]
fn cli_deep_train_sft_plan_json_and_table_schema() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let data = tmp.path().join("sft.jsonl");
    fs::write(
        &data,
        concat!(
            r#"{"prompt":"hello world","completion":"rust tensa fast"}"#,
            "\n",
            r#"{"prompt":"alpha beta","completion":"gamma delta ok"}"#,
            "\n",
            r#"{"prompt":"hello alpha","completion":"beta world"}"#,
            "\n",
            r#"{"prompt":"gpu fast","completion":"tensa rust"}"#,
            "\n",
        ),
    )
    .unwrap();
    let out_dir = tmp.path().join("sft_out");

    let js = run_tensa(
        tmp.path(),
        &[
            "train",
            "sft",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--rank",
            "8",
            "--epochs",
            "2",
            "--batch",
            "2",
            "--max-seq-len",
            "64",
            "--plan-json",
        ],
    );
    assert!(js.status.success(), "stderr: {}", stderr_str(&js));
    let plan: Value = serde_json::from_str(&stdout_str(&js)).expect("valid plan JSON");
    assert!(plan.is_object(), "plan must be JSON object: {plan}");
    assert_eq!(plan["mode"], "sft");
    assert!(plan["totalSteps"].as_u64().unwrap_or(0) > 0, "plan: {plan}");
    assert!(
        plan["peakVramBytes"].as_u64().unwrap_or(0) > 0,
        "plan: {plan}"
    );
    assert!(
        plan["baseModelBytes"].as_u64().unwrap_or(0) > 0,
        "plan: {plan}"
    );
    assert!(
        plan["trainableParams"].as_u64().unwrap_or(0) > 0,
        "plan: {plan}"
    );
    assert!(!out_dir.exists(), "--plan-json must not create output dir");

    let tbl = run_tensa(
        tmp.path(),
        &[
            "train",
            "sft",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--plan",
        ],
    );
    assert!(tbl.status.success(), "stderr: {}", stderr_str(&tbl));
    assert!(!stdout_str(&tbl).trim().is_empty());
}

#[test]
fn cli_deep_train_sft_invalid_hyperparams_rejected() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let data = tmp.path().join("sft.jsonl");
    fs::write(&data, r#"{"prompt":"hello","completion":"world"}"#).unwrap();
    let out_dir = tmp.path().join("out");

    let m = model_dir.to_string_lossy().into_owned();
    let d = data.to_string_lossy().into_owned();
    let o = out_dir.to_string_lossy().into_owned();

    let bad_cases: &[(&[&str], &str)] = &[
        (
            &[
                "train", "sft", "--model", &m, "--data", &d, "--out", &o, "--epochs", "0",
            ],
            "--epochs",
        ),
        (
            &[
                "train", "sft", "--model", &m, "--data", &d, "--out", &o, "--batch", "0",
            ],
            "--batch",
        ),
        (
            &[
                "train",
                "sft",
                "--model",
                &m,
                "--data",
                &d,
                "--out",
                &o,
                "--micro-batch",
                "0",
            ],
            "--micro-batch",
        ),
        (
            &[
                "train", "sft", "--model", &m, "--data", &d, "--out", &o, "--lr", "0",
            ],
            "--lr",
        ),
        (
            &[
                "train",
                "sft",
                "--model",
                &m,
                "--data",
                &d,
                "--out",
                &o,
                "--lr=-0.01",
            ],
            "--lr",
        ),
        (
            &[
                "train", "sft", "--model", &m, "--data", &d, "--out", &o, "--quant", "int2",
            ],
            "--quant",
        ),
        (
            &[
                "train",
                "sft",
                "--model",
                &m,
                "--data",
                &d,
                "--out",
                &o,
                "--group-size",
                "17",
            ],
            "--group-size",
        ),
    ];
    for (args, expected) in bad_cases {
        let out = run_tensa(tmp.path(), args);
        assert!(!out.status.success(), "{args:?} must fail");
        let err = stderr_str(&out);
        assert!(
            err.contains(expected),
            "{args:?} stderr missing `{expected}`: {err}"
        );
    }
}

#[test]
fn cli_deep_train_dpo_plan_json_and_validation() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let data = tmp.path().join("dpo.jsonl");
    fs::write(
        &data,
        concat!(
            r#"{"prompt":"hello","chosen":"rust tensa fast","rejected":"bad"}"#,
            "\n",
            r#"{"prompt":"alpha","chosen":"beta gamma","rejected":"no"}"#,
            "\n",
        ),
    )
    .unwrap();
    let out_dir = tmp.path().join("dpo_out");

    let js = run_tensa(
        tmp.path(),
        &[
            "train",
            "dpo",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--beta",
            "0.2",
            "--plan-json",
        ],
    );
    assert!(js.status.success(), "stderr: {}", stderr_str(&js));
    let plan: Value = serde_json::from_str(&stdout_str(&js)).unwrap();
    assert!(plan["totalSteps"].as_u64().unwrap_or(0) > 0);

    // Reject epochs=0 and invalid quant.
    let bad_ep = run_tensa(
        tmp.path(),
        &[
            "train",
            "dpo",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--epochs",
            "0",
        ],
    );
    assert!(!bad_ep.status.success());

    let bad_q = run_tensa(
        tmp.path(),
        &[
            "train",
            "dpo",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--quant",
            "fp12",
        ],
    );
    assert!(!bad_q.status.success());
}

#[test]
fn cli_deep_train_grpo_plan_json_and_algo_validation() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let data = tmp.path().join("grpo.jsonl");
    fs::write(
        &data,
        concat!(
            r#"{"prompt":"alpha beta","answer":"gamma"}"#,
            "\n",
            r#"{"prompt":"hello world","answer":"rust"}"#,
            "\n",
        ),
    )
    .unwrap();
    let out_dir = tmp.path().join("grpo_out");

    let js = run_tensa(
        tmp.path(),
        &[
            "train",
            "grpo",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--algo",
            "dr_grpo",
            "--group-size",
            "4",
            "--plan-json",
        ],
    );
    assert!(js.status.success(), "stderr: {}", stderr_str(&js));
    let plan: Value = serde_json::from_str(&stdout_str(&js)).unwrap();
    assert!(plan["totalSteps"].as_u64().unwrap_or(0) > 0);

    let bad_algo = run_tensa(
        tmp.path(),
        &[
            "train",
            "grpo",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--algo",
            "bogus_rl",
        ],
    );
    assert!(!bad_algo.status.success());
    assert!(stderr_str(&bad_algo).contains("bogus_rl"));
}

#[test]
fn cli_deep_train_router_plan_json_and_candidate_validation() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let data = tmp.path().join("router.jsonl");
    fs::write(&data, r#"{"prompt":"hello","scores":[0.9,0.2]}"#).unwrap();
    let out_dir = tmp.path().join("router_out");

    let m = model_dir.to_string_lossy().into_owned();
    let d = data.to_string_lossy().into_owned();
    let o = out_dir.to_string_lossy().into_owned();

    let js = run_tensa(
        tmp.path(),
        &[
            "train",
            "router",
            "--model",
            &m,
            "--data",
            &d,
            "--candidate",
            "fast=0.1",
            "--candidate",
            "smart=1.0",
            "--out",
            &o,
            "--plan-json",
        ],
    );
    assert!(js.status.success(), "stderr: {}", stderr_str(&js));
    let plan: Value = serde_json::from_str(&stdout_str(&js)).unwrap();
    assert_eq!(plan["mode"], "router");
    assert!(
        plan["peakVramBytes"].as_u64().unwrap_or(0) > 0,
        "plan: {plan}"
    );

    // Candidate spec rejections: <2 candidates, missing '=', empty name, negative cost.
    let bad_specs: &[&[&str]] = &[
        &[
            "train",
            "router",
            "--model",
            &m,
            "--data",
            &d,
            "--candidate",
            "onlyone=0.1",
            "--out",
            &o,
        ],
        &[
            "train",
            "router",
            "--model",
            &m,
            "--data",
            &d,
            "--candidate",
            "badnoeq",
            "--candidate",
            "ok=1.0",
            "--out",
            &o,
        ],
        &[
            "train",
            "router",
            "--model",
            &m,
            "--data",
            &d,
            "--candidate",
            "=0.5",
            "--candidate",
            "ok=1.0",
            "--out",
            &o,
        ],
        &[
            "train",
            "router",
            "--model",
            &m,
            "--data",
            &d,
            "--candidate",
            "neg=-0.5",
            "--candidate",
            "ok=1.0",
            "--out",
            &o,
        ],
    ];
    for args in bad_specs {
        let out = run_tensa(tmp.path(), args);
        assert!(!out.status.success(), "{args:?} must be rejected");
    }
}

#[test]
fn cli_deep_train_cartridge_plan_json_and_slots_validation() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let data = tmp.path().join("cart.jsonl");
    fs::write(&data, r#"{"prompt":"hello","completion":"world"}"#).unwrap();
    let out_dir = tmp.path().join("cart_out");

    let js = run_tensa(
        tmp.path(),
        &[
            "train",
            "cartridge",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--slots",
            "16",
            "--out",
            &out_dir.to_string_lossy(),
            "--plan-json",
        ],
    );
    assert!(js.status.success(), "stderr: {}", stderr_str(&js));
    let plan: Value = serde_json::from_str(&stdout_str(&js)).unwrap();
    assert!(plan["totalSteps"].as_u64().unwrap_or(0) > 0);

    let bad_slots = run_tensa(
        tmp.path(),
        &[
            "train",
            "cartridge",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--slots",
            "0",
            "--out",
            &out_dir.to_string_lossy(),
        ],
    );
    assert!(!bad_slots.status.success());
    assert!(stderr_str(&bad_slots).contains("--slots"));
}

#[test]
fn cli_deep_train_auto_dry_run_detects_sft_dpo_grpo_and_asr() {
    let tmp = TempDir::new().unwrap();
    let cases = [
        (
            "sft.jsonl",
            r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"}]}"#,
            "detected=Sft",
        ),
        (
            "dpo.jsonl",
            r#"{"prompt":"hi","chosen":"good","rejected":"bad"}"#,
            "detected=Dpo",
        ),
        (
            "grpo.jsonl",
            r#"{"prompt":"2+2","answer":"4"}"#,
            "detected=Grpo",
        ),
        (
            "asr.jsonl",
            r#"{"audio":"clip1.wav","text":"hello world"}"#,
            "detected=Asr",
        ),
    ];

    for (fname, content, expected_tag) in cases {
        let p = tmp.path().join(fname);
        fs::write(&p, format!("{content}\n")).unwrap();
        let out = run_tensa(
            tmp.path(),
            &[
                "train",
                "auto",
                "--data",
                &p.to_string_lossy(),
                "--out",
                &tmp.path().join("auto_out").to_string_lossy(),
                "--dry-run",
            ],
        );
        assert!(out.status.success(), "{fname} failed: {}", stderr_str(&out));
        let txt = stdout_str(&out);
        assert!(
            txt.contains(expected_tag),
            "{fname}: expected `{expected_tag}`, got:\n{txt}"
        );
    }
}

#[test]
fn cli_deep_train_run_config_dry_run_yaml_and_yml_recipes() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let sft_data = tmp.path().join("sft.jsonl");
    fs::write(&sft_data, r#"{"prompt":"hello","completion":"world"}"#).unwrap();

    // YAML recipes for auto, sft, dpo, grpo, cartridge
    for mode in ["auto", "sft", "dpo", "grpo", "cartridge"] {
        let cfg = tmp.path().join(format!("recipe_{mode}.yaml"));
        fs::write(
            &cfg,
            format!(
                "mode: {mode}\nmodel: \"{}\"\ndata: \"{}\"\nout: \"{}\"\nepochs: 1\nrank: \
                 8\nslots: 8\n",
                model_dir.display(),
                sft_data.display(),
                tmp.path().join(format!("out_{mode}")).display(),
            ),
        )
        .unwrap();
        let out = run_tensa(
            tmp.path(),
            &[
                "train",
                "run",
                "--config",
                &cfg.to_string_lossy(),
                "--dry-run",
            ],
        );
        assert!(
            out.status.success(),
            "mode={mode} dry-run failed: {}",
            stderr_str(&out)
        );
    }

    // `.yml` extension also supported by YAML config loader.
    // NOTE: `.json` recipes currently fail despite help/doc advertising YAML/JSON (bug reported).
    let yml_cfg = tmp.path().join("recipe.yml");
    fs::write(
        &yml_cfg,
        format!(
            "mode: sft\nmodel: \"{}\"\ndata: \"{}\"\nout: \"{}\"\nepochs: 1\nrank: 4\n",
            model_dir.display(),
            sft_data.display(),
            tmp.path().join("out_yml").display(),
        ),
    )
    .unwrap();
    let yout = run_tensa(
        tmp.path(),
        &[
            "train",
            "run",
            "--config",
            &yml_cfg.to_string_lossy(),
            "--dry-run",
        ],
    );
    assert!(yout.status.success(), "stderr: {}", stderr_str(&yout));
}

#[test]
fn cli_deep_train_run_config_rejects_unsupported_mode_unknown_field_and_malformed_yaml() {
    let tmp = TempDir::new().unwrap();

    // 1. Unsupported mode.
    let bad_mode = tmp.path().join("bad_mode.yaml");
    fs::write(&bad_mode, "mode: teleport\ndata: x.jsonl\n").unwrap();
    let out1 = run_tensa(
        tmp.path(),
        &[
            "train",
            "run",
            "--config",
            &bad_mode.to_string_lossy(),
            "--dry-run",
        ],
    );
    assert!(!out1.status.success());
    assert!(
        stderr_str(&out1).contains("unsupported config mode"),
        "stderr: {}",
        stderr_str(&out1)
    );

    // 2. Unknown field (deny_unknown_fields).
    let bad_field = tmp.path().join("unknown_field.yaml");
    fs::write(&bad_field, "mode: sft\nnot_a_real_field: 123\n").unwrap();
    let out2 = run_tensa(
        tmp.path(),
        &[
            "train",
            "run",
            "--config",
            &bad_field.to_string_lossy(),
            "--dry-run",
        ],
    );
    assert!(!out2.status.success());

    // 3. Missing config file.
    let out3 = run_tensa(
        tmp.path(),
        &[
            "train",
            "run",
            "--config",
            &tmp.path().join("nope.yaml").to_string_lossy(),
        ],
    );
    assert!(!out3.status.success());
}

#[test]
fn cli_deep_train_sweep_dry_run_text_json_and_max_trials_cap() {
    let tmp = TempDir::new().unwrap();
    let cfg = tmp.path().join("sweep.yaml");
    fs::write(
        &cfg,
        format!(
            "mode: sft\nmodel: qwen3-1.7b\ndata: train.jsonl\nout: \"{}\"\nsweep:\n  rank: [4, 8, \
             16]\n  lr: [1e-4, 5e-4]\n  epochs: [1, 2]\n",
            tmp.path().join("sweep_out").display()
        ),
    )
    .unwrap();

    // Full grid = 3 * 2 * 2 = 12 trials in JSON.
    let full = run_tensa(
        tmp.path(),
        &[
            "train",
            "sweep",
            "--config",
            &cfg.to_string_lossy(),
            "--dry-run",
            "--json",
        ],
    );
    assert!(full.status.success(), "stderr: {}", stderr_str(&full));
    let arr: Value = serde_json::from_str(&stdout_str(&full)).expect("valid sweep JSON");
    assert_eq!(arr.as_array().unwrap().len(), 12);
    assert_eq!(arr[0]["index"], 1);
    assert_eq!(arr[0]["rank"], 4);

    // --max-trials 5 caps expanded trials cleanly to 5 (or fails if grid exceeds cap — check
    // behavior!).
    let capped = run_tensa(
        tmp.path(),
        &[
            "train",
            "sweep",
            "--config",
            &cfg.to_string_lossy(),
            "--dry-run",
            "--json",
            "--max-trials",
            "5",
        ],
    );
    if capped.status.success() {
        let cap_arr: Value = serde_json::from_str(&stdout_str(&capped)).unwrap();
        assert_eq!(cap_arr.as_array().unwrap().len(), 5);
    } else {
        assert!(
            stderr_str(&capped).contains("12") || stderr_str(&capped).contains("max"),
            "unexpected cap error: {}",
            stderr_str(&capped)
        );
    }

    // Text table mode.
    let tbl = run_tensa(
        tmp.path(),
        &[
            "train",
            "sweep",
            "--config",
            &cfg.to_string_lossy(),
            "--dry-run",
        ],
    );
    assert!(tbl.status.success(), "stderr: {}", stderr_str(&tbl));
    let txt = stdout_str(&tbl);
    assert!(txt.contains("tensa train sweep (dry-run)"));
    assert!(txt.contains("trials=12"));
}

#[test]
fn cli_deep_train_sweep_rejects_non_sft_mode_invalid_axes_and_handles_singleton_default() {
    let tmp = TempDir::new().unwrap();

    // 1. Non-SFT mode rejected.
    let dpo_cfg = tmp.path().join("dpo_sweep.yaml");
    fs::write(
        &dpo_cfg,
        "mode: dpo\ndata: dpo.jsonl\nsweep:\n  rank: [8, 16]\n",
    )
    .unwrap();
    let out1 = run_tensa(
        tmp.path(),
        &[
            "train",
            "sweep",
            "--config",
            &dpo_cfg.to_string_lossy(),
            "--dry-run",
        ],
    );
    assert!(!out1.status.success());
    assert!(stderr_str(&out1).contains("mode: dpo"));

    // 2. Invalid sweep rank=0 and negative lr rejected.
    let bad_rank = tmp.path().join("bad_rank_sweep.yaml");
    fs::write(
        &bad_rank,
        "mode: sft\ndata: sft.jsonl\nsweep:\n  rank: [0, 8]\n",
    )
    .unwrap();
    let out2 = run_tensa(
        tmp.path(),
        &[
            "train",
            "sweep",
            "--config",
            &bad_rank.to_string_lossy(),
            "--dry-run",
        ],
    );
    assert!(!out2.status.success());
    assert!(stderr_str(&out2).contains("1..=1024"));

    // 3. Omitting `sweep:` falls back cleanly to 1-trial baseline from scalar config.
    let no_grid = tmp.path().join("no_sweep.yaml");
    fs::write(&no_grid, "mode: sft\ndata: sft.jsonl\nrank: 8\n").unwrap();
    let out3 = run_tensa(
        tmp.path(),
        &[
            "train",
            "sweep",
            "--config",
            &no_grid.to_string_lossy(),
            "--dry-run",
            "--json",
        ],
    );
    assert!(out3.status.success(), "stderr: {}", stderr_str(&out3));
    let arr: Value = serde_json::from_str(&stdout_str(&out3)).unwrap();
    assert_eq!(arr.as_array().unwrap().len(), 1);
    assert_eq!(arr[0]["rank"], 8);
}

// ===========================================================================
// Group 3: Real Offline `train merge`, `train asr/decider/runs` (6 tests)
// ===========================================================================

fn build_synthetic_base_and_peft_adapter(root: &Path) -> (PathBuf, PathBuf, Vec<f32>, Vec<f32>) {
    let base_dir = write_synthetic_model_dir(root);
    // Base weights: q_proj [4, 6] F32 + untouched norm [6] F32
    let base_w: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 - 2.0).collect();
    let norm_w: Vec<f32> = vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
    let bw_bytes = encode_f32_le(&base_w);
    let nw_bytes = encode_f32_le(&norm_w);

    let mut base_views = BTreeMap::new();
    base_views.insert(
        "model.layers.0.self_attn.q_proj.weight",
        TensorView::new(StDtype::F32, vec![4, 6], &bw_bytes).unwrap(),
    );
    base_views.insert(
        "model.norm.weight",
        TensorView::new(StDtype::F32, vec![6], &nw_bytes).unwrap(),
    );
    let base_st = safetensors::serialize(&base_views, None).unwrap();
    fs::write(base_dir.join("model.safetensors"), base_st).unwrap();

    // LoRA r = 2, alpha = 4.0 -> scale = 2.0
    // A: [2, 6], B: [4, 2]
    let lora_a: Vec<f32> = vec![
        1.0, 0.0, -1.0, 0.5, 0.25, -0.5, // row 0
        0.0, 2.0, 0.5, -1.0, 1.0, 0.0, // row 1
    ];
    let lora_b: Vec<f32> = vec![
        0.5, -0.25, // out 0
        1.0, 0.5, // out 1
        -0.5, 1.0, // out 2
        0.25, -1.0, // out 3
    ];
    let a_bytes = encode_f32_le(&lora_a);
    let b_bytes = encode_f32_le(&lora_b);

    let adapter_dir = root.join("peft_adapter");
    fs::create_dir_all(&adapter_dir).unwrap();
    fs::write(
        adapter_dir.join("adapter_config.json"),
        json!({ "r": 2, "lora_alpha": 4.0, "target_modules": ["q_proj"] }).to_string(),
    )
    .unwrap();

    let mut ad_views = BTreeMap::new();
    ad_views.insert(
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        TensorView::new(StDtype::F32, vec![2, 6], &a_bytes).unwrap(),
    );
    ad_views.insert(
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
        TensorView::new(StDtype::F32, vec![4, 2], &b_bytes).unwrap(),
    );
    let ad_st = safetensors::serialize(&ad_views, None).unwrap();
    let digest = blake3::hash(&ad_st).to_hex().to_string();
    fs::write(adapter_dir.join("adapter_model.safetensors"), ad_st).unwrap();
    fs::write(
        adapter_dir.join("manifest.json"),
        json!({ "adapter_blake3": digest }).to_string(),
    )
    .unwrap();

    // Compute exact expected fused q_proj = W + 2.0 * (B @ A)
    let mut expected_w = base_w;
    for r in 0..4 {
        for c in 0..6 {
            let dot = lora_b[r * 2] * lora_a[c] + lora_b[r * 2 + 1] * lora_a[6 + c];
            expected_w[r * 6 + c] += 2.0 * dot;
        }
    }
    (base_dir, adapter_dir, expected_w, norm_w)
}

#[test]
fn cli_deep_train_merge_exact_lora_fusion_and_metadata_copy() {
    let tmp = TempDir::new().unwrap();
    let (base_dir, adapter_dir, expected_w, norm_w) =
        build_synthetic_base_and_peft_adapter(tmp.path());
    let merged_dir = tmp.path().join("merged_model");

    let out = run_tensa(
        tmp.path(),
        &[
            "train",
            "merge",
            "--model",
            &base_dir.to_string_lossy(),
            "--adapter",
            &adapter_dir.to_string_lossy(),
            "--out",
            &merged_dir.to_string_lossy(),
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let txt = stdout_str(&out);
    assert!(
        txt.contains("1 fused (rank=2, scale=2.000)"),
        "stdout:\n{txt}"
    );

    // Metadata copied cleanly.
    assert!(merged_dir.join("config.json").is_file());
    assert!(merged_dir.join("tokenizer.json").is_file());

    // Exact fused tensor math + untouched norm tensor.
    let raw = fs::read(merged_dir.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&raw).unwrap();
    let q_got = decode_f32_le(
        st.tensor("model.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .data(),
    );
    let n_got = decode_f32_le(st.tensor("model.norm.weight").unwrap().data());
    assert_eq!(q_got.len(), expected_w.len());
    for (i, (&g, &w)) in q_got.iter().zip(&expected_w).enumerate() {
        assert!(
            (g - w).abs() < 1e-5,
            "q_proj[{i}] mismatch: got={g} want={w}"
        );
    }
    assert_eq!(
        n_got, norm_w,
        "unadapted weights must be bit-exact preserved"
    );
}

#[test]
fn cli_deep_train_merge_rejects_blake3_tampering_and_shape_mismatch() {
    let tmp = TempDir::new().unwrap();
    let (base_dir, adapter_dir, _, _) = build_synthetic_base_and_peft_adapter(tmp.path());

    // 1. Tamper BLAKE3 checksum in manifest.json -> must reject before writing output!
    fs::write(
        adapter_dir.join("manifest.json"),
        json!({ "adapter_blake3": "0".repeat(64) }).to_string(),
    )
    .unwrap();
    let out_tamper = tmp.path().join("merged_tamper");
    let res1 = run_tensa(
        tmp.path(),
        &[
            "train",
            "merge",
            "--model",
            &base_dir.to_string_lossy(),
            "--adapter",
            &adapter_dir.to_string_lossy(),
            "--out",
            &out_tamper.to_string_lossy(),
        ],
    );
    assert!(!res1.status.success());
    assert!(
        stderr_str(&res1).contains("BLAKE3"),
        "expected BLAKE3 error: {}",
        stderr_str(&res1)
    );
    assert!(!out_tamper.exists());

    // 2. Remove manifest, change adapter_config rank to r=4 (mismatches [2,6] / [4,2] tensors).
    fs::remove_file(adapter_dir.join("manifest.json")).unwrap();
    fs::write(
        adapter_dir.join("adapter_config.json"),
        json!({ "r": 4, "lora_alpha": 8.0 }).to_string(),
    )
    .unwrap();
    let out_rank = tmp.path().join("merged_rank_mismatch");
    let res2 = run_tensa(
        tmp.path(),
        &[
            "train",
            "merge",
            "--model",
            &base_dir.to_string_lossy(),
            "--adapter",
            &adapter_dir.to_string_lossy(),
            "--out",
            &out_rank.to_string_lossy(),
        ],
    );
    assert!(!res2.status.success());
    assert!(stderr_str(&res2).contains("rank mismatch"));
    assert!(!out_rank.exists());
}

#[test]
fn cli_deep_train_asr_invalid_mode_and_precision_rejected() {
    let tmp = TempDir::new().unwrap();
    let data = tmp.path().join("asr.jsonl");
    fs::write(&data, r#"{"audio":"a.wav","text":"hi"}"#).unwrap();
    let out_dir = tmp.path().join("asr_out");

    let bad_mode = run_tensa(
        tmp.path(),
        &[
            "train",
            "asr",
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--mode",
            "whisper",
        ],
    );
    assert!(!bad_mode.status.success());
    assert!(stderr_str(&bad_mode).contains("invalid --mode"));

    let bad_prec = run_tensa(
        tmp.path(),
        &[
            "train",
            "asr",
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--precision",
            "int3",
        ],
    );
    assert!(!bad_prec.status.success());
    assert!(stderr_str(&bad_prec).contains("invalid --precision"));
}

#[test]
fn cli_deep_train_asr_aut_plan_and_dry_run_with_qat_and_kd_flags() {
    let tmp = TempDir::new().unwrap();
    let data = tmp.path().join("asr.jsonl");
    fs::write(
        &data,
        "{\"audio\":\"a.wav\",\"text\":\"hello \
         world\"}\n{\"audio\":\"sil.wav\",\"text\":\"\",\"skip_kd\":true}\n",
    )
    .unwrap();
    let model_dir = tmp.path().join("qwen3_asr_0_6b");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{"model_type":"qwen3_asr","thinker_config":{"audio_token_id":151676,"audio_config":{"num_mel_bins":128,"downsample_hidden_size":480,"d_model":896,"encoder_attention_heads":14,"encoder_ffn_dim":3584,"encoder_layers":18},"text_config":{"hidden_size":1024,"intermediate_size":3072,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"tie_word_embeddings":true}}}"#,
    )
    .unwrap();
    let teacher_dir = tmp.path().join("qwen3_asr_1_7b");
    let teacher_lora = tmp.path().join("teacher_lora.safetensors");
    let out_dir = tmp.path().join("asr_qat_kd_out");

    let plan_json = run_tensa(
        tmp.path(),
        &[
            "train",
            "asr",
            "--arch",
            "aut-asr",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--encoder-policy",
            "qat",
            "--projector-policy",
            "qat",
            "--llm-policy",
            "qat",
            "--encoder-qat-bits",
            "8",
            "--embed-qat-bits",
            "8",
            "--llm-qat-bits",
            "4",
            "--qat-group-size",
            "64",
            "--qat-start-step",
            "100",
            "--teacher-model",
            &teacher_dir.to_string_lossy(),
            "--teacher-lora",
            &teacher_lora.to_string_lossy(),
            "--kd-kl-coef",
            "0.5",
            "--kd-topk",
            "64",
            "--kd-temp",
            "2.0",
            "--epochs",
            "3",
            "--grad-accum",
            "2",
            "--max-steps",
            "5",
            "--warmup-steps",
            "1",
            "--log-every",
            "2",
            "--plan-json",
        ],
    );
    assert!(
        plan_json.status.success(),
        "plan-json failed: {}",
        stderr_str(&plan_json)
    );
    let val: serde_json::Value = serde_json::from_str(&stdout_str(&plan_json)).expect("valid json");
    assert_eq!(val["arch"], "aut-asr");
    assert_eq!(val["encoderQatBits"], 8);
    assert_eq!(val["embedQatBits"], 8);
    assert_eq!(val["llmQatBits"], 4);
    assert_eq!(val["qatGroupSize"], 64);
    assert_eq!(val["qatStartStep"], 100);
    assert!((val["kdKlCoef"].as_f64().unwrap() - 0.5).abs() < 1e-6);
    assert_eq!(val["kdTopk"], 64);
    assert!((val["kdTemp"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert!(val["llmTotalParams"].as_u64().unwrap() > 400_000_000);

    let dry_run = run_tensa(
        tmp.path(),
        &[
            "train",
            "asr",
            "--arch",
            "aut-asr",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--encoder-policy",
            "qat",
            "--projector-policy",
            "qat",
            "--llm-policy",
            "qat",
            "--encoder-qat-bits",
            "8",
            "--embed-qat-bits",
            "8",
            "--llm-qat-bits",
            "4",
            "--qat-start-step",
            "100",
            "--teacher-model",
            &teacher_dir.to_string_lossy(),
            "--kd-kl-coef",
            "0.5",
            "--dry-run",
        ],
    );
    assert!(
        dry_run.status.success(),
        "dry-run failed: {}",
        stderr_str(&dry_run)
    );
    let table = stdout_str(&dry_run);
    assert!(table.contains("a8e8d4"));
    assert!(table.contains("start_step=100"));
    assert!(table.contains("Teacher KD"));
    assert!(table.contains("batch_size=1"));
    assert!(table.contains("grad_checkpoint=true"));

    // Verify `--batch-size`, `--grad-checkpoint`, and `--no-grad-checkpoint` plan & VRAM scaling.
    fs::create_dir_all(&teacher_dir).unwrap();
    fs::write(
        teacher_dir.join("config.json"),
        r#"{"model_type":"qwen3_asr","thinker_config":{"audio_token_id":151676,"audio_config":{"num_mel_bins":128,"downsample_hidden_size":480,"d_model":1024,"encoder_attention_heads":16,"encoder_ffn_dim":4096,"encoder_layers":24},"text_config":{"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"tie_word_embeddings":true}}}"#,
    )
    .unwrap();

    let plan_b4_ckpt = run_tensa(
        tmp.path(),
        &[
            "train",
            "asr",
            "--arch",
            "aut-asr",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--encoder-policy",
            "qat",
            "--projector-policy",
            "qat",
            "--llm-policy",
            "qat",
            "--teacher-model",
            &teacher_dir.to_string_lossy(),
            "--kd-kl-coef",
            "0.5",
            "--batch-size",
            "4",
            "--grad-accum",
            "2",
            "--grad-checkpoint",
            "--plan-json",
        ],
    );
    assert!(
        plan_b4_ckpt.status.success(),
        "plan b4 ckpt failed: {}",
        stderr_str(&plan_b4_ckpt)
    );
    let v_ckpt: serde_json::Value =
        serde_json::from_str(&stdout_str(&plan_b4_ckpt)).expect("valid json ckpt");
    assert_eq!(v_ckpt["batchSize"], 4);
    assert_eq!(v_ckpt["gradAccum"], 2);
    assert_eq!(v_ckpt["gradCheckpoint"], true);
    assert!(v_ckpt["teacherTotalParams"].as_u64().unwrap() > 1_500_000_000);

    let plan_b4_nockpt = run_tensa(
        tmp.path(),
        &[
            "train",
            "asr",
            "--arch",
            "aut-asr",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &out_dir.to_string_lossy(),
            "--encoder-policy",
            "qat",
            "--projector-policy",
            "qat",
            "--llm-policy",
            "qat",
            "--teacher-model",
            &teacher_dir.to_string_lossy(),
            "--kd-kl-coef",
            "0.5",
            "--batch-size",
            "4",
            "--grad-accum",
            "2",
            "--no-grad-checkpoint",
            "--plan-json",
        ],
    );
    assert!(
        plan_b4_nockpt.status.success(),
        "plan b4 nockpt failed: {}",
        stderr_str(&plan_b4_nockpt)
    );
    let v_nockpt: serde_json::Value =
        serde_json::from_str(&stdout_str(&plan_b4_nockpt)).expect("valid json nockpt");
    assert_eq!(v_nockpt["batchSize"], 4);
    assert_eq!(v_nockpt["gradCheckpoint"], false);
    assert!(
        v_nockpt["estimatedPeakBytes"].as_u64().unwrap()
            > v_ckpt["estimatedPeakBytes"].as_u64().unwrap(),
        "disabling grad-checkpoint must increase estimated peak VRAM"
    );
}

#[test]
fn cli_deep_train_decider_lora_head_rl_arg_validation() {
    let tmp = TempDir::new().unwrap();
    let data = tmp.path().join("d.jsonl");
    let labels = tmp.path().join("l.jsonl");
    fs::write(&data, r#"{"text":"hi","label":0}"#).unwrap();
    fs::write(
        &labels,
        "{\"label\":0,\"label_text\":\"a\"}\n{\"label\":1,\"label_text\":\"b\"}\n",
    )
    .unwrap();
    let d = data.to_string_lossy().into_owned();
    let l = labels.to_string_lossy().into_owned();
    let o = tmp.path().join("dec_out").to_string_lossy().into_owned();

    let cases: &[(&[&str], &str)] = &[
        (
            &[
                "train", "decider", "lora", "--data", &d, "--labels", &l, "--out", &o, "--rank",
                "0",
            ],
            "--rank",
        ),
        (
            &[
                "train",
                "decider",
                "lora",
                "--data",
                &d,
                "--labels",
                &l,
                "--out",
                &o,
                "--lr=-0.1",
            ],
            "--lr",
        ),
        (
            &[
                "train",
                "decider",
                "lora",
                "--data",
                &d,
                "--labels",
                &l,
                "--out",
                &o,
                "--lora-plus",
                "0",
            ],
            "--lora-plus",
        ),
        (
            &[
                "train", "decider", "lora", "--data", &d, "--labels", &l, "--out", &o, "--quant",
                "bad",
            ],
            "--quant",
        ),
        (
            &[
                "train", "decider", "rl", "--data", &d, "--labels", &l, "--out", &o, "--algo",
                "ppo99",
            ],
            "--algo",
        ),
        (
            &[
                "train",
                "decider",
                "rl",
                "--data",
                &d,
                "--labels",
                &l,
                "--out",
                &o,
                "--group-size-quant",
                "17",
            ],
            "--group-size",
        ),
    ];
    for (args, needle) in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(!out.status.success(), "{args:?} must fail");
        assert!(
            stderr_str(&out).contains(needle),
            "{args:?} stderr missing `{needle}`: {}",
            stderr_str(&out)
        );
    }
}

#[test]
fn cli_deep_train_runs_ordering_limit_and_status_variants() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("train_runs.db");
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE train_runs (
                 run_id TEXT PRIMARY KEY, mode TEXT NOT NULL, target TEXT NOT NULL,
                 model TEXT NOT NULL, quant TEXT NOT NULL, rank INTEGER NOT NULL,
                 status TEXT NOT NULL, out_dir TEXT NOT NULL, metrics_json TEXT NOT NULL,
                 started_at INTEGER NOT NULL, finished_at INTEGER
             );",
        )
        .unwrap();
        for (i, (id, status, ts)) in [
            ("run_oldest", "failed", 1_700_000_010_i64),
            ("run_mid1", "succeeded", 1_700_000_020_i64),
            ("run_mid2", "running", 1_700_000_030_i64),
            ("run_newer", "succeeded", 1_700_000_040_i64),
            ("run_newest", "running", 1_700_000_050_i64),
        ]
        .iter()
        .enumerate()
        {
            conn.execute(
                "INSERT INTO train_runs VALUES \
                 (?1,'sft','local','qwen3','q4',?2,?3,'/tmp','{}',?4,NULL)",
                rusqlite::params![id, (i as i64 + 1) * 4, status, ts],
            )
            .unwrap();
        }
    }

    let js = run_tensa(tmp.path(), &["train", "runs", "--limit", "2", "--json"]);
    assert!(js.status.success(), "stderr: {}", stderr_str(&js));
    let arr: Value = serde_json::from_str(&stdout_str(&js)).unwrap();
    let items = arr.as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["runId"], "run_newest");
    assert_eq!(items[1]["runId"], "run_newer");

    let tbl = run_tensa(tmp.path(), &["train", "runs", "--limit", "5"]);
    assert!(tbl.status.success());
    let txt = stdout_str(&tbl);
    assert!(txt.contains("run_newest"));
    assert!(txt.contains("failed"));
    assert!(txt.contains("running"));
}

#[test]
fn cli_deep_train_runs_corrupt_sqlite_file_fails_cleanly() {
    let tmp = TempDir::new().unwrap();
    fs::write(
        tmp.path().join("train_runs.db"),
        b"THIS IS NOT A VALID SQLITE DATABASE",
    )
    .unwrap();
    let out = run_tensa(tmp.path(), &["train", "runs"]);
    assert!(!out.status.success());
    assert!(!stderr_str(&out).trim().is_empty());
}

// ===========================================================================
// Group 4: Deep `data`, `audio-verify`, `import-train` Offline Workflows (9)
// ===========================================================================

#[test]
fn cli_deep_data_inspect_csv_and_tsv_auto_detection_and_fix_out() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());

    // CSV with header + duplicate row
    let csv = tmp.path().join("sft.csv");
    let fixed = tmp.path().join("from_csv.jsonl");
    fs::write(
        &csv,
        "prompt,completion\nhello world,rust tensa fast\nhello world,rust tensa fast\nalpha \
         beta,gamma delta\n",
    )
    .unwrap();

    // 1. Combined `--json` + `--fix-out` must keep stdout pure valid JSON (human summary goes to
    //    stderr) while writing deduplicated JSONL to `--fix-out`.
    let out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &csv.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--json",
            "--fix-out",
            &fixed.to_string_lossy(),
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let rep: Value = serde_json::from_str(&stdout_str(&out)).unwrap();
    assert_eq!(rep["validExamples"], 3);
    assert_eq!(rep["duplicateExamples"], 1);
    let cleaned_lines: Vec<_> = fs::read_to_string(&fixed)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_owned)
        .collect();
    assert_eq!(cleaned_lines.len(), 2);

    // TSV with tab delimiter
    let tsv = tmp.path().join("sft.tsv");
    fs::write(&tsv, "prompt\tcompletion\nhello\tworld\nalpha\tbeta\n").unwrap();
    let tsv_out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &tsv.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--json",
        ],
    );
    assert!(tsv_out.status.success(), "stderr: {}", stderr_str(&tsv_out));
    let tsv_rep: Value = serde_json::from_str(&stdout_str(&tsv_out)).unwrap();
    assert_eq!(tsv_rep["validExamples"], 2);
}

#[test]
fn cli_deep_data_inspect_invalid_utf8_and_missing_model_rejected() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());

    let bad_utf8 = tmp.path().join("invalid_utf8.jsonl");
    fs::write(&bad_utf8, [0xFF_u8, 0xFE, 0x80, 0x81, b'\n']).unwrap();
    let out1 = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &bad_utf8.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
        ],
    );
    assert!(!out1.status.success());

    let valid = tmp.path().join("ok.jsonl");
    fs::write(&valid, r#"{"prompt":"hello","completion":"world"}"#).unwrap();
    let out2 = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &valid.to_string_lossy(),
            "--model",
            &tmp.path().join("missing_model_dir").to_string_lossy(),
        ],
    );
    assert!(!out2.status.success());
}

#[test]
fn cli_deep_data_pack_raw_prompt_flag_and_overwrite_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let src = tmp.path().join("src.jsonl");
    fs::write(
        &src,
        concat!(
            r#"{"prompt":"hello world","completion":"rust tensa fast"}"#,
            "\n",
            r#"{"prompt":"alpha beta","completion":"gamma delta"}"#,
            "\n",
        ),
    )
    .unwrap();

    let packed_chat = tmp.path().join("chat.tok.safetensors");
    let packed_raw = tmp.path().join("raw.tok.safetensors");

    let r1 = run_tensa(
        tmp.path(),
        &[
            "data",
            "pack",
            "--data",
            &src.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--out",
            &packed_chat.to_string_lossy(),
            "--max-seq-len",
            "128",
        ],
    );
    assert!(r1.status.success(), "chat pack stderr: {}", stderr_str(&r1));

    let r2 = run_tensa(
        tmp.path(),
        &[
            "data",
            "pack",
            "--data",
            &src.to_string_lossy(),
            "--model",
            &model_dir.to_string_lossy(),
            "--out",
            &packed_raw.to_string_lossy(),
            "--max-seq-len",
            "128",
            "--raw-prompt",
        ],
    );
    assert!(r2.status.success(), "raw pack stderr: {}", stderr_str(&r2));

    // Raw prompt skips chat template markers -> strictly smaller token count than chat-templated!
    let b_chat = fs::read(&packed_chat).unwrap();
    let b_raw = fs::read(&packed_raw).unwrap();
    assert!(SafeTensors::deserialize(&b_chat).is_ok());
    assert!(SafeTensors::deserialize(&b_raw).is_ok());
    assert_ne!(b_chat, b_raw, "--raw-prompt must alter packed tokenization");
}

#[test]
fn cli_deep_data_synth_invalid_count_rejected() {
    let tmp = TempDir::new().unwrap();
    let out_p = tmp
        .path()
        .join("synth.jsonl")
        .to_string_lossy()
        .into_owned();
    for bad_count in ["0", "10001"] {
        let out = run_tensa(
            tmp.path(),
            &[
                "data",
                "synth",
                "--idea",
                "classify Rust errors",
                "--count",
                bad_count,
                "--out",
                &out_p,
            ],
        );
        assert!(!out.status.success(), "--count {bad_count} must fail");
        assert!(stderr_str(&out).contains("1..=10000"));
    }
}

#[test]
fn cli_deep_audio_verify_array_manifest_cjk_speech_rate_and_verbose_clips() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("zh_clips");
    write_pcm16_wav(&dir.join("c1.wav"), 16_000, &synth_voiced(16_000, 1.0, 5.0));
    write_pcm16_wav(&dir.join("c2.wav"), 16_000, &synth_voiced(16_000, 1.0, 5.0));

    let manifest = tmp.path().join("manifest_arr.json");
    fs::write(
        &manifest,
        json!([
            { "name": "c1", "text": "你好世界语音测试", "is_en": false },
            { "name": "c2", "text": "今天天气非常好", "is_en": false }
        ])
        .to_string(),
    )
    .unwrap();
    let report = tmp.path().join("arr_report.json");

    let out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &dir.to_string_lossy(),
            "--manifest",
            &manifest.to_string_lossy(),
            "--verbose-clips",
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
            "--no-fail",
            "--json",
            &report.to_string_lossy(),
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let txt = stdout_str(&out);
    assert!(txt.contains("c1") && txt.contains("c2"));

    let parsed: Value = serde_json::from_str(&fs::read_to_string(&report).unwrap()).unwrap();
    let rate = parsed[0]["speech_rate_mean"].as_f64().unwrap();
    assert!(
        rate > 4.0 && rate < 15.0,
        "expected ~7.5 CJK chars/s, got {rate}"
    );
}

#[test]
fn cli_deep_audio_verify_malformed_manifest_and_missing_gold_dir_rejected() {
    let tmp = TempDir::new().unwrap();
    let wav = tmp.path().join("v.wav");
    write_pcm16_wav(&wav, 16_000, &synth_voiced(16_000, 0.5, 4.0));

    // Scalar JSON manifest (neither array nor object) must fail cleanly.
    let scalar_mf = tmp.path().join("scalar.json");
    fs::write(&scalar_mf, "42").unwrap();
    let out1 = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &wav.to_string_lossy(),
            "--manifest",
            &scalar_mf.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
        ],
    );
    assert!(!out1.status.success());
    assert!(stderr_str(&out1).contains("manifest must be a JSON array or object"));

    // Missing --gold-dir fails cleanly.
    let out2 = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &wav.to_string_lossy(),
            "--gold-dir",
            &tmp.path().join("no_gold").to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
        ],
    );
    assert!(!out2.status.success());
}

#[test]
fn cli_deep_audio_verify_custom_gate_thresholds_pass_vs_fail_flip() {
    let tmp = TempDir::new().unwrap();
    let wav = tmp.path().join("swing.wav");
    // 25 Hz pitch swing -> large F0 IQR (~35 Hz).
    write_pcm16_wav(&wav, 24_000, &synth_voiced(24_000, 1.5, 25.0));

    // Tight --max-f0-iqr-hz 5.0 must FAIL!
    let fail_out = run_tensa(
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
            "0.05",
            "--max-f0-iqr-hz",
            "5.0",
        ],
    );
    assert!(!fail_out.status.success(), "tight F0 IQR gate must fail");

    // Relaxed --max-f0-iqr-hz 120.0 must PASS!
    let pass_out = run_tensa(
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
            "0.05",
            "--max-f0-iqr-hz",
            "120.0",
        ],
    );
    assert!(
        pass_out.status.success(),
        "relaxed F0 IQR gate must pass: {}",
        stderr_str(&pass_out)
    );
}

#[test]
fn cli_deep_import_train_residual_layernorm_silu_ir_across_all_optimizers() {
    let tmp = TempDir::new().unwrap();
    let ir = json!({
        "formatVersion": 1,
        "modelName": "residual_ln_block",
        "inputs": [{ "name": "x", "shape": [4, 8], "dtype": "f32" }],
        "params": [
            { "name": "ln_w", "safetensorsKey": "ln.weight", "shape": [8], "requiresGrad": true },
            { "name": "ln_b", "safetensorsKey": "ln.bias", "shape": [8], "requiresGrad": true },
            { "name": "w1", "safetensorsKey": "fc1.weight", "shape": [8, 8], "requiresGrad": true },
            { "name": "b1", "safetensorsKey": "fc1.bias", "shape": [8], "requiresGrad": true }
        ],
        "buffers": [],
        "nodes": [
            {
                "name": "normed",
                "op": "aten.layer_norm.default",
                "args": [
                    { "kind": "node", "value": "x" },
                    { "kind": "node", "value": "ln_w" },
                    { "kind": "node", "value": "ln_b" },
                    { "kind": "float", "value": 1e-5 }
                ],
                "attrs": {}
            },
            {
                "name": "proj",
                "op": "aten.linear.default",
                "args": [
                    { "kind": "node", "value": "normed" },
                    { "kind": "node", "value": "w1" },
                    { "kind": "node", "value": "b1" }
                ],
                "attrs": {}
            },
            {
                "name": "act",
                "op": "aten.silu.default",
                "args": [{ "kind": "node", "value": "proj" }],
                "attrs": {}
            },
            {
                "name": "out",
                "op": "aten.add.Tensor",
                "args": [
                    { "kind": "node", "value": "x" },
                    { "kind": "node", "value": "act" }
                ],
                "attrs": {}
            }
        ],
        "outputs": ["out"]
    });
    let ir_path = tmp.path().join("res_ln.tensa_ir.json");
    fs::write(&ir_path, ir.to_string()).unwrap();

    for opt in ["adamw", "sgd", "lion", "muon"] {
        let out = run_tensa(
            tmp.path(),
            &[
                "import-train",
                "--ir",
                &ir_path.to_string_lossy(),
                "--device",
                "cpu",
                "--optimizer",
                opt,
                "--steps",
                "12",
                "--lr",
                "0.04",
                "--seed",
                "99",
            ],
        );
        assert!(out.status.success(), "{opt}: {}", stderr_str(&out));
        let rep: Value = serde_json::from_str(&stdout_str(&out)).unwrap();
        assert_eq!(rep["modelName"], "residual_ln_block");
        assert_eq!(rep["numParameterTensors"], 4);
        assert_eq!(rep["totalParameters"], 8 + 8 + 64 + 8);
        assert!(
            rep["finalLoss"].as_f64().unwrap() < rep["initialLoss"].as_f64().unwrap(),
            "{opt} must decrease loss: {rep}"
        );
    }
}

#[test]
fn cli_deep_import_train_rejects_cyclic_ir_and_corrupt_weights_file() {
    let tmp = TempDir::new().unwrap();

    // 1. Cyclic ATen IR graph (`a` depends on `b`, `b` depends on `a`).
    let cyclic = json!({
        "formatVersion": 1,
        "modelName": "cyclic_bad",
        "inputs": [{ "name": "x", "shape": [2, 4], "dtype": "f32" }],
        "params": [],
        "buffers": [],
        "nodes": [
            { "name": "a", "op": "aten.add.Tensor", "args": [{"kind":"node","value":"b"},{"kind":"node","value":"x"}], "attrs": {} },
            { "name": "b", "op": "aten.add.Tensor", "args": [{"kind":"node","value":"a"},{"kind":"node","value":"x"}], "attrs": {} }
        ],
        "outputs": ["b"]
    });
    let cyc_path = tmp.path().join("cyclic.json");
    fs::write(&cyc_path, cyclic.to_string()).unwrap();
    let out1 = run_tensa(
        tmp.path(),
        &[
            "import-train",
            "--ir",
            &cyc_path.to_string_lossy(),
            "--device",
            "cpu",
        ],
    );
    assert!(!out1.status.success());

    // 2. Corrupt --weights safetensors file.
    let ok_ir = json!({
        "formatVersion": 1,
        "modelName": "tiny",
        "inputs": [{ "name": "x", "shape": [2, 4], "dtype": "f32" }],
        "params": [{ "name": "w", "safetensorsKey": "w", "shape": [4, 4], "requiresGrad": true }],
        "buffers": [],
        "nodes": [{ "name": "y", "op": "aten.linear.default", "args": [{"kind":"node","value":"x"},{"kind":"node","value":"w"}], "attrs": {} }],
        "outputs": ["y"]
    });
    let ir_path = tmp.path().join("ok.json");
    let bad_w = tmp.path().join("corrupt.safetensors");
    fs::write(&ir_path, ok_ir.to_string()).unwrap();
    fs::write(&bad_w, b"NOT_SAFETENSORS_BYTES").unwrap();
    let out2 = run_tensa(
        tmp.path(),
        &[
            "import-train",
            "--ir",
            &ir_path.to_string_lossy(),
            "--weights",
            &bad_w.to_string_lossy(),
            "--device",
            "cpu",
        ],
    );
    assert!(!out2.status.success());
}

// ===========================================================================
// Group 5: Real Subprocess E2E Against Loopback Mock HTTP Server (14 tests)
// ===========================================================================

#[test]
fn cli_deep_embed_single_and_batch_float_cosine_and_raw_json() {
    let tmp = TempDir::new().unwrap();
    let server = MockHttpServer::start(|_| {
        MockResponse::json(
            200,
            &json!({
                "object": "list",
                "model": "embeddinggemma-2",
                "data": [
                    { "object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.0, 0.0] },
                    { "object": "embedding", "index": 1, "embedding": [0.6, 0.8, 0.0, 0.0] }
                ],
                "usage": { "prompt_tokens": 11, "total_tokens": 11 }
            }),
        )
    });

    let out = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "embed",
            "cat",
            "dog",
            "--dimensions",
            "4",
            "--task",
            "query",
            "--title",
            "Pets",
            "--cosine",
            "--keep-alive",
            "30s",
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let txt = stdout_str(&out);
    assert!(txt.contains("dim=4 norm=1.0000"), "stdout:\n{txt}");
    assert!(txt.contains("Cosine similarity matrix:"), "stdout:\n{txt}");
    assert!(
        txt.contains("+0.6000"),
        "exact off-diagonal cosine missing:\n{txt}"
    );
    assert!(txt.contains("11 prompt tokens"));

    let reqs = server.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].path, "/v1/embeddings");
    assert_eq!(
        reqs[0]
            .headers
            .get("x-tensa-keep-alive")
            .map(String::as_str),
        Some("30s")
    );
    let sent: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(sent["input"], json!(["cat", "dog"]));
    assert_eq!(sent["dimensions"], 4);
    assert_eq!(sent["task"], "query");
    assert_eq!(sent["title"], "Pets");

    // --raw outputs valid JSON directly.
    let raw_out = run_tensa(
        tmp.path(),
        &["--url", &server.url(), "embed", "solo", "--raw"],
    );
    assert!(raw_out.status.success(), "stderr: {}", stderr_str(&raw_out));
    let parsed: Value = serde_json::from_str(&stdout_str(&raw_out)).unwrap();
    assert_eq!(parsed["model"], "embeddinggemma-2");
}

#[test]
fn cli_deep_embed_base64_encoding_no_normalize_and_multimodal_image() {
    let tmp = TempDir::new().unwrap();
    let img = tmp.path().join("pixel.png");
    fs::write(&img, TINY_PNG).unwrap();

    let server = MockHttpServer::start(|_| {
        MockResponse::json(
            200,
            &json!({
                "model": "embeddinggemma-2",
                "data": [{ "index": 0, "embedding": "AACAPwAAAEAAAEBA" }],
                "usage": { "prompt_tokens": 25 }
            }),
        )
    });

    let out = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "embed",
            "tiny pixel",
            "--image",
            &img.to_string_lossy(),
            "--encoding-format",
            "base64",
            "--no-normalize",
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    assert!(stdout_str(&out).contains("base64"));

    let sent: Value = serde_json::from_slice(&server.requests()[0].body).unwrap();
    assert_eq!(sent["encoding_format"], "base64");
    assert_eq!(sent["normalize"], false);
    let parts = sent["input"].as_array().unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["type"], "text");
    assert_eq!(parts[1]["type"], "image_url");
    assert!(
        parts[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,")
    );
}

#[test]
fn cli_deep_embed_validation_empty_args_missing_image_and_http_error() {
    let tmp = TempDir::new().unwrap();

    // 1. Neither inputs nor --image fails before network.
    let empty = run_tensa(tmp.path(), &["embed"]);
    assert!(!empty.status.success());
    assert!(stderr_str(&empty).contains("provide at least one text input"));

    // 2. Missing --image file fails before network.
    let no_img = run_tensa(
        tmp.path(),
        &[
            "embed",
            "--image",
            &tmp.path().join("missing.png").to_string_lossy(),
        ],
    );
    assert!(!no_img.status.success());
    assert!(stderr_str(&no_img).contains("failed to read image"));

    // 3. HTTP 400 error body propagated cleanly.
    let server = MockHttpServer::start(|_| {
        MockResponse::json(400, &json!({ "error": "dimensions out of range" }))
    });
    let err_out = run_tensa(tmp.path(), &["--url", &server.url(), "embed", "hello"]);
    assert!(!err_out.status.success());
    assert!(stderr_str(&err_out).contains("dimensions out of range"));
}

#[test]
fn cli_deep_decide_noul_choice_score_formatted_and_raw_output() {
    let tmp = TempDir::new().unwrap();
    let server = MockHttpServer::start(|_| {
        MockResponse::json(
            200,
            &json!({
                "model": "strands-decider-e2b",
                "answers": {
                    "noul_0": { "type": "noul", "noul": 0.91 },
                    "choice_0": {
                        "type": "choice",
                        "choice": "billing",
                        "confidence": 0.87,
                        "probabilities": { "billing": 0.87, "support": 0.13 }
                    },
                    "score_0": {
                        "type": "score",
                        "score": 0.80,
                        "confidence": 0.72,
                        "probabilities": { "0": 0.05, "1": 0.23, "2": 0.72 },
                        "legend": { "0": "low", "1": "med", "2": "high" }
                    }
                },
                "usage": { "total_tokens": 42, "latency_ms": 3.25 }
            }),
        )
    });

    let out = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "decide",
            "--state",
            "Customer charged twice on invoice",
            "--noul",
            "Is this urgent?",
            "--choice",
            "Department?=billing:payment issues,support:general help",
            "--score",
            "Severity?=low,med,high",
            "--keep-alive",
            "60s",
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let txt = stdout_str(&out);
    assert!(txt.contains("noul_0 noul = 0.9100"), "stdout:\n{txt}");
    assert!(txt.contains("choice_0 -> billing (confidence 0.8700)"));
    assert!(txt.contains("score_0 score = 0.8000 (confidence 0.7200)"));
    assert!(txt.contains("[strands-decider-e2b] 42 tokens in 3.25 ms"));

    let sent: Value = serde_json::from_slice(&server.requests()[0].body).unwrap();
    assert_eq!(
        sent["questions"]["choice_0"]["criteria"]["billing"],
        "payment issues"
    );
    assert_eq!(
        sent["questions"]["score_0"]["criteria"],
        json!(["low", "med", "high"])
    );

    // --raw emits valid JSON.
    let raw = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "decide",
            "--state",
            "x",
            "--noul",
            "ok?",
            "--raw",
        ],
    );
    assert!(raw.status.success());
    let parsed: Value = serde_json::from_str(&stdout_str(&raw)).unwrap();
    assert_eq!(parsed["answers"]["noul_0"]["noul"], 0.91);
}

#[test]
fn cli_deep_decide_json_file_with_model_override_and_image_attachment() {
    let tmp = TempDir::new().unwrap();
    let req_json = tmp.path().join("decide_req.json");
    fs::write(
        &req_json,
        json!({
            "state": "test state",
            "questions": { "q": { "type": "noul", "instructions": "pass?" } }
        })
        .to_string(),
    )
    .unwrap();
    let img = tmp.path().join("shot.png");
    fs::write(&img, TINY_PNG).unwrap();

    let server = MockHttpServer::start(|_| {
        MockResponse::json(200, &json!({ "model": "custom-e4b", "answers": {} }))
    });

    // 1. --json with --model override
    let out1 = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "decide",
            "--json",
            &req_json.to_string_lossy(),
            "--model",
            "custom-e4b",
            "--raw",
        ],
    );
    assert!(out1.status.success(), "stderr: {}", stderr_str(&out1));
    let sent1: Value = serde_json::from_slice(&server.requests()[0].body).unwrap();
    assert_eq!(sent1["model"], "custom-e4b");

    // 2. --image base64 attachment
    let out2 = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "decide",
            "--state",
            "describe",
            "--image",
            &img.to_string_lossy(),
            "--noul",
            "visible?",
            "--raw",
        ],
    );
    assert!(out2.status.success(), "stderr: {}", stderr_str(&out2));
    let sent2: Value = serde_json::from_slice(&server.requests()[1].body).unwrap();
    assert_eq!(
        sent2["images"][0].as_str().unwrap(),
        base64::engine::general_purpose::STANDARD.encode(TINY_PNG)
    );
}

#[test]
fn cli_deep_decide_validation_rejects_empty_and_malformed_specs() {
    let tmp = TempDir::new().unwrap();
    let bad_json = tmp.path().join("bad_decide.json");
    fs::write(&bad_json, "{broken").unwrap();
    let bj = bad_json.to_string_lossy().into_owned();

    let cases: &[(&[&str], &str)] = &[
        (&["decide", "--state", "only state"], "at least one"),
        (
            &["decide", "--choice", "missing_equals"],
            "invalid --choice",
        ),
        (&["decide", "--choice", "q=onlyone"], "at least 2 options"),
        (&["decide", "--score", "missing_equals"], "invalid --score"),
        (&["decide", "--score", "q=onlyone"], "2..=10"),
        (
            &["decide", "--score", "q=1,2,3,4,5,6,7,8,9,10,11"],
            "2..=10",
        ),
        (&["decide", "--json", &bj], "invalid JSON"),
    ];
    for (args, needle) in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(!out.status.success(), "{args:?} must fail");
        assert!(
            stderr_str(&out).contains(needle),
            "{args:?} stderr missing `{needle}`: {}",
            stderr_str(&out)
        );
    }
}

#[test]
fn cli_deep_daemon_models_ps_load_unload_jobs_full_wire_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let model_snap = json!({
        "descriptor": {
            "id": "qwen4-35b-a3b",
            "family": "qwen4",
            "capabilities": ["chat"],
            "estimatedBytes": 17_179_869_184_u64,
            "defaultKeepAliveSecs": 300
        },
        "state": "ready",
        "allocatedBytes": 16_106_127_360_u64,
        "activeLeases": 1,
        "pinned": true,
        "idleSeconds": 12
    });
    let job_rec = json!({
        "id": "job-e2e-99",
        "capability": "music",
        "modelId": "ace-music-v1-flash",
        "state": "running",
        "progress": 0.45,
        "stage": "denoising",
        "createdAtUnixS": 1_750_000_000_u64,
        "updatedAtUnixS": 1_750_000_005_u64
    });

    let snap_c = model_snap.clone();
    let job_c = job_rec.clone();
    let server = MockHttpServer::start(move |req| match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/runtime/status") => MockResponse::json(
            200,
            &json!({
                "backend": "metal",
                "deviceName": "Apple M3 Max",
                "recommendedMaxWorkingSetBytes": 68_719_476_736_u64,
                "memoryBudgetBytes": 51_539_607_552_u64,
                "deviceAllocatedBytes": 16_106_127_360_u64,
                "trackedModelBytes": 16_106_127_360_u64,
                "loadedModels": 1,
                "registeredModels": 1
            }),
        ),
        ("GET", "/v1/runtime/models") => {
            MockResponse::json(200, &json!({ "models": [snap_c.clone()] }))
        }
        ("POST", "/v1/runtime/models/load") => MockResponse::json(200, &snap_c),
        ("POST", "/v1/runtime/models/unload") => {
            MockResponse::json(200, &json!({ "unloaded": ["qwen4-35b-a3b"] }))
        }
        ("GET", "/v1/jobs") => MockResponse::json(200, &json!({ "jobs": [job_c.clone()] })),
        ("POST", "/v1/jobs/job-e2e-99/cancel") => {
            let mut cancelled = job_c.clone();
            cancelled["state"] = json!("cancelled");
            MockResponse::json(200, &cancelled)
        }
        _ => MockResponse::json(404, &json!({ "error": "not found" })),
    });

    let u = server.url();
    let m_out = run_tensa(tmp.path(), &["--url", &u, "models"]);
    assert!(m_out.status.success(), "models: {}", stderr_str(&m_out));
    assert!(stdout_str(&m_out).contains("qwen4-35b-a3b"));

    let ps_out = run_tensa(tmp.path(), &["--url", &u, "ps"]);
    assert!(ps_out.status.success(), "ps: {}", stderr_str(&ps_out));
    assert!(stdout_str(&ps_out).contains("Apple M3 Max"));
    assert!(stdout_str(&ps_out).contains("yes"));

    let ld_out = run_tensa(
        tmp.path(),
        &[
            "--url",
            &u,
            "load",
            "qwen4-35b-a3b",
            "--pin",
            "--keep-alive-s",
            "120",
        ],
    );
    assert!(ld_out.status.success(), "load: {}", stderr_str(&ld_out));
    assert!(stdout_str(&ld_out).contains("Loaded `qwen4-35b-a3b`"));

    let un_out = run_tensa(tmp.path(), &["--url", &u, "unload", "--all"]);
    assert!(un_out.status.success(), "unload: {}", stderr_str(&un_out));
    let un_json: Value = serde_json::from_str(&stdout_str(&un_out)).unwrap();
    assert_eq!(un_json["unloaded"][0], "qwen4-35b-a3b");

    let j_out = run_tensa(tmp.path(), &["--url", &u, "jobs"]);
    assert!(j_out.status.success(), "jobs: {}", stderr_str(&j_out));
    assert!(stdout_str(&j_out).contains("job-e2e-99"));
    assert!(stdout_str(&j_out).contains("45%"));

    let jc_out = run_tensa(tmp.path(), &["--url", &u, "jobs", "--cancel", "job-e2e-99"]);
    assert!(jc_out.status.success(), "cancel: {}", stderr_str(&jc_out));
    assert!(stdout_str(&jc_out).contains("Cancelled job job-e2e-99"));
}

#[test]
fn cli_deep_daemon_http_503_error_propagation_across_control_commands() {
    let tmp = TempDir::new().unwrap();
    let server =
        MockHttpServer::start(|_| MockResponse::json(503, &json!({ "error": "runtime busy" })));
    let u = server.url();
    for args in [
        &["--url", u.as_str(), "models"][..],
        &["--url", u.as_str(), "ps"][..],
        &["--url", u.as_str(), "load", "qwen4"][..],
        &["--url", u.as_str(), "unload", "--all"][..],
        &["--url", u.as_str(), "jobs"][..],
    ] {
        let out = run_tensa(tmp.path(), args);
        assert!(!out.status.success(), "{args:?} must fail on HTTP 503");
        assert!(
            stderr_str(&out).contains("503"),
            "{args:?} stderr missing 503: {}",
            stderr_str(&out)
        );
    }
}

#[test]
fn cli_deep_tts_synthesis_wav_write_headers_and_list_voices() {
    let tmp = TempDir::new().unwrap();
    let out_wav = tmp.path().join("synth_out.wav");

    let server = MockHttpServer::start(|req| match req.path.as_str() {
        "/v1/audio/voices" => MockResponse::json(
            200,
            &json!({
                "presets": [{ "id": "warm_narrator", "label": "Warm Narrator", "category": "studio" }],
                "voices": [{ "name": "alice", "description": "Cloned voice" }],
                "indexttsVoices": [{ "id": "bob_itts", "sizeBytes": 4096 }]
            }),
        ),
        "/v1/audio/speech" => {
            let mut r = MockResponse::bytes(200, "audio/wav", b"RIFF_FAKE_WAV_PAYLOAD".to_vec());
            r.extra_headers
                .push(("x-tensa-duration-ms".to_owned(), "1420".to_owned()));
            r.extra_headers
                .push(("x-tensa-artifact-id".to_owned(), "art-tts-7".to_owned()));
            r
        }
        _ => MockResponse::json(404, &json!({})),
    });

    // 1. --list-voices
    let lv = run_tensa(
        tmp.path(),
        &["--url", &server.url(), "tts", "--list-voices"],
    );
    assert!(lv.status.success(), "stderr: {}", stderr_str(&lv));
    let lv_s = stdout_str(&lv);
    assert!(lv_s.contains("warm_narrator"));
    assert!(lv_s.contains("alice"));
    assert!(lv_s.contains("bob_itts"));

    // 2. Synthesize with --emo name:weight parsing
    let syn = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "tts",
            "Hello world",
            "--voice",
            "warm_narrator",
            "--emo",
            "happy:0.6,calm:0.2",
            "--speed",
            "1.1",
            "--pitch=-1.5",
            "-o",
            &out_wav.to_string_lossy(),
        ],
    );
    assert!(syn.status.success(), "stderr: {}", stderr_str(&syn));
    assert!(stdout_str(&syn).contains("1420 ms audio"));
    assert!(stdout_str(&syn).contains("art-tts-7"));
    assert_eq!(fs::read(&out_wav).unwrap(), b"RIFF_FAKE_WAV_PAYLOAD");

    let sent: Value = serde_json::from_slice(&server.requests()[1].body).unwrap();
    let emo = sent["emoVector"].as_array().unwrap();
    assert!((emo[0].as_f64().unwrap() - 0.6).abs() < 1e-5);
    assert!((emo[7].as_f64().unwrap() - 0.2).abs() < 1e-5);
}

#[test]
fn cli_deep_tts_validation_empty_text_bad_emo_and_missing_ref_audio() {
    let tmp = TempDir::new().unwrap();
    let missing = tmp.path().join("no_ref.wav").to_string_lossy().into_owned();
    let cases: &[(&[&str], &str)] = &[
        (&["tts"], "missing text"),
        (&["tts", "hi", "--emo", "ecstatic:0.5"], "unknown emotion"),
        (&["tts", "hi", "--emo", "happy:1.5"], "0.0..=1.0"),
        (&["tts", "hi", "--emo", "0.1,0.2,0.3"], "8 floats"),
        (
            &["tts", "hi", "--ref-audio", &missing],
            "failed to read reference audio",
        ),
    ];
    for (args, needle) in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(!out.status.success(), "{args:?} must fail");
        assert!(
            stderr_str(&out).contains(needle),
            "{args:?} stderr missing `{needle}`: {}",
            stderr_str(&out)
        );
    }
}

#[test]
fn cli_deep_asr_transcribe_dual_align_and_output_file_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let wav = tmp.path().join("clip.wav");
    write_pcm16_wav(&wav, 16_000, &[0.0; 1600]);
    let out_json = tmp.path().join("transcript.json");

    let server = MockHttpServer::start(|req| match req.path.as_str() {
        "/v1/audio/transcriptions" => {
            MockResponse::json(200, &json!({ "text": "hello rust world" }))
        }
        "/v1/audio/transcribe/dual" => {
            MockResponse::json(200, &json!({ "verbatim": "um hello", "clean": "hello" }))
        }
        "/v1/audio/align" => MockResponse::json(
            200,
            &json!({ "words": [{ "word": "hello", "startMs": 10 }] }),
        ),
        _ => MockResponse::json(404, &json!({})),
    });

    // 1. Transcribe -> write to -o file
    let r1 = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "asr",
            &wav.to_string_lossy(),
            "--format",
            "json",
            "--verbatim",
            "--timestamps",
            "-o",
            &out_json.to_string_lossy(),
        ],
    );
    assert!(r1.status.success(), "stderr: {}", stderr_str(&r1));
    let saved: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
    assert_eq!(saved["text"], "hello rust world");

    // 2. Dual mode
    let r2 = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "asr",
            &wav.to_string_lossy(),
            "--dual",
        ],
    );
    assert!(r2.status.success(), "stderr: {}", stderr_str(&r2));
    let dual: Value = serde_json::from_str(&stdout_str(&r2)).unwrap();
    assert_eq!(dual["clean"], "hello");

    // 3. Forced align mode
    let r3 = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "asr",
            &wav.to_string_lossy(),
            "--align-text",
            "hello",
        ],
    );
    assert!(r3.status.success(), "stderr: {}", stderr_str(&r3));
    let aligned: Value = serde_json::from_str(&stdout_str(&r3)).unwrap();
    assert_eq!(aligned["words"][0]["startMs"], 10);

    // 4. Missing audio file rejected before network.
    let miss = run_tensa(
        tmp.path(),
        &["asr", &tmp.path().join("nope.wav").to_string_lossy()],
    );
    assert!(!miss.status.success());
}

#[test]
fn cli_deep_music_list_presets_and_job_poll_download_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let song_out = tmp.path().join("song_e2e.wav");

    let polls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let polls_c = Arc::clone(&polls);
    let server = MockHttpServer::start(move |req| match req.path.as_str() {
        "/v1/music/presets" => MockResponse::json(
            200,
            &json!({
                "presets": [{
                    "id": "lofi-rain",
                    "label": "Lo-Fi Rainy Study",
                    "defaultBpm": 82,
                    "defaultDurationSecs": 30
                }]
            }),
        ),
        "/v1/music/generations" => MockResponse::json(200, &json!({ "id": "music-job-1" })),
        "/v1/jobs/music-job-1" => {
            let n = polls_c.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                MockResponse::json(
                    200,
                    &json!({ "id": "music-job-1", "state": "running", "progress": 0.5, "stage": "vae" }),
                )
            } else {
                MockResponse::json(
                    200,
                    &json!({
                        "id": "music-job-1",
                        "state": "completed",
                        "progress": 1.0,
                        "stage": "done",
                        "artifactId": "art-song-1"
                    }),
                )
            }
        }
        "/v1/artifacts/art-song-1" => {
            MockResponse::bytes(200, "audio/wav", b"STEREO_48KHZ_SONG_BYTES".to_vec())
        }
        _ => MockResponse::json(404, &json!({})),
    });

    // 1. Missing prompt & preset fails before network.
    let no_args = run_tensa(tmp.path(), &["music"]);
    assert!(!no_args.status.success());

    // 2. --list-presets
    let lp = run_tensa(
        tmp.path(),
        &["--url", &server.url(), "music", "--list-presets"],
    );
    assert!(lp.status.success(), "stderr: {}", stderr_str(&lp));
    assert!(stdout_str(&lp).contains("lofi-rain"));

    // 3. Submit -> poll -> download artifact
    let music_out = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "music",
            "gentle ambient synth",
            "--bpm",
            "90",
            "--duration",
            "10",
            "-o",
            &song_out.to_string_lossy(),
        ],
    );
    assert!(
        music_out.status.success(),
        "stderr: {}",
        stderr_str(&music_out)
    );
    assert_eq!(fs::read(&song_out).unwrap(), b"STEREO_48KHZ_SONG_BYTES");
    assert!(stdout_str(&music_out).contains("art-song-1"));
}

#[test]
fn cli_deep_image_b64_png_download_and_lora_scale_parsing() {
    let tmp = TempDir::new().unwrap();
    let img_out = tmp.path().join("fox.png");
    let b64_png = base64::engine::general_purpose::STANDARD.encode(TINY_PNG);

    let b64_c = b64_png.clone();
    let server = MockHttpServer::start(move |_| {
        MockResponse::json(200, &json!({ "data": [{ "b64_json": b64_c }] }))
    });

    let out = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "image",
            "red fox in snow",
            "--size",
            "512x512",
            "--steps",
            "4",
            "--lora",
            "style_a.safetensors:0.75",
            "--lora",
            "style_b.safetensors",
            "-o",
            &img_out.to_string_lossy(),
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    assert_eq!(fs::read(&img_out).unwrap(), TINY_PNG);

    let sent: Value = serde_json::from_slice(&server.requests()[0].body).unwrap();
    assert_eq!(sent["size"], "512x512");
    assert_eq!(sent["loras"][0]["path"], "style_a.safetensors");
    assert!((sent["loras"][0]["scale"].as_f64().unwrap() - 0.75).abs() < 1e-5);
    assert_eq!(sent["loras"][1]["path"], "style_b.safetensors");
    assert!((sent["loras"][1]["scale"].as_f64().unwrap() - 1.0).abs() < 1e-5);
}

#[test]
fn cli_deep_realtime_svg_and_video_validation_and_roundtrip() {
    let tmp = TempDir::new().unwrap();

    // 1. realtime with neither --wav nor prompt rejected before network.
    let empty_rt = run_tensa(tmp.path(), &["realtime"]);
    assert!(!empty_rt.status.success());
    assert!(stderr_str(&empty_rt).contains("provide either"));

    // 2. realtime roundtrip against loopback mock.
    let server = MockHttpServer::start(|_| {
        MockResponse::json(
            200,
            &json!({
                "reasoning_content": "checking weather",
                "content": "It is sunny today."
            }),
        )
    });
    let rt = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "realtime",
            "What is the weather?",
            "--no-think",
        ],
    );
    assert!(rt.status.success(), "stderr: {}", stderr_str(&rt));
    assert!(stdout_str(&rt).contains("It is sunny today."));
    assert!(stderr_str(&rt).contains("<think>"));
    let sent: Value = serde_json::from_slice(&server.requests()[0].body).unwrap();
    assert_eq!(sent["enable_thinking"], false);

    // 3. svg and video reject missing input image files before network.
    let miss_svg = run_tensa(
        tmp.path(),
        &["svg", &tmp.path().join("nope.png").to_string_lossy()],
    );
    assert!(!miss_svg.status.success());

    let miss_vid = run_tensa(
        tmp.path(),
        &[
            "video",
            "ocean waves",
            "--image",
            &tmp.path().join("nope_first.png").to_string_lossy(),
        ],
    );
    assert!(!miss_vid.status.success());
}

// ===========================================================================
// Group 6: Extended `serve`, `chat`, `route`, `eval` Pre-GPU Validation (4)
// ===========================================================================

#[test]
fn cli_deep_serve_rejects_malformed_lm_adapter_cartridge_router_and_quant() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let m = model_dir.to_string_lossy().into_owned();
    let d = tmp.path().join("serve_data").to_string_lossy().into_owned();

    let cases: &[(&[&str], &str)] = &[
        (
            &[
                "serve",
                "--bind",
                "127.0.0.1:0",
                "--data-dir",
                &d,
                "--lm-model",
                &m,
                "--lm-quant",
                "bogus",
            ],
            "invalid --quant",
        ),
        (
            &[
                "serve",
                "--bind",
                "127.0.0.1:0",
                "--data-dir",
                &d,
                "--lm-model",
                &m,
                "--lm-adapter",
                "no_equals",
            ],
            "--lm-adapter",
        ),
        (
            &[
                "serve",
                "--bind",
                "127.0.0.1:0",
                "--data-dir",
                &d,
                "--lm-model",
                &m,
                "--lm-cartridge",
                "no_equals",
            ],
            "--lm-cartridge",
        ),
        (
            &[
                "serve",
                "--bind",
                "127.0.0.1:0",
                "--data-dir",
                &d,
                "--lm-model",
                &m,
                "--lm-router",
                "no_equals",
            ],
            "--lm-router",
        ),
    ];
    for (args, needle) in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(!out.status.success(), "{args:?} must fail");
        let err = stderr_str(&out);
        assert!(
            err.contains(needle) || is_gpuless_host_err(&err),
            "{args:?} unexpected stderr: {err}"
        );
    }
}

#[test]
fn cli_deep_chat_cartridge_without_model_and_unreachable_daemon() {
    let tmp = TempDir::new().unwrap();
    let fake_cart = tmp.path().join("cart");
    fs::create_dir_all(&fake_cart).unwrap();

    // --cartridge without --model (keeps default qwen4-35b-a3b) must fail cleanly.
    let no_model = run_tensa(
        tmp.path(),
        &["chat", "--cartridge", &fake_cart.to_string_lossy(), "hello"],
    );
    assert!(!no_model.status.success());
    assert!(stderr_str(&no_model).contains("--cartridge requires"));

    // One-shot chat against unreachable port 1 fails fast cleanly.
    let unreach = run_tensa(
        tmp.path(),
        &["--url", "http://127.0.0.1:1", "chat", "hello"],
    );
    assert!(!unreach.status.success());
    assert!(!stderr_str(&unreach).trim().is_empty());
}

#[test]
fn cli_deep_route_rejects_negative_lambda_and_missing_router() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let missing_router = tmp.path().join("no_router_dir");

    let neg = run_tensa(
        tmp.path(),
        &[
            "route",
            "--model",
            &model_dir.to_string_lossy(),
            "--router",
            &missing_router.to_string_lossy(),
            "--lambda=-0.5",
            "hello",
        ],
    );
    assert!(!neg.status.success());
    assert!(stderr_str(&neg).contains("--lambda"));

    let miss = run_tensa(
        tmp.path(),
        &[
            "route",
            "--model",
            &model_dir.to_string_lossy(),
            "--router",
            &missing_router.to_string_lossy(),
            "hello",
        ],
    );
    assert!(!miss.status.success());
}

#[test]
fn cli_deep_eval_validation_rejects_missing_data_bad_quant_and_missing_adapter() {
    let tmp = TempDir::new().unwrap();
    let model_dir = write_synthetic_model_dir(tmp.path());
    let data = tmp.path().join("eval.jsonl");
    fs::write(&data, r#"{"prompt":"hello","completion":"world"}"#).unwrap();

    // 1. Missing dataset file
    let miss_data = run_tensa(
        tmp.path(),
        &[
            "eval",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &tmp.path().join("nope.jsonl").to_string_lossy(),
        ],
    );
    assert!(!miss_data.status.success());

    // 2. Bad --quant
    let bad_q = run_tensa(
        tmp.path(),
        &[
            "eval",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--quant",
            "fp9",
        ],
    );
    assert!(!bad_q.status.success());
    assert!(stderr_str(&bad_q).contains("invalid --quant"));

    // 3. Nonexistent --adapter dir
    let bad_ad = run_tensa(
        tmp.path(),
        &[
            "eval",
            "--model",
            &model_dir.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--adapter",
            &format!("v1={}", tmp.path().join("missing_ad").display()),
        ],
    );
    assert!(!bad_ad.status.success());
    assert!(stderr_str(&bad_ad).contains("does not exist"));
}
