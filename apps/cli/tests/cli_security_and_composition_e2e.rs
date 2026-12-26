//! Security, Secret-Redaction, CWE-22 Path Traversal, Malformed Input, and End-to-End Composition
//! E2E Suite for `tensa-cli` (`apps/cli`, Domain D46, `clade:VP-50`).
//!
//! Strictly orthogonal to `apps/cli/tests/cli_e2e.rs` and `apps/cli/tests/cli_deep_e2e.rs` (45 new
//! E2E tests):
//! 1. End-to-end CLI workflow composition chains (dirty CSV -> `data inspect --json --fix-out` ->
//!    `data pack` -> `train sft --plan-json` / `train auto --dry-run` -> `train merge` math verify,
//!    `.json` vs `.yaml` recipe parity locking in PR #201, JSON/YAML sweep grid ordering,
//!    warm-start `import-train` chains, multi-layer LoRA merge, audio-verify report chains) (12
//!    tests).
//! 2. Secret redaction & auth/header injection hardening (`--api-key`, `HF_TOKEN`, `TENSA_API_KEY`,
//!    custom API key env vars across unreachable servers, HTTP 401/500 loopback mock servers, CRLF
//!    header injection, invalid URLs/flags, `--help`) (12 tests).
//! 3. CWE-22 path traversal & hostile/malformed input matrix across all CLI subcommands (15 tests).
//! 4. Concurrency, SQLite WAL contention, resource isolation & determinism (6 tests).
//!
//! Designed to execute 100% identically on both macOS Metal and GPU-less Linux CUDA CI runners
//! (`cargo test --features cuda -p tensa-cli --test cli_security_and_composition_e2e`).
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

use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde_json::{Value, json};
use tempfile::TempDir;

const TENSA_BIN: &str = env!("CARGO_BIN_EXE_tensa");

const SECRET_HF: &str = "hf_SECRET_SUPER_PRIVATE_99999";
const SECRET_API: &str = "sk-tensa-SECRET-KEY-88888";
const SECRET_ALT: &str = "tok_ULTRA_CONFIDENTIAL_77777";

// ===========================================================================
// Helpers: Isolated Runner, GPU-less Linux Guard, Fixtures & Loopback HTTP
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
        .env_remove("HF_ENDPOINT")
        .env_remove("TENSA_URL")
        .env_remove("TENSA_API_KEY")
        .env_remove("TENSA_STUDIO_BIN")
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

fn assert_secret_never_leaked(out: &Output, secret: &str, ctx: &str) {
    let so = stdout_str(out);
    let se = stderr_str(out);
    assert!(
        !so.contains(secret),
        "{ctx}: secret leaked in stdout!\nstdout:\n{so}"
    );
    assert!(
        !se.contains(secret),
        "{ctx}: secret leaked in stderr!\nstderr:\n{se}"
    );
}

fn write_synthetic_lm(root: &Path, name: &str) -> PathBuf {
    let dir = root.join(name);
    fs::create_dir_all(&dir).expect("create synthetic lm dir");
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
        "prompt",
        "reply",
        "ok",
        "good",
        "bad",
        "clean",
        "unique",
        "eval",
        "summarize",
        "translate",
        "one",
        "two",
        "three",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    for i in 0..48 {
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

fn write_base_and_lora(
    root: &Path,
    tag: &str,
    rank: usize,
    alpha: f32,
) -> (PathBuf, PathBuf, Vec<f32>) {
    let base_dir = write_synthetic_lm(root, &format!("base_{tag}"));
    let base_w: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5 - 1.5).collect(); // [3, 4]
    let norm_w: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let bw = encode_f32_le(&base_w);
    let nw = encode_f32_le(&norm_w);
    let mut base_views = BTreeMap::new();
    base_views.insert(
        "model.layers.0.self_attn.q_proj.weight",
        TensorView::new(StDtype::F32, vec![3, 4], &bw).unwrap(),
    );
    base_views.insert(
        "model.norm.weight",
        TensorView::new(StDtype::F32, vec![4], &nw).unwrap(),
    );
    fs::write(
        base_dir.join("model.safetensors"),
        safetensors::serialize(&base_views, None).unwrap(),
    )
    .unwrap();

    let lora_a: Vec<f32> = (0..rank * 4).map(|i| ((i as f32) - 2.0) * 0.25).collect();
    let lora_b: Vec<f32> = (0..3 * rank).map(|i| ((i as f32) + 1.0) * 0.2).collect();
    let ab = encode_f32_le(&lora_a);
    let bb = encode_f32_le(&lora_b);

    let adapter_dir = root.join(format!("adapter_{tag}"));
    fs::create_dir_all(&adapter_dir).unwrap();
    fs::write(
        adapter_dir.join("adapter_config.json"),
        json!({ "r": rank, "lora_alpha": alpha, "target_modules": ["q_proj"] }).to_string(),
    )
    .unwrap();
    let mut ad_views = BTreeMap::new();
    ad_views.insert(
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        TensorView::new(StDtype::F32, vec![rank, 4], &ab).unwrap(),
    );
    ad_views.insert(
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
        TensorView::new(StDtype::F32, vec![3, rank], &bb).unwrap(),
    );
    let ad_bytes = safetensors::serialize(&ad_views, None).unwrap();
    let digest = blake3::hash(&ad_bytes).to_hex().to_string();
    fs::write(adapter_dir.join("adapter_model.safetensors"), ad_bytes).unwrap();
    fs::write(
        adapter_dir.join("manifest.json"),
        json!({ "adapter_blake3": digest }).to_string(),
    )
    .unwrap();

    let scale = alpha / (rank as f32);
    let mut expected = base_w;
    for r in 0..3 {
        for c in 0..4 {
            let mut dot = 0.0_f32;
            for k in 0..rank {
                dot += lora_b[r * rank + k] * lora_a[k * 4 + c];
            }
            expected[r * 4 + c] += scale * dot;
        }
    }
    (base_dir, adapter_dir, expected)
}

fn write_pcm16_wav(path: &Path, sample_rate: u32, samples: &[f32]) {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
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
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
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

fn synth_voiced(sample_rate: u32, duration_s: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * duration_s) as usize;
    let mut out = Vec::with_capacity(n);
    let mut phase = 0.0_f32;
    for i in 0..n {
        let t = i as f32 / sample_rate as f32;
        let f0 = 155.0 + 5.0 * (2.0 * PI * 1.2 * t).sin();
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

fn minimal_mlp_ir() -> Value {
    json!({
        "formatVersion": 1,
        "modelName": "sec_comp_mlp",
        "inputs": [{ "name": "x", "shape": [4, 6], "dtype": "f32" }],
        "params": [
            { "name": "w1", "safetensorsKey": "fc1.weight", "shape": [8, 6], "requiresGrad": true },
            { "name": "b1", "safetensorsKey": "fc1.bias", "shape": [8], "requiresGrad": true },
            { "name": "w2", "safetensorsKey": "fc2.weight", "shape": [4, 8], "requiresGrad": true },
            { "name": "b2", "safetensorsKey": "fc2.bias", "shape": [4], "requiresGrad": true }
        ],
        "buffers": [],
        "nodes": [
            {
                "name": "h",
                "op": "aten.linear.default",
                "args": [{"kind":"node","value":"x"},{"kind":"node","value":"w1"},{"kind":"node","value":"b1"}],
                "attrs": {}
            },
            {
                "name": "a",
                "op": "aten.silu.default",
                "args": [{"kind":"node","value":"h"}],
                "attrs": {}
            },
            {
                "name": "y",
                "op": "aten.linear.default",
                "args": [{"kind":"node","value":"a"},{"kind":"node","value":"w2"},{"kind":"node","value":"b2"}],
                "attrs": {}
            }
        ],
        "outputs": ["y"]
    })
}

// --- Pure-Rust loopback (127.0.0.1:0) mock HTTP/1.1 server ---

#[derive(Debug, Clone)]
struct RecordedReq {
    path: String,
    headers: BTreeMap<String, String>,
}

struct MockResp {
    status: u16,
    content_type: String,
    body: Vec<u8>,
}

impl MockResp {
    fn json(status: u16, val: &Value) -> Self {
        Self {
            status,
            content_type: "application/json".to_owned(),
            body: serde_json::to_vec(val).unwrap(),
        }
    }

    fn text(status: u16, content_type: &str, body: &str) -> Self {
        Self {
            status,
            content_type: content_type.to_owned(),
            body: body.as_bytes().to_vec(),
        }
    }
}

struct LoopbackServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    recorded: Arc<Mutex<Vec<RecordedReq>>>,
    handle: Option<JoinHandle<()>>,
}

impl LoopbackServer {
    fn start<F>(handler: F) -> Self
    where
        F: Fn(&RecordedReq) -> MockResp + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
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
                let Ok(mut stream) = conn else { continue };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                if let Some(req) = parse_http_req(&mut stream) {
                    let resp = handler(&req);
                    rec_c.lock().unwrap().push(req);
                    write_http_resp(&mut stream, &resp);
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

    fn requests(&self) -> Vec<RecordedReq> {
        self.recorded.lock().unwrap().clone()
    }
}

impl Drop for LoopbackServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn parse_http_req(stream: &mut TcpStream) -> Option<RecordedReq> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut first = String::new();
    if reader.read_line(&mut first).ok()? == 0 {
        return None;
    }
    let mut parts = first.split_whitespace();
    let _method = parts.next()?;
    let path = parts.next()?.to_owned();
    let mut headers = BTreeMap::new();
    let mut content_len = 0_usize;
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
                content_len = val.parse().unwrap_or(0);
            }
            headers.insert(kl, val);
        }
    }
    let mut body = vec![0_u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    Some(RecordedReq { path, headers })
}

fn write_http_resp(stream: &mut TcpStream, resp: &MockResp) {
    let reason = match resp.status {
        200 => "OK",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        500 => "Internal Server Error",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {} {reason}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: \
         close\r\n\r\n",
        resp.status,
        resp.content_type,
        resp.body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&resp.body);
    let _ = stream.flush();
}

// ===========================================================================
// Group 1: End-to-End CLI Workflow Composition Chains (12 tests)
// ===========================================================================

#[test]
fn comp_chain_dirty_csv_inspect_fix_out_to_pack_to_sft_plan_to_auto_to_merge() {
    let tmp = TempDir::new().unwrap();
    let (base_dir, adapter_dir, expected_w) = write_base_and_lora(tmp.path(), "chain", 2, 4.0);

    // Dirty CSV: duplicate rows + empty/whitespace rows + valid rows.
    let dirty_csv = tmp.path().join("dirty.csv");
    fs::write(
        &dirty_csv,
        "prompt,completion\nhello world,rust tensa fast\nhello world,rust tensa fast\nalpha \
         beta,gamma delta ok\nsummarize one,two three clean\n",
    )
    .unwrap();
    let cleaned = tmp.path().join("cleaned.jsonl");
    let packed = tmp.path().join("packed.tok.safetensors");
    let merged = tmp.path().join("merged_out");

    // 1. data inspect --json --fix-out
    let r1 = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &dirty_csv.to_string_lossy(),
            "--model",
            &base_dir.to_string_lossy(),
            "--json",
            "--fix-out",
            &cleaned.to_string_lossy(),
        ],
    );
    assert!(r1.status.success(), "inspect: {}", stderr_str(&r1));
    let rep: Value = serde_json::from_str(&stdout_str(&r1)).unwrap();
    assert_eq!(rep["validExamples"], 4);
    assert_eq!(rep["duplicateExamples"], 1);
    let clean_lines: Vec<_> = fs::read_to_string(&cleaned)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_owned)
        .collect();
    assert_eq!(clean_lines.len(), 3);

    // 2. data pack
    let r2 = run_tensa(
        tmp.path(),
        &[
            "data",
            "pack",
            "--data",
            &cleaned.to_string_lossy(),
            "--model",
            &base_dir.to_string_lossy(),
            "--out",
            &packed.to_string_lossy(),
            "--max-seq-len",
            "128",
        ],
    );
    assert!(r2.status.success(), "pack: {}", stderr_str(&r2));
    let packed_bytes = fs::read(&packed).unwrap();
    assert!(SafeTensors::deserialize(&packed_bytes).is_ok());

    // 3. train sft --plan-json
    let r3 = run_tensa(
        tmp.path(),
        &[
            "train",
            "sft",
            "--model",
            &base_dir.to_string_lossy(),
            "--data",
            &cleaned.to_string_lossy(),
            "--out",
            &tmp.path().join("sft_plan_out").to_string_lossy(),
            "--plan-json",
        ],
    );
    assert!(r3.status.success(), "sft plan: {}", stderr_str(&r3));
    let plan: Value = serde_json::from_str(&stdout_str(&r3)).unwrap();
    assert_eq!(plan["mode"], "sft");
    assert!(plan["totalSteps"].as_u64().unwrap() > 0);

    // 4. train auto --dry-run
    let r4 = run_tensa(
        tmp.path(),
        &[
            "train",
            "auto",
            "--data",
            &cleaned.to_string_lossy(),
            "--model",
            &base_dir.to_string_lossy(),
            "--out",
            &tmp.path().join("auto_out").to_string_lossy(),
            "--dry-run",
        ],
    );
    assert!(r4.status.success(), "auto dry-run: {}", stderr_str(&r4));
    assert!(stdout_str(&r4).contains("detected=Sft"));

    // 5. train merge -> mathematical verification
    let r5 = run_tensa(
        tmp.path(),
        &[
            "train",
            "merge",
            "--model",
            &base_dir.to_string_lossy(),
            "--adapter",
            &adapter_dir.to_string_lossy(),
            "--out",
            &merged.to_string_lossy(),
        ],
    );
    assert!(r5.status.success(), "merge: {}", stderr_str(&r5));
    let merged_raw = fs::read(merged.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&merged_raw).unwrap();
    let got_q = decode_f32_le(
        st.tensor("model.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .data(),
    );
    for (i, (&g, &e)) in got_q.iter().zip(&expected_w).enumerate() {
        assert!((g - e).abs() < 1e-5, "merged[{i}] mismatch: {g} vs {e}");
    }
}

#[test]
fn comp_chain_dirty_jsonl_drop_truncated_and_eval_leakage_to_pack() {
    let tmp = TempDir::new().unwrap();
    let lm = write_synthetic_lm(tmp.path(), "lm_trunc");
    let train_f = tmp.path().join("train.jsonl");
    let eval_f = tmp.path().join("eval.jsonl");
    let long_prompt = (0..30)
        .map(|i| format!("tok{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    fs::write(
        &train_f,
        format!(
            "{{\"prompt\":\"hello world\",\"completion\":\"rust \
             fast\"}}\n{{\"prompt\":\"{long_prompt}\",\"completion\":\"reply \
             ok\"}}\n{{\"prompt\":\"alpha beta\",\"completion\":\"gamma \
             delta\"}}\n{{\"prompt\":\"alpha beta\",\"completion\":\"gamma delta\"}}\n"
        ),
    )
    .unwrap();
    fs::write(
        &eval_f,
        "{\"prompt\":\"hello world\",\"completion\":\"rust fast\"}\n",
    )
    .unwrap();
    let fixed = tmp.path().join("clean_filtered.jsonl");
    let packed = tmp.path().join("filtered.tok.safetensors");

    let r1 = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &train_f.to_string_lossy(),
            "--eval-data",
            &eval_f.to_string_lossy(),
            "--model",
            &lm.to_string_lossy(),
            "--max-seq-len",
            "16",
            "--drop-truncated",
            "--fix-out",
            &fixed.to_string_lossy(),
            "--json",
        ],
    );
    assert!(r1.status.success(), "inspect: {}", stderr_str(&r1));
    let rep: Value = serde_json::from_str(&stdout_str(&r1)).unwrap();
    assert!(rep["truncatedExamples"].as_u64().unwrap() >= 1);
    assert!(rep["duplicateExamples"].as_u64().unwrap() >= 1);

    let r2 = run_tensa(
        tmp.path(),
        &[
            "data",
            "pack",
            "--data",
            &fixed.to_string_lossy(),
            "--model",
            &lm.to_string_lossy(),
            "--out",
            &packed.to_string_lossy(),
            "--max-seq-len",
            "16",
        ],
    );
    assert!(r2.status.success(), "pack: {}", stderr_str(&r2));
    assert!(SafeTensors::deserialize(&fs::read(&packed).unwrap()).is_ok());
}

#[test]
fn comp_chain_train_run_json_vs_yaml_recipe_identical_sft_plan() {
    // Locks in PR #201 `.json` recipe loading fix + case-insensitive `.JSON` extension!
    let tmp = TempDir::new().unwrap();
    let lm = write_synthetic_lm(tmp.path(), "lm_recipe");
    let data = tmp.path().join("sft.jsonl");
    fs::write(
        &data,
        "{\"prompt\":\"hello world\",\"completion\":\"rust tensa fast\"}\n{\"prompt\":\"alpha \
         beta\",\"completion\":\"gamma delta\"}\n",
    )
    .unwrap();
    let out_dir = tmp.path().join("plan_out");

    let yaml_path = tmp.path().join("recipe.yaml");
    fs::write(
        &yaml_path,
        format!(
            "mode: sft\nmodel: \"{}\"\ndata: \"{}\"\nout: \"{}\"\nquant: q4\nrank: 8\nepochs: \
             2\nbatch: 2\nmax_seq_len: 64\nlr: 0.0003\nseed: 77\n",
            lm.display(),
            data.display(),
            out_dir.display()
        ),
    )
    .unwrap();

    let json_val = json!({
        "mode": "sft",
        "model": lm.to_string_lossy(),
        "data": data.to_string_lossy(),
        "out": out_dir.to_string_lossy(),
        "quant": "q4",
        "rank": 8,
        "epochs": 2,
        "batch": 2,
        "max_seq_len": 64,
        "lr": 0.0003,
        "seed": 77
    });
    let json_path = tmp.path().join("recipe.json");
    let upper_json_path = tmp.path().join("RECIPE.JSON");
    fs::write(&json_path, serde_json::to_string_pretty(&json_val).unwrap()).unwrap();
    fs::write(
        &upper_json_path,
        serde_json::to_string_pretty(&json_val).unwrap(),
    )
    .unwrap();

    let o_yaml = run_tensa(
        tmp.path(),
        &[
            "train",
            "run",
            "--config",
            &yaml_path.to_string_lossy(),
            "--dry-run",
        ],
    );
    let o_json = run_tensa(
        tmp.path(),
        &[
            "train",
            "run",
            "--config",
            &json_path.to_string_lossy(),
            "--dry-run",
        ],
    );
    let o_upper = run_tensa(
        tmp.path(),
        &[
            "train",
            "run",
            "--config",
            &upper_json_path.to_string_lossy(),
            "--dry-run",
        ],
    );

    assert!(o_yaml.status.success(), "yaml: {}", stderr_str(&o_yaml));
    assert!(o_json.status.success(), "json: {}", stderr_str(&o_json));
    assert!(o_upper.status.success(), "JSON: {}", stderr_str(&o_upper));
    assert_eq!(stdout_str(&o_yaml), stdout_str(&o_json));
    assert_eq!(stdout_str(&o_yaml), stdout_str(&o_upper));
}

#[test]
fn comp_chain_train_run_json_recipes_all_modes_auto_sft_dpo_grpo_cartridge() {
    let tmp = TempDir::new().unwrap();
    let lm = write_synthetic_lm(tmp.path(), "lm_all_json");
    let sft_f = tmp.path().join("sft.jsonl");
    let dpo_f = tmp.path().join("dpo.jsonl");
    let grpo_f = tmp.path().join("grpo.jsonl");
    fs::write(&sft_f, "{\"prompt\":\"hello\",\"completion\":\"world\"}\n").unwrap();
    fs::write(
        &dpo_f,
        "{\"prompt\":\"hello\",\"chosen\":\"good\",\"rejected\":\"bad\"}\n",
    )
    .unwrap();
    fs::write(&grpo_f, "{\"prompt\":\"one\",\"answer\":\"two\"}\n").unwrap();

    for (mode, df) in [
        ("auto", &sft_f),
        ("sft", &sft_f),
        ("dpo", &dpo_f),
        ("grpo", &grpo_f),
        ("cartridge", &sft_f),
    ] {
        let cfg = tmp.path().join(format!("{mode}.json"));
        fs::write(
            &cfg,
            json!({
                "mode": mode,
                "model": lm.to_string_lossy(),
                "data": df.to_string_lossy(),
                "out": tmp.path().join(format!("out_{mode}")).to_string_lossy(),
                "epochs": 1,
                "rank": 8,
                "slots": 8
            })
            .to_string(),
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
            "json mode={mode} failed: {}",
            stderr_str(&out)
        );
    }
}

#[test]
fn comp_chain_train_sweep_json_vs_yaml_identical_grid_cardinality_and_ordering() {
    let tmp = TempDir::new().unwrap();
    let out_dir = tmp.path().join("sweep_out");

    let yaml_cfg = tmp.path().join("sweep.yaml");
    fs::write(
        &yaml_cfg,
        format!(
            "mode: sft\nmodel: qwen3-1.7b\ndata: train.jsonl\nout: \"{}\"\nsweep:\n  rank: [4, \
             8]\n  lr: [1e-4, 3e-4, 5e-4]\n  epochs: [1, 2]\n  lora_plus: [1.0, 4.0]\n",
            out_dir.display()
        ),
    )
    .unwrap();

    let json_cfg = tmp.path().join("sweep.json");
    fs::write(
        &json_cfg,
        json!({
            "mode": "sft",
            "model": "qwen3-1.7b",
            "data": "train.jsonl",
            "out": out_dir.to_string_lossy(),
            "sweep": {
                "rank": [4, 8],
                "lr": [1e-4, 3e-4, 5e-4],
                "epochs": [1, 2],
                "lora_plus": [1.0, 4.0]
            }
        })
        .to_string(),
    )
    .unwrap();

    let oy = run_tensa(
        tmp.path(),
        &[
            "train",
            "sweep",
            "--config",
            &yaml_cfg.to_string_lossy(),
            "--dry-run",
            "--max-trials",
            "24",
            "--json",
        ],
    );
    let oj = run_tensa(
        tmp.path(),
        &[
            "train",
            "sweep",
            "--config",
            &json_cfg.to_string_lossy(),
            "--dry-run",
            "--max-trials",
            "24",
            "--json",
        ],
    );
    assert!(oy.status.success(), "yaml sweep: {}", stderr_str(&oy));
    assert!(oj.status.success(), "json sweep: {}", stderr_str(&oj));

    let vy: Value = serde_json::from_str(&stdout_str(&oy)).unwrap();
    let vj: Value = serde_json::from_str(&stdout_str(&oj)).unwrap();
    assert_eq!(vy, vj, "YAML and JSON sweep trial grids must be identical");
    let arr = vy.as_array().unwrap();
    assert_eq!(arr.len(), 2 * 3 * 2 * 2);
    for (i, item) in arr.iter().enumerate() {
        assert_eq!(item["index"], i + 1);
    }
}

#[test]
fn comp_chain_train_sweep_json_rejects_oversized_grid_and_invalid_lr() {
    let tmp = TempDir::new().unwrap();
    let big = tmp.path().join("big_sweep.json");
    fs::write(
        &big,
        json!({
            "mode": "sft",
            "data": "train.jsonl",
            "sweep": {
                "rank": [4, 8, 16, 32],
                "lr": [1e-5, 1e-4, 3e-4, 1e-3],
                "epochs": [1, 2, 3]
            }
        })
        .to_string(),
    )
    .unwrap();
    let r1 = run_tensa(
        tmp.path(),
        &[
            "train",
            "sweep",
            "--config",
            &big.to_string_lossy(),
            "--dry-run",
            "--max-trials",
            "10",
        ],
    );
    // Either rejects >10 or truncates to <=10; check invariant cleanly.
    if r1.status.success() {
        let r1j = run_tensa(
            tmp.path(),
            &[
                "train",
                "sweep",
                "--config",
                &big.to_string_lossy(),
                "--dry-run",
                "--json",
                "--max-trials",
                "10",
            ],
        );
        let arr: Value = serde_json::from_str(&stdout_str(&r1j)).unwrap();
        assert!(arr.as_array().unwrap().len() <= 10);
    } else {
        assert!(!stderr_str(&r1).trim().is_empty());
    }

    let neg_lr = tmp.path().join("neg_lr.json");
    fs::write(
        &neg_lr,
        json!({ "mode": "sft", "data": "train.jsonl", "lr": -0.001 }).to_string(),
    )
    .unwrap();
    let r2 = run_tensa(
        tmp.path(),
        &[
            "train",
            "sweep",
            "--config",
            &neg_lr.to_string_lossy(),
            "--dry-run",
        ],
    );
    assert!(!r2.status.success());
    assert!(stderr_str(&r2).contains("lr"));
}

#[test]
fn comp_chain_train_init_generated_yaml_works_with_train_run_and_sweep_dry_run() {
    let tmp = TempDir::new().unwrap();
    let lm = write_synthetic_lm(tmp.path(), "lm_init");
    let data = tmp.path().join("init_data.jsonl");
    fs::write(&data, "{\"prompt\":\"hello\",\"completion\":\"world\"}\n").unwrap();
    let recipe = tmp.path().join("generated.yaml");

    let r_init = run_tensa(
        tmp.path(),
        &["train", "init", "--out", &recipe.to_string_lossy()],
    );
    assert!(r_init.status.success(), "init: {}", stderr_str(&r_init));
    let mut text = fs::read_to_string(&recipe).unwrap();
    // Point the generated template at local synthetic model & data.
    text = text
        .lines()
        .map(|l| {
            if l.starts_with("model:") {
                format!("model: \"{}\"", lm.display())
            } else if l.starts_with("data:") {
                format!("data: \"{}\"", data.display())
            } else {
                l.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&recipe, text).unwrap();

    let r_run = run_tensa(
        tmp.path(),
        &[
            "train",
            "run",
            "--config",
            &recipe.to_string_lossy(),
            "--dry-run",
        ],
    );
    assert!(
        r_run.status.success(),
        "run dry-run: {}",
        stderr_str(&r_run)
    );

    let r_sw = run_tensa(
        tmp.path(),
        &[
            "train",
            "sweep",
            "--config",
            &recipe.to_string_lossy(),
            "--dry-run",
            "--json",
        ],
    );
    assert!(
        r_sw.status.success(),
        "sweep dry-run: {}",
        stderr_str(&r_sw)
    );
    let arr: Value = serde_json::from_str(&stdout_str(&r_sw)).unwrap();
    assert!(!arr.as_array().unwrap().is_empty());
}

#[test]
fn comp_chain_import_train_export_weights_then_warm_start_second_run() {
    let tmp = TempDir::new().unwrap();
    let ir_path = tmp.path().join("mlp.tensa_ir.json");
    fs::write(&ir_path, minimal_mlp_ir().to_string()).unwrap();
    let ckpt1 = tmp.path().join("stage1.safetensors");
    let ckpt2 = tmp.path().join("stage2.safetensors");

    let r1 = run_tensa(
        tmp.path(),
        &[
            "import-train",
            "--ir",
            &ir_path.to_string_lossy(),
            "--device",
            "cpu",
            "--steps",
            "10",
            "--lr",
            "0.05",
            "--seed",
            "42",
            "--out-weights",
            &ckpt1.to_string_lossy(),
        ],
    );
    assert!(r1.status.success(), "stage1: {}", stderr_str(&r1));
    let rep1: Value = serde_json::from_str(&stdout_str(&r1)).unwrap();
    assert!(ckpt1.is_file());

    let r2 = run_tensa(
        tmp.path(),
        &[
            "import-train",
            "--ir",
            &ir_path.to_string_lossy(),
            "--weights",
            &ckpt1.to_string_lossy(),
            "--device",
            "cpu",
            "--steps",
            "10",
            "--lr",
            "0.05",
            "--seed",
            "42",
            "--out-weights",
            &ckpt2.to_string_lossy(),
        ],
    );
    assert!(r2.status.success(), "stage2: {}", stderr_str(&r2));
    let rep2: Value = serde_json::from_str(&stdout_str(&r2)).unwrap();
    assert!(
        rep2["finalLoss"].as_f64().unwrap() < rep1["initialLoss"].as_f64().unwrap(),
        "warm-started run must end below initial cold loss: {rep1} vs {rep2}"
    );
    let raw2 = fs::read(&ckpt2).unwrap();
    let st2 = SafeTensors::deserialize(&raw2).unwrap();
    for key in ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"] {
        let vals = decode_f32_le(st2.tensor(key).unwrap().data());
        assert!(vals.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn comp_chain_train_merge_multi_layer_fractional_alpha_math_verification() {
    let tmp = TempDir::new().unwrap();
    let base_dir = write_synthetic_lm(tmp.path(), "base_multi");

    let w_q: Vec<f32> = (0..12).map(|i| (i as f32) * 0.1).collect(); // [3, 4]
    let w_v: Vec<f32> = (0..12).map(|i| -(i as f32) * 0.2).collect(); // [3, 4]
    let w_emb: Vec<f32> = (0..8).map(|i| (i as f32) * 0.75).collect(); // untouched [2, 4]
    let bq = encode_f32_le(&w_q);
    let bv = encode_f32_le(&w_v);
    let be = encode_f32_le(&w_emb);
    let mut bviews = BTreeMap::new();
    bviews.insert(
        "model.layers.0.self_attn.q_proj.weight",
        TensorView::new(StDtype::F32, vec![3, 4], &bq).unwrap(),
    );
    bviews.insert(
        "model.layers.0.self_attn.v_proj.weight",
        TensorView::new(StDtype::F32, vec![3, 4], &bv).unwrap(),
    );
    bviews.insert(
        "model.embed_tokens.weight",
        TensorView::new(StDtype::F32, vec![2, 4], &be).unwrap(),
    );
    fs::write(
        base_dir.join("model.safetensors"),
        safetensors::serialize(&bviews, None).unwrap(),
    )
    .unwrap();

    // r = 4, alpha = 6.0 => scale = 1.5
    let qa: Vec<f32> = (0..16).map(|i| (i as f32) * 0.05).collect();
    let qb: Vec<f32> = (0..12).map(|i| (i as f32) * -0.05 + 0.3).collect();
    let va: Vec<f32> = (0..16).map(|i| (i as f32) * -0.03 + 0.1).collect();
    let vb: Vec<f32> = (0..12).map(|i| (i as f32) * 0.04).collect();
    let qa_b = encode_f32_le(&qa);
    let qb_b = encode_f32_le(&qb);
    let va_b = encode_f32_le(&va);
    let vb_b = encode_f32_le(&vb);

    let adapter_dir = tmp.path().join("multi_adapter");
    fs::create_dir_all(&adapter_dir).unwrap();
    fs::write(
        adapter_dir.join("adapter_config.json"),
        json!({ "r": 4, "lora_alpha": 6.0, "target_modules": ["q_proj", "v_proj"] }).to_string(),
    )
    .unwrap();
    let mut aviews = BTreeMap::new();
    aviews.insert(
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        TensorView::new(StDtype::F32, vec![4, 4], &qa_b).unwrap(),
    );
    aviews.insert(
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
        TensorView::new(StDtype::F32, vec![3, 4], &qb_b).unwrap(),
    );
    aviews.insert(
        "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight",
        TensorView::new(StDtype::F32, vec![4, 4], &va_b).unwrap(),
    );
    aviews.insert(
        "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight",
        TensorView::new(StDtype::F32, vec![3, 4], &vb_b).unwrap(),
    );
    fs::write(
        adapter_dir.join("adapter_model.safetensors"),
        safetensors::serialize(&aviews, None).unwrap(),
    )
    .unwrap();

    let merged_dir = tmp.path().join("merged_multi");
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
    assert!(out.status.success(), "merge: {}", stderr_str(&out));
    assert!(stdout_str(&out).contains("2 fused (rank=4, scale=1.500)"));

    let raw = fs::read(merged_dir.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&raw).unwrap();
    assert_eq!(
        decode_f32_le(st.tensor("model.embed_tokens.weight").unwrap().data()),
        w_emb
    );
    for (key, base, a, b) in [
        ("model.layers.0.self_attn.q_proj.weight", &w_q, &qa, &qb),
        ("model.layers.0.self_attn.v_proj.weight", &w_v, &va, &vb),
    ] {
        let got = decode_f32_le(st.tensor(key).unwrap().data());
        for r in 0..3 {
            for c in 0..4 {
                let dot: f32 = (0..4).map(|k| b[r * 4 + k] * a[k * 4 + c]).sum();
                let want = base[r * 4 + c] + 1.5 * dot;
                assert!((got[r * 4 + c] - want).abs() < 1e-5, "{key}[{r},{c}]");
            }
        }
    }
}

#[test]
fn comp_chain_train_merge_output_is_immediately_usable_downstream_in_inspect_and_sft_plan() {
    let tmp = TempDir::new().unwrap();
    let (base_dir, adapter_dir, _) = write_base_and_lora(tmp.path(), "down", 2, 4.0);
    let merged = tmp.path().join("merged_ready");
    let m_out = run_tensa(
        tmp.path(),
        &[
            "train",
            "merge",
            "--model",
            &base_dir.to_string_lossy(),
            "--adapter",
            &adapter_dir.to_string_lossy(),
            "--out",
            &merged.to_string_lossy(),
        ],
    );
    assert!(m_out.status.success(), "merge: {}", stderr_str(&m_out));

    let data = tmp.path().join("sft.jsonl");
    fs::write(
        &data,
        "{\"prompt\":\"hello\",\"completion\":\"rust fast\"}\n",
    )
    .unwrap();
    let insp = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &data.to_string_lossy(),
            "--model",
            &merged.to_string_lossy(),
            "--json",
        ],
    );
    assert!(
        insp.status.success(),
        "downstream inspect: {}",
        stderr_str(&insp)
    );
    let plan = run_tensa(
        tmp.path(),
        &[
            "train",
            "sft",
            "--model",
            &merged.to_string_lossy(),
            "--data",
            &data.to_string_lossy(),
            "--out",
            &tmp.path().join("next_sft").to_string_lossy(),
            "--plan-json",
        ],
    );
    assert!(
        plan.status.success(),
        "downstream sft plan: {}",
        stderr_str(&plan)
    );
}

#[test]
fn comp_chain_audio_verify_multi_wav_with_gold_dir_and_manifest_json_report() {
    let tmp = TempDir::new().unwrap();
    let cand = tmp.path().join("cand");
    let gold = tmp.path().join("gold");
    for name in ["u1.wav", "u2.wav", "u3.wav"] {
        write_pcm16_wav(&cand.join(name), 16_000, &synth_voiced(16_000, 1.0));
        write_pcm16_wav(&gold.join(name), 16_000, &synth_voiced(16_000, 1.0));
    }
    let manifest = tmp.path().join("manifest.json");
    fs::write(
        &manifest,
        json!({
            "u1": { "text": "hello world test", "is_en": true },
            "u2": { "text": "rust tensa fast", "is_en": true },
            "u3": { "text": "audio verify pass", "is_en": true }
        })
        .to_string(),
    )
    .unwrap();
    let report = tmp.path().join("av_report.json");
    let out = run_tensa(
        tmp.path(),
        &[
            "audio-verify",
            &cand.to_string_lossy(),
            "--gold-dir",
            &gold.to_string_lossy(),
            "--manifest",
            &manifest.to_string_lossy(),
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
            "--no-fail",
            "--json",
            &report.to_string_lossy(),
        ],
    );
    assert!(out.status.success(), "audio-verify: {}", stderr_str(&out));
    let parsed: Value = serde_json::from_str(&fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(parsed[0]["clips"].as_array().unwrap().len(), 3);
    assert!(parsed[0]["gold_dur_ratio_mean"].as_f64().unwrap() > 0.8);
}

#[test]
fn comp_chain_train_sft_plan_scaling_monotonicity_across_quants_and_ranks() {
    let tmp = TempDir::new().unwrap();
    let lm = write_synthetic_lm(tmp.path(), "lm_scale");
    let data = tmp.path().join("sft.jsonl");
    fs::write(&data, "{\"prompt\":\"hello\",\"completion\":\"world\"}\n").unwrap();

    let get_plan = |quant: &str, rank: &str| -> Value {
        let out = run_tensa(
            tmp.path(),
            &[
                "train",
                "sft",
                "--model",
                &lm.to_string_lossy(),
                "--data",
                &data.to_string_lossy(),
                "--out",
                &tmp.path().join("o").to_string_lossy(),
                "--quant",
                quant,
                "--rank",
                rank,
                "--plan-json",
            ],
        );
        assert!(out.status.success(), "{quant}/{rank}: {}", stderr_str(&out));
        serde_json::from_str(&stdout_str(&out)).unwrap()
    };

    let p_q4 = get_plan("q4", "8");
    let p_q8 = get_plan("q8", "8");
    let p_bf = get_plan("bf16", "8");
    assert!(p_q4["baseModelBytes"].as_u64().unwrap() < p_q8["baseModelBytes"].as_u64().unwrap());
    assert!(p_q8["baseModelBytes"].as_u64().unwrap() < p_bf["baseModelBytes"].as_u64().unwrap());

    let p_r4 = get_plan("q4", "4");
    let p_r16 = get_plan("q4", "16");
    let p_r64 = get_plan("q4", "64");
    assert!(p_r4["trainableParams"].as_u64().unwrap() < p_r16["trainableParams"].as_u64().unwrap());
    assert!(
        p_r16["trainableParams"].as_u64().unwrap() < p_r64["trainableParams"].as_u64().unwrap()
    );
}

// ===========================================================================
// Group 2: Secret Redaction & Auth Injection Hardening (12 tests)
// ===========================================================================

#[test]
fn sec_redact_chat_api_key_flag_on_unreachable_server() {
    let tmp = TempDir::new().unwrap();
    let out = run_tensa(
        tmp.path(),
        &[
            "--url",
            "http://127.0.0.1:1",
            "chat",
            "--api-key",
            SECRET_API,
            "hello",
        ],
    );
    assert!(!out.status.success());
    assert_secret_never_leaked(&out, SECRET_API, "chat --api-key unreachable");
}

#[test]
fn sec_redact_chat_api_key_env_on_http_401_and_500_mock_server() {
    let tmp = TempDir::new().unwrap();
    for status in [401_u16, 500_u16] {
        let server = LoopbackServer::start(move |req| {
            if req.path == "/health" {
                MockResp::json(200, &json!({ "ok": true }))
            } else {
                MockResp::json(status, &json!({ "error": "auth or server failure" }))
            }
        });
        let out = tensa_cmd(tmp.path())
            .env("TENSA_API_KEY", SECRET_API)
            .args(["--url", &server.url(), "chat", "hello"])
            .output()
            .unwrap();
        assert!(!out.status.success(), "status={status} must fail");
        assert_secret_never_leaked(&out, SECRET_API, &format!("chat HTTP {status}"));
        let reqs = server.requests();
        let chat_req = reqs
            .iter()
            .find(|r| r.path == "/v1/chat/completions")
            .expect("chat request sent");
        assert_eq!(
            chat_req.headers.get("authorization").map(String::as_str),
            Some(format!("Bearer {SECRET_API}").as_str())
        );
    }
}

#[test]
fn sec_redact_chat_api_key_crlf_header_injection_rejected_without_leak() {
    let tmp = TempDir::new().unwrap();
    let server = LoopbackServer::start(|_| MockResp::json(200, &json!({ "ok": true })));
    let poisoned = format!("{SECRET_API}\r\nX-Injected: pwned");
    let out = run_tensa(
        tmp.path(),
        &[
            "--url",
            &server.url(),
            "chat",
            "--api-key",
            &poisoned,
            "hello",
        ],
    );
    assert!(!out.status.success());
    assert!(stderr_str(&out).contains("invalid HTTP header characters"));
    assert_secret_never_leaked(&out, SECRET_API, "chat CRLF injection");
}

#[test]
fn sec_redact_chat_api_key_on_invalid_url_scheme_and_unknown_flag() {
    let tmp = TempDir::new().unwrap();
    let o1 = run_tensa(
        tmp.path(),
        &[
            "--url",
            "ftp://127.0.0.1:8080",
            "chat",
            "--api-key",
            SECRET_API,
            "hi",
        ],
    );
    assert!(!o1.status.success());
    assert_secret_never_leaked(&o1, SECRET_API, "chat bad scheme");

    let o2 = run_tensa(
        tmp.path(),
        &["chat", "--api-key", SECRET_API, "--nonexistent-flag"],
    );
    assert!(!o2.status.success());
    assert_secret_never_leaked(&o2, SECRET_API, "chat unknown flag");
}

#[test]
fn sec_redact_studio_help_hides_tensa_api_key_env_value() {
    let tmp = TempDir::new().unwrap();
    let out = tensa_cmd(tmp.path())
        .env("TENSA_API_KEY", SECRET_API)
        .args(["studio", "--help"])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    assert_secret_never_leaked(&out, SECRET_API, "studio --help");
}

#[test]
fn sec_redact_studio_missing_bin_error_never_leaks_api_key() {
    let tmp = TempDir::new().unwrap();
    let missing = tmp.path().join("no_studio").to_string_lossy().into_owned();
    let out1 = run_tensa(
        tmp.path(),
        &["studio", "--bin", &missing, "--api-key", SECRET_API],
    );
    assert!(!out1.status.success());
    assert_secret_never_leaked(&out1, SECRET_API, "studio missing bin flag");

    let out2 = tensa_cmd(tmp.path())
        .env("TENSA_API_KEY", SECRET_API)
        .args(["studio", "--bin", &missing])
        .output()
        .unwrap();
    assert!(!out2.status.success());
    assert_secret_never_leaked(&out2, SECRET_API, "studio missing bin env");
}

#[test]
fn sec_redact_hf_token_never_leaks_on_offline_pull_and_bad_model() {
    let tmp = TempDir::new().unwrap();
    let out = tensa_cmd(tmp.path())
        .env("HF_TOKEN", SECRET_HF)
        .env("HUGGING_FACE_HUB_TOKEN", SECRET_HF)
        .args(["pull", "nonexistent-org-xyz/nonexistent-repo-999"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_secret_never_leaked(&out, SECRET_HF, "offline pull");
}

#[test]
fn sec_redact_hf_token_never_leaks_on_push_to_http_401_and_500_mock_hf() {
    let tmp = TempDir::new().unwrap();
    let artifact = tmp.path().join("adapter.safetensors");
    fs::write(&artifact, b"dummy-payload").unwrap();

    for status in [401_u16, 500_u16] {
        let server = LoopbackServer::start(move |_| {
            MockResp::json(status, &json!({ "error": "unauthorized or failed" }))
        });
        let out = tensa_cmd(tmp.path())
            .env("HF_HUB_OFFLINE", "0")
            .env("HF_ENDPOINT", server.url())
            .env("HF_TOKEN", SECRET_HF)
            .args([
                "push",
                "--path",
                &artifact.to_string_lossy(),
                "--repo",
                "alice/private-adapter",
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "push HTTP {status} must fail");
        assert_secret_never_leaked(&out, SECRET_HF, &format!("push HTTP {status}"));
    }
}

#[test]
fn sec_redact_hf_token_crlf_injection_rejected_without_leak() {
    let tmp = TempDir::new().unwrap();
    let artifact = tmp.path().join("adapter.safetensors");
    fs::write(&artifact, b"dummy").unwrap();
    let server = LoopbackServer::start(|_| MockResp::json(200, &json!({})));
    let bad_tok = format!("{SECRET_HF}\r\nX-Evil: 1");

    let out = tensa_cmd(tmp.path())
        .env("HF_HUB_OFFLINE", "0")
        .env("HF_ENDPOINT", server.url())
        .env("HF_TOKEN", &bad_tok)
        .args([
            "push",
            "--path",
            &artifact.to_string_lossy(),
            "--repo",
            "alice/private-adapter",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_secret_never_leaked(&out, SECRET_HF, "HF_TOKEN CRLF");
}

#[test]
fn sec_redact_data_synth_custom_api_key_never_leaks_on_http_401_and_500() {
    let tmp = TempDir::new().unwrap();
    let out_jsonl = tmp.path().join("synth.jsonl");
    for status in [401_u16, 500_u16] {
        let server = LoopbackServer::start(move |_| {
            MockResp::json(status, &json!({ "error": "invalid api key" }))
        });
        let out = tensa_cmd(tmp.path())
            .env("MY_SYNTH_SECRET_KEY", SECRET_ALT)
            .args([
                "data",
                "synth",
                "--idea",
                "classify Rust errors",
                "--count",
                "2",
                "--api-base",
                &server.url(),
                "--api-key-env",
                "MY_SYNTH_SECRET_KEY",
                "--out",
                &out_jsonl.to_string_lossy(),
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "synth HTTP {status} must fail");
        assert_secret_never_leaked(&out, SECRET_ALT, &format!("data synth HTTP {status}"));
    }
}

#[test]
fn sec_redact_chat_sse_stream_success_and_error_event_never_leaks_api_key() {
    let tmp = TempDir::new().unwrap();
    // 1. Success SSE stream
    let ok_srv = LoopbackServer::start(|req| {
        if req.path == "/health" {
            MockResp::json(200, &json!({ "ok": true }))
        } else {
            MockResp::text(
                200,
                "text/event-stream",
                "data: {\"choices\":[{\"delta\":{\"content\":\"pong\"}}]}\n\ndata: \
                 {\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n",
            )
        }
    });
    let o_ok = tensa_cmd(tmp.path())
        .env("TENSA_API_KEY", SECRET_API)
        .args(["--url", &ok_srv.url(), "chat", "ping"])
        .output()
        .unwrap();
    assert!(o_ok.status.success(), "sse ok: {}", stderr_str(&o_ok));
    assert!(stdout_str(&o_ok).contains("pong"));
    assert_secret_never_leaked(&o_ok, SECRET_API, "chat SSE success");

    // 2. Error SSE event
    let err_srv = LoopbackServer::start(|req| {
        if req.path == "/health" {
            MockResp::json(200, &json!({ "ok": true }))
        } else {
            MockResp::text(
                200,
                "text/event-stream",
                "data: {\"error\":{\"message\":\"upstream quota exceeded\"}}\n\n",
            )
        }
    });
    let o_err = tensa_cmd(tmp.path())
        .env("TENSA_API_KEY", SECRET_API)
        .args(["--url", &err_srv.url(), "chat", "ping"])
        .output()
        .unwrap();
    assert!(!o_err.status.success());
    assert!(stderr_str(&o_err).contains("upstream quota exceeded"));
    assert_secret_never_leaked(&o_err, SECRET_API, "chat SSE error");
}

#[test]
fn sec_redact_env_secrets_never_leak_across_daemon_client_and_training_errors() {
    let tmp = TempDir::new().unwrap();
    let cases: &[&[&str]] = &[
        &["--url", "http://127.0.0.1:1", "models"],
        &["--url", "http://127.0.0.1:1", "ps"],
        &["--url", "http://127.0.0.1:1", "jobs"],
        &["--url", "http://127.0.0.1:1", "embed", "hello"],
        &[
            "--url",
            "http://127.0.0.1:1",
            "decide",
            "--state",
            "s",
            "--noul",
            "q?",
        ],
        &["train", "run", "--config", "/nonexistent/recipe.yaml"],
    ];
    for args in cases {
        let out = tensa_cmd(tmp.path())
            .env("HF_TOKEN", SECRET_HF)
            .env("TENSA_API_KEY", SECRET_API)
            .args(*args)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{args:?} must fail");
        assert_secret_never_leaked(&out, SECRET_HF, &format!("{args:?} HF_TOKEN"));
        assert_secret_never_leaked(&out, SECRET_API, &format!("{args:?} TENSA_API_KEY"));
    }
}

// ===========================================================================
// Group 3: CWE-22 Path Traversal & Malformed Input Matrix (15 tests)
// ===========================================================================

#[test]
fn sec_path_traversal_data_inspect_and_pack_nonexistent_parent_paths() {
    let tmp = TempDir::new().unwrap();
    let lm = write_synthetic_lm(tmp.path(), "lm_trav");
    let ok_data = tmp.path().join("ok.jsonl");
    fs::write(
        &ok_data,
        "{\"prompt\":\"hello\",\"completion\":\"world\"}\n",
    )
    .unwrap();
    let trav = "../../../../../nonexistent_tensa_cwe22_sentinel/secret.jsonl";
    let trav_model = "../../../../../nonexistent_tensa_cwe22_sentinel/model";

    let lm_s = lm.to_string_lossy().into_owned();
    let ok_s = ok_data.to_string_lossy().into_owned();
    let out_tok = tmp
        .path()
        .join("out.tok.safetensors")
        .to_string_lossy()
        .into_owned();

    let cases: &[&[&str]] = &[
        &["data", "inspect", "--data", trav, "--model", &lm_s],
        &[
            "data",
            "inspect",
            "--data",
            &ok_s,
            "--eval-data",
            trav,
            "--model",
            &lm_s,
        ],
        &["data", "inspect", "--data", &ok_s, "--model", trav_model],
        &[
            "data", "pack", "--data", trav, "--model", &lm_s, "--out", &out_tok,
        ],
    ];
    for args in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(!out.status.success(), "{args:?} must fail");
        assert!(!stderr_str(&out).trim().is_empty());
    }
}

#[test]
fn sec_path_traversal_train_run_and_sweep_config_paths() {
    let tmp = TempDir::new().unwrap();
    for bad in [
        "../../../../nonexistent_cwe22/evil.yaml",
        "../../../../nonexistent_cwe22/evil.json",
    ] {
        let o1 = run_tensa(tmp.path(), &["train", "run", "--config", bad, "--dry-run"]);
        assert!(!o1.status.success());
        let o2 = run_tensa(
            tmp.path(),
            &["train", "sweep", "--config", bad, "--dry-run"],
        );
        assert!(!o2.status.success());
    }
}

#[test]
fn sec_path_traversal_train_merge_model_and_adapter_paths() {
    let tmp = TempDir::new().unwrap();
    let out_dir = tmp.path().join("should_not_exist");
    let o1 = run_tensa(
        tmp.path(),
        &[
            "train",
            "merge",
            "--model",
            "../../../../nonexistent_base",
            "--adapter",
            "../../../../nonexistent_adapter",
            "--out",
            &out_dir.to_string_lossy(),
        ],
    );
    assert!(!o1.status.success());
    assert!(!out_dir.exists());
}

#[test]
fn sec_path_traversal_chat_adapter_and_cartridge_paths() {
    let tmp = TempDir::new().unwrap();
    let o1 = run_tensa(
        tmp.path(),
        &["chat", "--adapter", "../../../../nonexistent_adapter", "hi"],
    );
    assert!(!o1.status.success());

    let o2 = run_tensa(
        tmp.path(),
        &[
            "chat",
            "--cartridge",
            "../../../../nonexistent_cartridge",
            "hi",
        ],
    );
    assert!(!o2.status.success());
}

#[test]
fn sec_path_traversal_serve_data_dir_file_collision_and_bad_model() {
    let tmp = TempDir::new().unwrap();
    let regular_file = tmp.path().join("not_a_dir");
    fs::write(&regular_file, b"file").unwrap();

    let o1 = run_tensa(
        tmp.path(),
        &[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--data-dir",
            &regular_file.to_string_lossy(),
        ],
    );
    assert!(!o1.status.success());
    let err1 = stderr_str(&o1);
    assert!(
        !err1.trim().is_empty() || is_gpuless_host_err(&err1),
        "expected error for file-as-data-dir"
    );

    let o2 = run_tensa(
        tmp.path(),
        &[
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--data-dir",
            &tmp.path().join("d").to_string_lossy(),
            "--lm-model",
            "../../../../nonexistent_lm_model",
        ],
    );
    assert!(!o2.status.success());
    let err2 = stderr_str(&o2);
    assert!(!err2.trim().is_empty() || is_gpuless_host_err(&err2));
}

#[test]
fn sec_malformed_binary_garbage_as_train_configs_yaml_and_json() {
    let tmp = TempDir::new().unwrap();
    let garbage: Vec<u8> = vec![0xFF, 0xFE, 0x00, 0x80, 0x01, 0xC0, 0xAF, 0x00, 0x7F, 0x99];
    for name in ["garbage.yaml", "garbage.json"] {
        let p = tmp.path().join(name);
        fs::write(&p, &garbage).unwrap();
        let o1 = run_tensa(
            tmp.path(),
            &[
                "train",
                "run",
                "--config",
                &p.to_string_lossy(),
                "--dry-run",
            ],
        );
        assert!(!o1.status.success(), "{name} run must fail");
        let o2 = run_tensa(
            tmp.path(),
            &[
                "train",
                "sweep",
                "--config",
                &p.to_string_lossy(),
                "--dry-run",
            ],
        );
        assert!(!o2.status.success(), "{name} sweep must fail");
    }
}

#[test]
fn sec_malformed_binary_garbage_as_data_inspect_pack_ir_and_auto() {
    let tmp = TempDir::new().unwrap();
    let lm = write_synthetic_lm(tmp.path(), "lm_bin");
    let garbage: Vec<u8> = vec![0x00, 0xFF, 0xFE, 0x80, 0x81, 0x00, b'{', 0xFF];

    let g_jsonl = tmp.path().join("g.jsonl");
    let g_csv = tmp.path().join("g.csv");
    let g_ir = tmp.path().join("g.tensa_ir.json");
    fs::write(&g_jsonl, &garbage).unwrap();
    fs::write(&g_csv, &garbage).unwrap();
    fs::write(&g_ir, &garbage).unwrap();

    for p in [&g_jsonl, &g_csv] {
        let o = run_tensa(
            tmp.path(),
            &[
                "data",
                "inspect",
                "--data",
                &p.to_string_lossy(),
                "--model",
                &lm.to_string_lossy(),
            ],
        );
        assert!(!o.status.success());
        let p_out = run_tensa(
            tmp.path(),
            &[
                "data",
                "pack",
                "--data",
                &p.to_string_lossy(),
                "--model",
                &lm.to_string_lossy(),
                "--out",
                &tmp.path().join("p.tok.safetensors").to_string_lossy(),
            ],
        );
        assert!(!p_out.status.success());
    }
    let ir_out = run_tensa(
        tmp.path(),
        &[
            "import-train",
            "--ir",
            &g_ir.to_string_lossy(),
            "--device",
            "cpu",
        ],
    );
    assert!(!ir_out.status.success());
}

#[test]
fn sec_malformed_truncated_safetensors_huge_header_in_train_merge() {
    let tmp = TempDir::new().unwrap();
    let (base_dir, adapter_dir, _) = write_base_and_lora(tmp.path(), "trunc_st", 2, 4.0);
    // 8-byte little-endian header length = u64::MAX (hostile OOM / overflow payload)
    let evil_st = u64::MAX.to_le_bytes();

    // 1. Poison adapter_model.safetensors (remove manifest so safetensors parser is hit directly)
    let _ = fs::remove_file(adapter_dir.join("manifest.json"));
    fs::write(adapter_dir.join("adapter_model.safetensors"), evil_st).unwrap();
    let o1 = run_tensa(
        tmp.path(),
        &[
            "train",
            "merge",
            "--model",
            &base_dir.to_string_lossy(),
            "--adapter",
            &adapter_dir.to_string_lossy(),
            "--out",
            &tmp.path().join("out1").to_string_lossy(),
        ],
    );
    assert!(!o1.status.success());

    // 2. Poison base model.safetensors
    let (base2, adapter2, _) = write_base_and_lora(tmp.path(), "trunc_base", 2, 4.0);
    fs::write(base2.join("model.safetensors"), evil_st).unwrap();
    let o2 = run_tensa(
        tmp.path(),
        &[
            "train",
            "merge",
            "--model",
            &base2.to_string_lossy(),
            "--adapter",
            &adapter2.to_string_lossy(),
            "--out",
            &tmp.path().join("out2").to_string_lossy(),
        ],
    );
    assert!(!o2.status.success());
}

#[test]
fn sec_malformed_directory_passed_as_file_args_across_subcommands() {
    let tmp = TempDir::new().unwrap();
    let lm = write_synthetic_lm(tmp.path(), "lm_dirarg");
    let empty_dir = tmp.path().join("some_dir");
    fs::create_dir_all(&empty_dir).unwrap();
    let d = empty_dir.to_string_lossy().into_owned();

    let wav = tmp.path().join("ok.wav");
    write_pcm16_wav(&wav, 16_000, &synth_voiced(16_000, 0.5));

    let cases: &[&[&str]] = &[
        &["train", "run", "--config", &d, "--dry-run"],
        &["train", "sweep", "--config", &d, "--dry-run"],
        &["import-train", "--ir", &d, "--device", "cpu"],
        &[
            "data",
            "inspect",
            "--data",
            &d,
            "--model",
            &lm.to_string_lossy(),
        ],
        &[
            "audio-verify",
            &wav.to_string_lossy(),
            "--manifest",
            &d,
            "--no-utmos",
            "--no-speaker",
            "--no-asr",
        ],
    ];
    for args in cases {
        let out = run_tensa(tmp.path(), args);
        assert!(
            !out.status.success(),
            "{args:?} must reject directory-as-file"
        );
    }
}

#[test]
fn sec_malformed_fix_out_and_out_targeting_file_as_parent_directory() {
    let tmp = TempDir::new().unwrap();
    let lm = write_synthetic_lm(tmp.path(), "lm_parent");
    let data = tmp.path().join("sft.jsonl");
    fs::write(&data, "{\"prompt\":\"hello\",\"completion\":\"world\"}\n").unwrap();
    let blocker = tmp.path().join("blocker_file");
    fs::write(&blocker, b"not a dir").unwrap();
    let impossible = blocker.join("child.jsonl").to_string_lossy().into_owned();

    let o1 = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &data.to_string_lossy(),
            "--model",
            &lm.to_string_lossy(),
            "--fix-out",
            &impossible,
        ],
    );
    assert!(!o1.status.success());

    let o2 = run_tensa(
        tmp.path(),
        &[
            "data",
            "pack",
            "--data",
            &data.to_string_lossy(),
            "--model",
            &lm.to_string_lossy(),
            "--out",
            &impossible,
        ],
    );
    assert!(!o2.status.success());

    let o3 = run_tensa(tmp.path(), &["train", "init", "--out", &impossible]);
    assert!(!o3.status.success());
}

#[test]
fn sec_malformed_corrupt_sqlite_db_variants_for_train_runs() {
    let tmp = TempDir::new().unwrap();

    // (a) Truncated 16-byte SQLite magic header
    let trunc_db = tmp.path().join("trunc.db");
    fs::write(&trunc_db, b"SQLite format 3\0").unwrap();
    let o1 = tensa_cmd(tmp.path())
        .env("TENSA_TRAIN_DB", &trunc_db)
        .args(["train", "runs", "--json"])
        .output()
        .unwrap();
    assert!(!o1.status.success());

    // (b) Valid SQLite DB with incompatible `train_runs` table schema
    let bad_schema = tmp.path().join("bad_schema.db");
    {
        let conn = rusqlite::Connection::open(&bad_schema).unwrap();
        conn.execute_batch("CREATE TABLE train_runs (wrong_col INTEGER);")
            .unwrap();
    }
    let o2 = tensa_cmd(tmp.path())
        .env("TENSA_TRAIN_DB", &bad_schema)
        .args(["train", "runs", "--json"])
        .output()
        .unwrap();
    assert!(!o2.status.success());

    // (c) Zero-byte empty file -> SQLite cleanly initializes schema & returns empty JSON array.
    let empty_db = tmp.path().join("empty.db");
    fs::write(&empty_db, b"").unwrap();
    let o3 = tensa_cmd(tmp.path())
        .env("TENSA_TRAIN_DB", &empty_db)
        .args(["train", "runs", "--json"])
        .output()
        .unwrap();
    assert!(o3.status.success(), "empty db stderr: {}", stderr_str(&o3));
    assert_eq!(
        serde_json::from_str::<Value>(&stdout_str(&o3)).unwrap(),
        json!([])
    );
}

#[test]
fn sec_malformed_audio_verify_hostile_wav_headers_no_panic_or_oom() {
    let tmp = TempDir::new().unwrap();

    // 1. 44-byte WAV header claiming 4 GiB data chunk with 0 actual data bytes.
    let huge_hdr = tmp.path().join("huge_chunk.wav");
    let mut b1 = Vec::new();
    b1.extend_from_slice(b"RIFF");
    b1.extend_from_slice(&u32::MAX.to_le_bytes());
    b1.extend_from_slice(b"WAVEfmt ");
    b1.extend_from_slice(&16_u32.to_le_bytes());
    b1.extend_from_slice(&1_u16.to_le_bytes());
    b1.extend_from_slice(&1_u16.to_le_bytes());
    b1.extend_from_slice(&16_000_u32.to_le_bytes());
    b1.extend_from_slice(&32_000_u32.to_le_bytes());
    b1.extend_from_slice(&2_u16.to_le_bytes());
    b1.extend_from_slice(&16_u16.to_le_bytes());
    b1.extend_from_slice(b"data");
    b1.extend_from_slice(&u32::MAX.to_le_bytes());
    fs::write(&huge_hdr, &b1).unwrap();

    // 2. Zero sample_rate WAV header (division-by-zero test).
    let zero_sr = tmp.path().join("zero_sr.wav");
    let mut b2 = b1.clone();
    b2[24..28].copy_from_slice(&0_u32.to_le_bytes());
    b2[40..44].copy_from_slice(&4_u32.to_le_bytes());
    b2.extend_from_slice(&[0_u8; 4]);
    fs::write(&zero_sr, &b2).unwrap();

    // 3. Non-PCM audio format tag (0x0055 MP3).
    let non_pcm = tmp.path().join("non_pcm.wav");
    let mut b3 = b2.clone();
    b3[20..22].copy_from_slice(&0x0055_u16.to_le_bytes());
    b3[24..28].copy_from_slice(&16_000_u32.to_le_bytes());
    fs::write(&non_pcm, &b3).unwrap();

    for p in [&huge_hdr, &zero_sr, &non_pcm] {
        let out = run_tensa(
            tmp.path(),
            &[
                "audio-verify",
                &p.to_string_lossy(),
                "--no-utmos",
                "--no-speaker",
                "--no-asr",
            ],
        );
        assert!(
            !out.status.success(),
            "hostile WAV {} must be rejected cleanly",
            p.display()
        );
        // Ensure clean error exit (not SIGABRT/SIGSEGV).
        assert!(out.status.code().is_some(), "process terminated by signal!");
    }
}

#[test]
fn sec_malformed_import_train_schema_violations_rejected_cleanly() {
    let tmp = TempDir::new().unwrap();
    let bad_irs = [
        // Wrong format version
        json!({ "formatVersion": 99, "modelName": "v99", "inputs": [], "params": [], "buffers": [], "nodes": [], "outputs": ["x"] }),
        // Empty outputs
        json!({ "formatVersion": 1, "modelName": "no_out", "inputs": [{"name":"x","shape":[2,2]}], "params": [], "buffers": [], "nodes": [], "outputs": [] }),
        // Duplicate node names
        json!({
            "formatVersion": 1, "modelName": "dup",
            "inputs": [{"name":"x","shape":[2,2]}], "params": [], "buffers": [],
            "nodes": [
                {"name":"n","op":"aten.relu.default","args":[{"kind":"node","value":"x"}],"attrs":{}},
                {"name":"n","op":"aten.relu.default","args":[{"kind":"node","value":"x"}],"attrs":{}}
            ],
            "outputs": ["n"]
        }),
        // Unsupported op
        json!({
            "formatVersion": 1, "modelName": "badop",
            "inputs": [{"name":"x","shape":[2,2]}], "params": [], "buffers": [],
            "nodes": [{"name":"n","op":"aten.__evil_exec__.default","args":[{"kind":"node","value":"x"}],"attrs":{}}],
            "outputs": ["n"]
        }),
    ];
    for (idx, ir) in bad_irs.iter().enumerate() {
        let p = tmp.path().join(format!("bad_ir_{idx}.json"));
        fs::write(&p, ir.to_string()).unwrap();
        let out = run_tensa(
            tmp.path(),
            &[
                "import-train",
                "--ir",
                &p.to_string_lossy(),
                "--device",
                "cpu",
            ],
        );
        assert!(!out.status.success(), "bad_ir_{idx} must fail");
        assert!(out.status.code().is_some());
    }
}

#[test]
fn sec_malformed_oversized_and_weird_env_vars_do_not_crash_cli() {
    let tmp = TempDir::new().unwrap();
    let huge_url = format!("http://127.0.0.1:8080/{}", "a".repeat(32_768));
    let out = tensa_cmd(tmp.path())
        .env("TENSA_URL", &huge_url)
        .env("TENSA_API_KEY", "🔑_non_ascii_key_测试")
        .env("HF_HOME", "")
        .args(["--version"])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    assert!(stdout_str(&out).contains("tensa "));

    let out_pull = tensa_cmd(tmp.path())
        .env("TENSA_URL", &huge_url)
        .args(["pull", "--list"])
        .output()
        .unwrap();
    assert!(
        out_pull.status.success(),
        "stderr: {}",
        stderr_str(&out_pull)
    );
}

#[test]
fn sec_malformed_control_chars_and_unicode_rtl_in_cli_payloads() {
    let tmp = TempDir::new().unwrap();
    let lm = write_synthetic_lm(tmp.path(), "lm_uni");
    // 1. Raw unescaped control byte (\x1b) inside JSON string is rejected cleanly per RFC 8259.
    let raw_ctrl = tmp.path().join("raw_ctrl.jsonl");
    fs::write(
        &raw_ctrl,
        "{\"prompt\":\"hello \x1b[31m\",\"completion\":\"world\"}\n",
    )
    .unwrap();
    let bad_out = run_tensa(
        tmp.path(),
        &[
            "data",
            "inspect",
            "--data",
            &raw_ctrl.to_string_lossy(),
            "--model",
            &lm.to_string_lossy(),
            "--json",
        ],
    );
    assert!(!bad_out.status.success());

    // 2. JSON-escaped control sequence + CJK + emoji + RTL override U+202E parses cleanly.
    let data = tmp.path().join("unicode_ctrl.jsonl");
    fs::write(
        &data,
        "{\"prompt\":\"hello \u{202E}dlrow \\u001b[31m🔥\",\"completion\":\"rust 世界 ok\"}\n",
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
            &lm.to_string_lossy(),
            "--json",
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr_str(&out));
    let rep: Value = serde_json::from_str(&stdout_str(&out)).unwrap();
    assert_eq!(rep["validExamples"], 1);
}

// ===========================================================================
// Group 4: Concurrency, SQLite WAL Contention & Determinism (6 tests)
// ===========================================================================

#[test]
fn conc_8_parallel_cli_data_inspect_and_pack_isolated_tempdirs() {
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            thread::spawn(move || -> Vec<u8> {
                let tmp = TempDir::new().unwrap();
                let lm = write_synthetic_lm(tmp.path(), &format!("lm_{tid}"));
                let raw = tmp.path().join("raw.csv");
                fs::write(
                    &raw,
                    "prompt,completion\nhello world,rust tensa fast\nhello world,rust tensa \
                     fast\nalpha beta,gamma delta\n",
                )
                .unwrap();
                let clean = tmp.path().join("clean.jsonl");
                let packed = tmp.path().join("packed.tok.safetensors");

                let r1 = run_tensa(
                    tmp.path(),
                    &[
                        "data",
                        "inspect",
                        "--data",
                        &raw.to_string_lossy(),
                        "--model",
                        &lm.to_string_lossy(),
                        "--json",
                        "--fix-out",
                        &clean.to_string_lossy(),
                    ],
                );
                assert!(r1.status.success(), "t{tid} inspect: {}", stderr_str(&r1));

                let r2 = run_tensa(
                    tmp.path(),
                    &[
                        "data",
                        "pack",
                        "--data",
                        &clean.to_string_lossy(),
                        "--model",
                        &lm.to_string_lossy(),
                        "--out",
                        &packed.to_string_lossy(),
                    ],
                );
                assert!(r2.status.success(), "t{tid} pack: {}", stderr_str(&r2));
                let raw_st = fs::read(&packed).unwrap();
                let st = SafeTensors::deserialize(&raw_st).unwrap();
                let mut canonical = Vec::new();
                for name in ["offsets", "input_ids", "targets"] {
                    canonical.extend_from_slice(st.tensor(name).unwrap().data());
                }
                canonical
            })
        })
        .collect();

    let outputs: Vec<Vec<u8>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for (i, bytes) in outputs.iter().enumerate().skip(1) {
        assert_eq!(
            bytes, &outputs[0],
            "packed safetensors tensor payloads diverged on worker {i}"
        );
    }
}

#[test]
fn conc_8_parallel_cli_train_merge_isolated_tempdirs_identical_output() {
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            thread::spawn(move || -> Vec<u8> {
                let tmp = TempDir::new().unwrap();
                let (base, adapter, _) =
                    write_base_and_lora(tmp.path(), &format!("m{tid}"), 2, 4.0);
                let out_dir = tmp.path().join("merged");
                let r = run_tensa(
                    tmp.path(),
                    &[
                        "train",
                        "merge",
                        "--model",
                        &base.to_string_lossy(),
                        "--adapter",
                        &adapter.to_string_lossy(),
                        "--out",
                        &out_dir.to_string_lossy(),
                    ],
                );
                assert!(r.status.success(), "t{tid} merge: {}", stderr_str(&r));
                fs::read(out_dir.join("model.safetensors")).unwrap()
            })
        })
        .collect();

    let outputs: Vec<Vec<u8>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for (i, bytes) in outputs.iter().enumerate().skip(1) {
        assert_eq!(
            bytes, &outputs[0],
            "merged safetensors diverged on worker {i}"
        );
    }
}

#[test]
fn conc_8_parallel_cli_train_runs_shared_sqlite_wal_db() {
    let shared_tmp = TempDir::new().unwrap();
    let db_path = shared_tmp.path().join("shared_runs.db");
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE train_runs (
                 run_id TEXT PRIMARY KEY, mode TEXT NOT NULL, target TEXT NOT NULL,
                 model TEXT NOT NULL, quant TEXT NOT NULL, rank INTEGER NOT NULL,
                 status TEXT NOT NULL, out_dir TEXT NOT NULL, metrics_json TEXT NOT NULL,
                 started_at INTEGER NOT NULL, finished_at INTEGER
             );
             INSERT INTO train_runs VALUES
                 \
             ('run_a','sft','local','qwen3','q4',16,'succeeded','/tmp/a','{}',1750000001,\
             1750000005),
                 \
             ('run_b','dpo','local','qwen3','q8',8,'succeeded','/tmp/b','{}',1750000002,\
             1750000009);",
        )
        .unwrap();
    }

    let handles: Vec<_> = (0..8)
        .map(|_| {
            let db = db_path.clone();
            let home = shared_tmp.path().to_path_buf();
            thread::spawn(move || -> Value {
                let out = tensa_cmd(&home)
                    .env("TENSA_TRAIN_DB", &db)
                    .args(["train", "runs", "--json"])
                    .output()
                    .unwrap();
                assert!(out.status.success(), "wal read: {}", stderr_str(&out));
                serde_json::from_str(&stdout_str(&out)).unwrap()
            })
        })
        .collect();

    let results: Vec<Value> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(results[0].as_array().unwrap().len(), 2);
    for r in &results[1..] {
        assert_eq!(r, &results[0]);
    }
}

#[test]
fn conc_4_parallel_cli_import_train_cpu_deterministic_seed() {
    let shared = TempDir::new().unwrap();
    let ir_path = shared.path().join("det_mlp.tensa_ir.json");
    fs::write(&ir_path, minimal_mlp_ir().to_string()).unwrap();

    let handles: Vec<_> = (0..4)
        .map(|_| {
            let ir = ir_path.clone();
            thread::spawn(move || -> (f64, f64) {
                let tmp = TempDir::new().unwrap();
                let out = run_tensa(
                    tmp.path(),
                    &[
                        "import-train",
                        "--ir",
                        &ir.to_string_lossy(),
                        "--device",
                        "cpu",
                        "--steps",
                        "8",
                        "--seed",
                        "1337",
                    ],
                );
                assert!(out.status.success(), "stderr: {}", stderr_str(&out));
                let v: Value = serde_json::from_str(&stdout_str(&out)).unwrap();
                (
                    v["initialLoss"].as_f64().unwrap(),
                    v["finalLoss"].as_f64().unwrap(),
                )
            })
        })
        .collect();

    let res: Vec<(f64, f64)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for &(init, fin) in &res[1..] {
        assert!((init - res[0].0).abs() < 1e-6);
        assert!((fin - res[0].1).abs() < 1e-6);
    }
}

#[test]
fn conc_8_parallel_cli_loopback_http_clients_against_single_mock_daemon() {
    let server = LoopbackServer::start(|req| match req.path.as_str() {
        "/v1/runtime/models" => MockResp::json(200, &json!({ "models": [] })),
        "/v1/jobs" => MockResp::json(200, &json!({ "jobs": [] })),
        "/v1/embeddings" => MockResp::json(
            200,
            &json!({
                "model": "embeddinggemma-2",
                "data": [{ "index": 0, "embedding": [1.0, 0.0] }],
                "usage": { "prompt_tokens": 2 }
            }),
        ),
        _ => MockResp::json(404, &json!({ "error": "not found" })),
    });
    let url = server.url();

    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let u = url.clone();
            thread::spawn(move || {
                let tmp = TempDir::new().unwrap();
                let out = match tid % 3 {
                    0 => run_tensa(tmp.path(), &["--url", &u, "models"]),
                    1 => run_tensa(tmp.path(), &["--url", &u, "jobs"]),
                    _ => run_tensa(tmp.path(), &["--url", &u, "embed", "hello", "--raw"]),
                };
                assert!(out.status.success(), "t{tid} failed: {}", stderr_str(&out));
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(server.requests().len(), 8);
}

#[test]
fn conc_cli_json_sweep_and_sft_plan_deterministic_across_parallel_runs() {
    let tmp = TempDir::new().unwrap();
    let lm = write_synthetic_lm(tmp.path(), "lm_det");
    let data = tmp.path().join("sft.jsonl");
    fs::write(&data, "{\"prompt\":\"hello\",\"completion\":\"world\"}\n").unwrap();
    let sweep_json = tmp.path().join("det_sweep.json");
    fs::write(
        &sweep_json,
        json!({
            "mode": "sft",
            "model": lm.to_string_lossy(),
            "data": data.to_string_lossy(),
            "sweep": { "rank": [4, 8, 16], "lr": [1e-4, 5e-4] }
        })
        .to_string(),
    )
    .unwrap();

    let handles: Vec<_> = (0..4)
        .map(|_| {
            let sw = sweep_json.clone();
            let lm_c = lm.clone();
            let d_c = data.clone();
            thread::spawn(move || -> (String, String) {
                let home = TempDir::new().unwrap();
                let o1 = run_tensa(
                    home.path(),
                    &[
                        "train",
                        "sweep",
                        "--config",
                        &sw.to_string_lossy(),
                        "--dry-run",
                        "--json",
                    ],
                );
                assert!(o1.status.success(), "sweep: {}", stderr_str(&o1));
                let o2 = run_tensa(
                    home.path(),
                    &[
                        "train",
                        "sft",
                        "--model",
                        &lm_c.to_string_lossy(),
                        "--data",
                        &d_c.to_string_lossy(),
                        "--out",
                        &home.path().join("o").to_string_lossy(),
                        "--plan-json",
                    ],
                );
                assert!(o2.status.success(), "plan: {}", stderr_str(&o2));
                (stdout_str(&o1), stdout_str(&o2))
            })
        })
        .collect();

    let res: Vec<(String, String)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for pair in &res[1..] {
        assert_eq!(pair.0, res[0].0, "sweep JSON not deterministic");
        assert_eq!(pair.1, res[0].1, "sft plan JSON not deterministic");
    }
}
