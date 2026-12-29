//! Daemon contract using a private cache and on-demand slots without real weights.
#![forbid(unsafe_code)]
#![cfg(any(target_os = "macos", feature = "cuda"))]

use std::{path::Path, process::Stdio, time::Duration};

use anyhow::{Context, Result};
use serde_json::{Value, json};
use tensa::{Backend as _, BackendError, DefaultBackend};
use tokio::{
    fs,
    process::Command,
    time::{sleep, timeout},
};

#[cfg(feature = "asr")]
#[tokio::test]
async fn serve_preserves_discovery_studio_and_shutdown() -> Result<()> {
    // The daemon opens the platform device even when all slots are lazy.
    if matches!(DefaultBackend::open(), Err(BackendError::NoDevice)) {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("index.html"), "fixture-studio").await?;
    let mut daemon = Command::new(env!("CARGO_BIN_EXE_tensa"))
        .env_clear()
        .env("HOME", root)
        .env("HF_HOME", root)
        .env("HF_HUB_CACHE", root)
        .env("LOCAL_AI_ENDPOINTS_DIR", root)
        .args([
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--preload",
            "--keep-alive-s",
            "41",
            "--memory-budget-gib",
            "7",
            "--asr-model-id",
            "fixture",
            "--asr-model-dir",
        ])
        .arg(root)
        .arg("--data-dir")
        .arg(root)
        .arg("--studio-dir")
        .arg(root)
        .kill_on_drop(true)
        .spawn()?;
    let pid = daemon.id().context("missing daemon PID")?;
    let path = root.join(format!("tensa-{pid}.json"));
    timeout(Duration::from_secs(20), async {
        while !fs::try_exists(&path).await? {
            if let Some(status) = daemon.try_wait()? {
                anyhow::bail!("daemon exited during startup with {status}");
            }
            sleep(Duration::from_millis(25)).await;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    let endpoint: Value = serde_json::from_slice(&fs::read(&path).await?)?;
    assert_eq!(endpoint["model"], "fixture");
    assert_eq!(endpoint["capabilities"], json!(["asr"]));
    let url = endpoint["url"].as_str().context("missing daemon URL")?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()?;
    let get = |path: &str| client.get(format!("{url}{path}")).send();
    let health: Value = get("/health").await?.json().await?;
    assert_eq!(health["status"], "ok");
    assert_eq!(health["service"], "tensa");
    assert_eq!(health["loadedModels"], 0);
    let status: Value = get("/v1/runtime/status").await?.json().await?;
    assert_eq!(status["memoryBudgetBytes"], 7_u64 << 30);
    let models: Value = get("/v1/runtime/models").await?.json().await?;
    assert_eq!(models["models"][0]["descriptor"]["id"], "fixture");
    assert_eq!(models["models"][0]["keepAliveS"], 41);
    assert_eq!(get("/studio").await?.text().await?, "fixture-studio");
    let events = get("/v1/runtime/events").await?;
    assert_eq!(events.headers()["content-type"], "text/event-stream");
    assert!(
        Command::new("kill")
            .arg("-TERM")
            .arg(pid.to_string())
            .status()
            .await?
            .success()
    );
    assert!(
        timeout(Duration::from_secs(8), daemon.wait())
            .await??
            .success()
    );
    assert!(!fs::try_exists(path).await?);
    Ok(())
}

#[cfg(any(
    all(
        feature = "qwen4",
        feature = "nemotron",
        feature = "gemma4",
        feature = "inkling2"
    ),
    all(feature = "nemotron", feature = "gemma4")
))]
async fn write_checkpoint_fixture(
    dir: &Path,
    config_json: &str,
    write_tokenizer: bool,
    write_weights: bool,
) -> Result<()> {
    fs::create_dir_all(dir).await?;
    fs::write(dir.join("config.json"), config_json).await?;
    if write_tokenizer {
        fs::write(
            dir.join("tokenizer.json"),
            r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<unk>":0},"unk_token":"<unk>"}}"#,
        )
        .await?;
    }
    if write_weights {
        fs::write(dir.join("model.safetensors"), b"synthetic").await?;
    }
    Ok(())
}

#[cfg(all(
    feature = "qwen4",
    feature = "nemotron",
    feature = "gemma4",
    feature = "inkling2"
))]
#[tokio::test]
async fn test_should_skip_corrupt_hf_home_checkpoints_on_serve_startup() -> Result<()> {
    if matches!(DefaultBackend::open(), Err(BackendError::NoDevice)) {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let hf_home = root.join("hf_home");
    let hub = hf_home.join("hub");

    // 1. Valid explicit Qwen4 checkpoint requested by the user.
    let valid_qwen = root.join("qwen4-valid");
    write_checkpoint_fixture(&valid_qwen, "{}", true, true).await?;

    // 2. Corrupt auto-discovered Nemotron snapshot missing `num_hidden_layers` (bug repro).
    let bad_nemotron = hub.join(
        "models--vroomfondel--Nemotron-Labs-Cascade-3-30B-A3B-NVFP4-ModelOpt/snapshots/\
         5cd3070c1816508ffea02b73d42e818178336131",
    );
    write_checkpoint_fixture(
        &bad_nemotron,
        r#"{"model_type":"nemotron_h","vocab_size":1024,"hidden_size":256,"num_attention_heads":4,"num_key_value_heads":2}"#,
        true,
        true,
    )
    .await?;

    // 3. Corrupt auto-discovered Gemma4 snapshot with invalid JSON config.
    let bad_gemma = hub.join("models--mlx-community--gemma-4-e4b-it-4bit/snapshots/rev1");
    write_checkpoint_fixture(&bad_gemma, "{corrupt-json", true, true).await?;

    // 4. Incomplete auto-discovered Inkling2 snapshot missing tokenizer and weights.
    let bad_inkling = hub.join("models--thinkingmachines--Inkling-2-Mini/snapshots/rev1");
    write_checkpoint_fixture(
        &bad_inkling,
        r#"{"model_type":"inkling2_loop"}"#,
        false,
        false,
    )
    .await?;

    let mut daemon = Command::new(env!("CARGO_BIN_EXE_tensa"))
        .env_clear()
        .env("HOME", root)
        .env("HF_HOME", &hf_home)
        .env("LOCAL_AI_ENDPOINTS_DIR", root)
        .args(["serve", "--bind", "127.0.0.1:0", "--qwen4-model-dir"])
        .arg(&valid_qwen)
        .arg("--data-dir")
        .arg(root.join("data"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let pid = daemon.id().context("missing daemon PID")?;
    let endpoint_path = root.join(format!("tensa-{pid}.json"));
    timeout(Duration::from_secs(20), async {
        while !fs::try_exists(&endpoint_path).await? {
            if let Some(status) = daemon.try_wait()? {
                anyhow::bail!("daemon aborted startup with {status}");
            }
            sleep(Duration::from_millis(25)).await;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;

    let endpoint: Value = serde_json::from_slice(&fs::read(&endpoint_path).await?)?;
    let url = endpoint["url"].as_str().context("missing daemon URL")?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()?;
    let models: Value = client
        .get(format!("{url}/v1/runtime/models"))
        .send()
        .await?
        .json()
        .await?;
    let ids: Vec<&str> = models["models"]
        .as_array()
        .context("expected models array")?
        .iter()
        .filter_map(|m| m["descriptor"]["id"].as_str())
        .collect();
    assert!(ids.contains(&"qwen4-35b-a3b"), "expected qwen4 in {ids:?}");
    assert!(
        !ids.contains(&"nemotron"),
        "corrupt nemotron must be skipped: {ids:?}"
    );
    assert!(
        !ids.contains(&"gemma4"),
        "corrupt gemma4 must be skipped: {ids:?}"
    );
    assert!(
        !ids.contains(&"inkling2"),
        "incomplete inkling2 must be skipped: {ids:?}"
    );

    assert!(
        Command::new("kill")
            .arg("-TERM")
            .arg(pid.to_string())
            .status()
            .await?
            .success()
    );
    let output = timeout(Duration::from_secs(8), daemon.wait_with_output()).await??;
    assert!(output.status.success());
    let logs = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        logs.contains("skipping invalid auto-discovered checkpoint"),
        "expected warning in logs: {logs}"
    );
    assert!(
        logs.contains("nemotron"),
        "expected nemotron in logs: {logs}"
    );
    assert!(logs.contains("gemma4"), "expected gemma4 in logs: {logs}");
    assert!(
        logs.contains("inkling2"),
        "expected inkling2 in logs: {logs}"
    );
    Ok(())
}

#[cfg(all(feature = "nemotron", feature = "gemma4"))]
#[tokio::test]
async fn test_should_fail_fast_on_explicit_invalid_model_dir_flags() -> Result<()> {
    if matches!(DefaultBackend::open(), Err(BackendError::NoDevice)) {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let root = dir.path();

    let bad_nemotron = root.join("explicit-bad-nemotron");
    write_checkpoint_fixture(
        &bad_nemotron,
        r#"{"model_type":"nemotron_h","vocab_size":1024,"hidden_size":256,"num_attention_heads":4,"num_key_value_heads":2}"#,
        true,
        true,
    )
    .await?;
    let nemotron_out = Command::new(env!("CARGO_BIN_EXE_tensa"))
        .env_clear()
        .env("HOME", root)
        .env("HF_HOME", root.join("empty_hf"))
        .env("LOCAL_AI_ENDPOINTS_DIR", root)
        .args(["serve", "--bind", "127.0.0.1:0", "--nemotron-model-dir"])
        .arg(&bad_nemotron)
        .arg("--data-dir")
        .arg(root.join("data-nemotron"))
        .output()
        .await?;
    assert!(!nemotron_out.status.success());
    let nemotron_err = String::from_utf8_lossy(&nemotron_out.stderr);
    assert!(
        nemotron_err.contains("invalid checkpoint for 'nemotron'")
            && nemotron_err.contains("num_hidden_layers"),
        "unexpected nemotron stderr: {nemotron_err}"
    );

    let bad_gemma = root.join("explicit-bad-gemma4");
    write_checkpoint_fixture(&bad_gemma, "{corrupt-json", true, true).await?;
    let gemma_out = Command::new(env!("CARGO_BIN_EXE_tensa"))
        .env_clear()
        .env("HOME", root)
        .env("HF_HOME", root.join("empty_hf"))
        .env("LOCAL_AI_ENDPOINTS_DIR", root)
        .args(["serve", "--bind", "127.0.0.1:0", "--gemma4-model-dir"])
        .arg(&bad_gemma)
        .arg("--data-dir")
        .arg(root.join("data-gemma"))
        .output()
        .await?;
    assert!(!gemma_out.status.success());
    let gemma_err = String::from_utf8_lossy(&gemma_out.stderr);
    assert!(
        gemma_err.contains("invalid checkpoint for 'gemma4'"),
        "unexpected gemma4 stderr: {gemma_err}"
    );
    Ok(())
}
