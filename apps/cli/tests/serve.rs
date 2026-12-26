//! Daemon contract using a private cache and an on-demand ASR slot without weights.
#![forbid(unsafe_code)]
#![cfg(all(target_os = "macos", feature = "asr"))]

use std::time::Duration;

use anyhow::{Context, Result};
use serde_json::{Value, json};
use tensa::{Backend as _, BackendError, DefaultBackend};
use tokio::{
    fs,
    process::Command,
    time::{sleep, timeout},
};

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
