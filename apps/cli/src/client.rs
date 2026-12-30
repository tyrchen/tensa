//! HTTP client talking to a running `tensa serve` daemon for `ps`, `models`, `load`, `unload`,
//! and `jobs` subcommands.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::Value;
use tensa_runtime::{JobRecord, ModelSnapshot, RuntimeStatus};

/// Lightweight client targeting a local or remote `tensa` server (supports direct Unix Domain
/// Socket transport to bypass local proxy env vars and TCP port conflicts).
#[derive(Debug, Clone)]
pub struct TensaClient {
    base_url: String,
    http: reqwest::Client,
}

impl TensaClient {
    /// Creates a client targeting `uds_path` directly when present (falling back to `base_url`).
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP client fails to initialize.
    pub fn new_with_uds(base_url: &str, uds_path: Option<&Path>) -> Result<Self> {
        let mut builder = reqwest::Client::builder().timeout(std::time::Duration::from_secs(600));
        #[cfg(unix)]
        if let Some(sock) = uds_path
            && sock.exists()
        {
            builder = builder.no_proxy().unix_socket(sock);
            let http = builder
                .build()
                .context("failed to initialize UDS HTTP client")?;
            return Ok(Self {
                base_url: "http://localhost".to_owned(),
                http,
            });
        }
        #[cfg(not(unix))]
        let _ = uds_path;
        if base_url.contains("127.0.0.1")
            || base_url.contains("localhost")
            || base_url.contains("[::1]")
        {
            builder = builder.no_proxy();
        }
        let http = builder
            .build()
            .context("failed to initialize HTTP client")?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_owned(),
            http,
        })
    }

    /// Fetches `/v1/runtime/status`.
    ///
    /// # Errors
    ///
    /// Returns an error if the daemon is unreachable or returns a non-success status.
    pub async fn status(&self) -> Result<RuntimeStatus> {
        let url = format!("{}/v1/runtime/status", self.base_url);
        let resp =
            self.http.get(&url).send().await.with_context(|| {
                format!("failed to connect to tensa daemon at {}", self.base_url)
            })?;
        ensure_ok(&resp)?;
        resp.json().await.context("invalid runtime status JSON")
    }

    /// Fetches `/v1/runtime/models`.
    ///
    /// # Errors
    ///
    /// Returns an error if the daemon is unreachable or returns invalid JSON.
    pub async fn models(&self) -> Result<Vec<ModelSnapshot>> {
        let url = format!("{}/v1/runtime/models", self.base_url);
        let resp =
            self.http.get(&url).send().await.with_context(|| {
                format!("failed to connect to tensa daemon at {}", self.base_url)
            })?;
        ensure_ok(&resp)?;
        let val: Value = resp.json().await.context("invalid models response")?;
        let models = serde_json::from_value(val["models"].clone())
            .context("failed to decode model snapshots")?;
        Ok(models)
    }

    /// Calls `POST /v1/runtime/models/load`.
    ///
    /// # Errors
    ///
    /// Returns an error on connection or server error.
    pub async fn load_model(
        &self,
        model_id: &str,
        pin: bool,
        keep_alive_s: Option<u64>,
    ) -> Result<ModelSnapshot> {
        let url = format!("{}/v1/runtime/models/load", self.base_url);
        let resp = self
            .http
            .post(&url)
            .json(&serde_json::json!({
                "modelId": model_id,
                "pin": pin,
                "keepAliveS": keep_alive_s,
            }))
            .send()
            .await
            .with_context(|| format!("failed to connect to tensa daemon at {}", self.base_url))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("tensa daemon returned {status}: {body}");
        }
        resp.json().await.context("invalid load response")
    }

    /// Calls `POST /v1/runtime/models/unload`.
    ///
    /// # Errors
    ///
    /// Returns an error on connection or server error.
    pub async fn unload_model(&self, model_id: Option<&str>, all: bool) -> Result<Value> {
        let url = format!("{}/v1/runtime/models/unload", self.base_url);
        let resp = self
            .http
            .post(&url)
            .json(&serde_json::json!({
                "modelId": model_id,
                "all": all,
            }))
            .send()
            .await
            .with_context(|| format!("failed to connect to tensa daemon at {}", self.base_url))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("tensa daemon returned {status}: {body}");
        }
        resp.json().await.context("invalid unload response")
    }

    /// Lists `/v1/jobs`.
    ///
    /// # Errors
    ///
    /// Returns an error on connection or server error.
    pub async fn jobs(&self) -> Result<Vec<JobRecord>> {
        let url = format!("{}/v1/jobs", self.base_url);
        let resp =
            self.http.get(&url).send().await.with_context(|| {
                format!("failed to connect to tensa daemon at {}", self.base_url)
            })?;
        ensure_ok(&resp)?;
        let val: Value = resp.json().await.context("invalid jobs response")?;
        serde_json::from_value(val["jobs"].clone()).context("failed to decode jobs")
    }

    /// Cancels `POST /v1/jobs/{id}/cancel`.
    ///
    /// # Errors
    ///
    /// Returns an error on connection or server error.
    pub async fn cancel_job(&self, id: &str) -> Result<JobRecord> {
        let url = format!("{}/v1/jobs/{id}/cancel", self.base_url);
        let resp =
            self.http.post(&url).send().await.with_context(|| {
                format!("failed to connect to tensa daemon at {}", self.base_url)
            })?;
        ensure_ok(&resp)?;
        resp.json().await.context("invalid cancel response")
    }
}

fn ensure_ok(resp: &reqwest::Response) -> Result<()> {
    if !resp.status().is_success() {
        bail!("tensa daemon returned HTTP {}", resp.status());
    }
    Ok(())
}
