//! HTTP client talking to a running `tensa serve` daemon for `ps`, `models`, `load`, `unload`,
//! and `jobs` subcommands.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tensa_runtime::{JobRecord, ModelSnapshot, RuntimeStatus};

/// Request payload sent to `POST /v1/rerank` (`clade:DES-604`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankCliRequest {
    /// Optional model ID override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Query text to score documents against.
    pub query: String,
    /// Candidate documents to score.
    pub documents: Vec<String>,
    /// Optional top-N result limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_n: Option<usize>,
    /// Whether to echo matched document text in results.
    pub return_documents: bool,
    /// Optional custom rerank task instruction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruction: Option<String>,
}

/// Echoed document object inside [`RerankCliResultItem`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankCliReturnedDocument {
    /// Matched UTF-8 document text.
    pub text: String,
}

/// One ranked result entry returned by `POST /v1/rerank`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankCliResultItem {
    /// Zero-based index in the submitted `documents` slice.
    pub index: usize,
    /// Relevance score in `[0.0, 1.0]`.
    pub relevance_score: f32,
    /// Echoed document text when `return_documents = true`.
    #[serde(default)]
    pub document: Option<RerankCliReturnedDocument>,
}

/// Token usage summary returned by `POST /v1/rerank`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankCliUsage {
    /// Total input tokens scored across all candidate pairs.
    pub total_tokens: usize,
}

/// Response returned by `POST /v1/rerank`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankCliResponse {
    /// Request identifier.
    pub id: String,
    /// Model ID that scored the request.
    pub model: String,
    /// Ranked document results (highest relevance first).
    pub results: Vec<RerankCliResultItem>,
    /// Token accounting.
    #[serde(default)]
    pub usage: RerankCliUsage,
}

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

    /// Calls `POST /v1/rerank` to score and rank candidate documents against a query.
    ///
    /// # Errors
    ///
    /// Returns an error if the daemon is unreachable, returns a non-success HTTP status, or
    /// produces invalid JSON.
    pub async fn rerank(
        &self,
        req: &RerankCliRequest,
        keep_alive: Option<&str>,
    ) -> Result<RerankCliResponse> {
        let url = format!("{}/v1/rerank", self.base_url);
        let mut builder = self.http.post(&url).json(req);
        if let Some(ka) = keep_alive {
            builder = builder.header("x-tensa-keep-alive", ka);
        }
        let resp = builder
            .send()
            .await
            .with_context(|| format!("failed to connect to tensa daemon at {}", self.base_url))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("rerank request failed (HTTP {status}): {body}");
        }
        resp.json().await.context("invalid rerank JSON response")
    }
}

fn ensure_ok(resp: &reqwest::Response) -> Result<()> {
    if !resp.status().is_success() {
        bail!("tensa daemon returned HTTP {}", resp.status());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_serialize_rerank_request_and_deserialize_response() {
        let req = RerankCliRequest {
            model: Some("qwen3-reranker".to_owned()),
            query: "rust metal gpu".to_owned(),
            documents: vec!["python cpu".to_owned(), "rust metal kernels".to_owned()],
            top_n: Some(1),
            return_documents: true,
            instruction: None,
        };
        let val = serde_json::to_value(&req).expect("serialize request");
        assert_eq!(val["model"], "qwen3-reranker");
        assert_eq!(val["query"], "rust metal gpu");
        assert_eq!(val["top_n"], 1);
        assert_eq!(val["return_documents"], true);
        assert!(val.get("instruction").is_none());

        let resp_json = serde_json::json!({
            "id": "rerank-1",
            "model": "qwen3-reranker",
            "results": [
                {
                    "index": 1,
                    "relevance_score": 0.94,
                    "document": { "text": "rust metal kernels" }
                }
            ],
            "usage": { "total_tokens": 42 }
        });
        let parsed: RerankCliResponse =
            serde_json::from_value(resp_json).expect("deserialize response");
        assert_eq!(parsed.model, "qwen3-reranker");
        assert_eq!(parsed.results.len(), 1);
        assert_eq!(parsed.results[0].index, 1);
        assert!((parsed.results[0].relevance_score - 0.94).abs() < 1e-5);
        assert_eq!(
            parsed.results[0].document.as_ref().map(|d| d.text.as_str()),
            Some("rust metal kernels")
        );
        assert_eq!(parsed.usage.total_tokens, 42);
    }

    #[tokio::test]
    async fn test_should_call_post_v1_rerank_over_http() {
        use axum::{Json, Router, routing::post};

        let app = Router::new().route(
            "/v1/rerank",
            post(|Json(body): Json<RerankCliRequest>| async move {
                Json(RerankCliResponse {
                    id: "rerank-test".to_owned(),
                    model: body.model.unwrap_or_else(|| "qwen3-reranker".to_owned()),
                    results: vec![RerankCliResultItem {
                        index: 1,
                        relevance_score: 0.99,
                        document: body.return_documents.then(|| RerankCliReturnedDocument {
                            text: body.documents[1].clone(),
                        }),
                    }],
                    usage: RerankCliUsage { total_tokens: 16 },
                })
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = TensaClient::new_with_uds(&format!("http://{addr}"), None).expect("client");
        let resp = client
            .rerank(
                &RerankCliRequest {
                    model: Some("qwen3-reranker".to_owned()),
                    query: "async rust".to_owned(),
                    documents: vec!["unrelated".to_owned(), "tokio async rust".to_owned()],
                    top_n: Some(1),
                    return_documents: true,
                    instruction: None,
                },
                Some("60s"),
            )
            .await
            .expect("rerank call");
        assert_eq!(resp.id, "rerank-test");
        assert_eq!(resp.results[0].index, 1);
        assert_eq!(
            resp.results[0].document.as_ref().map(|d| d.text.as_str()),
            Some("tokio async rust")
        );
        server.abort();
    }
}
