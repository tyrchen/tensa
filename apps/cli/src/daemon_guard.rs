//! Daemon discovery, duplicate-server prevention, and CLI local-GPU conflict guard
//! (`clade:RFC-169`, `clade:DES-577` Scheme A).
//!
//! Prevents accidental dual-loading of multi-gigabyte checkpoints when a local `tensa serve`
//! daemon is already running:
//! - Detects live `tensa serve` instances via [`EndpointRegistryGuard::default_dir`] and cleans
//!   unreachable stale endpoint records left by `SIGKILL`.
//! - Blocks accidental duplicate `tensa serve` launches unless `--allow-multiple` is passed.
//! - Before direct local GPU commands (`train`, `eval`, `chat --lm-model`, `route`, `run`,
//!   `audio-verify`, `import-train`), checks live OS/GPU memory headroom against running daemons,
//!   reports actionable diagnostics, and optionally evicts idle daemon models via `--evict-daemon`.
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Result, bail};
use futures_util::future::join_all;
use reqwest::Client;
use tensa_core::{
    Backend, CrossProcessMemoryGuard, MemoryPolicy, MemoryPressure, MemoryTelemetry, format_gib,
};
use tensa_runtime::{ModelSnapshot, ModelState, RuntimeStatus};
use tensa_server::registry::{EndpointRecord, EndpointRegistryGuard, discover_endpoints_in};

const PROBE_CONNECT_TIMEOUT: Duration = Duration::from_millis(400);
const PROBE_REQUEST_TIMEOUT: Duration = Duration::from_millis(1200);
const EVICT_POLL_TIMEOUT: Duration = Duration::from_secs(5);
const EVICT_POLL_INTERVAL: Duration = Duration::from_millis(200);

/// Policy flags controlling CLI behavior when a local `tensa serve` daemon is running.
#[derive(Debug, Clone, Copy, Default)]
pub struct DaemonGuardPolicy {
    /// Automatically call `POST /v1/runtime/models/unload {"all": true}` on live daemons to
    /// release idle models when system memory is insufficient (`--evict-daemon`).
    pub evict_daemon: bool,
    /// Unconditionally forbid direct local GPU loads whenever any live `tensa serve` daemon is
    /// running (`--strict-no-local` / `TENSA_FORBID_LOCAL_WITH_DAEMON=1`).
    pub strict_no_local: bool,
}

/// Live telemetry snapshot of a reachable local `tensa serve` daemon.
#[derive(Debug, Clone)]
pub struct LiveDaemonInfo {
    /// Registry record (`pid`, `url`, `uds_path`, `capabilities`).
    pub record: EndpointRecord,
    /// Live `/v1/runtime/status` snapshot.
    pub status: RuntimeStatus,
    /// Live `/v1/runtime/models` catalog.
    pub models: Vec<ModelSnapshot>,
}

impl LiveDaemonInfo {
    /// Resident models with zero active leases that can be safely unloaded on demand.
    #[must_use]
    pub fn idle_resident_models(&self) -> Vec<&ModelSnapshot> {
        self.models
            .iter()
            .filter(|m| m.state == ModelState::Ready && m.active_leases == 0)
            .collect()
    }
}

/// Resolved daemon transport target (preferring UDS when available to bypass TCP port conflicts
/// and local proxy environment variables).
#[derive(Debug, Clone)]
pub struct DaemonTarget {
    /// HTTP base URL (used for TCP transport or as the logical host over UDS).
    pub base_url: String,
    /// Optional reachable Unix Domain Socket path (`~/.tensa/daemon.sock`).
    pub uds_path: Option<PathBuf>,
}

fn build_probe_client(uds_path: Option<&Path>) -> Result<Client> {
    let mut builder = Client::builder()
        .no_proxy()
        .connect_timeout(PROBE_CONNECT_TIMEOUT)
        .timeout(PROBE_REQUEST_TIMEOUT);
    #[cfg(unix)]
    if let Some(sock) = uds_path {
        builder = builder.unix_socket(sock);
    }
    #[cfg(not(unix))]
    let _ = uds_path;
    builder.build().map_err(Into::into)
}

fn daemon_client_and_base(record: &EndpointRecord) -> Result<(Client, String)> {
    #[cfg(unix)]
    if let Some(ref raw_uds) = record.uds_path {
        let p = Path::new(raw_uds);
        if p.exists()
            && let Ok(client) = build_probe_client(Some(p))
        {
            return Ok((client, "http://localhost".to_owned()));
        }
    }
    Ok((
        build_probe_client(None)?,
        record.url.trim_end_matches('/').to_owned(),
    ))
}

/// Concurrently probes all registered `tensa-*.json` endpoints in `endpoints_dir`, pruning stale
/// files whose UDS/HTTP endpoint is unreachable (`clade:RFC-169`).
#[allow(clippy::disallowed_methods)]
pub async fn discover_live_daemons_in(endpoints_dir: &Path) -> Vec<LiveDaemonInfo> {
    let candidates = discover_endpoints_in(endpoints_dir, "tensa");
    if candidates.is_empty() {
        return Vec::new();
    }

    let probes = candidates.into_iter().map(|(path, record)| async move {
        let Ok((client, base)) = daemon_client_and_base(&record) else {
            return None;
        };
        let status_url = format!("{base}/v1/runtime/status");
        let Ok(status_resp) = client.get(&status_url).send().await else {
            // Unreachable daemon (likely SIGKILLed before Drop ran): clean up stale registry entry.
            let _ = std::fs::remove_file(&path);
            return None;
        };
        if !status_resp.status().is_success() {
            return None;
        }
        let Ok(status) = status_resp.json::<RuntimeStatus>().await else {
            return None;
        };

        let models_url = format!("{base}/v1/runtime/models");
        let models = match client.get(&models_url).send().await {
            Ok(resp) if resp.status().is_success() => resp
                .json::<serde_json::Value>()
                .await
                .ok()
                .and_then(|v| {
                    serde_json::from_value::<Vec<ModelSnapshot>>(v["models"].clone()).ok()
                })
                .unwrap_or_default(),
            _ => Vec::new(),
        };

        Some(LiveDaemonInfo {
            record,
            status,
            models,
        })
    });

    join_all(probes).await.into_iter().flatten().collect()
}

/// Discovers live `tensa serve` daemons from the default registry directory.
pub async fn discover_live_daemons() -> Vec<LiveDaemonInfo> {
    discover_live_daemons_in(&EndpointRegistryGuard::default_dir()).await
}

/// Resolves the target daemon transport: when `--url` is left at `default_url`, prefers a live
/// registered daemon's Unix Domain Socket (immune to proxy env vars and port conflicts) or its
/// registered loopback URL.
pub async fn resolve_daemon_target(configured_url: &str, default_url: &str) -> DaemonTarget {
    if configured_url.trim_end_matches('/') != default_url.trim_end_matches('/') {
        return DaemonTarget {
            base_url: configured_url.to_owned(),
            uds_path: None,
        };
    }
    let live = discover_live_daemons().await;
    if let Some(first) = live.first() {
        let uds_path = first
            .record
            .uds_path
            .as_deref()
            .map(PathBuf::from)
            .filter(|p| p.exists());
        return DaemonTarget {
            base_url: first.record.url.clone(),
            uds_path,
        };
    }
    // Check default UDS socket even if registry file is absent.
    let default_uds = EndpointRegistryGuard::default_uds_path();
    if default_uds.exists()
        && let Ok(client) = build_probe_client(Some(&default_uds))
        && let Ok(resp) = client.get("http://localhost/health").send().await
        && resp.status().is_success()
    {
        return DaemonTarget {
            base_url: configured_url.to_owned(),
            uds_path: Some(default_uds),
        };
    }
    DaemonTarget {
        base_url: configured_url.to_owned(),
        uds_path: None,
    }
}

/// Prevents accidentally launching a second `tensa serve` daemon on the same machine unless
/// `allow_multiple` is explicitly enabled (`clade:DES-577` Scheme A).
///
/// # Errors
///
/// Returns an actionable error describing the existing healthy daemon(s).
pub async fn ensure_no_duplicate_serve_in(
    endpoints_dir: &Path,
    allow_multiple: bool,
) -> Result<()> {
    if allow_multiple {
        return Ok(());
    }
    let live = discover_live_daemons_in(endpoints_dir).await;
    let Some(existing) = live.first() else {
        return Ok(());
    };
    let loaded_summary = format_daemon_models(existing);
    bail!(
        "another `tensa serve` daemon is already running (pid={}, url={}, \
         allocated={}).\n{loaded_summary}\nHint:\n  1) Reuse the existing daemon (e.g. `tensa \
         ps`, `tensa chat`, `tensa load <model>`), or\n  2) Stop the existing daemon first, or\n  \
         3) Pass `--allow-multiple` if you intentionally want a second server instance.",
        existing.record.pid,
        existing.record.url,
        format_gib(existing.status.device_allocated_bytes),
    );
}

/// Estimates bytes needed for a local model path (summing `.safetensors` files if `model_hint`
/// resolves to a local file or directory, with quantization scaling and a conservative floor).
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn estimate_local_model_bytes(
    model_hint: Option<&str>,
    quant: Option<&str>,
    floor_bytes: u64,
) -> u64 {
    let Some(raw) = model_hint else {
        return floor_bytes;
    };
    let path = Path::new(raw);
    let raw_bytes = if path.is_file() {
        std::fs::metadata(path).map_or(0, |m| m.len())
    } else if path.is_dir() {
        std::fs::read_dir(path)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                let is_weights = p
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| matches!(ext, "safetensors" | "gguf" | "bin"));
                is_weights
                    .then(|| std::fs::metadata(&p).ok().map(|m| m.len()))
                    .flatten()
            })
            .fold(0_u64, u64::saturating_add)
    } else {
        0
    };

    if raw_bytes == 0 {
        return floor_bytes;
    }

    // Account for runtime quantization compression when loading BF16 checkpoints as Q8/Q4.
    let scaled = match quant.map(|q| q.trim().to_ascii_lowercase()).as_deref() {
        Some("q4" | "4" | "int4" | "nvfp4" | "mxfp4") => raw_bytes.saturating_mul(35) / 100,
        Some("q8" | "8" | "int8" | "fp8") => raw_bytes.saturating_mul(60) / 100,
        _ => raw_bytes,
    };
    // Add 15% headroom for KV cache / scratch / activations.
    let with_headroom = scaled.saturating_add(scaled / 7);
    with_headroom.max(floor_bytes)
}

/// Checks live OS/GPU memory and running `tensa serve` daemons before any direct local GPU CLI
/// command (`train`, `eval`, `chat --lm-model`, `route`, `audio-verify`, `run`, `import-train`).
///
/// # Errors
///
/// Returns an actionable error when strict mode forbids local loads alongside a daemon, or when
/// live safe available memory / pressure cannot satisfy `estimated_needed_bytes`.
pub async fn guard_local_gpu_load(
    operation: &str,
    estimated_needed_bytes: u64,
    policy: DaemonGuardPolicy,
) -> Result<()> {
    let telemetry = sample_default_backend_telemetry();
    guard_local_gpu_load_with(
        operation,
        estimated_needed_bytes,
        policy,
        &EndpointRegistryGuard::default_dir(),
        || telemetry,
    )
    .await
}

/// Testable core of [`guard_local_gpu_load`] accepting an explicit registry directory and
/// telemetry sampler.
///
/// # Errors
///
/// Returns an actionable error if local execution is disallowed or unsafe for current memory.
pub async fn guard_local_gpu_load_with<F>(
    operation: &str,
    estimated_needed_bytes: u64,
    policy: DaemonGuardPolicy,
    endpoints_dir: &Path,
    mut sample_telemetry: F,
) -> Result<()>
where
    F: FnMut() -> Option<MemoryTelemetry>,
{
    if !MemoryPolicy::is_enabled() && !policy.strict_no_local {
        return Ok(());
    }

    let live_daemons = discover_live_daemons_in(endpoints_dir).await;

    // Rule 1: Explicit strict mode forbids any local GPU load while `tensa serve` is running.
    if policy.strict_no_local
        && let Some(daemon) = live_daemons.first()
    {
        let summary = format_daemon_models(daemon);
        bail!(
            "local GPU load for `{operation}` refused (`--strict-no-local` / \
             `TENSA_FORBID_LOCAL_WITH_DAEMON=1`): a local `tensa serve` daemon is running \
             (pid={}, url={}, allocated={}).\n{summary}\nHint: route requests through the running \
             `tensa serve` daemon, or stop it before running local GPU commands.",
            daemon.record.pid,
            daemon.record.url,
            format_gib(daemon.status.device_allocated_bytes),
        );
    }

    let Some(mut telemetry) = sample_telemetry() else {
        return Ok(());
    };
    let mem_policy = MemoryPolicy::default();
    let peer_reserved = CrossProcessMemoryGuard::default()
        .inspect_peers()
        .total_peer_reserved_bytes;
    let mut safe_avail = mem_policy.safe_available_bytes(&telemetry, peer_reserved);

    // Rule 2: Memory is sufficient and OS pressure is normal -> allow cleanly.
    if telemetry.pressure < MemoryPressure::Warning && estimated_needed_bytes <= safe_avail {
        if let Some(daemon) = live_daemons.first() {
            tracing::info!(
                operation,
                daemon_pid = daemon.record.pid,
                daemon_url = %daemon.record.url,
                safe_available_gib = (safe_avail as f64) / 1_073_741_824.0,
                "proceeding with local GPU load alongside running tensa serve (memory sufficient)"
            );
        }
        return Ok(());
    }

    // Rule 3: Insufficient memory — check whether live daemons hold idle models we can evict.
    let evictable_daemons: Vec<&LiveDaemonInfo> = live_daemons
        .iter()
        .filter(|d| !d.idle_resident_models().is_empty())
        .collect();

    if policy.evict_daemon && !evictable_daemons.is_empty() {
        for daemon in &evictable_daemons {
            if let Ok((client, base)) = daemon_client_and_base(&daemon.record) {
                let unload_url = format!("{base}/v1/runtime/models/unload");
                tracing::info!(
                    operation,
                    daemon_pid = daemon.record.pid,
                    daemon_url = %daemon.record.url,
                    "evicting idle models on running tensa serve (--evict-daemon)"
                );
                let _ = client
                    .post(&unload_url)
                    .json(&serde_json::json!({ "all": true }))
                    .send()
                    .await;
            }
        }

        // Poll OS memory telemetry briefly while macOS / Metal reclaims released pages.
        let deadline = Instant::now() + EVICT_POLL_TIMEOUT;
        while Instant::now() < deadline {
            if let Some(updated) = sample_telemetry() {
                telemetry = updated;
                let updated_peers = CrossProcessMemoryGuard::default()
                    .inspect_peers()
                    .total_peer_reserved_bytes;
                safe_avail = mem_policy.safe_available_bytes(&telemetry, updated_peers);
                if telemetry.pressure < MemoryPressure::Warning
                    && estimated_needed_bytes <= safe_avail
                {
                    return Ok(());
                }
            }
            tokio::time::sleep(EVICT_POLL_INTERVAL).await;
        }
    }

    // Rule 4: Still insufficient -> fail gracefully with rich, actionable diagnostics.
    let mut msg = format!(
        "insufficient memory to start local GPU `{operation}`: need ~{}, safe available {} (total \
         {}, wired {}/{}, pressure={}).",
        format_gib(estimated_needed_bytes),
        format_gib(safe_avail),
        format_gib(telemetry.total_bytes),
        format_gib(telemetry.wired_bytes),
        format_gib(telemetry.wired_limit_bytes),
        telemetry.pressure,
    );

    if !live_daemons.is_empty() {
        msg.push_str("\nDetected running local `tensa serve` daemon(s):");
        for daemon in &live_daemons {
            msg.push_str(&format!(
                "\n  * pid={} url={} (device allocated: {})\n{}",
                daemon.record.pid,
                daemon.record.url,
                format_gib(daemon.status.device_allocated_bytes),
                format_daemon_models(daemon),
            ));
        }
        if !evictable_daemons.is_empty() {
            msg.push_str(
                "\nHint:\n  1) Route inference through the running `tensa serve` daemon instead \
                 of loading locally, or\n  2) Unload idle daemon models first: `tensa unload \
                 --all`, or\n  3) Re-run with `--evict-daemon` (or `TENSA_EVICT_DAEMON=1`) to \
                 unload idle daemon models automatically.",
            );
        } else {
            msg.push_str(
                "\nHint: the running daemon has active requests or no evictable idle models; wait \
                 for active requests to finish, stop the daemon, or use lower quantization \
                 (`--quant q4`).",
            );
        }
    } else {
        msg.push_str(
            "\nHint: close memory-heavy applications, use lower quantization (`--quant q4`), or \
             enable `--ple-disk` before retrying.",
        );
    }

    bail!("{msg}");
}

fn format_daemon_models(daemon: &LiveDaemonInfo) -> String {
    let resident: Vec<&ModelSnapshot> = daemon
        .models
        .iter()
        .filter(|m| m.state != ModelState::Unloaded)
        .collect();
    if resident.is_empty() {
        return "    (no models currently resident)".to_owned();
    }
    resident
        .iter()
        .map(|m| {
            let idle = m
                .idle_seconds
                .map_or_else(|| "active".to_owned(), |s| format!("idle {s}s"));
            let pin = if m.pinned { ", pinned" } else { "" };
            format!(
                "    - {} ({}, {:?}, leases={}, {}{})",
                m.descriptor.id,
                format_gib(m.allocated_bytes),
                m.state,
                m.active_leases,
                idle,
                pin
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn sample_default_backend_telemetry() -> Option<MemoryTelemetry> {
    tensa::DefaultBackend::open()
        .ok()
        .and_then(|dev| dev.memory_telemetry())
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::disallowed_methods)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use axum::{
        Json, Router,
        routing::{get, post},
    };
    use tokio::net::TcpListener;

    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    async fn spawn_mock_daemon(
        dir: &Path,
        evicted_flag: Arc<AtomicBool>,
        active_leases: usize,
    ) -> (EndpointRegistryGuard, tokio::task::JoinHandle<()>) {
        let flag_status = Arc::clone(&evicted_flag);
        let flag_models = Arc::clone(&evicted_flag);
        let flag_unload = Arc::clone(&evicted_flag);

        let app = Router::new()
            .route(
                "/v1/runtime/status",
                get(move || {
                    let evicted = flag_status.load(Ordering::SeqCst);
                    async move {
                        Json(RuntimeStatus {
                            device_name: "Mock Apple M5 Pro".to_owned(),
                            backend: "metal".to_owned(),
                            metal_tier: Some("metal4".to_owned()),
                            recommended_max_working_set_bytes: 48 * GIB,
                            memory_budget_bytes: 37 * GIB,
                            device_allocated_bytes: if evicted { 0 } else { 33 * GIB },
                            tracked_model_bytes: if evicted { 0 } else { 33 * GIB },
                            loaded_models: usize::from(!evicted),
                            registered_models: 1,
                            system_available_bytes: None,
                            system_wired_bytes: None,
                            memory_pressure: Some("normal".to_owned()),
                            effective_budget_bytes: None,
                        })
                    }
                }),
            )
            .route(
                "/v1/runtime/models",
                get(move || {
                    let evicted = flag_models.load(Ordering::SeqCst);
                    async move {
                        let models = if evicted {
                            Vec::new()
                        } else {
                            vec![serde_json::json!({
                                "descriptor": {
                                    "id": "qwen4-35b-a3b",
                                    "displayName": "Qwen4 35B",
                                    "family": "qwen4",
                                    "capabilities": ["chat"],
                                    "estimatedBytes": 33 * GIB
                                },
                                "state": "ready",
                                "allocatedBytes": 33 * GIB,
                                "activeLeases": active_leases,
                                "pinned": false,
                                "idleSeconds": 120,
                                "loadCount": 1
                            })]
                        };
                        Json(serde_json::json!({ "models": models }))
                    }
                }),
            )
            .route(
                "/v1/runtime/models/unload",
                post(move || {
                    let flag = Arc::clone(&flag_unload);
                    async move {
                        flag.store(true, Ordering::SeqCst);
                        Json(serde_json::json!({ "unloaded": 1 }))
                    }
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Write registry record with a distinct synthetic PID so discover_endpoints_in does not
        // skip it as `my_pid`.
        let record = EndpointRecord {
            schema_version: 1,
            service: "tensa".to_owned(),
            pid: std::process::id().wrapping_add(100_000),
            url: format!("http://{addr}"),
            model: "qwen4-35b-a3b".to_owned(),
            variant: "native".to_owned(),
            capabilities: vec!["chat".to_owned()],
            managed_by: "test".to_owned(),
            started_at_unix_s: 1_700_000_000,
            uds_path: None,
        };
        let path = dir.join(format!("tensa-{}.json", record.pid));
        std::fs::write(&path, serde_json::to_vec(&record).expect("json")).expect("write");
        // Dummy guard just for return type; clean up in test via tempdir.
        let guard = EndpointRegistryGuard::register_in(
            dir,
            "tensa-self-noop",
            addr,
            "noop",
            "test",
            vec![],
        )
        .await
        .expect("guard");
        (guard, task)
    }

    #[tokio::test]
    async fn test_duplicate_serve_blocked_and_stale_endpoints_pruned() {
        let tmp = tempfile::tempdir().expect("tempdir");
        // Plant an unreachable stale record.
        let stale = EndpointRecord {
            schema_version: 1,
            service: "tensa".to_owned(),
            pid: 999_123,
            url: "http://127.0.0.1:1".to_owned(),
            model: "stale".to_owned(),
            variant: "native".to_owned(),
            capabilities: vec![],
            managed_by: "test".to_owned(),
            started_at_unix_s: 1,
            uds_path: None,
        };
        let stale_path = tmp.path().join("tensa-999123.json");
        std::fs::write(&stale_path, serde_json::to_vec(&stale).expect("json")).expect("write");

        // Stale record must be pruned and not block `tensa serve`.
        ensure_no_duplicate_serve_in(tmp.path(), false)
            .await
            .expect("stale daemon must not block startup");
        assert!(!stale_path.exists(), "stale endpoint file should be pruned");

        // Now spawn a real healthy mock daemon.
        let evicted = Arc::new(AtomicBool::new(false));
        let (_g, task) = spawn_mock_daemon(tmp.path(), evicted, 0).await;

        let err = ensure_no_duplicate_serve_in(tmp.path(), false)
            .await
            .expect_err("live daemon must block duplicate tensa serve");
        assert!(err.to_string().contains("already running"));
        assert!(err.to_string().contains("qwen4-35b-a3b"));

        // `--allow-multiple` overrides the duplicate guard.
        ensure_no_duplicate_serve_in(tmp.path(), true)
            .await
            .expect("--allow-multiple should succeed");
        task.abort();
    }

    #[tokio::test]
    async fn test_local_guard_blocks_with_hint_and_evict_daemon_recovers() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let evicted = Arc::new(AtomicBool::new(false));
        let (_g, task) = spawn_mock_daemon(tmp.path(), Arc::clone(&evicted), 0).await;

        let make_tel = |ev: &AtomicBool| {
            let avail_gib = if ev.load(Ordering::SeqCst) { 42 } else { 14 };
            Some(MemoryTelemetry {
                total_bytes: 64 * GIB,
                available_bytes: avail_gib * GIB,
                wired_bytes: if ev.load(Ordering::SeqCst) {
                    6 * GIB
                } else {
                    39 * GIB
                },
                wired_limit_bytes: 48 * GIB,
                device_allocated_bytes: 0,
                recommended_working_set_bytes: 48 * GIB,
                pressure: MemoryPressure::Normal,
                unified_memory: true,
            })
        };

        // 1. Default policy: fails gracefully with daemon diagnostic and --evict-daemon hint.
        let err = guard_local_gpu_load_with(
            "train sft",
            20 * GIB,
            DaemonGuardPolicy::default(),
            tmp.path(),
            || make_tel(&evicted),
        )
        .await
        .expect_err("must refuse when safe available < 20 GiB");
        let msg = err.to_string();
        assert!(msg.contains("qwen4-35b-a3b"), "msg={msg}");
        assert!(msg.contains("--evict-daemon"), "msg={msg}");

        // 2. Strict mode refuses even a tiny 1 GiB local load while daemon is running.
        let strict_err = guard_local_gpu_load_with(
            "eval",
            GIB,
            DaemonGuardPolicy {
                evict_daemon: false,
                strict_no_local: true,
            },
            tmp.path(),
            || make_tel(&evicted),
        )
        .await
        .expect_err("strict mode must refuse local load");
        assert!(strict_err.to_string().contains("--strict-no-local"));

        // 3. `--evict-daemon` triggers POST /v1/runtime/models/unload and succeeds once memory
        //    recovers.
        guard_local_gpu_load_with(
            "train sft",
            20 * GIB,
            DaemonGuardPolicy {
                evict_daemon: true,
                strict_no_local: false,
            },
            tmp.path(),
            || make_tel(&evicted),
        )
        .await
        .expect("--evict-daemon should unload idle daemon models and allow local load");
        assert!(evicted.load(Ordering::SeqCst));

        task.abort();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_uds_transport_discovery_and_concurrent_stale_pruning() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // Plant 16 stale unreachable endpoint files to verify concurrent pruning.
        for i in 0..16_u32 {
            let pid = 800_000 + i;
            let stale = EndpointRecord {
                schema_version: 1,
                service: "tensa".to_owned(),
                pid,
                url: "http://127.0.0.1:1".to_owned(),
                model: "stale".to_owned(),
                variant: "native".to_owned(),
                capabilities: vec![],
                managed_by: "test".to_owned(),
                started_at_unix_s: u64::from(i),
                uds_path: None,
            };
            std::fs::write(
                tmp.path().join(format!("tensa-{pid}.json")),
                serde_json::to_vec(&stale).expect("json"),
            )
            .expect("write");
        }

        // Serve a mock daemon strictly over a Unix Domain Socket (with an unreachable TCP URL!).
        let sock_path = tmp.path().join("daemon.sock");
        let uds_listener = tokio::net::UnixListener::bind(&sock_path).expect("bind uds");
        let app = Router::new()
            .route(
                "/v1/runtime/status",
                get(|| async {
                    Json(RuntimeStatus {
                        device_name: "UDS Mock Metal".to_owned(),
                        backend: "metal".to_owned(),
                        metal_tier: Some("metal4".to_owned()),
                        recommended_max_working_set_bytes: 48 * GIB,
                        memory_budget_bytes: 37 * GIB,
                        device_allocated_bytes: 0,
                        tracked_model_bytes: 0,
                        loaded_models: 0,
                        registered_models: 0,
                        system_available_bytes: None,
                        system_wired_bytes: None,
                        memory_pressure: Some("normal".to_owned()),
                        effective_budget_bytes: None,
                    })
                }),
            )
            .route(
                "/v1/runtime/models",
                get(|| async { Json(serde_json::json!({ "models": [] })) }),
            );
        let task = tokio::spawn(async move {
            let _ = axum::serve(uds_listener, app).await;
        });

        let uds_pid = std::process::id().wrapping_add(200_000);
        let uds_rec = EndpointRecord {
            schema_version: 1,
            service: "tensa".to_owned(),
            pid: uds_pid,
            url: "http://127.0.0.1:1".to_owned(),
            model: "uds-only".to_owned(),
            variant: "native".to_owned(),
            capabilities: vec!["chat".to_owned()],
            managed_by: "test".to_owned(),
            started_at_unix_s: 1_800_000_000,
            uds_path: Some(sock_path.display().to_string()),
        };
        std::fs::write(
            tmp.path().join(format!("tensa-{uds_pid}.json")),
            serde_json::to_vec(&uds_rec).expect("json"),
        )
        .expect("write uds rec");

        let live = discover_live_daemons_in(tmp.path()).await;
        assert_eq!(live.len(), 1, "only UDS daemon should be discovered");
        assert_eq!(live[0].status.device_name, "UDS Mock Metal");
        for i in 0..16_u32 {
            assert!(
                !tmp.path()
                    .join(format!("tensa-{}.json", 800_000 + i))
                    .exists(),
                "stale endpoint {i} must be pruned concurrently"
            );
        }

        // Verify `TensaClient::new_with_uds` talks directly to the UDS daemon.
        let client =
            crate::client::TensaClient::new_with_uds("http://127.0.0.1:1", Some(&sock_path))
                .expect("uds client");
        let st = client.status().await.expect("status over uds");
        assert_eq!(st.device_name, "UDS Mock Metal");

        task.abort();
    }
}
