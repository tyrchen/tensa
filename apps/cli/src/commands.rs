//! Command handlers for `tensa run`, `hardware`, `pull`, `serve`, `ps`, `models`, `load`,
//! `unload`, `jobs`, and `rerank`, plus local browser launch helpers.
#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    net::SocketAddr,
    path::PathBuf,
    time::Duration,
};

use anyhow::{Context, Result};
use tensa_core::Backend;
use tensa_server::host::{RuntimeConfig, TensaHost};

use crate::{
    GIB, VERSION,
    cli_args::RerankArgs,
    client::{self, TensaClient},
    daemon_guard::{DaemonTarget, ensure_no_duplicate_serve_in},
    hub::{self, HubOptions, resolve_or_download_model},
    plugins,
    serve_args::ServeArgs,
};

pub(crate) fn browser_url_for_bind(bind: SocketAddr) -> String {
    match bind {
        SocketAddr::V4(v4) => {
            let host = if v4.ip().is_unspecified() {
                "127.0.0.1".to_owned()
            } else {
                v4.ip().to_string()
            };
            format!("http://{host}:{}", v4.port())
        }
        SocketAddr::V6(v6) => {
            let host = if v6.ip().is_unspecified() {
                "::1".to_owned()
            } else {
                v6.ip().to_string()
            };
            format!("http://[{host}]:{}", v6.port())
        }
    }
}

pub(crate) fn spawn_open_browser_when_ready(bind: SocketAddr) -> tokio::task::JoinHandle<()> {
    let base_url = browser_url_for_bind(bind);
    let health_url = format!("{base_url}/health");
    tokio::spawn(async move {
        let Ok(client) = reqwest::Client::builder()
            .timeout(Duration::from_millis(500))
            .build()
        else {
            return;
        };
        for _ in 0..100 {
            if let Ok(resp) = client.get(&health_url).send().await
                && resp.status().is_success()
            {
                if let Err(err) = open_in_browser(&base_url) {
                    tracing::warn!(url = %base_url, error = %err, "failed to launch browser for Tensa Studio");
                } else {
                    tracing::info!(url = %base_url, "opened Tensa Studio in default browser");
                }
                return;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        tracing::warn!(url = %base_url, "timed out waiting for server health check before opening browser");
    })
}

pub(crate) fn open_in_browser(url: &str) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = tokio::process::Command::new("open");
        c.arg(url);
        c
    };
    #[cfg(target_os = "linux")]
    let mut cmd = {
        let mut c = tokio::process::Command::new("xdg-open");
        c.arg(url);
        c
    };
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = tokio::process::Command::new("cmd");
        c.args(["/C", "start", "", url]);
        c
    };
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn cmd_run_script(
    script: Option<PathBuf>,
    code: Option<String>,
    device: &str,
    allow_dirs: Vec<PathBuf>,
    read_dirs: Vec<PathBuf>,
    max_heap_mb: usize,
    max_vram_mb: usize,
    timeout_ms: u64,
    audit_sync: bool,
    emit_stubs: Option<PathBuf>,
    stats: bool,
    script_args: Vec<String>,
) -> Result<()> {
    if let Some(stub_path) = emit_stubs {
        if script.is_some() || code.is_some() {
            anyhow::bail!("`--emit-stubs` cannot be combined with a script path or `-c/--code`");
        }
        if let Some(parent) = stub_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::write(&stub_path, tensa_script::tensa_pyi_stub()).await?;
        let mut out = io::stdout().lock();
        writeln!(out, "Wrote tensa.pyi type stubs to {}", stub_path.display())?;
        return Ok(());
    }

    let parsed_device: tensa_script::ScriptDevice =
        device.parse().map_err(|e: String| anyhow::anyhow!("{e}"))?;
    let max_heap_bytes = max_heap_mb.saturating_mul(1024 * 1024);
    let max_vram_bytes = max_vram_mb.saturating_mul(1024 * 1024);
    let mut argv = Vec::with_capacity(script_args.len() + 1);
    if let Some(ref p) = script {
        argv.push(p.display().to_string());
    } else {
        argv.push("<inline>".to_owned());
    }
    argv.extend(script_args);

    let cfg = tensa_script::ScriptConfig {
        device: parsed_device,
        max_heap_bytes,
        max_vram_bytes,
        timeout_ms,
        stream_stdout: true,
        audit_sync,
        allowed_dirs: allow_dirs,
        read_only_dirs: read_dirs,
        import_only_dirs: Vec::new(),
        argv,
    };

    tensa_script::clear_interrupt();
    let ctrl_c_task = tokio::spawn(async {
        if tokio::signal::ctrl_c().await.is_ok() {
            tensa_script::request_interrupt();
            {
                let mut err = io::stderr().lock();
                let _ = writeln!(
                    err,
                    "[tensa run] Ctrl-C received: requesting cooperative KeyboardInterrupt (press \
                     Ctrl-C again to force exit)"
                );
            }
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(130);
            }
        }
    });

    let run_res = tokio::task::spawn_blocking(move || match (script, code) {
        (Some(_), Some(_)) => {
            anyhow::bail!("specify either a script path or `-c/--code`, not both");
        }
        (None, None) => {
            anyhow::bail!("provide a `.py` script path, `-c/--code '<python>'`, or `--emit-stubs`");
        }
        (Some(path), None) => Ok(tensa_script::run_file(&path, cfg)?),
        (None, Some(src)) => Ok(tensa_script::run_script(&src, "<inline>", cfg)?),
    })
    .await;
    ctrl_c_task.abort();
    tensa_script::clear_interrupt();
    let report = run_res.context("script execution task panicked")??;

    if stats {
        use std::io::Write as _;
        let mut err = std::io::stderr().lock();
        let _ = writeln!(
            err,
            "[tensa run] device={} elapsed={:.2}ms live_bytes={} peak_live_bytes={} cache_hits={} \
             cache_misses={}",
            report.device,
            report.elapsed.as_secs_f64() * 1000.0,
            report.allocator_stats.live_bytes,
            report.allocator_stats.peak_live_bytes,
            report.allocator_stats.cache_hits,
            report.allocator_stats.cache_misses,
        );
    }
    Ok(())
}

pub(crate) fn cmd_hardware() -> Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "tensa hardware (v{VERSION})\n")?;
    let dev = tensa::DefaultBackend::open().context("failed to open default GPU backend")?;
    let caps = dev.caps();
    let max_ws = dev.recommended_max_working_set_bytes();
    let budget = max_ws.saturating_mul(78).saturating_div(100);
    writeln!(out, "  Backend       : {}", tensa::DefaultBackend::NAME)?;
    writeln!(out, "  Device        : {}", dev.device_name())?;
    if let Some(tier) = caps.metal_tier {
        writeln!(out, "  Metal tier    : {}", tier.as_str())?;
    }
    if let Some((maj, min)) = caps.compute_capability {
        writeln!(
            out,
            "  CUDA SM       : {maj}.{min} ({} SMs)",
            caps.compute_units
        )?;
    }
    writeln!(
        out,
        "  Features      : native_bf16={} matrix_units={} wide_gpu={}",
        caps.has_native_bf16, caps.has_matrix_units, caps.is_wide_gpu
    )?;
    writeln!(
        out,
        "  Working set   : {:.1} GiB (default 78% budget: {:.1} GiB)",
        max_ws as f64 / GIB as f64,
        budget as f64 / GIB as f64
    )?;
    writeln!(
        out,
        "  Allocated now : {:.2} MiB",
        dev.current_allocated_bytes() as f64 / (1024.0 * 1024.0)
    )?;
    if let Some(tel) = dev.memory_telemetry() {
        let policy = tensa_core::MemoryPolicy::default();
        let peers = tensa_core::CrossProcessMemoryGuard::default().inspect_peers();
        let safe_avail = policy.safe_available_bytes(&tel, peers.total_peer_reserved_bytes);
        writeln!(
            out,
            "  System memory : {:.2} GiB total, {:.2} GiB available, {:.2} GiB safe (pressure={})",
            tel.total_bytes as f64 / GIB as f64,
            tel.available_bytes as f64 / GIB as f64,
            safe_avail as f64 / GIB as f64,
            tel.pressure,
        )?;
        if tel.unified_memory && tel.wired_limit_bytes > 0 {
            writeln!(
                out,
                "  Wired memory  : {:.2} / {:.2} GiB (headroom: {:.2} GiB)",
                tel.wired_bytes as f64 / GIB as f64,
                tel.wired_limit_bytes as f64 / GIB as f64,
                policy.wired_headroom_bytes(&tel) as f64 / GIB as f64,
            )?;
        }
    }
    writeln!(
        out,
        "  Studio UI     : embedded={}",
        tensa_studio::embedded_router().is_some()
    )?;
    Ok(())
}

pub(crate) async fn cmd_pull(
    model: &str,
    list: bool,
    hf_endpoint: Option<String>,
    update: bool,
) -> Result<()> {
    if list {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "{:<14} {:<10} {:<42} DESCRIPTION",
            "PRESET", "SIZE", "REPO"
        )?;
        for preset in hub::MODEL_PRESETS {
            writeln!(
                out,
                "{:<14} {:<10} {:<42} {}",
                preset.name, preset.approx_size, preset.repo_id, preset.description
            )?;
        }
        return Ok(());
    }
    let mut hub_opts = HubOptions::from_env(hf_endpoint, false);
    hub_opts.check_updates = update;
    let resolved = resolve_or_download_model(model, None, None, &hub_opts).await?;
    let mut out = io::stdout().lock();
    let source_kind = if resolved.from_cache {
        "cached"
    } else {
        "downloaded"
    };
    writeln!(
        out,
        "Model ready ({}, {source_kind}):",
        resolved.source_label
    )?;
    writeln!(out, "  model_dir : {}", resolved.model_dir.display())?;
    if let Some(ref tok) = resolved.tokenizer_path {
        writeln!(out, "  tokenizer : {}", tok.display())?;
    }
    if let Some(ref tmpl) = resolved.chat_template_path {
        writeln!(out, "  template  : {}", tmpl.display())?;
    }
    Ok(())
}

pub(crate) async fn cmd_serve(args: ServeArgs) -> Result<()> {
    ensure_no_duplicate_serve_in(
        &tensa_server::registry::EndpointRegistryGuard::default_dir(),
        args.allow_multiple,
    )
    .await?;
    let bind_addr = args.resolved_bind();
    let uds_path = if args.no_uds {
        None
    } else {
        args.uds
            .clone()
            .or_else(|| Some(tensa_server::registry::EndpointRegistryGuard::default_uds_path()))
    };
    let models = plugins::resolve_serve_models(&args).await?;
    let preload = match plugins::resolve_serve_preload(&args) {
        tensa_server::host::Preload::Models(ids) => {
            let filtered: Vec<String> = ids
                .into_iter()
                .filter(|id| {
                    !models.iter().any(|spec| {
                        spec.id() == Some(id.as_str()) && spec.family() == Some("causal-lm")
                    })
                })
                .collect();
            if filtered.is_empty() {
                tensa_server::host::Preload::None
            } else {
                tensa_server::host::Preload::Models(filtered)
            }
        }
        other => other,
    };
    let studio = studio_router(args.studio_dir).await;
    let host = TensaHost::builder()
        .version(VERSION)
        .data_dir(args.data_dir.unwrap_or_else(default_data_dir))
        .runtime(RuntimeConfig {
            memory_budget_bytes: args.memory_budget_gib.map(|g| g.saturating_mul(GIB)),
            default_keep_alive: Duration::from_secs(args.keep_alive_s),
            ..RuntimeConfig::default()
        })
        .register_all(models)
        .preload(preload)
        .optional_fallback(studio)
        .serve_compatibility()
        .build()
        .await?;

    let model_summary = host
        .control()
        .models()
        .into_iter()
        .map(|m| m.descriptor.id)
        .collect::<Vec<_>>()
        .join(",");
    let browser = args.open.then(|| spawn_open_browser_when_ready(bind_addr));
    let result = tensa_server::serve_with_shutdown(
        host.router(),
        bind_addr,
        uds_path,
        host.capabilities().to_vec(),
        model_summary,
        host.shutdown_signal(),
    )
    .await;
    if let Some(task) = browser {
        task.abort();
    }
    let cleanup = host.shutdown().await;
    result.context("tensa server exited with error")?;
    cleanup.context("failed to shut down tensa host")
}

pub(crate) async fn studio_router(studio_dir: Option<PathBuf>) -> Option<axum::Router> {
    tensa_studio::router(studio_dir.as_deref()).await
}

pub(crate) async fn cmd_ps(target: &DaemonTarget) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
    let status = client.status().await?;
    let models = client.models().await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "GPU: {} ({})  Allocated: {:.2} GiB / Budget: {:.1} GiB  Loaded: {}/{}",
        status.device_name,
        status.backend,
        status.device_allocated_bytes as f64 / GIB as f64,
        status.memory_budget_bytes as f64 / GIB as f64,
        status.loaded_models,
        status.registered_models
    )?;
    if let Some(sys_avail) = status.system_available_bytes {
        writeln!(
            out,
            "System: Safe Available {:.2} GiB  Wired {:.2} GiB  Pressure: {}",
            sys_avail as f64 / GIB as f64,
            status.system_wired_bytes.unwrap_or(0) as f64 / GIB as f64,
            status.memory_pressure.as_deref().unwrap_or("unknown"),
        )?;
    }
    writeln!(
        out,
        "\n{:<28} {:<10} {:>10} {:>7} {:>6} {:>10}",
        "MODEL", "STATE", "MEMORY", "LEASES", "PIN", "IDLE"
    )?;
    for m in models {
        let mem = format!("{:.2} GiB", m.allocated_bytes as f64 / GIB as f64);
        let idle = m
            .idle_seconds
            .map_or_else(|| "-".to_owned(), |s| format!("{s}s"));
        writeln!(
            out,
            "{:<28} {:<10} {:>10} {:>7} {:>6} {:>10}",
            m.descriptor.id,
            format!("{:?}", m.state),
            mem,
            m.active_leases,
            if m.pinned { "yes" } else { "no" },
            idle
        )?;
    }
    Ok(())
}

pub(crate) async fn cmd_models(target: &DaemonTarget) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
    let models = client.models().await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{:<28} {:<16} {:<18} {:<10}",
        "MODEL", "FAMILY", "CAPABILITIES", "STATE"
    )?;
    for m in models {
        let caps = m
            .descriptor
            .capabilities
            .iter()
            .map(|c| c.as_str())
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            out,
            "{:<28} {:<16} {:<18} {:?}",
            m.descriptor.id, m.descriptor.family, caps, m.state
        )?;
    }
    Ok(())
}

pub(crate) async fn cmd_load(
    target: &DaemonTarget,
    model_id: &str,
    pin: bool,
    keep_alive_s: Option<u64>,
) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
    let snap = client.load_model(model_id, pin, keep_alive_s).await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Loaded `{}` ({:?}, {:.2} GiB, pinned={})",
        snap.descriptor.id,
        snap.state,
        snap.allocated_bytes as f64 / GIB as f64,
        snap.pinned
    )?;
    Ok(())
}

pub(crate) async fn cmd_unload(
    target: &DaemonTarget,
    model_id: Option<&str>,
    all: bool,
) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
    let val = client.unload_model(model_id, all).await?;
    let mut out = io::stdout().lock();
    writeln!(out, "{}", serde_json::to_string_pretty(&val)?)?;
    Ok(())
}

pub(crate) async fn cmd_jobs(target: &DaemonTarget, cancel: Option<&str>) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
    let mut out = io::stdout().lock();
    if let Some(id) = cancel {
        let rec = client.cancel_job(id).await?;
        writeln!(out, "Cancelled job {} ({:?})", rec.id, rec.state)?;
        return Ok(());
    }
    let jobs = client.jobs().await?;
    writeln!(
        out,
        "{:<38} {:<10} {:<16} {:>7} STAGE",
        "JOB ID", "CAP", "STATE", "PROG"
    )?;
    for j in jobs {
        writeln!(
            out,
            "{:<38} {:<10} {:<16} {:>6.0}% {}",
            j.id,
            j.capability.as_str(),
            format!("{:?}", j.state),
            j.progress * 100.0,
            j.stage
        )?;
    }
    Ok(())
}

pub(crate) async fn cmd_rerank(target: &DaemonTarget, args: RerankArgs) -> Result<()> {
    let client = TensaClient::new_with_uds(&target.base_url, target.uds_path.as_deref())?;
    let req = client::RerankCliRequest {
        model: args.model,
        query: args.query,
        documents: args.docs.clone(),
        top_n: args.top_n,
        return_documents: args.return_documents,
        instruction: args.instruction,
    };
    let resp = client.rerank(&req, args.keep_alive.as_deref()).await?;
    let mut out = io::stdout().lock();
    if args.raw {
        writeln!(out, "{}", serde_json::to_string_pretty(&resp)?)?;
        return Ok(());
    }
    for (rank, item) in resp.results.iter().enumerate() {
        let preview = item
            .document
            .as_ref()
            .map(|d| d.text.as_str())
            .or_else(|| args.docs.get(item.index).map(String::as_str))
            .unwrap_or("");
        writeln!(
            out,
            "#{} [doc {}] score={:.4}  {}",
            rank + 1,
            item.index,
            item.relevance_score,
            preview
        )?;
    }
    writeln!(
        out,
        "\n[{}] {} result(s), {} total tokens",
        resp.model,
        resp.results.len(),
        resp.usage.total_tokens
    )?;
    Ok(())
}

pub(crate) fn default_data_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
    PathBuf::from(home)
        .join("Library")
        .join("Application Support")
        .join("tensa")
}
