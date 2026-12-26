//! Built-in Open-Closed [`tensa_server::CapabilityPlugin`] implementations for the 7 model
//! families shipped in `tensa` (`clade:RFC-109`).
//!
//! Adding an 8th model family requires only adding one new struct implementing
//! [`CapabilityPlugin`] and pushing it into [`build_default_registry`] — zero edits to
//! `cmd_serve` or `tensa_server::build_unified_router_with_extensions`.
#![forbid(unsafe_code)]

use std::{net::SocketAddr, path::PathBuf, sync::Arc};

use tensa_server::PluginRegistry;
#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "asr",
    feature = "tts",
    feature = "indextts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg"
))]
use tensa_server::{CapabilityPlugin, PluginContext, PluginRegistration};

#[cfg(feature = "qwen4")]
use crate::hub::{HubOptions, resolve_or_download_model};

#[cfg(any(feature = "qwen4", feature = "gemma4", feature = "video"))]
const GIB: u64 = 1024 * 1024 * 1024;

/// Model discovery and override arguments parsed by `tensa serve`.
#[derive(Debug)]
#[cfg_attr(
    not(all(
        feature = "qwen4",
        feature = "gemma4",
        feature = "asr",
        feature = "tts",
        feature = "indextts",
        feature = "music",
        feature = "video",
        feature = "image",
        feature = "svg"
    )),
    allow(dead_code)
)]
pub struct ModelServeOptions {
    pub bind: SocketAddr,
    pub config: Option<PathBuf>,
    pub qwen4_model_dir: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub qwen4_model_id: String,
    pub dense_bits: Option<String>,
    pub qwen4_paged_kv: Option<String>,
    pub qwen4_paged_kv_threshold: Option<u32>,
    pub qwen4_kv_hot_tokens: Option<u32>,
    pub qwen4_kv_spill_dir: Option<PathBuf>,
    pub qwen4_kv_snapshot_dir: Option<PathBuf>,
    pub dflash2_dir: Option<PathBuf>,
    pub dflash2_format: Option<String>,
    pub ple_disk: bool,
    pub gemma4_model_dir: Option<PathBuf>,
    pub gemma4_model_id: String,
    pub gemma4_quant: String,
    pub gemma4_no_vision: bool,
    pub asr_model_dir: Option<PathBuf>,
    pub asr_model_id: String,
    pub asr_lora: Option<PathBuf>,
    pub tts_model: Option<String>,
    pub tts_model_id: String,
    pub tts_lora: Option<PathBuf>,
    pub indextts_model_dir: Option<PathBuf>,
    pub indextts_model_id: String,
    pub music_model_dir: Option<PathBuf>,
    pub music_model_id: String,
    pub video_model_dir: Option<PathBuf>,
    pub video_model_id: String,
    pub wan_model_dir: Option<PathBuf>,
    pub wan_model_id: String,
    pub image_model_dir: Option<PathBuf>,
    pub image_model_id: String,
    pub svg_model_dir: Option<PathBuf>,
    pub svg_model_id: String,
    pub svg_precision: String,
    pub fish_atd_model_dir: Option<PathBuf>,
    pub fish_thinker_model_dir: Option<PathBuf>,
    pub decider_model_dir: Option<PathBuf>,
    pub decider_model_id: String,
    pub decider_adapters: Vec<String>,
    pub embed_model_dir: Option<PathBuf>,
    pub embed_model_id: String,
    pub embed_no_vision: bool,
}

/// Builds the default [`PluginRegistry`] containing every model family enabled at compile time.
#[allow(unused_variables)]
pub async fn build_default_registry(
    backend: Arc<tensa::DefaultBackend>,
    opts: ModelServeOptions,
) -> PluginRegistry {
    #[allow(unused_mut)]
    let mut registry = PluginRegistry::new();

    #[cfg(feature = "qwen4")]
    {
        let resolved = resolve_qwen4_paths(opts.qwen4_model_dir, opts.tokenizer).await;
        registry.push(Box::new(Qwen4Plugin {
            backend: Arc::clone(&backend),
            bind: opts.bind,
            config_path: opts.config,
            model_id: opts.qwen4_model_id,
            dense_bits: opts.dense_bits,
            qwen4_paged_kv: opts.qwen4_paged_kv,
            qwen4_paged_kv_threshold: opts.qwen4_paged_kv_threshold,
            qwen4_kv_hot_tokens: opts.qwen4_kv_hot_tokens,
            qwen4_kv_spill_dir: opts.qwen4_kv_spill_dir,
            qwen4_kv_snapshot_dir: opts.qwen4_kv_snapshot_dir,
            dflash2_dir: opts.dflash2_dir,
            dflash2_format: opts.dflash2_format,
            ple_disk: opts.ple_disk,
            resolved,
        }));
    }

    #[cfg(feature = "gemma4")]
    {
        registry.push(Box::new(Gemma4Plugin {
            backend: Arc::clone(&backend),
            model_dir: opts.gemma4_model_dir,
            model_id: opts.gemma4_model_id,
            quant: opts.gemma4_quant,
            no_vision: opts.gemma4_no_vision,
        }));
    }

    #[cfg(feature = "asr")]
    {
        registry.push(Box::new(CohereAsrPlugin {
            backend: Arc::clone(&backend),
            model_dir: opts.asr_model_dir,
            model_id: opts.asr_model_id,
            lora: opts.asr_lora,
        }));
    }

    #[cfg(feature = "tts")]
    {
        registry.push(Box::new(VoxCpmPlugin {
            backend: Arc::clone(&backend),
            model_spec: opts.tts_model,
            model_id: opts.tts_model_id.clone(),
            lora: opts.tts_lora,
        }));
    }

    #[cfg(feature = "indextts")]
    {
        registry.push(Box::new(IndexTtsPlugin {
            backend: Arc::clone(&backend),
            model_dir: opts.indextts_model_dir,
            model_id: opts.indextts_model_id,
        }));
    }

    #[cfg(feature = "music")]
    {
        registry.push(Box::new(AceMusicPlugin {
            backend: Arc::clone(&backend),
            model_dir: opts.music_model_dir,
            model_id: opts.music_model_id,
        }));
    }

    #[cfg(feature = "video")]
    {
        registry.push(Box::new(LtxPlugin {
            backend: Arc::clone(&backend),
            model_dir: opts.video_model_dir,
            model_id: opts.video_model_id,
        }));
        registry.push(Box::new(WanPlugin {
            backend: Arc::clone(&backend),
            model_dir: opts.wan_model_dir,
            model_id: opts.wan_model_id,
        }));
    }

    #[cfg(feature = "image")]
    {
        registry.push(Box::new(FluxPlugin {
            backend: Arc::clone(&backend),
            model_dir: opts.image_model_dir,
            model_id: opts.image_model_id,
        }));
    }

    #[cfg(feature = "svg")]
    {
        registry.push(Box::new(UnlimitedSvgPlugin {
            backend: Arc::clone(&backend),
            model_dir: opts.svg_model_dir,
            model_id: opts.svg_model_id,
            precision: opts.svg_precision,
        }));
    }

    #[cfg(feature = "realtime")]
    {
        registry.push(Box::new(tensa_server::realtime::FishRealtimePlugin::new(
            Arc::clone(&backend),
            opts.fish_atd_model_dir,
            opts.fish_thinker_model_dir,
            opts.tts_model_id,
        )));
    }

    #[cfg(feature = "decide")]
    {
        let mut parsed_adapters = Vec::with_capacity(opts.decider_adapters.len());
        for raw in &opts.decider_adapters {
            match tensa_server::decide::parse_decider_adapter_spec(raw) {
                Ok(spec) => parsed_adapters.push(spec),
                Err(err) => {
                    tracing::error!(spec = %raw, error = %err, "ignoring invalid --decider-adapter");
                }
            }
        }
        registry.push(Box::new(
            tensa_server::decide::StrandsDeciderPlugin::new(
                Arc::clone(&backend),
                opts.decider_model_dir,
                opts.decider_model_id,
            )
            .with_adapters(parsed_adapters),
        ));
    }

    #[cfg(feature = "embed")]
    {
        registry.push(Box::new(tensa_server::embed::EmbeddingGemma2Plugin::new(
            backend,
            opts.embed_model_dir,
            opts.embed_model_id,
            !opts.embed_no_vision,
        )));
    }

    registry
}

// ---------------------------------------------------------------------------
// 1. Qwen4 Chat / Reasoning / Anthropic / OpenAI Responses plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "qwen4")]
#[derive(Debug)]
struct Qwen4Plugin {
    backend: Arc<tensa::DefaultBackend>,
    bind: SocketAddr,
    config_path: Option<PathBuf>,
    model_id: String,
    dense_bits: Option<String>,
    qwen4_paged_kv: Option<String>,
    qwen4_paged_kv_threshold: Option<u32>,
    qwen4_kv_hot_tokens: Option<u32>,
    qwen4_kv_spill_dir: Option<PathBuf>,
    qwen4_kv_snapshot_dir: Option<PathBuf>,
    dflash2_dir: Option<PathBuf>,
    dflash2_format: Option<String>,
    ple_disk: bool,
    resolved: Option<(PathBuf, PathBuf, Option<PathBuf>)>,
}

#[cfg(feature = "qwen4")]
impl CapabilityPlugin for Qwen4Plugin {
    fn name(&self) -> &'static str {
        "qwen4"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some((model_dir, tok_path, chat_tmpl)) = self.resolved.clone() else {
            return Ok(None);
        };

        let mut server_cfg = if let Some(ref cfg_file) = self.config_path {
            qwen4_rs_core::ServerConfig::load(Some(cfg_file))
                .map_err(|err| format!("failed to load config {}: {err}", cfg_file.display()))?
        } else {
            qwen4_rs_core::ServerConfig::default()
        };
        server_cfg.model_dir = model_dir.clone();
        server_cfg.tokenizer_path = Some(tok_path.clone());
        server_cfg.chat_template_path = chat_tmpl.or(server_cfg.chat_template_path);
        server_cfg.listen_addr = self.bind;
        if let Some(ref raw_bits) = self.dense_bits {
            let parsed: qwen4_rs_core::DenseBits = raw_bits
                .parse()
                .map_err(|err| format!("invalid --dense-bits `{raw_bits}`: {err}"))?;
            server_cfg.dense_bits = parsed;
        }
        if let Some(ref raw_policy) = self.qwen4_paged_kv {
            let parsed: qwen4_rs_core::PagedKvPolicy = raw_policy
                .parse()
                .map_err(|err| format!("invalid --qwen4-paged-kv `{raw_policy}`: {err}"))?;
            server_cfg.qwen4_paged_kv = parsed;
        }
        if let Some(threshold) = self.qwen4_paged_kv_threshold {
            server_cfg.qwen4_paged_kv_threshold = threshold;
        }
        if let Some(hot_tokens) = self.qwen4_kv_hot_tokens {
            server_cfg.qwen4_kv_hot_tokens = hot_tokens;
        }
        if let Some(ref spill_dir) = self.qwen4_kv_spill_dir {
            server_cfg.qwen4_kv_spill_dir = Some(spill_dir.clone());
        }
        if let Some(ref snap_dir) = self.qwen4_kv_snapshot_dir {
            server_cfg.qwen4_kv_snapshot_dir = Some(snap_dir.clone());
        }
        if self.ple_disk {
            server_cfg.ple_disk = true;
        }
        if let Some(ref df_dir) = self.dflash2_dir {
            server_cfg.dflash2_dir = Some(df_dir.clone());
        }
        if let Some(ref df_fmt) = self.dflash2_format {
            let norm = df_fmt.trim().to_ascii_lowercase();
            if !matches!(
                norm.as_str(),
                "mxfp4"
                    | "fp4"
                    | "bf16"
                    | "native"
                    | "q4"
                    | "int4"
                    | "4"
                    | "q4-affine"
                    | "q8"
                    | "int8"
                    | "8"
                    | "q8-affine"
            ) {
                return Err(format!(
                    "invalid --dflash2-format `{df_fmt}`: expected `mxfp4`, `bf16`, `q4`, or `q8`"
                ));
            }
            server_cfg.dflash2_format = Some(df_fmt.clone());
        }

        let tokenizer = qwen4_rs_tokenizer::Qwen4Tokenizer::from_files(
            &tok_path,
            server_cfg.chat_template_path.as_deref(),
        )
        .map_err(|err| format!("failed to load tokenizer {}: {err}", tok_path.display()))?;
        let guidance = qwen4_rs_tokenizer::GuidanceFactory::from_tokenizer_file(&tok_path, None)
            .map_err(|err| {
                tracing::warn!(error = %err, "structured output guidance factory unavailable");
                err
            })
            .ok();
        let message_end_tokens = tokenizer
            .encode("<|im_end|>\n")
            .unwrap_or_else(|_| vec![248_046]);

        let metrics = Arc::new(tensa_server::qwen4::metrics::ServerMetrics::new());
        let loader = Arc::new(tensa_server::qwen4::actor::Qwen4EngineLoader::new(
            Arc::clone(&self.backend),
            server_cfg.clone(),
            Arc::clone(&metrics),
            message_end_tokens,
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "qwen4".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Chat],
                estimated_bytes: 20 * GIB,
                source_path: Some(model_dir),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );

        let conv_db = ctx.data_dir.join("conversations.sqlite3");
        let conv_store = tensa_server::qwen4::store::ConversationStore::open(&conv_db)
            .map_err(|err| {
                tracing::warn!(error = %err, "failed to open conversations store");
                err
            })
            .ok();
        let rate_limiter = tensa_server::qwen4::middleware::build_rate_limiter(&server_cfg);
        let max_concurrency = server_cfg.max_concurrency.max(1);

        let chat_state = tensa_server::qwen4::AppState {
            config: Arc::new(arc_swap::ArcSwap::from_pointee(server_cfg)),
            backend: tensa_server::qwen4::ChatBackend::OnDemand {
                manager: ctx.models.clone(),
                model_id: self.model_id.clone(),
            },
            tokenizer,
            guidance,
            metrics,
            concurrency: Arc::new(tokio::sync::Semaphore::new(max_concurrency)),
            rate_limiter: Arc::new(arc_swap::ArcSwap::from_pointee(rate_limiter)),
            store: conv_store,
        };
        ctx.server_state.chat = Some(chat_state);

        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["chat".to_owned()],
            preload_models: vec![self.model_id.clone()],
            ..PluginRegistration::default()
        }))
    }
}

#[cfg(feature = "qwen4")]
async fn resolve_qwen4_paths(
    explicit_dir: Option<PathBuf>,
    explicit_tok: Option<PathBuf>,
) -> Option<(PathBuf, PathBuf, Option<PathBuf>)> {
    if let Some(dir) = explicit_dir {
        let tok = explicit_tok.unwrap_or_else(|| dir.join("tokenizer.json"));
        let tmpl = dir.join("chat_template.jinja");
        let tmpl_opt = tokio::fs::try_exists(&tmpl)
            .await
            .unwrap_or(false)
            .then_some(tmpl);
        return Some((dir, tok, tmpl_opt));
    }
    let hub_opts = HubOptions::from_env(None, true);
    // Offline: try every Qwen4 preset in turn, so a machine that pulled the
    // compact `4bit` checkpoint (and not the default `oq4e-mtp`) is found too.
    for preset in QWEN4_PRESET_ORDER {
        if let Ok(resolved) =
            resolve_or_download_model(preset, explicit_tok.as_deref(), None, &hub_opts).await
            && resolved.from_cache
        {
            return Some((
                resolved.model_dir,
                resolved.tokenizer_path?,
                resolved.chat_template_path,
            ));
        }
    }
    None
}

/// The Qwen4 presets `serve` looks for offline, smallest first.
#[cfg(any(feature = "qwen4", test))]
const QWEN4_PRESET_ORDER: [&str; 3] = ["4bit", "oq4e-mtp", "oq6e-mtp"];

// ---------------------------------------------------------------------------
// 1b. Gemma 4 Dense (E2B / E4B / 12B / 31B) Chat & Multimodal plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "gemma4")]
const GEMMA4_DISCOVERY_REPOS: &[&str] = &[
    "mlx-community/gemma-4-e4b-it-4bit",
    "mlx-community/gemma-4-e4b-it-8bit",
    "mlx-community/gemma-4-e2b-it-4bit",
    "mlx-community/gemma-4-e2b-it-8bit",
    "mlx-community/gemma-4-12b-it-4bit",
    "mlx-community/gemma-4-12b-it-8bit",
    "mlx-community/gemma-4-31b-it-4bit",
    "mlx-community/gemma-4-31b-it-8bit",
    "google/gemma-4-E4B-it",
    "google/gemma-4-E2B-it",
    "google/gemma-4-12B-it",
    "google/gemma-4-31B-it",
];

#[cfg(feature = "gemma4")]
#[derive(Debug)]
struct Gemma4Plugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
    quant: String,
    no_vision: bool,
}

#[cfg(feature = "gemma4")]
fn parse_gemma4_quant(raw: &str) -> Result<gemma4_rs::BaseQuantMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" | "native" => Ok(gemma4_rs::BaseQuantMode::Bf16),
        "q8" | "int8" | "8" | "8bit" => Ok(gemma4_rs::BaseQuantMode::Q8 { group_size: 64 }),
        "q4" | "int4" | "4" | "4bit" => Ok(gemma4_rs::BaseQuantMode::Q4 { group_size: 64 }),
        other => Err(format!(
            "invalid --gemma4-quant `{other}`: expected `bf16`, `q8`, or `q4`"
        )),
    }
}

#[cfg(feature = "gemma4")]
fn estimate_gemma4_bytes(
    cfg: &gemma4_rs::Gemma4ModelConfig,
    quant: gemma4_rs::BaseQuantMode,
) -> u64 {
    let layers = cfg.text.num_hidden_layers as u64;
    let hidden = cfg.text.hidden_size as u64;
    let base_gib = match (layers, hidden) {
        (0..=36, 0..=2048) => 9 * GIB,     // E2B BF16 (~8-9 GiB)
        (0..=44, 2049..=3072) => 15 * GIB, // E4B BF16 (~14-15 GiB)
        (0..=52, 3073..=4096) => 24 * GIB, // 12B BF16 (~23-24 GiB)
        _ => 62 * GIB,                     // 31B BF16 (~60-62 GiB)
    };
    let effective = if let Some(ref preq) = cfg.quantization {
        match preq.bits {
            4 => base_gib / 3,
            // Interpolate the existing Q4 and Q8 admission estimates. As with
            // those widths, the global bit count approximates mixed checkpoints.
            5 => (base_gib * 39) / 100,
            6 => (base_gib * 44) / 100,
            8 => (base_gib * 55) / 100,
            _ => base_gib,
        }
    } else {
        match quant {
            gemma4_rs::BaseQuantMode::Bf16 => base_gib,
            gemma4_rs::BaseQuantMode::Q8 { .. } => (base_gib * 55) / 100,
            gemma4_rs::BaseQuantMode::Q4 { .. } => base_gib / 3,
        }
    };
    effective.max(2 * GIB)
}

#[cfg(feature = "gemma4")]
impl CapabilityPlugin for Gemma4Plugin {
    fn name(&self) -> &'static str {
        "gemma4"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            GEMMA4_DISCOVERY_REPOS
                .iter()
                .find_map(|repo| crate::hub::find_cached_hf_snapshot(repo))
        }) else {
            return Ok(None);
        };

        let quant_mode = parse_gemma4_quant(&self.quant)?;
        let cfg = gemma4_rs::Gemma4ModelConfig::load_from_dir(&dir)
            .map_err(|err| format!("invalid Gemma 4 checkpoint `{}`: {err}", dir.display()))?;
        let estimated_bytes = estimate_gemma4_bytes(&cfg, quant_mode);
        let load_vision = !self.no_vision;
        let metrics = Arc::new(tensa_server::gemma4::Gemma4Metrics::new());

        let loader = Arc::new(tensa_server::gemma4::Gemma4ModelLoader::new(
            Arc::clone(&self.backend),
            dir.clone(),
            quant_mode,
            load_vision,
            Arc::clone(&metrics),
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "gemma4".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Chat],
                estimated_bytes,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );

        let shutdown = ctx.server_state.shutdown_signal();
        ctx.server_state.gemma_chat = Some(tensa_server::gemma4::Gemma4AppState::on_demand(
            ctx.models.clone(),
            self.model_id.clone(),
            metrics,
            tensa_server::gemma4::DEFAULT_GEMMA4_MAX_BODY_BYTES,
            shutdown,
        ));

        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            quant = ?quant_mode,
            vision = load_vision,
            estimated_gib = estimated_bytes / GIB,
            "registered on-demand Gemma 4 chat & multimodal model"
        );

        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["chat".to_owned()],
            preload_models: vec![self.model_id.clone()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 2. Cohere Transcribe 2 ASR plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "asr")]
#[derive(Debug)]
struct CohereAsrPlugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
    lora: Option<PathBuf>,
}

#[cfg(feature = "asr")]
impl CapabilityPlugin for CohereAsrPlugin {
    fn name(&self) -> &'static str {
        "cohere-asr"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self
            .model_dir
            .clone()
            .or_else(|| crate::hub::find_cached_hf_snapshot(cohere_transcribe::NANO_MODEL))
            .or_else(|| crate::hub::find_cached_hf_snapshot(cohere_transcribe::FULL_MODEL))
        else {
            return Ok(None);
        };
        let estimated_bytes = if dir.to_string_lossy().contains("cohere-transcribe-2.0-nano") {
            1_200 * 1024 * 1024
        } else {
            4_200 * 1024 * 1024
        };
        let loader = Arc::new(
            tensa_server::asr::CohereAsrLoader::new(
                Arc::clone(&self.backend),
                cohere_transcribe::Precision::Bf16,
            )
            .with_lora_dir(self.lora.clone()),
        );
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "cohere-asr".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Asr],
                estimated_bytes,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            "registered on-demand Cohere Transcribe 2 ASR model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["asr".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 3. VoxCPM2 48 kHz TTS + Voice Cloning plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "tts")]
#[derive(Debug)]
struct VoxCpmPlugin {
    backend: Arc<tensa::DefaultBackend>,
    model_spec: Option<String>,
    model_id: String,
    lora: Option<PathBuf>,
}

#[cfg(feature = "tts")]
impl CapabilityPlugin for VoxCpmPlugin {
    fn name(&self) -> &'static str {
        "voxcpm"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let resolved: Option<(String, Option<PathBuf>, u64)> = if let Some(ref spec) =
            self.model_spec
        {
            let expanded = voxcpm_rs_core::expand_model_shorthand(spec);
            let p = PathBuf::from(&expanded);
            let src_path = if p.is_dir() {
                Some(p)
            } else {
                crate::hub::find_cached_hf_snapshot(&expanded)
            };
            let est = if expanded.contains("4bit") {
                900 * 1024 * 1024
            } else if expanded.contains("bf16") {
                2_400 * 1024 * 1024
            } else {
                1_400 * 1024 * 1024
            };
            Some((expanded, src_path, est))
        } else if let Some(dir) = crate::hub::find_cached_hf_snapshot("mlx-community/VoxCPM2-8bit")
        {
            Some((
                "mlx-community/VoxCPM2-8bit".to_owned(),
                Some(dir),
                1_400 * 1024 * 1024,
            ))
        } else if let Some(dir) = crate::hub::find_cached_hf_snapshot("mlx-community/VoxCPM2-4bit")
        {
            Some((
                "mlx-community/VoxCPM2-4bit".to_owned(),
                Some(dir),
                900 * 1024 * 1024,
            ))
        } else {
            crate::hub::find_cached_hf_snapshot("mlx-community/VoxCPM2-bf16").map(|dir| {
                (
                    "mlx-community/VoxCPM2-bf16".to_owned(),
                    Some(dir),
                    2_400 * 1024 * 1024,
                )
            })
        };

        let Some((spec, src_path, estimated_bytes)) = resolved else {
            return Ok(None);
        };
        let loader = Arc::new(tensa_server::tts::VoxCpmLoader::new(
            Arc::clone(&self.backend),
            spec.clone(),
            self.lora.clone(),
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "voxcpm".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Tts],
                estimated_bytes,
                source_path: src_path,
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            spec = %spec,
            "registered on-demand VoxCPM2 TTS model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["tts".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 4. IndexTTS-2.5 Expressive Emotion + Director TTS plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "indextts")]
#[derive(Debug)]
struct IndexTtsPlugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(feature = "indextts")]
impl CapabilityPlugin for IndexTtsPlugin {
    fn name(&self) -> &'static str {
        "index-tts"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            index_tts_rs_core::models::resolve_model_dir(
                None,
                index_tts_rs_core::config::DEFAULT_MODEL_REPO,
            )
            .ok()
        }) else {
            return Ok(None);
        };
        let loader = Arc::new(tensa_server::indextts::IndexTtsLoader::new(
            Arc::clone(&self.backend),
            dir.clone(),
            None,
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "index-tts".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Tts],
                estimated_bytes: 2_200 * 1024 * 1024,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            "registered on-demand IndexTTS-2.5 expressive TTS model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["tts".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 5. ACE-Music-V1-Flash Music Generation plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "music")]
#[derive(Debug)]
struct AceMusicPlugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(feature = "music")]
impl CapabilityPlugin for AceMusicPlugin {
    fn name(&self) -> &'static str {
        "ace-music"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            if let Some(env_dir) = std::env::var_os("ACEMUSIC_MODELS_DIR").filter(|v| !v.is_empty())
            {
                let path = PathBuf::from(env_dir);
                if path.join("config.json").is_file() {
                    return Some(path);
                }
            }
            if let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
                ace_music_rs_core::DEFAULT_MODEL_REPO,
                crate::hub::ACE_MUSIC_REQUIRED_FILES,
            ) {
                return Some(hf_dir);
            }
            let mut legacy_candidates = vec![ace_music_rs_core::default_models_dir()];
            if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
                legacy_candidates.push(home.join(".acemusic/models/ACE-Music-V1-Flash"));
                legacy_candidates
                    .push(home.join("Library/Caches/ace-music/models/ace-music-v1-flash"));
                legacy_candidates.push(home.join(".cache/ace-music/models/ace-music-v1-flash"));
                legacy_candidates.push(home.join("models/ACE-Music-V1-Flash"));
            }
            for legacy in &legacy_candidates {
                if let Some(migrated) = crate::hub::migrate_legacy_model_dir_to_hf_cache(
                    legacy,
                    ace_music_rs_core::DEFAULT_MODEL_REPO,
                    crate::hub::ACE_MUSIC_REQUIRED_FILES,
                ) {
                    return Some(migrated);
                }
            }
            legacy_candidates
                .into_iter()
                .find(|p| p.join("config.json").is_file())
        }) else {
            return Ok(None);
        };
        let loader = Arc::new(tensa_server::music::AceMusicLoader::new(
            Arc::clone(&self.backend),
            dir.clone(),
            ace_music_rs_core::WeightPrecision::Int4,
            ace_music_rs_core::LoopDepth::Two,
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "ace-music".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Music],
                estimated_bytes: 7_200 * 1024 * 1024,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            "registered on-demand ACE-Music-V1-Flash music generation model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["music".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 6. LTX-2.5 Audio-Video Generation plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "video")]
#[derive(Debug)]
struct LtxPlugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(feature = "video")]
impl CapabilityPlugin for LtxPlugin {
    fn name(&self) -> &'static str {
        "ltx"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let ltx_min_files = [
            ltx_pipeline::models::GEMMA_REL,
            ltx_pipeline::models::DIT_DISTILLED_REL,
            ltx_pipeline::models::VIDEO_VAE_CONV_REL,
        ];
        let Some(dir) = self.model_dir.clone().or_else(|| {
            if let Some(env_dir) = std::env::var_os("LTX_MODELS_DIR").filter(|v| !v.is_empty()) {
                let path = PathBuf::from(env_dir);
                if path.join(ltx_pipeline::models::DIT_DISTILLED_REL).is_file() {
                    return Some(path);
                }
            }
            if let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
                ltx_pipeline::models::HF_REPO_ID,
                &ltx_min_files,
            ) {
                return Some(hf_dir);
            }
            let legacy = ltx_pipeline::default_models_dir();
            if let Some(migrated) = crate::hub::migrate_legacy_model_dir_to_hf_cache(
                &legacy,
                ltx_pipeline::models::HF_REPO_ID,
                &ltx_min_files,
            ) {
                return Some(migrated);
            }
            if legacy
                .join(ltx_pipeline::models::DIT_DISTILLED_REL)
                .is_file()
            {
                Some(legacy)
            } else {
                None
            }
        }) else {
            return Ok(None);
        };
        let loader = Arc::new(tensa_server::video::LtxLoader::new(
            Arc::clone(&self.backend),
            dir.clone(),
            ltx_pipeline::ResidencyPolicy::Auto,
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "ltx".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Video],
                estimated_bytes: 22 * GIB,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            "registered on-demand LTX-2.5 audio-video generation model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["video".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 6b. Wan 2.2 FP8 / TI2V-5B Video Generation plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "video")]
#[derive(Debug)]
struct WanPlugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(feature = "video")]
impl CapabilityPlugin for WanPlugin {
    fn name(&self) -> &'static str {
        "wan"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let tok_fallback = crate::hub::find_cached_hf_snapshot_with_files(
            crate::hub::WAN_UMT5_TOKENIZER_REPO,
            &["tokenizer.json"],
        )
        .map(|d| d.join("tokenizer.json"));

        let mut registered = Vec::new();

        // 1. Explicit `--wan-model-dir` or `WAN_MODELS_DIR` override.
        if let Some(dir) = self.model_dir.clone().or_else(|| {
            std::env::var_os("WAN_MODELS_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        }) {
            let reg = wan_pipeline::WanModelRegistry::new(dir.clone());
            if let Ok(paths) = reg.discover_variant(None, tok_fallback.as_deref()) {
                let est_bytes = match paths.variant {
                    wan_core::WanVariant::Ti2v5b => 12 * GIB,
                    wan_core::WanVariant::I2vA14b | wan_core::WanVariant::T2vA14b => 22 * GIB,
                };
                let loader = Arc::new(tensa_server::video::WanLoader::new(
                    Arc::clone(&self.backend),
                    dir.clone(),
                    Some(paths.variant),
                    tok_fallback.clone(),
                ));
                ctx.models.register_model(
                    tensa_runtime::ModelDescriptor {
                        id: self.model_id.clone(),
                        family: "wan".to_owned(),
                        capabilities: vec![tensa_runtime::ModelCapability::Video],
                        estimated_bytes: est_bytes,
                        source_path: Some(dir.clone()),
                        default_keep_alive_s: Some(ctx.default_keep_alive_s),
                    },
                    loader,
                );
                tracing::info!(
                    model = %self.model_id,
                    variant = ?paths.variant,
                    dir = %dir.display(),
                    "registered on-demand Wan 2.2 video generation model"
                );
                registered.push(self.model_id.clone());
            }
        }

        // 2. Auto-discover cached `wan-2.2-fp8` (I2V-A14B FP8) from Hugging Face Hub cache.
        if !registered.iter().any(|id| id == "wan-2.2-fp8") {
            let min_a14b = [
                "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "split_files/vae/wan_2.1_vae.safetensors",
            ];
            if let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
                crate::hub::WAN_22_HF_REPO,
                &min_a14b,
            ) && (hf_dir.join("tokenizer.json").is_file() || tok_fallback.is_some())
            {
                let loader = Arc::new(tensa_server::video::WanLoader::new(
                    Arc::clone(&self.backend),
                    hf_dir.clone(),
                    Some(wan_core::WanVariant::I2vA14b),
                    tok_fallback.clone(),
                ));
                ctx.models.register_model(
                    tensa_runtime::ModelDescriptor {
                        id: "wan-2.2-fp8".to_owned(),
                        family: "wan".to_owned(),
                        capabilities: vec![tensa_runtime::ModelCapability::Video],
                        estimated_bytes: 22 * GIB,
                        source_path: Some(hf_dir.clone()),
                        default_keep_alive_s: Some(ctx.default_keep_alive_s),
                    },
                    loader,
                );
                tracing::info!(
                    model = "wan-2.2-fp8",
                    dir = %hf_dir.display(),
                    "registered cached Wan 2.2 I2V-A14B FP8 video generation model"
                );
                registered.push("wan-2.2-fp8".to_owned());
            }
        }

        // 3. Auto-discover cached `wan-2.2-5b` (TI2V-5B) from Hugging Face Hub cache.
        if !registered.iter().any(|id| id == "wan-2.2-5b")
            && let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
                crate::hub::WAN_22_HF_REPO,
                crate::hub::WAN_22_5B_REQUIRED_FILES,
            )
            && (hf_dir.join("tokenizer.json").is_file() || tok_fallback.is_some())
        {
            let loader = Arc::new(tensa_server::video::WanLoader::new(
                Arc::clone(&self.backend),
                hf_dir.clone(),
                Some(wan_core::WanVariant::Ti2v5b),
                tok_fallback,
            ));
            ctx.models.register_model(
                tensa_runtime::ModelDescriptor {
                    id: "wan-2.2-5b".to_owned(),
                    family: "wan".to_owned(),
                    capabilities: vec![tensa_runtime::ModelCapability::Video],
                    estimated_bytes: 12 * GIB,
                    source_path: Some(hf_dir.clone()),
                    default_keep_alive_s: Some(ctx.default_keep_alive_s),
                },
                loader,
            );
            tracing::info!(
                model = "wan-2.2-5b",
                dir = %hf_dir.display(),
                "registered cached Wan 2.2 TI2V-5B video generation model"
            );
            registered.push("wan-2.2-5b".to_owned());
        }

        if registered.is_empty() {
            return Ok(None);
        }
        Ok(Some(PluginRegistration {
            registered_models: registered,
            advertised_capabilities: vec!["video".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 7. Unlimited-SVG Image-to-SVG Vectorization plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "svg")]
#[derive(Debug)]
struct UnlimitedSvgPlugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
    precision: String,
}

#[cfg(feature = "svg")]
impl CapabilityPlugin for UnlimitedSvgPlugin {
    fn name(&self) -> &'static str {
        "unlimited-svg"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            crate::hub::find_cached_hf_snapshot(unlimited_svg_core::DEFAULT_MODEL_REPO)
        }) else {
            return Ok(None);
        };
        let precision = match self.precision.trim().to_ascii_lowercase().as_str() {
            "bf16" => unlimited_svg_core::Precision::Bf16,
            "q4" => unlimited_svg_core::Precision::Q4,
            _ => unlimited_svg_core::Precision::Q8,
        };
        let estimated_bytes = match precision {
            unlimited_svg_core::Precision::Bf16 => 7_200 * 1024 * 1024,
            unlimited_svg_core::Precision::Q8 => 4_000 * 1024 * 1024,
            unlimited_svg_core::Precision::Q4 => 2_500 * 1024 * 1024,
            _ => 4_000 * 1024 * 1024,
        };
        let loader = Arc::new(tensa_server::svg::UnlimitedSvgLoader::new(
            Arc::clone(&self.backend),
            dir.clone(),
            precision,
            18_432,
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "unlimited-svg".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Svg],
                estimated_bytes,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            precision = precision.as_str(),
            "registered on-demand Unlimited-SVG image-to-SVG model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["svg".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 8. FLUX.1-schnell Text-to-Image + Runtime LoRA plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "image")]
#[derive(Debug)]
struct FluxPlugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(feature = "image")]
impl CapabilityPlugin for FluxPlugin {
    fn name(&self) -> &'static str {
        "flux-schnell"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            crate::hub::find_cached_hf_snapshot_with_files(
                flux_schnell_core::DEFAULT_MODEL_REPO,
                &["flux1-schnell.safetensors"],
            )
        }) else {
            return Ok(None);
        };
        let loader = Arc::new(tensa_server::image::FluxLoader::new(
            Arc::clone(&self.backend),
            dir.clone(),
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "flux-schnell".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Image],
                estimated_bytes: 24 * 1024 * 1024 * 1024,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            "registered on-demand FLUX.1-schnell image + LoRA model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["image".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::QWEN4_PRESET_ORDER;
    use crate::hub::{DEFAULT_MODEL_PRESET, find_preset};

    #[cfg(feature = "gemma4")]
    #[test]
    fn gemma4_admission_uses_packed_checkpoint_width() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = gemma4_rs::Gemma4ModelConfig::from_json_str(
            r#"{
                "model_type": "gemma4",
                "quantization": {"bits": 4, "group_size": 64},
                "text_config": {
                    "hidden_size": 2560, "intermediate_size": 10240, "num_hidden_layers": 2,
                    "num_attention_heads": 8, "num_key_value_heads": 2,
                    "layer_types": ["sliding_attention", "full_attention"]
                }
            }"#,
        )?;
        let mut previous = 0;
        for bits in [4, 5, 6, 8] {
            cfg.quantization
                .as_mut()
                .ok_or("missing quantization")?
                .bits = bits;
            let estimate = super::estimate_gemma4_bytes(&cfg, gemma4_rs::BaseQuantMode::Bf16);
            assert!(estimate > previous && estimate < 15 * super::GIB);
            previous = estimate;
        }
        Ok(())
    }

    #[test]
    fn test_should_look_for_every_qwen4_preset_offline() {
        assert!(QWEN4_PRESET_ORDER.contains(&DEFAULT_MODEL_PRESET));
        for preset in QWEN4_PRESET_ORDER {
            let found = find_preset(preset).expect("a built-in preset");
            assert!(found.repo_id.starts_with("mlx-community/Qwen4-"));
        }
    }
}
