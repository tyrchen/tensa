//! Daemon model discovery, CLI overrides, and legacy cache migration.
//! Resolved checkpoints use the server's shared built-in adapters.
#![forbid(unsafe_code)]

use std::{collections::HashSet, path::PathBuf};

#[cfg(feature = "train")]
use anyhow::Context;
use anyhow::Result;
use tensa_server::host::{CapabilityGroup, ModelSpec, Preload};
use tensa_server_builtins::{self as host, serve};

#[cfg(feature = "qwen4")]
use crate::hub::{HubOptions, resolve_or_download_model};
use crate::{
    ServeArgs,
    serve_args::{derive_model_ids, parse_model_arg, resolve_generic_model},
};

/// Resolves the [`Preload`] policy for `tensa serve` so `--preload` loads only explicitly
/// requested `ModelManager`-managed models (and never tries to preload eager `--lm-model`
/// routes or unrelated auto-discovered checkpoints in `HF_HOME`, `clade:RES-312`).
pub fn resolve_serve_preload(args: &ServeArgs) -> Preload {
    if !args.preload {
        return Preload::None;
    }
    let llm = &args.llm;
    let media = &args.media;
    let extra = &args.extra;
    let mut managed_ids = Vec::new();
    for raw in &args.models {
        if let Ok(parsed) = parse_model_arg(raw) {
            let (canonical_id, _) = derive_model_ids(&parsed);
            managed_ids.push(canonical_id);
        }
    }
    #[cfg(feature = "qwen4")]
    if llm.qwen4_model_dir.is_some() {
        managed_ids.push(llm.qwen4_model_id.clone());
    }
    #[cfg(feature = "gemma4")]
    if llm.gemma4_model_dir.is_some() {
        managed_ids.push(llm.gemma4_model_id.clone());
    }
    #[cfg(feature = "inkling2")]
    if llm.inkling2_model_dir.is_some() {
        managed_ids.push(llm.inkling2_model_id.clone());
    }
    #[cfg(feature = "nemotron")]
    if llm.nemotron_model_dir.is_some() {
        managed_ids.push(llm.nemotron_model_id.clone());
    }
    #[cfg(feature = "asr")]
    if media.asr_model_dir.is_some() {
        managed_ids.push(media.asr_model_id.clone());
    }
    #[cfg(feature = "tts")]
    if media.tts_model.is_some() {
        managed_ids.push(media.tts_model_id.clone());
    }
    #[cfg(feature = "indextts")]
    if media.indextts_model_dir.is_some() {
        managed_ids.push(media.indextts_model_id.clone());
    }
    #[cfg(feature = "cosyvoice3")]
    if media.cosyvoice3_model_dir.is_some() {
        managed_ids.push(media.cosyvoice3_model_id.clone());
    }
    #[cfg(feature = "f5tts")]
    if media.f5tts_model_dir.is_some() {
        managed_ids.push(media.f5tts_model_id.clone());
    }
    #[cfg(feature = "music")]
    if media.music_model_dir.is_some() {
        managed_ids.push(media.music_model_id.clone());
    }
    #[cfg(feature = "video")]
    if media.video_model_dir.is_some() {
        managed_ids.push(media.video_model_id.clone());
    }
    #[cfg(feature = "video")]
    if media.wan_model_dir.is_some() {
        managed_ids.push(media.wan_model_id.clone());
    }
    #[cfg(feature = "image")]
    if media.image_model_dir.is_some() {
        managed_ids.push(media.image_model_id.clone());
    }
    #[cfg(feature = "svg")]
    if media.svg_model_dir.is_some() {
        managed_ids.push(media.svg_model_id.clone());
    }
    #[cfg(feature = "decide")]
    if extra.decider_model_dir.is_some() {
        managed_ids.push(extra.decider_model_id.clone());
    }
    #[cfg(feature = "embed")]
    if extra.embed_model_dir.is_some() {
        managed_ids.push(extra.embed_model_id.clone());
    }
    #[cfg(feature = "rerank")]
    if extra.rerank_model_dir.is_some() {
        managed_ids.push(extra.rerank_model_id.clone());
    }
    if !managed_ids.is_empty() {
        Preload::Models(managed_ids)
    } else if extra.lm_model.is_some() {
        // `--lm-model` is mounted as an eager CausalLmService outside `ModelManager`; do not
        // pass it to `Preload::Models` (which would fail lookup) and do not fall back to
        // `Preload::Recommended` (which would load unrelated auto-discovered models).
        Preload::None
    } else {
        Preload::Recommended
    }
}

/// Resolve startup flags and offline cache candidates before opening the runtime.
pub async fn resolve_serve_models(args: &ServeArgs) -> Result<Vec<ModelSpec>> {
    let llm = &args.llm;
    let media = &args.media;
    let extra = &args.extra;

    #[cfg(feature = "decide")]
    let adapters = extra
        .decider_adapters
        .iter()
        .map(|s| {
            tensa_server_builtins::decide::parse_decider_adapter_spec(s).map_err(anyhow::Error::msg)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut models = Vec::new();
    let mut explicit_ids: HashSet<String> = HashSet::new();
    let mut explicit_groups: HashSet<CapabilityGroup> = HashSet::new();
    if !args.models.is_empty() {
        let registry = host::builtin_registry();
        for raw in &args.models {
            let spec = resolve_generic_model(raw, &registry)?;
            if let Some(id) = spec.id() {
                explicit_ids.insert(id.to_owned());
            }
            if let Some(group) = spec.capability_group() {
                explicit_groups.insert(group);
            }
            models.push(spec);
        }
    }
    let push_spec = |models: &mut Vec<ModelSpec>, spec: ModelSpec| {
        if spec.is_auto_discovered() {
            if let Some(id) = spec.id()
                && explicit_ids.contains(id)
            {
                return;
            }
            if let Some(group) = spec.capability_group()
                && explicit_groups.contains(&group)
            {
                return;
            }
        }
        models.push(spec);
    };
    #[cfg(feature = "qwen4")]
    let qwen_explicit = llm.qwen4_model_dir.is_some();
    #[cfg(feature = "qwen4")]
    let qwen = resolve_qwen4_paths(llm.qwen4_model_dir.clone(), llm.tokenizer.clone()).await;
    #[cfg(feature = "train")]
    if let Some(lm) = &extra.lm_model {
        models.push(resolve_lm(args, lm)?.into());
    }
    #[cfg(not(feature = "train"))]
    if extra.lm_model.is_some() {
        anyhow::bail!("`--lm-model` requires building `tensa-cli` with the `train` feature");
    }

    #[cfg(feature = "qwen4")]
    if let Some((model_dir, tok_path, chat_tmpl)) = qwen {
        let mut spec = host::Qwen4::new(&llm.qwen4_model_id, model_dir)
            .tokenizer(tok_path)
            .bind(args.resolved_bind());
        if let Some(path) = chat_tmpl {
            spec = spec.chat_template(path);
        }
        if let Some(value) = &llm.config {
            spec = spec.config(value);
        }
        if let Some(value) = &llm.dense_bits {
            spec = spec.dense_bits(value.parse().map_err(anyhow::Error::msg)?);
        }
        if let Some(value) = &llm.qwen4_paged_kv {
            spec = spec.paged_kv(value.parse().map_err(anyhow::Error::msg)?);
        }
        if let Some(value) = llm.qwen4_paged_kv_threshold {
            spec = spec.paged_kv_threshold(value);
        }
        if let Some(value) = llm.qwen4_kv_hot_tokens {
            spec = spec.kv_hot_tokens(value);
        }
        if let Some(value) = &llm.qwen4_kv_spill_dir {
            spec = spec.kv_spill_dir(value);
        }
        if let Some(value) = &llm.qwen4_kv_snapshot_dir {
            spec = spec.kv_snapshot_dir(value);
        }
        if let Some(value) = &llm.dflash2_dir {
            spec = spec.dflash2_dir(value);
        }
        if let Some(value) = &llm.dflash2_format {
            spec = spec.dflash2_format(value);
        }
        if llm.ple_disk {
            spec = spec.ple_disk(true);
        }
        let model_spec: ModelSpec = spec.into();
        if qwen_explicit {
            models.push(model_spec);
        } else if let Some(valid) = validate_autodiscovered_candidate(model_spec)? {
            push_spec(&mut models, valid);
        }
    }
    #[cfg(feature = "gemma4")]
    if let Some(spec) = resolve_explicit_or_discovered(
        llm.gemma4_model_dir.clone(),
        GEMMA4_DISCOVERY_REPOS
            .iter()
            .filter_map(|repo| crate::hub::find_cached_hf_snapshot(repo)),
        |dir| {
            Ok(host::Gemma4::new(&llm.gemma4_model_id, dir)
                .quant(llm.gemma4_quant.parse().map_err(anyhow::Error::msg)?)
                .vision(!llm.gemma4_no_vision)
                .into())
        },
    )? {
        push_spec(&mut models, spec);
    }
    #[cfg(feature = "inkling2")]
    if let Some(spec) = resolve_explicit_or_discovered(
        llm.inkling2_model_dir.clone(),
        INKLING2_DISCOVERY_REPOS
            .iter()
            .filter_map(|repo| crate::hub::find_cached_hf_snapshot(repo)),
        |dir| {
            Ok(host::Inkling2::new(&llm.inkling2_model_id, dir)
                .kv_bits(llm.inkling2_kv_bits.parse().map_err(anyhow::Error::msg)?)
                .max_context(llm.inkling2_max_context)
                .requant(llm.inkling2_requant.parse().map_err(anyhow::Error::msg)?)
                .mtp(!llm.inkling2_no_mtp)
                .vision(!llm.inkling2_no_vision)
                .into())
        },
    )? {
        push_spec(&mut models, spec);
    }
    #[cfg(feature = "nemotron")]
    if let Some(spec) = resolve_explicit_or_discovered(
        llm.nemotron_model_dir.clone(),
        NEMOTRON_DISCOVERY_REPOS
            .iter()
            .filter_map(|repo| crate::hub::find_cached_hf_snapshot(repo)),
        |dir| {
            Ok(host::Nemotron::new(&llm.nemotron_model_id, dir)
                .kv_bits(llm.nemotron_kv_bits.parse().map_err(anyhow::Error::msg)?)
                .max_context(llm.nemotron_max_context)
                .prefix_slots(llm.nemotron_prefix_slots)
                .into())
        },
    )? {
        push_spec(&mut models, spec);
    }
    #[cfg(feature = "asr")]
    if let Some(spec) = resolve_explicit_or_discovered(
        media.asr_model_dir.clone(),
        [serve::NANO_MODEL, serve::FULL_MODEL]
            .into_iter()
            .filter_map(crate::hub::find_cached_hf_snapshot),
        |dir| {
            let mut spec = host::CohereAsr::new(&media.asr_model_id, dir);
            if let Some(path) = &media.asr_lora {
                spec = spec.lora(path);
            }
            Ok(spec.into())
        },
    )? {
        models.push(spec);
    }
    #[cfg(feature = "tts")]
    let has_voxcpm = if let Some(explicit) = media.tts_model.as_deref() {
        let (source, cached) = resolve_voxcpm_explicit(explicit);
        let mut spec = host::VoxCpm::for_serve(&media.tts_model_id, source, cached);
        if let Some(path) = &media.tts_lora {
            spec = spec.lora(path);
        }
        models.push(spec.into());
        true
    } else {
        let mut found = false;
        for &repo in VOXCPM_DISCOVERY_REPOS {
            let Some(dir) = crate::hub::find_cached_hf_snapshot(repo) else {
                continue;
            };
            let mut spec = host::VoxCpm::for_serve(&media.tts_model_id, repo.to_owned(), Some(dir));
            if let Some(path) = &media.tts_lora {
                spec = spec.lora(path);
            }
            if let Some(valid) = validate_autodiscovered_candidate(spec.into())? {
                models.push(valid);
                found = true;
                break;
            }
        }
        found
    };
    #[cfg(not(feature = "tts"))]
    let has_voxcpm = false;
    #[cfg(feature = "indextts")]
    if let Some(spec) = resolve_explicit_or_discovered(
        media.indextts_model_dir.clone(),
        serve::index_tts_dir(),
        |dir| Ok(host::IndexTts::new(&media.indextts_model_id, dir).into()),
    )? {
        models.push(spec);
    }
    #[cfg(feature = "cosyvoice3")]
    let has_cosyvoice3 = if let Some(spec) = resolve_explicit_or_discovered(
        media.cosyvoice3_model_dir.clone(),
        COSYVOICE3_DISCOVERY_REPOS
            .iter()
            .filter_map(|repo| crate::hub::find_cached_hf_snapshot(repo)),
        |dir| Ok(host::CosyVoice3::new(&media.cosyvoice3_model_id, dir).into()),
    )? {
        models.push(spec);
        true
    } else {
        false
    };
    #[cfg(not(feature = "cosyvoice3"))]
    let has_cosyvoice3 = false;
    #[cfg(feature = "f5tts")]
    if serve::f5_tts_vocos_file(media.f5tts_vocos_path.as_deref()).is_some()
        && let Some(spec) = resolve_explicit_or_discovered(
            media.f5tts_model_dir.clone(),
            serve::f5_tts_dir(),
            |dir| {
                let mut spec = host::F5Tts::new(&media.f5tts_model_id, dir);
                if let Some(ref vp) = media.f5tts_vocos_path {
                    spec = spec.vocos_path(vp);
                }
                if let Some(ref lp) = media.f5tts_lora {
                    spec = spec.lora(lp);
                }
                Ok(spec.into())
            },
        )?
    {
        models.push(spec);
    }
    #[cfg(feature = "music")]
    {
        if let Some(spec) =
            resolve_explicit_or_discovered(media.music_model_dir.clone(), resolve_music(), |dir| {
                Ok(host::AceMusic::new(&media.music_model_id, dir).into())
            })?
        {
            models.push(spec);
        }
        if let Some(spec) = resolve_explicit_or_discovered(None, resolve_groova_music(), |dir| {
            Ok(host::GroovaMusic::new("groova-music", dir).into())
        })? {
            models.push(spec);
        }
    }
    #[cfg(feature = "video")]
    {
        if let Some(spec) =
            resolve_explicit_or_discovered(media.video_model_dir.clone(), resolve_ltx(), |dir| {
                Ok(host::Ltx::new(&media.video_model_id, dir).into())
            })?
        {
            models.push(spec);
        }
        models.extend(resolve_wan(args));
        models.extend(resolve_movieroll(args));
    }
    #[cfg(feature = "image")]
    if let Some(spec) = resolve_explicit_or_discovered(
        media.image_model_dir.clone(),
        crate::hub::find_cached_hf_snapshot_with_files(
            serve::FLUX_REPO,
            &["flux1-schnell.safetensors"],
        ),
        |dir| Ok(host::FluxSchnell::new(&media.image_model_id, dir).into()),
    )? {
        models.push(spec);
    }
    #[cfg(feature = "svg")]
    if let Some(spec) = resolve_explicit_or_discovered(
        media.svg_model_dir.clone(),
        crate::hub::find_cached_hf_snapshot(serve::SVG_REPO),
        |dir| {
            let precision = match media.svg_precision.trim().to_ascii_lowercase().as_str() {
                "bf16" => host::SvgPrecision::Bf16,
                "q4" => host::SvgPrecision::Q4,
                _ => host::SvgPrecision::Q8,
            };
            Ok(host::UnlimitedSvg::new(&media.svg_model_id, dir)
                .precision(precision)
                .into())
        },
    )? {
        models.push(spec);
    }
    #[cfg(feature = "realtime")]
    {
        let realtime_tts_id = media.realtime_tts_model_id.clone().unwrap_or_else(|| {
            if has_cosyvoice3 && !has_voxcpm {
                media.cosyvoice3_model_id.clone()
            } else {
                media.tts_model_id.clone()
            }
        });
        models.push(
            serve::DaemonPlugin::Realtime(
                media.fish_atd_model_dir.clone(),
                media.fish_thinker_model_dir.clone(),
                realtime_tts_id,
            )
            .into(),
        );
    }
    #[cfg(feature = "decide")]
    if !explicit_groups
        .iter()
        .any(|g| g.as_str() == CapabilityGroup::DECIDE)
    {
        models.push(
            serve::DaemonPlugin::Decide(
                extra.decider_model_dir.clone(),
                extra.decider_model_id.clone(),
                adapters,
            )
            .into(),
        );
    }
    #[cfg(feature = "embed")]
    if !explicit_groups
        .iter()
        .any(|g| g.as_str() == CapabilityGroup::EMBED)
    {
        models.push(
            serve::DaemonPlugin::Embed(
                extra.embed_model_dir.clone(),
                extra.embed_model_id.clone(),
                !extra.embed_no_vision,
            )
            .into(),
        );
    }
    #[cfg(feature = "rerank")]
    if !explicit_groups.iter().any(|g| g.as_str() == "rerank") {
        models.push(
            serve::DaemonPlugin::Rerank(
                extra.rerank_model_dir.clone(),
                extra.rerank_model_id.clone(),
            )
            .into(),
        );
    }
    #[cfg(feature = "train")]
    models.push(host::Training::new().into());
    Ok(models)
}

#[cfg(feature = "train")]
fn resolve_lm(args: &ServeArgs, lm: &str) -> Result<host::CausalLm> {
    let extra = &args.extra;
    fn named_dir<'a>(raw: &'a str, flag: &str) -> Result<(&'a str, PathBuf)> {
        let (name, path) = raw
            .split_once('=')
            .with_context(|| format!("invalid {flag} `{raw}`: expected `NAME=PATH`"))?;
        Ok((name.trim(), PathBuf::from(path.trim())))
    }

    let dir = crate::train::resolve_causal_lm_dir(lm)?;
    let quant = match extra.lm_quant.trim().to_ascii_lowercase().as_str() {
        "bf16" => host::LmQuant::Bf16,
        "q8" => host::LmQuant::Q8 { group_size: 64 },
        "q4" => host::LmQuant::Q4 { group_size: 64 },
        other => anyhow::bail!("invalid --quant `{other}`: expected `bf16`, `q8`, or `q4`"),
    };
    let mut spec =
        host::CausalLm::new(extra.lm_model_id.as_deref().unwrap_or(lm), dir).quant(quant);
    for raw in &extra.lm_adapters {
        let (name, path) = named_dir(raw, "--lm-adapter")?;
        spec = spec.adapter(name, path);
    }
    for raw in &extra.lm_cartridges {
        let (name, path) = named_dir(raw, "--lm-cartridge")?;
        spec = spec.cartridge(name, path);
    }
    for raw in &extra.lm_routers {
        let (name, path) = named_dir(raw, "--lm-router")?;
        spec = spec.router(name, path);
    }
    Ok(spec)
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

#[cfg(feature = "inkling2")]
const INKLING2_DISCOVERY_REPOS: &[&str] = &["thinkingmachines/Inkling-2-Mini"];

#[cfg(feature = "nemotron")]
const NEMOTRON_DISCOVERY_REPOS: &[&str] = &[
    "mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit",
    "vroomfondel/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4-ModelOpt",
    "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
];

#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr",
    feature = "tts",
    feature = "indextts",
    feature = "cosyvoice3",
    feature = "f5tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg"
))]
fn validate_autodiscovered_candidate(spec: ModelSpec) -> Result<Option<ModelSpec>> {
    let spec = spec.auto_discovered();
    match spec.validate() {
        Ok(()) => Ok(Some(spec)),
        Err(err) if err.is_skippable_autodiscovery() => {
            let group_slug = spec.capability_group().map(|g| g.as_str().to_owned());
            let family = spec
                .family()
                .or(group_slug.as_deref())
                .or_else(|| spec.id())
                .unwrap_or("unknown");
            let path = spec
                .path()
                .map_or_else(|| "<none>".to_owned(), |p| p.display().to_string());
            tracing::warn!(
                family = %family,
                model = %spec.id().unwrap_or("<unnamed>"),
                path = %path,
                error = %err,
                "skipping invalid auto-discovered checkpoint"
            );
            Ok(None)
        }
        Err(err) => Err(err.into()),
    }
}

#[cfg(any(
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr",
    feature = "indextts",
    feature = "cosyvoice3",
    feature = "f5tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg"
))]
fn resolve_explicit_or_discovered<F>(
    explicit_dir: Option<PathBuf>,
    candidates: impl IntoIterator<Item = PathBuf>,
    mut build: F,
) -> Result<Option<ModelSpec>>
where
    F: FnMut(PathBuf) -> Result<ModelSpec>,
{
    if let Some(dir) = explicit_dir {
        return Ok(Some(build(dir)?));
    }
    for dir in candidates {
        if let Some(spec) = validate_autodiscovered_candidate(build(dir)?)? {
            return Ok(Some(spec));
        }
    }
    Ok(None)
}

#[cfg(feature = "tts")]
const VOXCPM_DISCOVERY_REPOS: &[&str] = &[
    "mlx-community/VoxCPM2-8bit",
    "mlx-community/VoxCPM2-4bit",
    "mlx-community/VoxCPM2-bf16",
];

#[cfg(feature = "tts")]
fn resolve_voxcpm_explicit(spec: &str) -> (String, Option<PathBuf>) {
    let expanded = serve::expand_model_shorthand(spec);
    let path = PathBuf::from(&expanded);
    let cached = if path.is_dir() {
        Some(path)
    } else {
        crate::hub::find_cached_hf_snapshot(&expanded)
    };
    (expanded, cached)
}

#[cfg(feature = "cosyvoice3")]
const COSYVOICE3_DISCOVERY_REPOS: &[&str] = &[
    "mlx-community/Fun-CosyVoice3-0.5B-2512-8bit",
    "mlx-community/Fun-CosyVoice3-0.5B-2512-4bit",
    "mlx-community/Fun-CosyVoice3-0.5B-2512-fp16",
];

#[cfg(feature = "music")]
fn resolve_music() -> Option<PathBuf> {
    if let Some(env_dir) = std::env::var_os("ACEMUSIC_MODELS_DIR").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(env_dir);
        if path.join("config.json").is_file() {
            return Some(path);
        }
    }
    for req_files in [
        crate::hub::ACE_MUSIC_REQUIRED_FILES,
        crate::hub::ACE_MUSIC_BF16_REQUIRED_FILES,
    ] {
        if let Some(hf_dir) =
            crate::hub::find_cached_hf_snapshot_with_files(serve::MUSIC_REPO, req_files)
        {
            return Some(hf_dir);
        }
    }
    let mut legacy_candidates = vec![serve::music_dir()];
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        legacy_candidates.push(home.join(".acemusic/models/ACE-Music-V1-Flash"));
        legacy_candidates.push(home.join("Library/Caches/ace-music/models/ace-music-v1-flash"));
        legacy_candidates.push(home.join(".cache/ace-music/models/ace-music-v1-flash"));
        legacy_candidates.push(home.join("models/ACE-Music-V1-Flash"));
    }
    for legacy in &legacy_candidates {
        for req_files in [
            crate::hub::ACE_MUSIC_REQUIRED_FILES,
            crate::hub::ACE_MUSIC_BF16_REQUIRED_FILES,
        ] {
            if let Some(migrated) = crate::hub::migrate_legacy_model_dir_to_hf_cache(
                legacy,
                serve::MUSIC_REPO,
                req_files,
            ) {
                return Some(migrated);
            }
        }
    }
    legacy_candidates
        .into_iter()
        .find(|p| p.join("config.json").is_file())
}

#[cfg(feature = "music")]
fn resolve_groova_music() -> Option<PathBuf> {
    if let Some(env_dir) = std::env::var_os("GROOVA_MODELS_DIR").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(env_dir);
        if crate::hub::GROOVA_MUSIC_REQUIRED_FILES
            .iter()
            .all(|rel| path.join(rel).is_file())
        {
            return Some(path);
        }
    }
    crate::hub::find_cached_hf_snapshot_with_files(
        crate::hub::GROOVA_MUSIC_HF_REPO,
        crate::hub::GROOVA_MUSIC_REQUIRED_FILES,
    )
}

#[cfg(feature = "video")]
fn resolve_ltx() -> Option<PathBuf> {
    let ltx_min_files = [
        serve::GEMMA_REL,
        serve::DIT_DISTILLED_REL,
        serve::VIDEO_VAE_CONV_REL,
    ];

    if let Some(env_dir) = std::env::var_os("LTX_MODELS_DIR").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(env_dir);
        if path.join(serve::DIT_DISTILLED_REL).is_file() {
            return Some(path);
        }
    }
    if let Some(hf_dir) =
        crate::hub::find_cached_hf_snapshot_with_files(serve::LTX_REPO, &ltx_min_files)
    {
        return Some(hf_dir);
    }
    let legacy = serve::ltx_dir();
    if let Some(migrated) =
        crate::hub::migrate_legacy_model_dir_to_hf_cache(&legacy, serve::LTX_REPO, &ltx_min_files)
    {
        return Some(migrated);
    }
    if legacy.join(serve::DIT_DISTILLED_REL).is_file() {
        Some(legacy)
    } else {
        None
    }
}

#[cfg(feature = "video")]
fn resolve_wan(args: &ServeArgs) -> Vec<ModelSpec> {
    let tok_fallback = crate::hub::find_cached_hf_snapshot_with_files(
        crate::hub::WAN_UMT5_TOKENIZER_REPO,
        &["tokenizer.json"],
    )
    .map(|d| d.join("tokenizer.json"));

    let mut registered: Vec<ModelSpec> = Vec::new();
    let resolve = |id: &str, dir: PathBuf, variant: host::WanVariant| {
        let mut spec = host::Wan::new(id, dir).variant(variant);
        if let Some(path) = &tok_fallback {
            spec = spec.tokenizer_fallback(path);
        }
        spec
    };

    // 1. Explicit `--wan-model-dir` or `WAN_MODELS_DIR` override.
    if let Some(dir) = args.media.wan_model_dir.clone().or_else(|| {
        std::env::var_os("WAN_MODELS_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }) {
        // An incomplete override has always fallen through to the cached variants.
        let spec = resolve(&args.media.wan_model_id, dir, host::WanVariant::Auto);
        if let Ok(spec) = spec.resolve_for_serve() {
            registered.push(spec.into());
        }
    }

    // 2. Auto-discover cached `wan-2.2-fp8` (I2V-A14B FP8) from Hugging Face Hub cache.
    if !registered
        .iter()
        .any(|spec| spec.id() == Some("wan-2.2-fp8"))
    {
        let min_a14b = [
            "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
            "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
            "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "split_files/vae/wan_2.1_vae.safetensors",
        ];
        if let Some(hf_dir) =
            crate::hub::find_cached_hf_snapshot_with_files(crate::hub::WAN_22_HF_REPO, &min_a14b)
            && (hf_dir.join("tokenizer.json").is_file() || tok_fallback.is_some())
        {
            registered.push(
                ModelSpec::from(resolve("wan-2.2-fp8", hf_dir, host::WanVariant::I2vA14b))
                    .auto_discovered(),
            );
        }
    }

    // 3. Auto-discover cached `wan-2.2-5b` (TI2V-5B) from Hugging Face Hub cache.
    if !registered
        .iter()
        .any(|spec| spec.id() == Some("wan-2.2-5b"))
        && let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
            crate::hub::WAN_22_HF_REPO,
            crate::hub::WAN_22_5B_REQUIRED_FILES,
        )
        && (hf_dir.join("tokenizer.json").is_file() || tok_fallback.is_some())
    {
        registered.push(
            ModelSpec::from(resolve("wan-2.2-5b", hf_dir, host::WanVariant::Ti2v5b))
                .auto_discovered(),
        );
    }

    registered
}

#[cfg(feature = "video")]
fn resolve_movieroll(args: &ServeArgs) -> Vec<ModelSpec> {
    let shared_root = args.media.movieroll_shared_root.clone().or_else(|| {
        std::env::var_os("MOVIEROLL_SHARED_ROOT")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    let build_spec = |id: &str, dir: PathBuf| {
        let mut spec = host::MovieRoll::new(id, dir);
        if let Some(ref root) = shared_root {
            spec = spec.shared_root(root);
        }
        spec
    };

    let mut registered: Vec<ModelSpec> = Vec::new();

    // 1. Explicit `--movieroll-model-dir` or `MOVIEROLL_MODELS_DIR` override.
    if let Some(dir) = args.media.movieroll_model_dir.clone().or_else(|| {
        std::env::var_os("MOVIEROLL_MODELS_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }) {
        registered.push(build_spec(&args.media.movieroll_model_id, dir).into());
    }

    // 2. Auto-discover cached `movieroll-t2v-int8` from Hugging Face Hub cache.
    if !registered
        .iter()
        .any(|spec| spec.id() == Some("movieroll-t2v-int8"))
        && let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
            crate::hub::MOVIEROLL_HF_REPO,
            crate::hub::MOVIEROLL_T2V_INT8_REQUIRED_FILES,
        )
    {
        registered.push(
            ModelSpec::from(build_spec(
                "movieroll-t2v-int8",
                hf_dir.join("distilled/t2v-int8"),
            ))
            .auto_discovered(),
        );
    }

    // 3. Auto-discover cached `movieroll-i2v-int8` from Hugging Face Hub cache.
    if !registered
        .iter()
        .any(|spec| spec.id() == Some("movieroll-i2v-int8"))
        && let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
            crate::hub::MOVIEROLL_HF_REPO,
            crate::hub::MOVIEROLL_I2V_INT8_REQUIRED_FILES,
        )
    {
        registered.push(
            ModelSpec::from(build_spec(
                "movieroll-i2v-int8",
                hf_dir.join("distilled/i2v-int8"),
            ))
            .auto_discovered(),
        );
    }

    registered
}

#[cfg(test)]
mod tests {
    use super::QWEN4_PRESET_ORDER;
    use crate::hub::{DEFAULT_MODEL_PRESET, find_preset};

    #[test]
    fn test_should_look_for_every_qwen4_preset_offline() {
        assert!(QWEN4_PRESET_ORDER.contains(&DEFAULT_MODEL_PRESET));
        for preset in QWEN4_PRESET_ORDER {
            let found = find_preset(preset).expect("a built-in preset");
            assert!(found.repo_id.starts_with("mlx-community/Qwen4-"));
        }
    }

    #[cfg(feature = "nemotron")]
    #[tokio::test]
    async fn test_should_skip_incomplete_autodiscovered_candidate_and_preserve_explicit()
    -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let incomplete = dir.path().join("incomplete");
        let complete = dir.path().join("complete");
        tokio::fs::create_dir_all(&incomplete).await?;
        tokio::fs::write(incomplete.join("config.json"), "{}").await?;
        tokio::fs::create_dir_all(&complete).await?;
        tokio::fs::write(complete.join("config.json"), "{}").await?;
        tokio::fs::write(complete.join("tokenizer.json"), "{}").await?;
        tokio::fs::write(complete.join("model.safetensors"), b"weights").await?;

        // Auto-discovery skips the incomplete first candidate and picks the complete fallback.
        let discovered = super::resolve_explicit_or_discovered(
            None,
            [incomplete.clone(), complete.clone()],
            |path| Ok(tensa_server_builtins::Nemotron::new("nemotron", path).into()),
        )?
        .expect("complete candidate should be selected");
        assert!(discovered.is_auto_discovered());
        assert_eq!(discovered.path(), Some(complete.as_path()));
        assert_eq!(discovered.family(), Some("nemotron"));

        // Explicit override is never marked auto-discovered and is not silently skipped.
        let explicit =
            super::resolve_explicit_or_discovered(Some(incomplete.clone()), [], |path| {
                Ok(tensa_server_builtins::Nemotron::new("nemotron", path).into())
            })?
            .expect("explicit candidate should be returned");
        assert!(!explicit.is_auto_discovered());
        assert_eq!(explicit.path(), Some(incomplete.as_path()));
        Ok(())
    }

    #[test]
    fn test_should_scope_preload_and_exclude_eager_lm_model() {
        use clap::Parser;
        use tensa_server::host::Preload;

        let parse_serve = |argv: &[&str]| match crate::Cli::try_parse_from(argv).expect("cli") {
            crate::Cli {
                command: crate::Command::Serve(args),
                ..
            } => *args,
            other => panic!("expected Serve, got {other:?}"),
        };

        // Bare `--preload` without explicit model flags preloads recommended models.
        let bare = parse_serve(&["tensa", "serve", "--preload"]);
        assert!(matches!(
            super::resolve_serve_preload(&bare),
            Preload::Recommended
        ));

        // `--preload` with only `--lm-model` must NOT pass the eager LM ID to ModelManager
        // and must NOT fall back to Preload::Recommended.
        let lm_only = parse_serve(&[
            "tensa",
            "serve",
            "--preload",
            "--lm-model",
            "/tmp/qwen3",
            "--lm-model-id",
            "qwen3-1.7b-bf16",
        ]);
        assert!(matches!(
            super::resolve_serve_preload(&lm_only),
            Preload::None
        ));

        // `--preload` with both `--lm-model` and a managed model only preloads the managed model.
        let mixed = parse_serve(&[
            "tensa",
            "serve",
            "--preload",
            "--lm-model",
            "/tmp/qwen3",
            "--gemma4-model-dir",
            "/tmp/gemma4",
            "--gemma4-model-id",
            "gemma4-e2b",
        ]);
        match super::resolve_serve_preload(&mixed) {
            Preload::Models(ids) => assert_eq!(ids, vec!["gemma4-e2b".to_owned()]),
            other => panic!("expected Preload::Models([gemma4-e2b]), got {other:?}"),
        }

        // Repeatable `--model path` and `--model path=alias` integrate with `--preload`.
        let generic = parse_serve(&[
            "tensa",
            "serve",
            "--preload",
            "--model",
            "/tmp/deepseek-v2-lite",
            "--model",
            "deepseek-ai/DeepSeek-V2-Lite-Chat=ds-lite",
            "--model",
            "Tongyi-MAI/Z-Image-Turbo",
        ]);
        match super::resolve_serve_preload(&generic) {
            Preload::Models(ids) => assert_eq!(
                ids,
                vec![
                    "deepseek-v2-lite".to_owned(),
                    "ds-lite".to_owned(),
                    "Tongyi-MAI--Z-Image-Turbo".to_owned(),
                ]
            ),
            other => panic!("expected Preload::Models for --model flags, got {other:?}"),
        }
    }
}
