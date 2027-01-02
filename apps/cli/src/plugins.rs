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
    serve_args::{derive_model_ids, parse_kv_cache_arg, parse_model_arg, resolve_generic_model},
};

macro_rules! push_preloads {
    ($ids:expr, $( $(#[$attr:meta])* ($opt:expr, $id:expr) ),* $(,)?) => {
        $( $(#[$attr])* if $opt.is_some() { $ids.push($id.clone()); } )*
    };
}

macro_rules! resolve_families {
    (
        models = $models:ident,
        unshadowed = $push_u:ident;
        $(
            $(#[$attr:meta])*
            $mode:ident ( $explicit:expr, $candidates:expr, |$dir:ident| $build:expr $(,)? )
        ),* $(,)?
    ) => {
        $(
            $(#[$attr])*
            if let Some(spec) = resolve_explicit_or_discovered($explicit, $candidates, |$dir| $build)? {
                resolve_families!(@push $mode, $models, $push_u, spec);
            }
        )*
    };
    (@push unshadowed, $models:ident, $push_u:ident, $spec:ident) => { $push_u(&mut $models, $spec); };
    (@push always, $models:ident, $_push_u:ident, $spec:ident) => { $models.push($spec); };
}

/// Resolves the [`Preload`] policy for `tensa serve` so `--preload` loads only explicitly
/// requested `ModelManager`-managed models (and never tries to preload eager `--lm-model`
/// routes or unrelated auto-discovered checkpoints in `HF_HOME`, `clade:RES-312`).
pub fn resolve_serve_preload(args: &ServeArgs) -> Preload {
    if !args.preload {
        return Preload::None;
    }
    let (llm, media, extra) = (&args.llm, &args.media, &args.extra);
    let mut managed_ids: Vec<String> = args
        .models
        .iter()
        .filter_map(|raw| parse_model_arg(raw).ok())
        .map(|parsed| derive_model_ids(&parsed).0)
        .collect();

    push_preloads! {
        managed_ids,
        #[cfg(feature = "qwen4")] (llm.qwen4_model_dir, llm.qwen4_model_id),
        #[cfg(feature = "gemma4")] (llm.gemma4_model_dir, llm.gemma4_model_id),
        #[cfg(feature = "inkling2")] (llm.inkling2_model_dir, llm.inkling2_model_id),
        #[cfg(feature = "nemotron")] (llm.nemotron_model_dir, llm.nemotron_model_id),
        #[cfg(feature = "asr")] (media.asr_model_dir, media.asr_model_id),
        #[cfg(feature = "tts")] (media.tts_model, media.tts_model_id),
        #[cfg(feature = "indextts")] (media.indextts_model_dir, media.indextts_model_id),
        #[cfg(feature = "cosyvoice3")] (media.cosyvoice3_model_dir, media.cosyvoice3_model_id),
        #[cfg(feature = "f5tts")] (media.f5tts_model_dir, media.f5tts_model_id),
        #[cfg(feature = "music")] (media.music_model_dir, media.music_model_id),
        #[cfg(feature = "video")] (media.video_model_dir, media.video_model_id),
        #[cfg(feature = "video")] (media.wan_model_dir, media.wan_model_id),
        #[cfg(feature = "image")] (media.image_model_dir, media.image_model_id),
        #[cfg(feature = "svg")] (media.svg_model_dir, media.svg_model_id),
        #[cfg(feature = "decide")] (extra.decider_model_dir, extra.decider_model_id),
        #[cfg(feature = "embed")] (extra.embed_model_dir, extra.embed_model_id),
        #[cfg(feature = "rerank")] (extra.rerank_model_dir, extra.rerank_model_id),
    }

    if !managed_ids.is_empty() {
        Preload::Models(managed_ids)
    } else if extra.lm_model.is_some() {
        Preload::None
    } else {
        Preload::Recommended
    }
}

/// Resolve startup flags and offline cache candidates before opening the runtime.
pub async fn resolve_serve_models(args: &ServeArgs) -> Result<Vec<ModelSpec>> {
    let (llm, media, extra) = (&args.llm, &args.media, &args.extra);
    let kv_mode = parse_kv_cache_arg(&llm.kv_cache)?;
    #[cfg(feature = "mla")]
    host::blueprint_lm::set_default_kv_quant_mode(host::blueprint_lm::to_kv_quant_mode(kv_mode));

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
        let registry = host::builtin_registry_with_kv_mode(kv_mode);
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
    let push_if_unshadowed = |models: &mut Vec<ModelSpec>, spec: ModelSpec| {
        if !(spec.is_auto_discovered()
            && (spec.id().is_some_and(|id| explicit_ids.contains(id))
                || spec
                    .capability_group()
                    .is_some_and(|g| explicit_groups.contains(&g))))
        {
            models.push(spec);
        }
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
        let spec = build_qwen4_spec(args, model_dir, tok_path, chat_tmpl)?;
        if qwen_explicit {
            models.push(spec);
        } else if let Some(valid) = validate_autodiscovered_candidate(spec)? {
            push_if_unshadowed(&mut models, valid);
        }
    }

    resolve_families! {
        models = models,
        unshadowed = push_if_unshadowed;
        #[cfg(feature = "gemma4")]
        unshadowed(llm.gemma4_model_dir.clone(), cached_hf_snapshots(GEMMA4_DISCOVERY_REPOS), |dir| {
            Ok(host::Gemma4::new(&llm.gemma4_model_id, dir)
                .quant(llm.gemma4_quant.parse().map_err(anyhow::Error::msg)?)
                .vision(!llm.gemma4_no_vision)
                .into())
        }),
        #[cfg(feature = "inkling2")]
        unshadowed(llm.inkling2_model_dir.clone(), cached_hf_snapshots(INKLING2_DISCOVERY_REPOS), |dir| {
            Ok(host::Inkling2::new(&llm.inkling2_model_id, dir)
                .kv_bits(llm.inkling2_kv_bits.parse().map_err(anyhow::Error::msg)?)
                .max_context(llm.inkling2_max_context)
                .requant(llm.inkling2_requant.parse().map_err(anyhow::Error::msg)?)
                .mtp(!llm.inkling2_no_mtp)
                .vision(!llm.inkling2_no_vision)
                .into())
        }),
        #[cfg(feature = "nemotron")]
        unshadowed(llm.nemotron_model_dir.clone(), cached_hf_snapshots(NEMOTRON_DISCOVERY_REPOS), |dir| {
            Ok(host::Nemotron::new(&llm.nemotron_model_id, dir)
                .kv_bits(llm.nemotron_kv_bits.parse().map_err(anyhow::Error::msg)?)
                .max_context(llm.nemotron_max_context)
                .prefix_slots(llm.nemotron_prefix_slots)
                .into())
        }),
        #[cfg(feature = "asr")]
        always(media.asr_model_dir.clone(), cached_hf_snapshots(&[serve::NANO_MODEL, serve::FULL_MODEL]), |dir| {
            let mut s = host::CohereAsr::new(&media.asr_model_id, dir);
            if let Some(p) = &media.asr_lora { s = s.lora(p); }
            Ok(s.into())
        }),
        #[cfg(feature = "indextts")]
        always(media.indextts_model_dir.clone(), serve::index_tts_dir(), |dir| {
            Ok(host::IndexTts::new(&media.indextts_model_id, dir).into())
        }),
        #[cfg(feature = "music")]
        always(media.music_model_dir.clone(), resolve_music(), |dir| {
            Ok(host::AceMusic::new(&media.music_model_id, dir).into())
        }),
        #[cfg(feature = "music")]
        always(None, resolve_groova_music(), |dir| {
            Ok(host::GroovaMusic::new("groova-music", dir).into())
        }),
        #[cfg(feature = "video")]
        always(media.video_model_dir.clone(), resolve_ltx(), |dir| {
            Ok(host::Ltx::new(&media.video_model_id, dir).into())
        }),
        #[cfg(feature = "image")]
        always(
            media.image_model_dir.clone(),
            crate::hub::find_cached_hf_snapshot_with_files(serve::FLUX_REPO, &["flux1-schnell.safetensors"]),
            |dir| Ok(host::FluxSchnell::new(&media.image_model_id, dir).into()),
        ),
        #[cfg(feature = "svg")]
        always(media.svg_model_dir.clone(), crate::hub::find_cached_hf_snapshot(serve::SVG_REPO), |dir| {
            let precision = match media.svg_precision.trim().to_ascii_lowercase().as_str() {
                "bf16" => host::SvgPrecision::Bf16,
                "q4" => host::SvgPrecision::Q4,
                _ => host::SvgPrecision::Q8,
            };
            Ok(host::UnlimitedSvg::new(&media.svg_model_id, dir).precision(precision).into())
        }),
    }

    #[cfg(feature = "tts")]
    let has_voxcpm = resolve_voxcpm(media, &mut models)?;
    #[cfg(not(feature = "tts"))]
    let has_voxcpm = false;

    #[cfg(feature = "cosyvoice3")]
    let has_cosyvoice3 = match resolve_explicit_or_discovered(
        media.cosyvoice3_model_dir.clone(),
        cached_hf_snapshots(COSYVOICE3_DISCOVERY_REPOS),
        |dir| Ok(host::CosyVoice3::new(&media.cosyvoice3_model_id, dir).into()),
    )? {
        Some(spec) => {
            models.push(spec);
            true
        }
        None => false,
    };
    #[cfg(not(feature = "cosyvoice3"))]
    let has_cosyvoice3 = false;

    #[cfg(feature = "f5tts")]
    if serve::f5_tts_vocos_file(media.f5tts_vocos_path.as_deref()).is_some()
        && let Some(spec) = resolve_explicit_or_discovered(
            media.f5tts_model_dir.clone(),
            serve::f5_tts_dir(),
            |dir| {
                let mut s = host::F5Tts::new(&media.f5tts_model_id, dir);
                if let Some(ref vp) = media.f5tts_vocos_path {
                    s = s.vocos_path(vp);
                }
                if let Some(ref lp) = media.f5tts_lora {
                    s = s.lora(lp);
                }
                Ok(s.into())
            },
        )?
    {
        models.push(spec);
    }

    #[cfg(feature = "video")]
    {
        models.extend(resolve_wan(args));
        models.extend(resolve_movieroll(args));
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

    #[cfg(any(feature = "decide", feature = "embed", feature = "rerank"))]
    let push_daemon = |models: &mut Vec<ModelSpec>, group: &str, plugin: serve::DaemonPlugin| {
        if !explicit_groups.iter().any(|g| g.as_str() == group) {
            models.push(plugin.into());
        }
    };
    #[cfg(feature = "decide")]
    push_daemon(
        &mut models,
        CapabilityGroup::DECIDE,
        serve::DaemonPlugin::Decide(
            extra.decider_model_dir.clone(),
            extra.decider_model_id.clone(),
            adapters,
        ),
    );
    #[cfg(feature = "embed")]
    push_daemon(
        &mut models,
        CapabilityGroup::EMBED,
        serve::DaemonPlugin::Embed(
            extra.embed_model_dir.clone(),
            extra.embed_model_id.clone(),
            !extra.embed_no_vision,
        ),
    );
    #[cfg(feature = "rerank")]
    push_daemon(
        &mut models,
        "rerank",
        serve::DaemonPlugin::Rerank(
            extra.rerank_model_dir.clone(),
            extra.rerank_model_id.clone(),
        ),
    );

    #[cfg(feature = "train")]
    models.push(host::Training::new().into());
    Ok(models)
}

#[cfg(feature = "qwen4")]
fn build_qwen4_spec(
    args: &ServeArgs,
    model_dir: PathBuf,
    tok_path: PathBuf,
    chat_tmpl: Option<PathBuf>,
) -> Result<ModelSpec> {
    macro_rules! apply_opt {
        ($spec:ident, $( $opt:expr => $m:ident ),* $(,)?) => {
            $( if let Some(v) = $opt { $spec = $spec.$m(v); } )*
        };
    }
    let llm = &args.llm;
    let mut spec = host::Qwen4::new(&llm.qwen4_model_id, model_dir)
        .tokenizer(tok_path)
        .bind(args.resolved_bind());
    apply_opt!(
        spec,
        chat_tmpl => chat_template,
        llm.config.as_ref() => config,
        llm.qwen4_paged_kv_threshold => paged_kv_threshold,
        llm.qwen4_kv_hot_tokens => kv_hot_tokens,
        llm.qwen4_kv_spill_dir.as_ref() => kv_spill_dir,
        llm.qwen4_kv_snapshot_dir.as_ref() => kv_snapshot_dir,
        llm.dflash2_dir.as_ref() => dflash2_dir,
        llm.dflash2_format.as_ref() => dflash2_format,
    );
    if let Some(v) = &llm.dense_bits {
        spec = spec.dense_bits(v.parse().map_err(anyhow::Error::msg)?);
    }
    if let Some(v) = &llm.qwen4_paged_kv {
        spec = spec.paged_kv(v.parse().map_err(anyhow::Error::msg)?);
    }
    if llm.ple_disk {
        spec = spec.ple_disk(true);
    }
    Ok(spec.into())
}

#[cfg(feature = "tts")]
fn resolve_voxcpm(
    media: &crate::serve_args::ServeMediaArgs,
    models: &mut Vec<ModelSpec>,
) -> Result<bool> {
    let attach = |s: host::VoxCpm| match &media.tts_lora {
        Some(p) => s.lora(p),
        None => s,
    };
    if let Some(explicit) = media.tts_model.as_deref() {
        let expanded = serve::expand_model_shorthand(explicit);
        let path = PathBuf::from(&expanded);
        let cached = if path.is_dir() {
            Some(path)
        } else {
            crate::hub::find_cached_hf_snapshot(&expanded)
        };
        models.push(
            attach(host::VoxCpm::for_serve(
                &media.tts_model_id,
                expanded,
                cached,
            ))
            .into(),
        );
        return Ok(true);
    }
    for &repo in VOXCPM_DISCOVERY_REPOS {
        let Some(dir) = crate::hub::find_cached_hf_snapshot(repo) else {
            continue;
        };
        let spec = attach(host::VoxCpm::for_serve(
            &media.tts_model_id,
            repo.to_owned(),
            Some(dir),
        ));
        if let Some(valid) = validate_autodiscovered_candidate(spec.into())? {
            models.push(valid);
            return Ok(true);
        }
    }
    Ok(false)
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
        let (n, p) = named_dir(raw, "--lm-adapter")?;
        spec = spec.adapter(n, p);
    }
    for raw in &extra.lm_cartridges {
        let (n, p) = named_dir(raw, "--lm-cartridge")?;
        spec = spec.cartridge(n, p);
    }
    for raw in &extra.lm_routers {
        let (n, p) = named_dir(raw, "--lm-router")?;
        spec = spec.router(n, p);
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
    for preset in QWEN4_PRESET_ORDER {
        if let Ok(r) =
            resolve_or_download_model(preset, explicit_tok.as_deref(), None, &hub_opts).await
            && r.from_cache
        {
            return Some((r.model_dir, r.tokenizer_path?, r.chat_template_path));
        }
    }
    None
}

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

#[cfg(feature = "tts")]
const VOXCPM_DISCOVERY_REPOS: &[&str] = &[
    "mlx-community/VoxCPM2-8bit",
    "mlx-community/VoxCPM2-4bit",
    "mlx-community/VoxCPM2-bf16",
];

#[cfg(feature = "cosyvoice3")]
const COSYVOICE3_DISCOVERY_REPOS: &[&str] = &[
    "mlx-community/Fun-CosyVoice3-0.5B-2512-8bit",
    "mlx-community/Fun-CosyVoice3-0.5B-2512-4bit",
    "mlx-community/Fun-CosyVoice3-0.5B-2512-fp16",
];

#[cfg(any(
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr",
    feature = "cosyvoice3"
))]
fn cached_hf_snapshots<'a>(repos: &'a [&'a str]) -> impl Iterator<Item = PathBuf> + 'a {
    repos
        .iter()
        .filter_map(|r| crate::hub::find_cached_hf_snapshot(r))
}

#[cfg(any(feature = "music", feature = "video"))]
fn non_empty_env_path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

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

#[cfg(any(feature = "music", feature = "video"))]
fn discover_legacy_or_hf(
    env_var: &str,
    sentinel: &str,
    repo: &str,
    req_file_sets: &[&[&str]],
    legacy_dirs: Vec<PathBuf>,
) -> Option<PathBuf> {
    if let Some(path) = non_empty_env_path(env_var)
        && path.join(sentinel).is_file()
    {
        return Some(path);
    }
    for req_files in req_file_sets {
        if let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(repo, req_files) {
            return Some(hf_dir);
        }
    }
    for legacy in &legacy_dirs {
        for req_files in req_file_sets {
            if let Some(migrated) =
                crate::hub::migrate_legacy_model_dir_to_hf_cache(legacy, repo, req_files)
            {
                return Some(migrated);
            }
        }
    }
    legacy_dirs.into_iter().find(|p| p.join(sentinel).is_file())
}

#[cfg(feature = "music")]
fn resolve_music() -> Option<PathBuf> {
    let mut legacy = vec![serve::music_dir()];
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        legacy.extend([
            home.join(".acemusic/models/ACE-Music-V1-Flash"),
            home.join("Library/Caches/ace-music/models/ace-music-v1-flash"),
            home.join(".cache/ace-music/models/ace-music-v1-flash"),
            home.join("models/ACE-Music-V1-Flash"),
        ]);
    }
    discover_legacy_or_hf(
        "ACEMUSIC_MODELS_DIR",
        "config.json",
        serve::MUSIC_REPO,
        &[
            crate::hub::ACE_MUSIC_REQUIRED_FILES,
            crate::hub::ACE_MUSIC_BF16_REQUIRED_FILES,
        ],
        legacy,
    )
}

#[cfg(feature = "music")]
fn resolve_groova_music() -> Option<PathBuf> {
    if let Some(path) = non_empty_env_path("GROOVA_MODELS_DIR")
        && crate::hub::GROOVA_MUSIC_REQUIRED_FILES
            .iter()
            .all(|rel| path.join(rel).is_file())
    {
        return Some(path);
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
    discover_legacy_or_hf(
        "LTX_MODELS_DIR",
        serve::DIT_DISTILLED_REL,
        serve::LTX_REPO,
        &[&ltx_min_files],
        vec![serve::ltx_dir()],
    )
}

#[cfg(feature = "video")]
fn resolve_wan(args: &ServeArgs) -> Vec<ModelSpec> {
    const MIN_A14B: &[&str] = &[
        "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "split_files/vae/wan_2.1_vae.safetensors",
    ];
    let tok_fallback = crate::hub::find_cached_hf_snapshot_with_files(
        crate::hub::WAN_UMT5_TOKENIZER_REPO,
        &["tokenizer.json"],
    )
    .map(|d| d.join("tokenizer.json"));
    let build = |id: &str, dir: PathBuf, variant: host::WanVariant| {
        let mut s = host::Wan::new(id, dir).variant(variant);
        if let Some(p) = &tok_fallback {
            s = s.tokenizer_fallback(p);
        }
        s
    };
    let mut registered = Vec::new();
    if let Some(dir) = args
        .media
        .wan_model_dir
        .clone()
        .or_else(|| non_empty_env_path("WAN_MODELS_DIR"))
        && let Ok(spec) =
            build(&args.media.wan_model_id, dir, host::WanVariant::Auto).resolve_for_serve()
    {
        registered.push(spec.into());
    }
    for (id, req_files, variant) in [
        ("wan-2.2-fp8", MIN_A14B, host::WanVariant::I2vA14b),
        (
            "wan-2.2-5b",
            crate::hub::WAN_22_5B_REQUIRED_FILES,
            host::WanVariant::Ti2v5b,
        ),
    ] {
        if !registered.iter().any(|s: &ModelSpec| s.id() == Some(id))
            && let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
                crate::hub::WAN_22_HF_REPO,
                req_files,
            )
            && (hf_dir.join("tokenizer.json").is_file() || tok_fallback.is_some())
        {
            registered.push(ModelSpec::from(build(id, hf_dir, variant)).auto_discovered());
        }
    }
    registered
}

#[cfg(feature = "video")]
fn resolve_movieroll(args: &ServeArgs) -> Vec<ModelSpec> {
    let shared_root = args
        .media
        .movieroll_shared_root
        .clone()
        .or_else(|| non_empty_env_path("MOVIEROLL_SHARED_ROOT"));
    let build = |id: &str, dir: PathBuf| {
        let mut s = host::MovieRoll::new(id, dir);
        if let Some(ref root) = shared_root {
            s = s.shared_root(root);
        }
        s
    };
    let mut registered = Vec::new();
    if let Some(dir) = args
        .media
        .movieroll_model_dir
        .clone()
        .or_else(|| non_empty_env_path("MOVIEROLL_MODELS_DIR"))
    {
        registered.push(build(&args.media.movieroll_model_id, dir).into());
    }
    for (id, req_files, subdir) in [
        (
            "movieroll-t2v-int8",
            crate::hub::MOVIEROLL_T2V_INT8_REQUIRED_FILES,
            "distilled/t2v-int8",
        ),
        (
            "movieroll-i2v-int8",
            crate::hub::MOVIEROLL_I2V_INT8_REQUIRED_FILES,
            "distilled/i2v-int8",
        ),
    ] {
        if !registered.iter().any(|s: &ModelSpec| s.id() == Some(id))
            && let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
                crate::hub::MOVIEROLL_HF_REPO,
                req_files,
            )
        {
            registered.push(ModelSpec::from(build(id, hf_dir.join(subdir))).auto_discovered());
        }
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

        let discovered = super::resolve_explicit_or_discovered(
            None,
            [incomplete.clone(), complete.clone()],
            |path| Ok(tensa_server_builtins::Nemotron::new("nemotron", path).into()),
        )?
        .expect("complete candidate should be selected");
        assert!(discovered.is_auto_discovered());
        assert_eq!(discovered.path(), Some(complete.as_path()));
        assert_eq!(discovered.family(), Some("nemotron"));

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

        let bare = parse_serve(&["tensa", "serve", "--preload"]);
        assert!(matches!(
            super::resolve_serve_preload(&bare),
            Preload::Recommended
        ));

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
