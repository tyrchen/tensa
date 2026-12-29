//! Daemon model discovery, CLI overrides, and legacy cache migration.
//! Resolved checkpoints use the server's shared built-in adapters.
#![forbid(unsafe_code)]

use std::path::PathBuf;

use anyhow::{Context, Result};
use tensa_server::host::ModelSpec;
use tensa_server_builtins::{self as host, serve};

use crate::ServeArgs;
#[cfg(feature = "qwen4")]
use crate::hub::{HubOptions, resolve_or_download_model};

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
        if let Some(value) = &llm.ane_prefill {
            spec = spec.ane_prefill(value.parse().map_err(anyhow::Error::msg)?);
        }
        models.push(spec.into());
    }
    #[cfg(feature = "gemma4")]
    if let Some(dir) = llm.gemma4_model_dir.clone().or_else(|| {
        GEMMA4_DISCOVERY_REPOS
            .iter()
            .find_map(|repo| crate::hub::find_cached_hf_snapshot(repo))
    }) {
        models.push(
            host::Gemma4::new(&llm.gemma4_model_id, dir)
                .quant(llm.gemma4_quant.parse().map_err(anyhow::Error::msg)?)
                .vision(!llm.gemma4_no_vision)
                .into(),
        );
    }
    #[cfg(feature = "inkling2")]
    if let Some(dir) = llm.inkling2_model_dir.clone().or_else(|| {
        INKLING2_DISCOVERY_REPOS
            .iter()
            .find_map(|repo| crate::hub::find_cached_hf_snapshot(repo))
    }) {
        models.push(
            host::Inkling2::new(&llm.inkling2_model_id, dir)
                .kv_bits(llm.inkling2_kv_bits.parse().map_err(anyhow::Error::msg)?)
                .max_context(llm.inkling2_max_context)
                .requant(llm.inkling2_requant.parse().map_err(anyhow::Error::msg)?)
                .mtp(!llm.inkling2_no_mtp)
                .vision(!llm.inkling2_no_vision)
                .into(),
        );
    }
    #[cfg(feature = "nemotron")]
    if let Some(dir) = llm.nemotron_model_dir.clone().or_else(|| {
        NEMOTRON_DISCOVERY_REPOS
            .iter()
            .find_map(|repo| crate::hub::find_cached_hf_snapshot(repo))
    }) {
        models.push(
            host::Nemotron::new(&llm.nemotron_model_id, dir)
                .kv_bits(llm.nemotron_kv_bits.parse().map_err(anyhow::Error::msg)?)
                .max_context(llm.nemotron_max_context)
                .prefix_slots(llm.nemotron_prefix_slots)
                .into(),
        );
    }
    #[cfg(feature = "asr")]
    if let Some(dir) = media
        .asr_model_dir
        .clone()
        .or_else(|| crate::hub::find_cached_hf_snapshot(serve::NANO_MODEL))
        .or_else(|| crate::hub::find_cached_hf_snapshot(serve::FULL_MODEL))
    {
        let mut spec = host::CohereAsr::new(&media.asr_model_id, dir);
        if let Some(path) = &media.asr_lora {
            spec = spec.lora(path);
        }
        models.push(spec.into());
    }
    #[cfg(feature = "tts")]
    if let Some((source, cached)) = resolve_voxcpm(media.tts_model.as_deref()) {
        let mut spec = host::VoxCpm::for_serve(&media.tts_model_id, source, cached);
        if let Some(path) = &media.tts_lora {
            spec = spec.lora(path);
        }
        models.push(spec.into());
    }
    #[cfg(feature = "indextts")]
    if let Some(dir) = media
        .indextts_model_dir
        .clone()
        .or_else(serve::index_tts_dir)
    {
        models.push(host::IndexTts::new(&media.indextts_model_id, dir).into());
    }
    #[cfg(feature = "cosyvoice3")]
    let has_cosyvoice3 = if let Some(dir) = media
        .cosyvoice3_model_dir
        .clone()
        .or_else(resolve_cosyvoice3)
    {
        models.push(host::CosyVoice3::new(&media.cosyvoice3_model_id, dir).into());
        true
    } else {
        false
    };
    #[cfg(not(feature = "cosyvoice3"))]
    let has_cosyvoice3 = false;
    #[cfg(feature = "f5tts")]
    if let Some(dir) = media.f5tts_model_dir.clone().or_else(serve::f5_tts_dir)
        && serve::f5_tts_vocos_file(media.f5tts_vocos_path.as_deref()).is_some()
    {
        let mut spec = host::F5Tts::new(&media.f5tts_model_id, dir);
        if let Some(ref vp) = media.f5tts_vocos_path {
            spec = spec.vocos_path(vp);
        }
        if let Some(ref lp) = media.f5tts_lora {
            spec = spec.lora(lp);
        }
        models.push(spec.into());
    }
    #[cfg(feature = "music")]
    if let Some(dir) = media.music_model_dir.clone().or_else(resolve_music) {
        models.push(host::AceMusic::new(&media.music_model_id, dir).into());
    }
    #[cfg(feature = "video")]
    {
        if let Some(dir) = media.video_model_dir.clone().or_else(resolve_ltx) {
            models.push(host::Ltx::new(&media.video_model_id, dir).into());
        }
        models.extend(resolve_wan(args));
    }
    #[cfg(feature = "image")]
    if let Some(dir) = media.image_model_dir.clone().or_else(|| {
        crate::hub::find_cached_hf_snapshot_with_files(
            serve::FLUX_REPO,
            &["flux1-schnell.safetensors"],
        )
    }) {
        models.push(host::FluxSchnell::new(&media.image_model_id, dir).into());
    }
    #[cfg(feature = "svg")]
    if let Some(dir) = media
        .svg_model_dir
        .clone()
        .or_else(|| crate::hub::find_cached_hf_snapshot(serve::SVG_REPO))
    {
        let precision = match media.svg_precision.trim().to_ascii_lowercase().as_str() {
            "bf16" => host::SvgPrecision::Bf16,
            "q4" => host::SvgPrecision::Q4,
            _ => host::SvgPrecision::Q8,
        };
        models.push(
            host::UnlimitedSvg::new(&media.svg_model_id, dir)
                .precision(precision)
                .into(),
        );
    }
    #[cfg(feature = "realtime")]
    {
        let realtime_tts_id = media.realtime_tts_model_id.clone().unwrap_or_else(|| {
            if has_cosyvoice3 && media.tts_model.is_none() && resolve_voxcpm(None).is_none() {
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
    models.push(
        serve::DaemonPlugin::Decide(
            extra.decider_model_dir.clone(),
            extra.decider_model_id.clone(),
            adapters,
        )
        .into(),
    );
    #[cfg(feature = "embed")]
    models.push(
        serve::DaemonPlugin::Embed(
            extra.embed_model_dir.clone(),
            extra.embed_model_id.clone(),
            !extra.embed_no_vision,
        )
        .into(),
    );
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

#[cfg(feature = "tts")]
fn resolve_voxcpm(explicit: Option<&str>) -> Option<(String, Option<PathBuf>)> {
    if let Some(spec) = explicit {
        let expanded = serve::expand_model_shorthand(spec);
        let path = PathBuf::from(&expanded);
        let cached = if path.is_dir() {
            Some(path)
        } else {
            crate::hub::find_cached_hf_snapshot(&expanded)
        };
        return Some((expanded, cached));
    }
    [
        "mlx-community/VoxCPM2-8bit",
        "mlx-community/VoxCPM2-4bit",
        "mlx-community/VoxCPM2-bf16",
    ]
    .into_iter()
    .find_map(|repo| {
        crate::hub::find_cached_hf_snapshot(repo).map(|dir| (repo.to_owned(), Some(dir)))
    })
}

#[cfg(feature = "cosyvoice3")]
fn resolve_cosyvoice3() -> Option<PathBuf> {
    [
        "mlx-community/Fun-CosyVoice3-0.5B-2512-8bit",
        "mlx-community/Fun-CosyVoice3-0.5B-2512-4bit",
        "mlx-community/Fun-CosyVoice3-0.5B-2512-fp16",
    ]
    .into_iter()
    .find_map(crate::hub::find_cached_hf_snapshot)
}

#[cfg(feature = "music")]
fn resolve_music() -> Option<PathBuf> {
    if let Some(env_dir) = std::env::var_os("ACEMUSIC_MODELS_DIR").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(env_dir);
        if path.join("config.json").is_file() {
            return Some(path);
        }
    }
    if let Some(hf_dir) = crate::hub::find_cached_hf_snapshot_with_files(
        serve::MUSIC_REPO,
        crate::hub::ACE_MUSIC_REQUIRED_FILES,
    ) {
        return Some(hf_dir);
    }
    let mut legacy_candidates = vec![serve::music_dir()];
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        legacy_candidates.push(home.join(".acemusic/models/ACE-Music-V1-Flash"));
        legacy_candidates.push(home.join("Library/Caches/ace-music/models/ace-music-v1-flash"));
        legacy_candidates.push(home.join(".cache/ace-music/models/ace-music-v1-flash"));
        legacy_candidates.push(home.join("models/ACE-Music-V1-Flash"));
    }
    for legacy in &legacy_candidates {
        if let Some(migrated) = crate::hub::migrate_legacy_model_dir_to_hf_cache(
            legacy,
            serve::MUSIC_REPO,
            crate::hub::ACE_MUSIC_REQUIRED_FILES,
        ) {
            return Some(migrated);
        }
    }
    legacy_candidates
        .into_iter()
        .find(|p| p.join("config.json").is_file())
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
            registered.push(resolve("wan-2.2-fp8", hf_dir, host::WanVariant::I2vA14b).into());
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
        registered.push(resolve("wan-2.2-5b", hf_dir, host::WanVariant::Ti2v5b).into());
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
}
