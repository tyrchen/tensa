//! Built-in offline Hugging Face Hub [`CheckpointDetector`] implementations for all model
//! families including `DeepSeek-V2/V3/Moonlight` (MLA-LM), `Z-Image-Turbo`, `Qwen3-Embedding-*`,
//! and `Qwen3-Reranker-*` (`clade:RFC-157`, `clade:DES-522`, `clade:DES-604`).
#![forbid(unsafe_code)]

mod encoder;
pub(crate) mod gguf;
mod qwen3_specialized;
mod vlm;

use std::{path::Path, sync::Arc};

use serde::Deserialize;
use tensa_server::host::{
    CheckpointDetector, Family, HfCache, ModelSpec, has_complete_safetensors, is_populated_file,
    read_small_file, valid_tree_depth,
};

#[cfg(feature = "rerank")]
pub(crate) use self::qwen3_specialized::Qwen3SpecializedAdapter;
use self::qwen3_specialized::classify_qwen3_specialized_from_config;
#[cfg(all(feature = "embed", feature = "rerank"))]
pub use self::qwen3_specialized::{
    DEFAULT_QWEN3_EMBED_MAX_KV_SLOTS, Qwen3EmbedLoader, Qwen3EmbedderBackend,
};
pub use self::{
    encoder::{
        EncoderCheckpointKind, detect_encoder_checkpoint, detect_encoder_checkpoint_with_hint,
    },
    qwen3_specialized::{Qwen3SpecializedKind, detect_qwen3_specialized},
    vlm::{is_blueprint_vlm_checkpoint, is_blueprint_vlm_checkpoint_with_hint},
};

#[derive(Deserialize)]
pub(crate) struct MinimalTextConfig {
    pub(crate) model_type: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct MinimalCheckpointConfig {
    pub(crate) model_type: Option<String>,
    #[serde(default)]
    pub(crate) architectures: Vec<String>,
    #[serde(default)]
    pub(crate) is_causal: Option<bool>,
    #[serde(default)]
    pub(crate) text_config: Option<MinimalTextConfig>,
}

/// Core files required by `tensa_ace_music::core::ModelManifest::load` regardless of LM precision.
pub(crate) const ACE_MUSIC_BASE_FILES: &[&str] = &[
    "config.json",
    "decoder/config.json",
    "decoder/weights.safetensors",
    "dit/config.json",
    "dit/tokenizer/tokenizer.json",
    "dit/weights.safetensors",
];

/// Files required by `tensa_ace_music::core::ModelManifest::load` and pipeline tokenizer loading.
pub const ACE_MUSIC_REQUIRED_FILES: &[&str] = &[
    "config.json",
    "decoder/config.json",
    "decoder/weights.safetensors",
    "dit/config.json",
    "dit/tokenizer/tokenizer.json",
    "dit/weights.safetensors",
    "lm/loop/config.json",
    "lm/loop/weights.safetensors",
    "lm/model.safetensors",
    "lm/tokenizer.json",
];

pub(crate) fn has_ace_music_lm(has: impl Fn(&str) -> bool) -> bool {
    ["lm", "lm-mlx-4bit"].into_iter().any(|dir| {
        has(&format!("{dir}/loop/config.json"))
            && has(&format!("{dir}/loop/weights.safetensors"))
            && has(&format!("{dir}/model.safetensors"))
            && has(&format!("{dir}/tokenizer.json"))
    })
}

/// Files required by `tensa_groova::ResolvedCheckpoint::load` (`clade:RFC-174`).
pub const GROOVA_MUSIC_REQUIRED_FILES: &[&str] = &[
    "config.json",
    "groova/config.json",
    "groova/model.safetensors",
    "groova/tokenizer.json",
    "groova/tokenizer_config.json",
    "msvae/bigvgan_v2_48khz_25hz_base_vae64.json",
    "msvae/model.safetensors",
];

/// Creates an [`HfCache`] pre-wired with all compiled built-in family detectors.
#[must_use]
pub fn hf_cache(root: impl Into<std::path::PathBuf>) -> HfCache {
    HfCache::new(root).with_detectors(all_detectors())
}

/// Returns the ordered list of all built-in [`CheckpointDetector`]s derived directly from
/// [`crate::plugin::builtin_registry`].
#[must_use]
pub fn all_detectors() -> Vec<Arc<dyn CheckpointDetector>> {
    crate::plugin::builtin_registry().to_detectors()
}

/// Offline detector for declarative Blueprint LM checkpoints (`llama`, `mistral`, `qwen2`,
/// `qwen3`, `qwen3_moe`, `mixtral`, `glm4`, `chatglm`, `gemma2`, `gemma3`, and matching GGUF
/// architectures) without reading any weight payloads.
///
/// Explicitly excludes specialized flagship families (`qwen4`, `gemma4`, `nemotron_h`,
/// `inkling2_loop`, `deepseek_v2`/`deepseek_v3`/`moonlight`), `Qwen3-Embedding`/`Qwen3-Reranker`,
/// and sequence classification models.
#[must_use]
pub fn is_blueprint_lm_checkpoint_with_hint(hint_name: &str, dir: &Path) -> bool {
    if is_blueprint_vlm_checkpoint_with_hint(hint_name, dir) {
        return false;
    }
    let has = |name: &str| is_populated_file(&dir.join(name));
    if !has("tokenizer.json") {
        return false;
    }
    if has("config.json")
        && has_complete_safetensors(dir)
        && let Some(cfg_bytes) = read_small_file(&dir.join("config.json"), 1 << 20)
        && let Ok(cfg) = serde_json::from_slice::<MinimalCheckpointConfig>(&cfg_bytes)
    {
        if classify_qwen3_specialized_from_config(hint_name, dir, &cfg).is_some() {
            return false;
        }
        if cfg
            .architectures
            .iter()
            .any(|a| a.contains("ForSequenceClassification"))
        {
            return false;
        }
        let mt = cfg
            .text_config
            .as_ref()
            .and_then(|t| t.model_type.as_deref())
            .or(cfg.model_type.as_deref());
        if let Some(raw_mt) = mt {
            let low = raw_mt.trim().to_ascii_lowercase();
            if matches!(
                low.as_str(),
                "llama"
                    | "llama4"
                    | "llama4_text"
                    | "smollm"
                    | "smollm3"
                    | "mistral"
                    | "mistral3"
                    | "qwen2"
                    | "qwen3"
                    | "qwen3_moe"
                    | "qwen2_moe"
                    | "mixtral"
                    | "glm4"
                    | "glm"
                    | "chatglm"
                    | "gemma2"
                    | "gemma3"
                    | "gemma3_text"
            ) {
                return true;
            }
        }
    }
    gguf::is_blueprint_gguf_dir(dir, true)
}

/// Convenience wrapper around [`is_blueprint_lm_checkpoint_with_hint`] using the directory name as
/// the hint.
#[must_use]
pub fn is_blueprint_lm_checkpoint(dir: &Path) -> bool {
    let hint = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
    is_blueprint_lm_checkpoint_with_hint(hint, dir)
}

/// Offline detector for DeepSeek-V2 / DeepSeek-V3 / Moonlight MLA-LM checkpoints (SafeTensors or
/// GGUF `deepseek2`) without reading any weight payloads.
#[must_use]
pub fn is_mla_lm_checkpoint(dir: &Path) -> bool {
    let has = |name: &str| is_populated_file(&dir.join(name));
    if !has("tokenizer.json") {
        return false;
    }
    if has("config.json")
        && has_complete_safetensors(dir)
        && let Some(cfg_bytes) = read_small_file(&dir.join("config.json"), 1 << 20)
        && let Ok(cfg) = serde_json::from_slice::<MinimalCheckpointConfig>(&cfg_bytes)
        && matches!(
            cfg.model_type.as_deref(),
            Some("deepseek_v2" | "deepseek_v3" | "moonlight")
        )
    {
        return true;
    }
    gguf::is_mla_lm_gguf_dir(dir, true)
}

pub(crate) fn detect_family(id: &str, dir: &Path) -> Option<Family> {
    #[derive(Deserialize)]
    struct Config {
        model_type: Option<String>,
    }
    let name = id
        .rsplit("--")
        .next()?
        .to_ascii_lowercase()
        .replace(['-', '_', '.'], "");
    for (prefix, family) in [
        ("strandsdecider", Family::StrandsDecider),
        ("embeddinggemma2", Family::EmbeddingGemma2),
        ("realtime1miniatd", Family::FishAtd),
        ("realtime1minithinker", Family::FishThinker),
        ("llada30live", Family::Llada3Live),
        ("llada3live", Family::Llada3Live),
        ("coheretranscribe", Family::CohereAsr),
        ("voxcpm", Family::VoxCpm),
        ("indextts", Family::IndexTts),
        ("funcosyvoice3", Family::CosyVoice3),
        ("cosyvoice3", Family::CosyVoice3),
        ("f5tts", Family::F5Tts),
        ("acemusic", Family::AceMusic),
        ("groovamusic", Family::GroovaMusic),
        ("ltx", Family::Ltx),
        ("wan22", Family::Wan),
        ("movieroll", Family::MovieRoll),
        ("flux1schnell", Family::FluxSchnell),
        ("unlimitedsvg", Family::UnlimitedSvg),
    ] {
        if name.starts_with(prefix) {
            return Some(family);
        }
    }
    if is_populated_file(&dir.join("flux1-schnell.safetensors"))
        && is_populated_file(&dir.join("ae.safetensors"))
    {
        return Some(Family::FluxSchnell);
    }
    if let Some(thinker_cfg_bytes) = read_small_file(&dir.join("thinker/config.json"), 1 << 20)
        && let Ok(tcfg) = serde_json::from_slice::<Config>(&thinker_cfg_bytes)
        && tcfg.model_type.as_deref() == Some("llada3_live")
    {
        return Some(Family::Llada3Live);
    }
    if let Some(cfg_bytes) = read_small_file(&dir.join("config.json"), 1 << 20)
        && let Ok(config) = serde_json::from_slice::<MinimalCheckpointConfig>(&cfg_bytes)
    {
        if classify_qwen3_specialized_from_config(id, dir, &config).is_some() {
            return None;
        }
        if matches!(
            config.model_type.as_deref(),
            Some("deepseek_v2" | "deepseek_v3" | "moonlight")
        ) {
            return None;
        }
        let from_cfg = match config.model_type.as_deref() {
            Some("gemma4" | "gemma4_text") => Some(Family::Gemma4),
            Some("inkling2_loop" | "inkling2_loop_text") => Some(Family::Inkling2),
            Some("nemotron_h") => Some(Family::Nemotron),
            Some("qwen4" | "qwen4_moe" | "qwen4_text") => Some(Family::Qwen4),
            Some("qwen2" | "qwen3" | "llama") => Some(Family::CausalLm),
            Some("cosyvoice3") => Some(Family::CosyVoice3),
            Some("MovieRoll-16164-MMDiT") => Some(Family::MovieRoll),
            Some("groovamusic") => Some(Family::GroovaMusic),
            None if name.starts_with("nemotron") || name.starts_with("cascade3") => {
                Some(Family::Nemotron)
            }
            _ if name.starts_with("gemma4") => Some(Family::Gemma4),
            _ if name.starts_with("inkling2") => Some(Family::Inkling2),
            _ if name.starts_with("qwen4") => Some(Family::Qwen4),
            _ => None,
        };
        if from_cfg.is_some() {
            return from_cfg;
        }
    }
    if gguf::is_qwen4_gguf_dir(dir, false) {
        return Some(Family::Qwen4);
    }
    None
}

pub(crate) fn family_spec(family: Family, id: &str, dir: &Path) -> Option<ModelSpec> {
    macro_rules! adapter {
        ($feature:literal, $ty:ident) => {{
            #[cfg(feature = $feature)]
            {
                Some(crate::$ty::new(id, dir).into())
            }
            #[cfg(not(feature = $feature))]
            {
                None
            }
        }};
    }
    let _ = (id, dir);
    match family {
        Family::Gemma4 => adapter!("gemma4", Gemma4),
        Family::Inkling2 => adapter!("inkling2", Inkling2),
        Family::Nemotron => adapter!("nemotron", Nemotron),
        Family::Qwen4 => adapter!("qwen4", Qwen4),
        Family::CohereAsr => adapter!("asr", CohereAsr),
        Family::VoxCpm => adapter!("tts", VoxCpm),
        Family::IndexTts => adapter!("indextts", IndexTts),
        Family::CosyVoice3 => adapter!("cosyvoice3", CosyVoice3),
        Family::F5Tts => adapter!("f5tts", F5Tts),
        Family::AceMusic => adapter!("music", AceMusic),
        Family::GroovaMusic => adapter!("music", GroovaMusic),
        Family::Ltx => adapter!("video", Ltx),
        Family::Wan => adapter!("video", Wan),
        Family::MovieRoll => adapter!("video", MovieRoll),
        Family::FluxSchnell => adapter!("image", FluxSchnell),
        Family::UnlimitedSvg => adapter!("svg", UnlimitedSvg),
        Family::FishAtd => adapter!("realtime", FishAtd),
        Family::FishThinker => adapter!("realtime", FishThinker),
        Family::Llada3Live => adapter!("llada3-live", Llada3Live),
        Family::StrandsDecider => adapter!("decide", StrandsDecider),
        Family::EmbeddingGemma2 => adapter!("embed", EmbeddingGemma2),
        Family::CausalLm => adapter!("train", CausalLm),
        _ => None,
    }
}

pub(crate) fn family_complete(family: Family, dir: &Path) -> bool {
    let has = |name: &str| is_populated_file(&dir.join(name));
    match family {
        Family::FishAtd => has("config.json") && has_complete_safetensors(dir),
        Family::StrandsDecider => {
            has("config.json")
                && has("decision_config.json")
                && has("readout.safetensors")
                && has_complete_safetensors(dir)
        }
        Family::Qwen4 => {
            (has("config.json") && has("tokenizer.json") && has_complete_safetensors(dir))
                || gguf::is_qwen4_gguf_dir(dir, true)
        }
        Family::Gemma4
        | Family::Inkling2
        | Family::Nemotron
        | Family::CohereAsr
        | Family::VoxCpm
        | Family::EmbeddingGemma2
        | Family::FishThinker
        | Family::CausalLm => {
            has("config.json") && has("tokenizer.json") && has_complete_safetensors(dir)
        }
        Family::AceMusic => ACE_MUSIC_BASE_FILES.iter().copied().all(&has) && has_ace_music_lm(has),
        Family::GroovaMusic => GROOVA_MUSIC_REQUIRED_FILES.iter().copied().all(&has),
        Family::FluxSchnell => has("flux1-schnell.safetensors") && has("ae.safetensors"),
        Family::UnlimitedSvg => {
            has("config.json") && has("tokenizer.json") && has("model-00001-of-000001.safetensors")
        }
        #[cfg(feature = "indextts")]
        Family::IndexTts => tensa_index_tts::core::models::REQUIRED_MODEL_FILES
            .into_iter()
            .chain([
                "raw/bigvgan.safetensors",
                "raw/campplus.safetensors",
                "raw/emo.safetensors",
                "raw/length_regulator.safetensors",
                "raw/semantic_codec.safetensors",
                "raw/semantic_model.safetensors",
            ])
            .all(has),
        #[cfg(not(feature = "indextts"))]
        Family::IndexTts => false,
        Family::CosyVoice3 => {
            has("config.json")
                && has("tokenizer.json")
                && (has("model.safetensors")
                    || (has("llm.safetensors")
                        && has("flow.safetensors")
                        && has("hift.safetensors")
                        && has("campplus.safetensors")
                        && has("speech_tokenizer_v3.safetensors")))
        }
        #[cfg(feature = "f5tts")]
        Family::F5Tts => {
            crate::f5tts::resolve_f5_checkpoint_files(dir).is_some()
                && crate::f5tts::resolve_vocos_file(None).is_some()
        }
        #[cfg(not(feature = "f5tts"))]
        Family::F5Tts => false,
        #[cfg(feature = "video")]
        Family::Ltx => {
            use tensa_ltx::pipeline::models::{DIT_DISTILLED_REL, GEMMA_REL, VIDEO_VAE_CONV_REL};
            [DIT_DISTILLED_REL, GEMMA_REL, VIDEO_VAE_CONV_REL]
                .into_iter()
                .all(has)
        }
        #[cfg(not(feature = "video"))]
        Family::Ltx => false,
        Family::Wan => valid_tree_depth(dir, 8).unwrap_or(false),
        Family::MovieRoll => {
            (has("config.json") && has("model.safetensors"))
                || [
                    "distilled/t2v-int8",
                    "distilled/i2v-int8",
                    "distilled/t2v",
                    "distilled/i2v",
                    "base",
                ]
                .into_iter()
                .any(|sub| {
                    has(&format!("{sub}/config.json")) && has(&format!("{sub}/model.safetensors"))
                })
        }
        Family::Llada3Live => {
            has("thinker/config.json")
                && has("talker/config.json")
                && has_complete_safetensors(&dir.join("thinker"))
                && has_complete_safetensors(&dir.join("talker"))
        }
        _ => false,
    }
}
