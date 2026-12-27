//! Zero-Python Hugging Face Hub model resolver and resumable downloader compatible with the
//! standard `~/.cache/huggingface/hub` layout.
//!
//! - Reuses any existing local snapshots downloaded by `hf`, `mlx-lm`, or `oMLX` with zero network
//!   traffic.
//! - Automatically downloads missing weights + companion tokenizer (`tokenizer.json` &
//!   `chat_template.jinja`) with `indicatif` progress bars, atomic `.part` -> final renames, HTTP
//!   Range resume, `HF_TOKEN` auth (`secrecy::SecretString`), and `HF_ENDPOINT` mirrors.

use std::{
    collections::BTreeSet,
    fs,
    io::Write,
    path::{Component, Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::{
    Client, StatusCode,
    header::{AUTHORIZATION, CONTENT_RANGE, HeaderValue, RANGE},
    redirect,
};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use tokio::io::AsyncWriteExt;
use url::Url;

/// Default Hugging Face Hub base endpoint.
pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";

/// Default model preset when `--model` is omitted (`64 GB Apple M5 Pro` Pareto optimum).
pub const DEFAULT_MODEL_PRESET: &str = "oq4e-mtp";

/// Companion repo providing `tokenizer.json` + `chat_template.jinja` for weights-only MTP repos.
pub const DEFAULT_TOKENIZER_REPO: &str = "mlx-community/Qwen4-35B-A3B-4bit-text";

/// Exact minimal file set required from `ACE-Music/ACE-Music-V1-Flash` (~10.5 GB total instead of
/// the 23 GB multi-quant repo; Metal quantizes `lm/model.safetensors` on load).
pub const ACE_MUSIC_REQUIRED_FILES: &[&str] = &[
    "config.json",
    "decoder/config.json",
    "decoder/weights.safetensors",
    "dit/config.json",
    "dit/tokenizer/tokenizer.json",
    "dit/tokenizer/tokenizer_config.json",
    "dit/tokenizer/vocab.json",
    "dit/tokenizer/merges.txt",
    "dit/weights.safetensors",
    "lm/config.json",
    "lm/tokenizer.json",
    "lm/tokenizer_config.json",
    "lm/loop/config.json",
    "lm/loop/weights.safetensors",
    "lm/model.safetensors",
];

/// Exact 8-bit / BF16 checkpoint files required from `Lightricks/LTX-2.5` (~39.7 GB total).
pub const LTX_REQUIRED_FILES: &[&str] = &[
    "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
    "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
    "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
];

/// Apache 2.0 Hugging Face repository hosting scaled FP8 Wan 2.2 checkpoints.
pub const WAN_22_HF_REPO: &str = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged";

/// Companion Hugging Face repository providing `tokenizer.json` for UMT5-XXL.
pub const WAN_UMT5_TOKENIZER_REPO: &str = "google/umt5-xxl";

/// Exact FP8 checkpoint + LightX2V distilled LoRA + UMT5-XXL FP8 + Wan 2.1 VAE file set for
/// `Wan2.2-I2V-A14B` FP8 (~36 GB disk, ~16–20 GB peak VRAM on L40S 48 GB).
pub const WAN_22_FP8_REQUIRED_FILES: &[&str] = &[
    "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
    "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
    "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
    "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
    "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "split_files/vae/wan_2.1_vae.safetensors",
];

/// Compact unified `Wan2.2-TI2V-5B` T2V+I2V checkpoint + UMT5-XXL FP8 + Wan 2.2 48ch 16× VAE
/// (~18 GB disk, ~11 GB peak VRAM).
pub const WAN_22_5B_REQUIRED_FILES: &[&str] = &[
    "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
    "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "split_files/vae/wan2.2_vae.safetensors",
];

/// Exact file set required from `yunfengwang/IndexTTS-2.5-mlx` (~3.4 GB total).
///
/// The repository also holds training leftovers (`raw/*`, `hf_cache/`); the loader reads only
/// these files, so `FullModel` (`.safetensors` + config names) would miss the `.npz` projection,
/// the `.tiktoken` vocabulary and the `raw/` sub-models.
pub const INDEXTTS_REQUIRED_FILES: &[&str] = &[
    "cfm_estimator.safetensors",
    "gpt_int8.safetensors",
    "multilingual_zh_ja_yue_char_del.tiktoken",
    "spk_proj.npz",
    "raw/bigvgan.safetensors",
    "raw/campplus.safetensors",
    "raw/emo.safetensors",
    "raw/length_regulator.safetensors",
    "raw/semantic_codec.safetensors",
    "raw/semantic_model.safetensors",
];

/// Exact minimal file set required from `google/embeddinggemma-2` (~1.49 GB BF16,
/// text + vision + audio multimodal encoder, `clade:DES-512`).
pub const EMBEDDING_GEMMA2_REQUIRED_FILES: &[&str] = &[
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "1_Pooling/config.json",
    "2_Normalize/config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
];

/// Built-in Tensa model preset metadata (checkpoints hosted on Hugging Face Hub).
#[derive(Debug, Clone, Copy)]
pub struct ModelPreset {
    /// Short CLI name (e.g. `oq4e-mtp`, `ace-music`, `ltx`).
    pub name: &'static str,
    /// Hugging Face repository ID (`org/repo`).
    pub repo_id: &'static str,
    /// Optional companion repo for `tokenizer.json` + `chat_template.jinja` if absent in main
    /// repo.
    pub companion_tokenizer_repo: Option<&'static str>,
    /// Optional explicit allowlist of relative paths to download (omits redundant upstream
    /// shards).
    pub required_files: Option<&'static [&'static str]>,
    /// Whether this model requires a root-level `tokenizer.json` (true for Qwen4 LLM presets).
    pub requires_root_tokenizer: bool,
    /// Approximate download size for display in `tensa pull --list`.
    pub approx_size: &'static str,
    /// Short recommendation notes.
    pub description: &'static str,
}

/// Curated Tensa model presets unified under `~/.cache/huggingface/hub`.
pub const MODEL_PRESETS: &[ModelPreset] = &[
    ModelPreset {
        name: "oq4e-mtp",
        repo_id: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        companion_tokenizer_repo: Some(DEFAULT_TOKENIZER_REPO),
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~29 GB",
        description: "Recommended (M5 Pro 64 GB): mixed 4/6-bit + Lightning MTP (92-100 tok/s)",
    },
    ModelPreset {
        name: "4bit",
        repo_id: "mlx-community/Qwen4-35B-A3B-4bit-text",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~20 GB",
        description: "Compact pure 4-bit text weights (includes tokenizer.json)",
    },
    ModelPreset {
        name: "oq6e-mtp",
        repo_id: "mlx-community/Qwen4-35B-A3B-oQ6e-mtp",
        companion_tokenizer_repo: Some(DEFAULT_TOKENIZER_REPO),
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~38 GB",
        description: "High-precision 6-bit mixed weights + Lightning MTP",
    },
    ModelPreset {
        name: "cohere-asr",
        repo_id: "CohereLabs/cohere-transcribe-2.0-nano",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~1.0 GB",
        description: "ASR (456M FastConformer + 10ms alignment + dual-track filler diff)",
    },
    ModelPreset {
        name: "cohere-asr-full",
        repo_id: "CohereLabs/cohere-transcribe-2.0",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~4.0 GB",
        description: "ASR Full 2B multilingual speech-to-text & forced alignment",
    },
    ModelPreset {
        name: "voxcpm",
        repo_id: "mlx-community/VoxCPM2-8bit",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~1.1 GB",
        description: "TTS (48 kHz bilingual speech synthesis + zero-shot voice cloning)",
    },
    ModelPreset {
        name: "voxcpm-4bit",
        repo_id: "mlx-community/VoxCPM2-4bit",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~0.6 GB",
        description: "TTS compact 4-bit quantized VoxCPM2 weights",
    },
    ModelPreset {
        name: "voxcpm-bf16",
        repo_id: "mlx-community/VoxCPM2-bf16",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~2.1 GB",
        description: "TTS full BF16 precision VoxCPM2 weights",
    },
    ModelPreset {
        name: "indextts",
        repo_id: "yunfengwang/IndexTTS-2.5-mlx",
        companion_tokenizer_repo: None,
        required_files: Some(INDEXTTS_REQUIRED_FILES),
        requires_root_tokenizer: false,
        approx_size: "~3.5 GB",
        description: "TTS (IndexTTS-2.5 expressive 8-class emotion + [[emo=...]] director scripts)",
    },
    ModelPreset {
        name: "cosyvoice3",
        repo_id: "mlx-community/Fun-CosyVoice3-0.5B-2512-8bit",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~1.2 GB",
        description: "TTS (Fun-CosyVoice 3.0 low-latency 24 kHz bi-streaming, 8-bit)",
    },
    ModelPreset {
        name: "cosyvoice3-4bit",
        repo_id: "mlx-community/Fun-CosyVoice3-0.5B-2512-4bit",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~0.8 GB",
        description: "TTS compact 4-bit quantized Fun-CosyVoice 3.0 weights",
    },
    ModelPreset {
        name: "cosyvoice3-fp16",
        repo_id: "mlx-community/Fun-CosyVoice3-0.5B-2512-fp16",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~2.0 GB",
        description: "TTS full FP16 precision Fun-CosyVoice 3.0 weights",
    },
    ModelPreset {
        name: "ace-music",
        repo_id: "ACE-Music/ACE-Music-V1-Flash",
        companion_tokenizer_repo: None,
        required_files: Some(ACE_MUSIC_REQUIRED_FILES),
        requires_root_tokenizer: false,
        approx_size: "~10.5 GB",
        description: "Music (ACE-Music-V1-Flash 48 kHz stereo song synthesis, 15 Metal files)",
    },
    ModelPreset {
        name: "ltx",
        repo_id: "Lightricks/LTX-2.5",
        companion_tokenizer_repo: None,
        required_files: Some(LTX_REQUIRED_FILES),
        requires_root_tokenizer: false,
        approx_size: "~39.7 GB",
        description: "Video (LTX-2.5 22B Distilled INT8-ConvRot + Gemma 4 + Audio/Video VAE)",
    },
    ModelPreset {
        name: "wan-2.2-fp8",
        repo_id: WAN_22_HF_REPO,
        companion_tokenizer_repo: Some(WAN_UMT5_TOKENIZER_REPO),
        required_files: Some(WAN_22_FP8_REQUIRED_FILES),
        requires_root_tokenizer: true,
        approx_size: "~36.0 GB",
        description: "Video (Apache 2.0 Wan 2.2 I2V-A14B MoE FP8 + LightX2V 4-8 step LoRA + UMT5 \
                      FP8)",
    },
    ModelPreset {
        name: "wan-2.2-5b",
        repo_id: WAN_22_HF_REPO,
        companion_tokenizer_repo: Some(WAN_UMT5_TOKENIZER_REPO),
        required_files: Some(WAN_22_5B_REQUIRED_FILES),
        requires_root_tokenizer: true,
        approx_size: "~18.0 GB",
        description: "Video (Apache 2.0 Wan 2.2 TI2V-5B unified T2V+I2V + 48ch 16x 3D VAE)",
    },
    ModelPreset {
        name: "flux-schnell",
        repo_id: "black-forest-labs/FLUX.1-schnell",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~24.0 GB",
        description: "Image (FLUX.1-schnell Apache 2.0 4-step text-to-image + runtime LoRA)",
    },
    ModelPreset {
        name: "unlimited-svg",
        repo_id: "baidu/Unlimited-SVG",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~6.7 GB",
        description: "SVG (DeepEncoder SAM+CLIP + 12-layer MoE image-to-SVG vectorization)",
    },
    ModelPreset {
        name: "fish-atd",
        repo_id: "fishaudio/realtime1-mini-atd",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~9.7 GB",
        description: "Realtime Turn Detection (Fish Audio 320 ms 4B GDN + 0.6B causal audio \
                      encoder)",
    },
    ModelPreset {
        name: "fish-thinker",
        repo_id: "pratikgx/realtime1-mini-thinker-mlx-4bit",
        companion_tokenizer_repo: Some("fishaudio/realtime1-mini-thinker"),
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~19.5 GB",
        description: "Realtime Voice Agent Brain (Fish Audio 35B-A3B 4-bit speech-in reasoning + \
                      tools)",
    },
    ModelPreset {
        name: "gemma4-e2b-4bit",
        repo_id: "mlx-community/gemma-4-e2b-it-4bit",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~3.4 GB",
        description: "Gemma 4 Dense E2B Instruct (4-bit MLX, multimodal vision + fast chat)",
    },
    ModelPreset {
        name: "gemma4-e4b-4bit",
        repo_id: "mlx-community/gemma-4-e4b-it-4bit",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~4.9 GB",
        description: "Gemma 4 Dense E4B Instruct (4-bit MLX, multimodal vision + thinking chat)",
    },
    ModelPreset {
        name: "gemma4-12b-4bit",
        repo_id: "mlx-community/gemma-4-12b-it-4bit",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~7.8 GB",
        description: "Gemma 4 Dense 12B Instruct (4-bit MLX, balanced quality & speed)",
    },
    ModelPreset {
        name: "gemma4-31b-4bit",
        repo_id: "mlx-community/gemma-4-31b-it-4bit",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~18.5 GB",
        description: "Gemma 4 Dense 31B Instruct (4-bit MLX, flagship dense reasoning & vision)",
    },
    ModelPreset {
        name: "inkling2-mini",
        repo_id: "thinkingmachines/Inkling-2-Mini",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~20.2 GB",
        description: "Inkling-2-Mini (inkling2_loop 26.4B/5.4B looped MoE, NVFP4/MXFP8, 131K+ \
                      ctx, MTP & vision)",
    },
    ModelPreset {
        name: "embeddinggemma-2",
        repo_id: "google/embeddinggemma-2",
        companion_tokenizer_repo: None,
        required_files: Some(EMBEDDING_GEMMA2_REQUIRED_FILES),
        requires_root_tokenizer: true,
        approx_size: "~1.5 GB",
        description: "EmbeddingGemma 2 (740M native multimodal text+image embedding, 768-d MRL \
                      512/256/128)",
    },
    ModelPreset {
        name: "strands-decider-e2b",
        repo_id: "StrandsAgents/strands-decider-E2B-gemma4-v2-2611",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~9.5 GB",
        description: "System-1 Decision Model (Gemma 4 E2B v2: ~35 ms routing, guardrails & \
                      scoring)",
    },
    ModelPreset {
        name: "strands-decider-e4b",
        repo_id: "StrandsAgents/strands-decider-E4B-gemma4-v2-2611",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~14.9 GB",
        description: "System-1 Decision Model (Gemma 4 E4B v2: balanced accuracy & low latency)",
    },
    ModelPreset {
        name: "strands-decider-12b",
        repo_id: "StrandsAgents/strands-decider-12B-gemma4-v2-2611",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~22.3 GB",
        description: "System-1 Decision Model (Gemma 4 12B v2: high-accuracy agent routing & eval)",
    },
    ModelPreset {
        name: "qwen2.5-0.5b",
        repo_id: "Qwen/Qwen2.5-0.5B-Instruct",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~1.0 GB",
        description: "Causal LM (Qwen2.5 0.5B Instruct — ultra-fast local SFT / GRPO / Cartridge)",
    },
    ModelPreset {
        name: "qwen3-0.6b",
        repo_id: "Qwen/Qwen3-0.6B",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~1.2 GB",
        description: "Causal LM (Qwen3 0.6B — QK-Norm dense backbone for fast single-GPU training)",
    },
    ModelPreset {
        name: "qwen3-1.7b",
        repo_id: "Qwen/Qwen3-1.7B",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~3.4 GB",
        description: "Causal LM (Qwen3 1.7B — balanced default for single-GPU SFT, DPO & GRPO)",
    },
    ModelPreset {
        name: "deepseek-r1-1.5b",
        repo_id: "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~3.6 GB",
        description: "Causal LM (DeepSeek-R1-Distill-Qwen 1.5B — reasoning SFT & GRPO baseline)",
    },
    ModelPreset {
        name: "llama3-1b",
        repo_id: "meta-llama/Llama-3.2-1B-Instruct",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~2.5 GB",
        description: "Causal LM (Llama 3.2 1B Instruct — compact single-GPU fine-tuning)",
    },
    ModelPreset {
        name: "gemma-2-2b",
        repo_id: "google/gemma-2-2b-it",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~5.2 GB",
        description: "Causal LM (Gemma 2 2B Instruct — GeGLU 4-norm single-GPU fine-tuning)",
    },
    ModelPreset {
        name: "gemma-3-1b",
        repo_id: "google/gemma-3-1b-it",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~2.0 GB",
        description: "Causal LM (Gemma 3 1B Instruct — GeGLU + QK-Norm + 4-norm fine-tuning)",
    },
    ModelPreset {
        name: "gemma-3-4b",
        repo_id: "google/gemma-3-4b-it",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: false,
        approx_size: "~8.6 GB",
        description: "Causal LM (Gemma 3 4B Instruct — multimodal text backbone fine-tuning)",
    },
];

/// Offline lookup for a previously cached Hugging Face snapshot of `repo_id` in
/// `~/.cache/huggingface/hub` containing `config.json`.
#[cfg(any(feature = "gemma4", feature = "asr", feature = "tts", feature = "svg"))]
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn find_cached_hf_snapshot(repo_id: &str) -> Option<PathBuf> {
    find_cached_hf_snapshot_with_files(repo_id, &["config.json"])
}

/// Offline lookup for a previously cached Hugging Face snapshot of `repo_id` in
/// `~/.cache/huggingface/hub` containing every relative path in `required_files`.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn find_cached_hf_snapshot_with_files(
    repo_id: &str,
    required_files: &[&str],
) -> Option<PathBuf> {
    let opts = HubOptions::from_env(None, true);
    let snap_dir = opts.resolved_cache_dir().join(repo_cache_dirname(repo_id));
    let has_all = |candidate: &Path| {
        required_files
            .iter()
            .all(|rel| fs::metadata(candidate.join(rel)).is_ok_and(|m| m.is_file() && m.len() > 0))
    };
    // Prefer `refs/main` pointer if present and valid.
    let ref_main = snap_dir.join("refs").join("main");
    if let Ok(rev) = fs::read_to_string(&ref_main) {
        let candidate = snap_dir.join("snapshots").join(rev.trim());
        if has_all(&candidate) {
            return Some(candidate);
        }
    }
    let snapshots = snap_dir.join("snapshots");
    let entries = fs::read_dir(&snapshots).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if has_all(&path) {
            return Some(path);
        }
    }
    None
}

/// Silently migrates a legacy standalone model directory (e.g.
/// `~/.acemusic/models/ACE-Music-V1-Flash` or `~/.cache/ltx/models/LTX-2.5`) into the unified
/// Hugging Face Hub cache (`~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/local`)
/// using an atomic filesystem rename (zero extra disk space on APFS/same-volume filesystems) and
/// leaves a backward-compatible symlink at `legacy_dir`.
///
/// Idempotent: if a complete HF cache snapshot already exists, or `legacy_dir` is already a
/// symlink or incomplete, this returns the existing HF snapshot (or `None`) without modifying
/// disk state.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn migrate_legacy_model_dir_to_hf_cache(
    legacy_dir: &Path,
    repo_id: &str,
    required_files: &[&str],
) -> Option<PathBuf> {
    if let Some(existing) = find_cached_hf_snapshot_with_files(repo_id, required_files) {
        return Some(existing);
    }
    let meta = fs::symlink_metadata(legacy_dir).ok()?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return None;
    }
    let complete = required_files
        .iter()
        .all(|rel| fs::metadata(legacy_dir.join(rel)).is_ok_and(|m| m.is_file() && m.len() > 0));
    if !complete {
        return None;
    }

    let opts = HubOptions::from_env(None, true);
    let repo_dir = opts.resolved_cache_dir().join(repo_cache_dirname(repo_id));
    let snapshots_dir = repo_dir.join("snapshots");
    let refs_dir = repo_dir.join("refs");
    let blobs_dir = repo_dir.join("blobs");
    let dest = snapshots_dir.join("local");
    if dest.exists() {
        return None;
    }
    if fs::create_dir_all(&snapshots_dir).is_err()
        || fs::create_dir_all(&refs_dir).is_err()
        || fs::create_dir_all(&blobs_dir).is_err()
    {
        return None;
    }

    match fs::rename(legacy_dir, &dest) {
        Ok(()) => {
            let _ = fs::write(refs_dir.join("main"), "local");
            #[cfg(unix)]
            {
                let _ = std::os::unix::fs::symlink(&dest, legacy_dir);
            }
            tracing::info!(
                repo = %repo_id,
                from = %legacy_dir.display(),
                to = %dest.display(),
                "migrated legacy model directory into unified Hugging Face cache"
            );
            Some(dest)
        }
        Err(err) => {
            tracing::warn!(
                repo = %repo_id,
                from = %legacy_dir.display(),
                to = %dest.display(),
                error = %err,
                "could not rename legacy model directory into Hugging Face cache; keeping original path"
            );
            None
        }
    }
}

/// Resolved local paths ready to pass into `ServerConfig`.
#[derive(Debug, Clone)]
pub struct ResolvedModelPaths {
    /// Local directory containing `config.json` and `.safetensors` weights.
    pub model_dir: PathBuf,
    /// Resolved `tokenizer.json` path (present for LLM / tokenizer-bearing models).
    pub tokenizer_path: Option<PathBuf>,
    /// Optional `chat_template.jinja` path (sibling of `tokenizer_path` if present).
    pub chat_template_path: Option<PathBuf>,
    /// Canonical source label (preset repo ID or local path).
    pub source_label: String,
    /// Whether this resolution satisfied entirely from local disk/cache without downloading.
    pub from_cache: bool,
}

/// Options controlling Hugging Face resolution and downloading.
#[derive(Clone)]
pub struct HubOptions {
    /// Base HF Hub URL (defaults to `HF_ENDPOINT` env var or `https://huggingface.co`).
    pub endpoint: String,
    /// Optional HF access token (`HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`).
    pub token: Option<SecretString>,
    /// Git revision / branch / commit SHA (default: `"main"`).
    pub revision: String,
    /// Explicit cache root override (defaults to `$HF_HUB_CACHE`, `$HF_HOME/hub`, or
    /// `~/.cache/huggingface/hub`).
    pub cache_dir: Option<PathBuf>,
    /// When `true`, fail instead of attempting network downloads when files are missing.
    pub offline: bool,
    /// When `true`, query Hugging Face Hub for the latest commit on `revision` even if a local
    /// snapshot already exists, reusing unchanged files from `blobs/` via symlinks.
    pub check_updates: bool,
}

impl std::fmt::Debug for HubOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HubOptions")
            .field("endpoint", &self.endpoint)
            .field("token", &self.token.as_ref().map(|_| "[REDACTED]"))
            .field("revision", &self.revision)
            .field("cache_dir", &self.cache_dir)
            .field("offline", &self.offline)
            .field("check_updates", &self.check_updates)
            .finish()
    }
}

impl HubOptions {
    /// Builds [`HubOptions`] from environment variables (`HF_ENDPOINT`, `HF_TOKEN`,
    /// `HUGGING_FACE_HUB_TOKEN`, `HF_HUB_CACHE`, `HF_HOME`) and falls back to
    /// `~/.cache/huggingface/token` (or `$HF_HOME/token`) for gated repositories.
    #[must_use]
    #[allow(clippy::disallowed_methods)]
    pub fn from_env(endpoint_override: Option<String>, offline: bool) -> Self {
        let endpoint = endpoint_override
            .or_else(|| std::env::var("HF_ENDPOINT").ok())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());
        let token = std::env::var("HF_TOKEN")
            .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .or_else(read_hf_token_file)
            .map(SecretString::from);
        Self {
            endpoint,
            token,
            revision: "main".to_owned(),
            cache_dir: None,
            offline,
            check_updates: false,
        }
    }

    /// Resolves the effective Hugging Face Hub cache root directory.
    #[must_use]
    pub fn resolved_cache_dir(&self) -> PathBuf {
        if let Some(ref explicit) = self.cache_dir {
            return explicit.clone();
        }
        if let Ok(hub_cache) = std::env::var("HF_HUB_CACHE")
            && !hub_cache.trim().is_empty()
        {
            return PathBuf::from(hub_cache);
        }
        if let Ok(hf_home) = std::env::var("HF_HOME")
            && !hf_home.trim().is_empty()
        {
            return PathBuf::from(hf_home).join("hub");
        }
        let home = std::env::var("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("."));
        home.join(".cache").join("huggingface").join("hub")
    }
}

/// Looks up a built-in preset by short alias (case-insensitive) or exact repo ID.
#[must_use]
pub fn find_preset(spec: &str) -> Option<&'static ModelPreset> {
    let lower = spec.trim().to_ascii_lowercase();
    MODEL_PRESETS.iter().find(|p| {
        p.name == lower
            || (lower == "4bit-text" && p.name == "4bit")
            || (lower == "ltx-2.5" && p.name == "ltx")
            || (lower == "ace-music-v1-flash" && p.name == "ace-music")
            || p.repo_id.eq_ignore_ascii_case(spec.trim())
    })
}

#[allow(clippy::disallowed_methods)]
fn read_hf_token_file() -> Option<String> {
    let token_path = if let Ok(hf_home) = std::env::var("HF_HOME")
        && !hf_home.trim().is_empty()
    {
        PathBuf::from(hf_home).join("token")
    } else {
        let home = std::env::var("HOME").ok()?;
        PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("token")
    };
    let text = fs::read_to_string(token_path).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

#[allow(clippy::disallowed_methods)]
fn find_cached_snapshot_for_filter(
    cache_dir: &Path,
    repo_id: &str,
    revision: &str,
    filter: DownloadFilter,
) -> Option<(PathBuf, u64)> {
    if validate_repo_id(repo_id).is_err() || validate_revision(revision).is_err() {
        return None;
    }
    let repo_dir = cache_dir.join(repo_cache_dirname(repo_id));
    let snapshots_dir = repo_dir.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }

    // 1. Direct commit SHA lookup (`snapshots/<revision>`), matching `huggingface_hub`.
    if validate_snapshot_sha(revision).is_ok() {
        let direct = snapshots_dir.join(revision);
        if is_snapshot_complete_for_filter(&direct, filter) {
            return Some((direct.clone(), dir_size_bytes(&direct)));
        }
    }

    // 2. Exact commit referenced by `refs/<revision>`.
    let ref_path = repo_dir.join("refs").join(revision);
    if let Ok(sha) = fs::read_to_string(&ref_path) {
        let sha_trimmed = sha.trim();
        if validate_snapshot_sha(sha_trimmed).is_ok() {
            let candidate = snapshots_dir.join(sha_trimmed);
            if is_snapshot_complete_for_filter(&candidate, filter) {
                return Some((candidate.clone(), dir_size_bytes(&candidate)));
            }
        }
    }

    // 3. Only fall back to scanning `snapshots/*` for default `main` (never silently substitute
    //    `main` when the user explicitly pinned another branch or commit SHA).
    if revision != "main" {
        return None;
    }
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    if let Ok(entries) = fs::read_dir(&snapshots_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if is_snapshot_complete_for_filter(&path, filter) {
                let mtime = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                if best.as_ref().is_none_or(|(t, _)| mtime > *t) {
                    best = Some((mtime, path));
                }
            }
        }
    }
    best.map(|(_, p)| {
        let bytes = dir_size_bytes(&p);
        (p, bytes)
    })
}

/// Checks whether a local snapshot already holds `tokenizer.json` (used for lightweight companion
/// tokenizer cache hits without requiring full model weights in that repo).
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn find_cached_tokenizer(cache_dir: &Path, repo_id: &str, revision: &str) -> Option<PathBuf> {
    if validate_repo_id(repo_id).is_err() || validate_revision(revision).is_err() {
        return None;
    }
    let repo_dir = cache_dir.join(repo_cache_dirname(repo_id));
    let snapshots_dir = repo_dir.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }
    if validate_snapshot_sha(revision).is_ok() {
        let tok = snapshots_dir.join(revision).join("tokenizer.json");
        if tok.is_file() {
            return Some(tok);
        }
    }
    let ref_path = repo_dir.join("refs").join(revision);
    if let Ok(sha) = fs::read_to_string(&ref_path) {
        let sha_trimmed = sha.trim();
        if validate_snapshot_sha(sha_trimmed).is_ok() {
            let tok = snapshots_dir.join(sha_trimmed).join("tokenizer.json");
            if tok.is_file() {
                return Some(tok);
            }
        }
    }
    if revision != "main" {
        return None;
    }
    if let Ok(entries) = fs::read_dir(&snapshots_dir) {
        for entry in entries.flatten() {
            let tok = entry.path().join("tokenizer.json");
            if tok.is_file() {
                return Some(tok);
            }
        }
    }
    None
}

/// Resolves a user-supplied model spec (preset name, local path, or HF `org/repo`) together with
/// its tokenizer (`explicit_tokenizer` or auto-resolved companion tokenizer), automatically
/// downloading any missing files from Hugging Face Hub unless `opts.offline` is `true`.
///
/// # Errors
///
/// Returns an error if validation fails, the model is missing in `--offline` mode, or download
/// fails.
pub async fn resolve_or_download_model(
    model_spec: &str,
    explicit_tokenizer: Option<&Path>,
    explicit_chat_template: Option<&Path>,
    opts: &HubOptions,
) -> Result<ResolvedModelPaths> {
    let trimmed = model_spec.trim();
    if trimmed.is_empty() {
        bail!("model specification must be non-empty");
    }
    validate_revision(&opts.revision)?;
    let cache_dir = opts.resolved_cache_dir();

    // Case 1: Explicit existing local directory.
    let as_path = Path::new(trimmed);
    let (model_dir, companion_repo, requires_root_tokenizer, source_label, mut from_cache) =
        if as_path.is_dir() {
            (
                as_path.to_path_buf(),
                Some(DEFAULT_TOKENIZER_REPO),
                true,
                as_path.display().to_string(),
                true,
            )
        } else {
            if looks_like_local_path(trimmed) {
                bail!(
                    "local model directory `{trimmed}` does not exist (pass a valid directory, a \
                     preset like `oq4e-mtp` / `ace-music` / `ltx`, or a Hugging Face repo ID like \
                     `org/model`)"
                );
            }
            let (repo_id, companion, filter, requires_tok) =
                if let Some(preset) = find_preset(trimmed) {
                    let filter = match preset.required_files {
                        Some(files) => DownloadFilter::ExactFiles(files),
                        None => DownloadFilter::FullModel,
                    };
                    (
                        preset.repo_id.to_owned(),
                        preset.companion_tokenizer_repo,
                        filter,
                        preset.requires_root_tokenizer,
                    )
                } else {
                    validate_repo_id(trimmed)?;
                    (
                        trimmed.to_owned(),
                        Some(DEFAULT_TOKENIZER_REPO),
                        DownloadFilter::FullModel,
                        true,
                    )
                };

            if opts.check_updates && opts.offline {
                bail!("cannot combine `--update` with `--offline`");
            }

            let (resolved_dir, companion, requires_tok, resolved_repo, was_latest) = if !opts
                .check_updates
                && let Some((cached_dir, _)) =
                    find_cached_snapshot_for_filter(&cache_dir, &repo_id, &opts.revision, filter)
            {
                tracing::info!(
                    repo = %repo_id,
                    dir = %cached_dir.display(),
                    "using cached Hugging Face model snapshot"
                );
                (cached_dir, companion, requires_tok, repo_id, true)
            } else {
                if opts.offline {
                    bail!(
                        "model `{repo_id}` is not present in local cache ({}) and `--offline` is \
                         set; run `tensa pull {trimmed}` while online first",
                        cache_dir.display()
                    );
                }
                let (downloaded, was_already_latest) =
                    download_repo_files(&repo_id, &cache_dir, opts, filter)
                        .await
                        .with_context(|| {
                            format!("failed to download model `{repo_id}` from Hugging Face")
                        })?;
                (
                    downloaded,
                    companion,
                    requires_tok,
                    repo_id,
                    was_already_latest,
                )
            };

            // Community MLX CosyVoice3 packs omit S3TokenizerV3; pull the companion
            // `mlx-community/S3TokenizerV3` repo automatically so Flow DiT always gets acoustic
            // prompt_mel conditioning and ZeroShot mode works out of the box.
            if resolved_repo.starts_with("mlx-community/Fun-CosyVoice3-")
                && !opts.offline
                && find_cached_snapshot_for_filter(
                    &cache_dir,
                    "mlx-community/S3TokenizerV3",
                    "main",
                    DownloadFilter::FullModel,
                )
                .is_none()
            {
                let mut s3_opts = opts.clone();
                s3_opts.revision = "main".to_owned();
                if let Err(err) = download_repo_files(
                    "mlx-community/S3TokenizerV3",
                    &cache_dir,
                    &s3_opts,
                    DownloadFilter::FullModel,
                )
                .await
                {
                    tracing::warn!(
                        error = %err,
                        "optional companion mlx-community/S3TokenizerV3 download failed; \
                         CosyVoice3 will run in cross-lingual fallback mode"
                    );
                }
            }
            (
                resolved_dir,
                companion,
                requires_tok,
                resolved_repo,
                was_latest,
            )
        };

    // Resolve tokenizer.json (explicit -> inside model_dir -> companion HF repo when required).
    let tokenizer_path = if let Some(explicit) = explicit_tokenizer {
        if !explicit.is_file() {
            bail!("explicit tokenizer file not found: {}", explicit.display());
        }
        Some(explicit.to_path_buf())
    } else if model_dir.join("tokenizer.json").is_file() {
        Some(model_dir.join("tokenizer.json"))
    } else if !requires_root_tokenizer {
        let nested_lm_tok = model_dir.join("lm").join("tokenizer.json");
        nested_lm_tok.is_file().then_some(nested_lm_tok)
    } else {
        let tok_repo = companion_repo.unwrap_or(DEFAULT_TOKENIZER_REPO);
        if !opts.check_updates
            && let Some(cached_tok) = find_cached_tokenizer(&cache_dir, tok_repo, "main")
        {
            tracing::info!(
                repo = %tok_repo,
                path = %cached_tok.display(),
                "using cached companion tokenizer"
            );
            Some(cached_tok)
        } else {
            if opts.offline {
                bail!(
                    "tokenizer.json not found in {} or companion cache `{tok_repo}` (`--offline` \
                     is set)",
                    model_dir.display()
                );
            }
            let mut tok_opts = opts.clone();
            tok_opts.revision = "main".to_owned();
            let (tok_dir, tok_was_cached) = download_repo_files(
                tok_repo,
                &cache_dir,
                &tok_opts,
                DownloadFilter::TokenizerOnly,
            )
            .await
            .with_context(|| format!("failed to download companion tokenizer from `{tok_repo}`"))?;
            if !tok_was_cached {
                from_cache = false;
            }
            let tok_file = tok_dir.join("tokenizer.json");
            if !tok_file.is_file() {
                bail!(
                    "companion repo `{tok_repo}` did not provide tokenizer.json at {}",
                    tok_file.display()
                );
            }
            Some(tok_file)
        }
    };

    let chat_template_path = if let Some(explicit) = explicit_chat_template {
        if !explicit.is_file() {
            bail!(
                "explicit chat template file not found: {}",
                explicit.display()
            );
        }
        Some(explicit.to_path_buf())
    } else {
        let sibling = tokenizer_path
            .as_deref()
            .and_then(Path::parent)
            .map(|p| p.join("chat_template.jinja"))
            .filter(|p| p.is_file());
        sibling.or_else(|| {
            let in_model = model_dir.join("chat_template.jinja");
            in_model.is_file().then_some(in_model)
        })
    };

    Ok(ResolvedModelPaths {
        model_dir,
        tokenizer_path,
        chat_template_path,
        source_label,
        from_cache,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DownloadFilter {
    FullModel,
    TokenizerOnly,
    ExactFiles(&'static [&'static str]),
}

#[derive(Debug, Deserialize)]
struct HfRepoInfo {
    sha: String,
    #[serde(default)]
    siblings: Vec<HfSibling>,
}

#[derive(Debug, Deserialize)]
struct HfLfsInfo {
    sha256: String,
    #[serde(default)]
    size: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct HfSibling {
    rfilename: String,
    #[serde(rename = "blobId", default)]
    blob_id: Option<String>,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<HfLfsInfo>,
}

impl HfSibling {
    /// Returns the content-addressed blob identifier (`lfs.sha256` for LFS files or git `blobId`
    /// for regular files) and optional expected size, matching `huggingface_hub`'s `blobs/` cache.
    fn blob_key_and_size(&self) -> Option<(&str, Option<u64>)> {
        if let Some(ref lfs) = self.lfs
            && validate_blob_id(&lfs.sha256).is_ok()
        {
            return Some((lfs.sha256.as_str(), lfs.size.or(self.size)));
        }
        if let Some(ref bid) = self.blob_id
            && validate_blob_id(bid).is_ok()
        {
            return Some((bid.as_str(), self.size));
        }
        None
    }
}

async fn commit_hf_ref(repo_dir: &Path, revision: &str, sha: &str) {
    let ref_path = repo_dir.join("refs").join(revision);
    if let Some(parent) = ref_path.parent() {
        let _ = tokio::fs::create_dir_all(parent).await;
    }
    let ref_tmp = part_path_for(&ref_path);
    if let Err(err) = tokio::fs::write(&ref_tmp, sha).await {
        tracing::warn!(path = %ref_path.display(), error = %err, "failed writing HF ref tmp file");
    } else if let Err(err) = tokio::fs::rename(&ref_tmp, &ref_path).await {
        tracing::warn!(path = %ref_path.display(), error = %err, "failed committing HF ref file");
    }
}

#[allow(clippy::disallowed_methods)]
fn is_snapshot_complete_for_filter(dir: &Path, filter: DownloadFilter) -> bool {
    match filter {
        DownloadFilter::FullModel => is_complete_model_snapshot(dir),
        DownloadFilter::TokenizerOnly => dir.join("tokenizer.json").is_file(),
        DownloadFilter::ExactFiles(files) => files
            .iter()
            .all(|rel| fs::metadata(dir.join(rel)).is_ok_and(|m| m.is_file() && m.len() > 0)),
    }
}

/// Ensures `dest` (inside `snapshots/<sha>/<rel_name>`) links to `blobs/<blob_key>` using the
/// standard relative symlink layout of `huggingface_hub`.
async fn link_snapshot_to_blob(dest: &Path, rel_name: &str, blob_key: &str) -> Result<()> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    // Depth from `snapshots/<sha>/<sub...>/<file>` up to `repo_dir` is `2 + subdir_count`.
    let subdir_depth = rel_name.matches('/').count();
    let mut rel_target = PathBuf::new();
    for _ in 0..subdir_depth.saturating_add(2) {
        rel_target.push("..");
    }
    rel_target.push("blobs");
    rel_target.push(blob_key);

    if tokio::fs::symlink_metadata(dest).await.is_ok() {
        if let Ok(existing) = tokio::fs::read_link(dest).await
            && existing == rel_target
        {
            return Ok(());
        }
        let _ = tokio::fs::remove_file(dest).await;
    }

    #[cfg(unix)]
    {
        tokio::fs::symlink(&rel_target, dest)
            .await
            .with_context(|| {
                format!(
                    "failed creating symlink {} -> {}",
                    dest.display(),
                    rel_target.display()
                )
            })?;
    }
    #[cfg(not(unix))]
    {
        let blob_abs = dest.parent().unwrap_or(dest).join(&rel_target);
        tokio::fs::hard_link(&blob_abs, dest)
            .await
            .with_context(|| {
                format!(
                    "failed linking {} -> {}",
                    dest.display(),
                    blob_abs.display()
                )
            })?;
    }
    Ok(())
}

async fn download_repo_files(
    repo_id: &str,
    cache_dir: &Path,
    opts: &HubOptions,
    filter: DownloadFilter,
) -> Result<(PathBuf, bool)> {
    validate_repo_id(repo_id)?;
    validate_revision(&opts.revision)?;
    let base_url = validate_endpoint(&opts.endpoint)?;

    let client = Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(180))
        .redirect(no_downgrade_redirect_policy())
        .user_agent(format!("tensa/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .context("failed to initialize HTTPS client")?;

    let api_url = build_hf_api_url(&base_url, repo_id, &opts.revision)?;
    let mut meta_req = client.get(api_url.clone());
    if let Some(ref tok) = opts.token {
        meta_req = meta_req.header(AUTHORIZATION, bearer_header(tok)?);
    }
    let meta_resp = meta_req
        .send()
        .await
        .with_context(|| format!("failed to query Hugging Face metadata at {api_url}"))?;
    if !meta_resp.status().is_success() {
        bail!(
            "Hugging Face API returned {} for `{repo_id}` (rev `{}`). Set HF_TOKEN if the repo is \
             gated, or HF_ENDPOINT for a mirror.",
            meta_resp.status(),
            opts.revision
        );
    }
    let info: HfRepoInfo = meta_resp
        .json()
        .await
        .context("failed to parse Hugging Face repository metadata JSON")?;
    validate_snapshot_sha(&info.sha)?;

    let files: Vec<HfSibling> = info
        .siblings
        .into_iter()
        .filter(|s| should_download_file(&s.rfilename, filter))
        .collect();
    if files.is_empty() {
        bail!("no matching files found in `{repo_id}` for download filter {filter:?}");
    }

    let repo_dir = cache_dir.join(repo_cache_dirname(repo_id));
    let snapshot_dir = repo_dir.join("snapshots").join(&info.sha);
    let blobs_dir = repo_dir.join("blobs");

    // Fast path when remote revision SHA is already complete locally (e.g. `qwen4 pull --update`
    // when nothing changed upstream). Also verify every file selected by `should_download_file`
    // is present so snapshots downloaded by older versions that omitted a newly-required metadata
    // file (e.g. `decision_config.json`) still fetch the missing file while reusing existing blobs.
    if is_snapshot_complete_for_filter(&snapshot_dir, filter)
        && files
            .iter()
            .all(|f| snapshot_dir.join(&f.rfilename).is_file())
    {
        commit_hf_ref(&repo_dir, &opts.revision, &info.sha).await;
        return Ok((snapshot_dir, true));
    }

    tokio::fs::create_dir_all(&snapshot_dir)
        .await
        .with_context(|| format!("failed to create snapshot dir {}", snapshot_dir.display()))?;

    let mut reused_files = 0_usize;
    let mut reused_bytes = 0_u64;
    let mut to_download: Vec<&HfSibling> = Vec::new();

    for sib in &files {
        validate_rel_filename(&sib.rfilename)?;
        let dest = snapshot_dir.join(&sib.rfilename);
        if let Some((blob_key, expected_size)) = sib.blob_key_and_size() {
            let blob_path = blobs_dir.join(blob_key);
            if let Ok(meta) = tokio::fs::metadata(&blob_path).await
                && meta.is_file()
                && meta.len() > 0
                && expected_size.is_none_or(|sz| meta.len() == sz)
            {
                link_snapshot_to_blob(&dest, &sib.rfilename, blob_key).await?;
                reused_files += 1;
                reused_bytes = reused_bytes.saturating_add(meta.len());
                continue;
            }
        } else if tokio::fs::metadata(&dest)
            .await
            .is_ok_and(|m| m.is_file() && m.len() > 0)
        {
            reused_files += 1;
            continue;
        }
        to_download.push(sib);
    }

    let label = match filter {
        DownloadFilter::FullModel | DownloadFilter::ExactFiles(_) => "model",
        DownloadFilter::TokenizerOnly => "tokenizer",
    };
    let download_count = to_download.len();
    {
        let mut stderr = std::io::stderr().lock();
        if reused_files > 0 {
            let _ = writeln!(
                stderr,
                "Updating {label} `{repo_id}` (reusing {reused_files} unchanged files [{}], \
                 downloading {download_count} changed files) -> {}",
                format_bytes(reused_bytes),
                snapshot_dir.display()
            );
        } else {
            let _ = writeln!(
                stderr,
                "Downloading {label} `{repo_id}` ({download_count} files) -> {}",
                snapshot_dir.display()
            );
        }
    }

    for (idx, sib) in to_download.iter().enumerate() {
        let rel_name = &sib.rfilename;
        let dest = snapshot_dir.join(rel_name);
        let file_url = build_hf_resolve_url(&base_url, repo_id, &info.sha, rel_name)?;

        if let Some((blob_key, _expected_size)) = sib.blob_key_and_size() {
            tokio::fs::create_dir_all(&blobs_dir).await?;
            let blob_path = blobs_dir.join(blob_key);
            download_single_file(
                &client,
                &file_url,
                &blob_path,
                opts.token.as_ref(),
                idx + 1,
                download_count,
                rel_name,
            )
            .await
            .with_context(|| format!("failed downloading `{rel_name}` from `{repo_id}`"))?;
            link_snapshot_to_blob(&dest, rel_name, blob_key).await?;
        } else {
            if let Some(parent) = dest.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            download_single_file(
                &client,
                &file_url,
                &dest,
                opts.token.as_ref(),
                idx + 1,
                download_count,
                rel_name,
            )
            .await
            .with_context(|| format!("failed downloading `{rel_name}` from `{repo_id}`"))?;
        }
    }

    // Atomically record refs/<revision> = <sha> (compatible with huggingface_hub cache layout).
    commit_hf_ref(&repo_dir, &opts.revision, &info.sha).await;

    Ok((snapshot_dir, download_count == 0))
}

async fn download_single_file(
    client: &Client,
    url: &Url,
    dest: &Path,
    token: Option<&SecretString>,
    file_index: usize,
    total_files: usize,
    display_name: &str,
) -> Result<()> {
    let part_path = part_path_for(dest);
    let existing_len = tokio::fs::metadata(&part_path)
        .await
        .map(|m| m.len())
        .unwrap_or(0);

    let mut req = client.get(url.clone());
    if let Some(tok) = token {
        req = req.header(AUTHORIZATION, bearer_header(tok)?);
    }
    if existing_len > 0 {
        req = req.header(RANGE, format!("bytes={existing_len}-"));
    }

    let resp = req.send().await?;
    match resp.status() {
        StatusCode::PARTIAL_CONTENT if existing_len > 0 => {
            let content_range = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range);
            match content_range {
                Some(ContentRange::Range { start, end, total }) if start == existing_len => {
                    let expected_chunk = resp
                        .content_length()
                        .or_else(|| end.checked_sub(start).and_then(|d| d.checked_add(1)));
                    let total_bytes = total.unwrap_or_else(|| {
                        existing_len.saturating_add(expected_chunk.unwrap_or(0))
                    });
                    write_stream_to_file(
                        resp,
                        &part_path,
                        dest,
                        existing_len,
                        expected_chunk,
                        total_bytes,
                        file_index,
                        total_files,
                        display_name,
                    )
                    .await
                }
                _ => {
                    // Server/proxy returned a misaligned Content-Range; restart cleanly from 0.
                    drop(resp);
                    let _ = tokio::fs::remove_file(&part_path).await;
                    restart_full_download(
                        client,
                        url,
                        &part_path,
                        dest,
                        token,
                        file_index,
                        total_files,
                        display_name,
                    )
                    .await
                }
            }
        }
        StatusCode::OK => {
            let expected = resp.content_length();
            write_stream_to_file(
                resp,
                &part_path,
                dest,
                0,
                expected,
                expected.unwrap_or(0),
                file_index,
                total_files,
                display_name,
            )
            .await
        }
        StatusCode::RANGE_NOT_SATISFIABLE if existing_len > 0 => {
            // Check whether the partial file already holds the entire object (`bytes */<len>`).
            let exact_total = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range);
            if matches!(exact_total, Some(ContentRange::Unsatisfied { total }) if total == existing_len)
            {
                tokio::fs::rename(&part_path, dest).await.with_context(|| {
                    format!(
                        "failed moving completed partial file {} -> {}",
                        part_path.display(),
                        dest.display()
                    )
                })?;
                return Ok(());
            }
            drop(resp);
            let _ = tokio::fs::remove_file(&part_path).await;
            restart_full_download(
                client,
                url,
                &part_path,
                dest,
                token,
                file_index,
                total_files,
                display_name,
            )
            .await
        }
        other => bail!("HTTP {other} downloading {display_name}"),
    }
}

#[allow(clippy::too_many_arguments)]
async fn restart_full_download(
    client: &Client,
    url: &Url,
    part_path: &Path,
    dest: &Path,
    token: Option<&SecretString>,
    file_index: usize,
    total_files: usize,
    display_name: &str,
) -> Result<()> {
    let mut retry = client.get(url.clone());
    if let Some(tok) = token {
        retry = retry.header(AUTHORIZATION, bearer_header(tok)?);
    }
    let retry_resp = retry.send().await?;
    if retry_resp.status() != StatusCode::OK {
        bail!("HTTP {} downloading {display_name}", retry_resp.status());
    }
    let expected = retry_resp.content_length();
    write_stream_to_file(
        retry_resp,
        part_path,
        dest,
        0,
        expected,
        expected.unwrap_or(0),
        file_index,
        total_files,
        display_name,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn write_stream_to_file(
    resp: reqwest::Response,
    part_path: &Path,
    dest: &Path,
    initial_bytes: u64,
    expected_chunk_bytes: Option<u64>,
    total_bytes: u64,
    file_index: usize,
    total_files: usize,
    display_name: &str,
) -> Result<()> {
    let pb = if total_bytes > 0 {
        let bar = ProgressBar::new(total_bytes);
        if let Ok(style) = ProgressStyle::with_template(
            "  [{msg}] [{bar:32.cyan/dim}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})",
        ) {
            bar.set_style(style.progress_chars("=> "));
        }
        bar.set_position(initial_bytes);
        bar
    } else {
        ProgressBar::new_spinner()
    };
    pb.set_message(format!("{file_index}/{total_files} {display_name}"));

    let mut file = if initial_bytes > 0 {
        tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(part_path)
            .await?
    } else {
        tokio::fs::File::create(part_path).await?
    };

    let mut bytes_received = 0_u64;
    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = match chunk_res {
            Ok(c) => c,
            Err(err) => {
                pb.abandon();
                return Err(err.into());
            }
        };
        file.write_all(&chunk).await?;
        let n = u64::try_from(chunk.len()).unwrap_or(0);
        bytes_received = bytes_received.saturating_add(n);
        pb.inc(n);
    }
    file.flush().await?;
    drop(file);

    if let Some(expected) = expected_chunk_bytes
        && bytes_received != expected
    {
        pb.abandon();
        bail!(
            "incomplete download for {display_name}: received {bytes_received} bytes, expected \
             {expected} bytes (partial file kept for resume)"
        );
    }
    let final_size = initial_bytes.saturating_add(bytes_received);
    if final_size == 0 {
        pb.abandon();
        let _ = tokio::fs::remove_file(part_path).await;
        bail!("downloaded file {display_name} is empty (0 bytes)");
    }

    tokio::fs::rename(part_path, dest).await.with_context(|| {
        format!(
            "failed moving downloaded file {} -> {}",
            part_path.display(),
            dest.display()
        )
    })?;
    pb.finish_and_clear();
    Ok(())
}

/// Parsed HTTP `Content-Range` response header for byte ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContentRange {
    Range {
        start: u64,
        end: u64,
        total: Option<u64>,
    },
    Unsatisfied {
        total: u64,
    },
}

fn parse_content_range(raw: &str) -> Option<ContentRange> {
    let rest = raw.trim().strip_prefix("bytes ")?;
    let (range_part, total_part) = rest.split_once('/')?;
    let total = if total_part.trim() == "*" {
        None
    } else {
        Some(total_part.trim().parse::<u64>().ok()?)
    };
    if range_part.trim() == "*" {
        return Some(ContentRange::Unsatisfied { total: total? });
    }
    let (start_s, end_s) = range_part.split_once('-')?;
    let start = start_s.trim().parse::<u64>().ok()?;
    let end = end_s.trim().parse::<u64>().ok()?;
    if end < start {
        return None;
    }
    Some(ContentRange::Range { start, end, total })
}

fn part_path_for(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn no_downgrade_redirect_policy() -> redirect::Policy {
    redirect::Policy::custom(|attempt| {
        if attempt.previous().len() >= 10 {
            return attempt.error("too many redirects");
        }
        let was_https = attempt.previous().iter().any(|u| u.scheme() == "https");
        if was_https && attempt.url().scheme() != "https" {
            return attempt.error("refusing insecure redirect downgrade from https to http");
        }
        attempt.follow()
    })
}

fn build_hf_api_url(base: &Url, repo_id: &str, revision: &str) -> Result<Url> {
    let (owner, name) = repo_id
        .split_once('/')
        .context("repo_id must contain owner/name")?;
    let mut url = base.clone();
    {
        let mut segs = url
            .path_segments_mut()
            .map_err(|()| anyhow::anyhow!("HF endpoint URL cannot be a base"))?;
        segs.pop_if_empty();
        segs.push("api")
            .push("models")
            .push(owner)
            .push(name)
            .push("revision")
            .push(revision);
    }
    url.set_query(Some("blobs=true"));
    Ok(url)
}

fn build_hf_resolve_url(base: &Url, repo_id: &str, sha: &str, rel_name: &str) -> Result<Url> {
    let (owner, name) = repo_id
        .split_once('/')
        .context("repo_id must contain owner/name")?;
    let mut url = base.clone();
    {
        let mut segs = url
            .path_segments_mut()
            .map_err(|()| anyhow::anyhow!("HF endpoint URL cannot be a base"))?;
        segs.pop_if_empty();
        segs.push(owner).push(name).push("resolve").push(sha);
        for part in rel_name.split('/') {
            segs.push(part);
        }
    }
    Ok(url)
}

fn looks_like_local_path(spec: &str) -> bool {
    spec.starts_with('/')
        || spec.starts_with("./")
        || spec.starts_with("../")
        || spec.starts_with("~/")
        || spec == "."
        || spec == ".."
}

fn should_download_file(name: &str, filter: DownloadFilter) -> bool {
    match filter {
        DownloadFilter::TokenizerOnly => {
            matches!(
                name,
                "tokenizer.json" | "tokenizer_config.json" | "chat_template.jinja"
            )
        }
        DownloadFilter::ExactFiles(files) => files.contains(&name),
        DownloadFilter::FullModel => {
            let basename = name.rsplit('/').next().unwrap_or(name);
            name.ends_with(".safetensors")
                || matches!(
                    basename,
                    "config.json"
                        | "decision_config.json"
                        | "model.safetensors.index.json"
                        | "tokenizer.json"
                        | "tokenizer_config.json"
                        | "special_tokens_map.json"
                        | "processor_config.json"
                        | "chat_template.jinja"
                        | "generation_config.json"
                )
        }
    }
}

#[allow(clippy::disallowed_methods)]
fn is_complete_model_snapshot(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    // Strands Decider v2 checkpoints ship `readout.safetensors` alongside `decision_config.json`;
    // treat a snapshot that has `readout.safetensors` without `decision_config.json` as incomplete
    // so `tensa pull` fetches the missing metadata file while reusing existing weight blobs.
    if dir.join("readout.safetensors").is_file() && !dir.join("decision_config.json").is_file() {
        return false;
    }
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let Ok(raw) = fs::read_to_string(&index_path) else {
            return false;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return false;
        };
        let Some(weight_map) = val.get("weight_map").and_then(serde_json::Value::as_object) else {
            return false;
        };
        let shards: BTreeSet<&str> = weight_map
            .values()
            .filter_map(serde_json::Value::as_str)
            .collect();
        if shards.is_empty() {
            return false;
        }
        return shards.into_iter().all(|shard| {
            validate_rel_filename(shard).is_ok()
                && fs::metadata(dir.join(shard)).is_ok_and(|m| m.len() > 0)
        });
    }
    // Unsharded single-file model fallback
    fs::metadata(dir.join("model.safetensors")).is_ok_and(|m| m.len() > 0)
}

fn repo_cache_dirname(repo_id: &str) -> String {
    format!("models--{}", repo_id.replace('/', "--"))
}

#[allow(clippy::disallowed_methods)]
fn dir_size_bytes(dir: &Path) -> u64 {
    fn walk(path: &Path, depth: u8) -> u64 {
        if depth == 0 {
            return 0;
        }
        let mut total = 0_u64;
        if let Ok(entries) = fs::read_dir(path) {
            for entry in entries.flatten() {
                let p = entry.path();
                if let Ok(meta) = fs::metadata(&p) {
                    if meta.is_file() {
                        total = total.saturating_add(meta.len());
                    } else if meta.is_dir() {
                        total = total.saturating_add(walk(&p, depth - 1));
                    }
                }
            }
        }
        total
    }
    walk(dir, 6)
}

fn bearer_header(token: &SecretString) -> Result<HeaderValue> {
    let mut val = HeaderValue::from_str(&format!("Bearer {}", token.expose_secret()))
        .context("HF_TOKEN contains invalid HTTP header characters")?;
    val.set_sensitive(true);
    Ok(val)
}

/// Validates a Hugging Face repository ID (`<owner>/<name>`, strict ASCII allowlist).
///
/// # Errors
///
/// Returns an error if the format is invalid or contains traversal characters.
pub fn validate_repo_id(repo_id: &str) -> Result<()> {
    let Some((owner, name)) = repo_id.split_once('/') else {
        bail!("invalid Hugging Face repo ID `{repo_id}` (expected `<org>/<model>`)");
    };
    if name.contains('/') {
        bail!("invalid Hugging Face repo ID `{repo_id}` (too many `/` segments)");
    }
    for seg in [owner, name] {
        if seg.is_empty()
            || seg.len() > 128
            || seg == "."
            || seg == ".."
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            bail!("invalid Hugging Face repo segment `{seg}` in `{repo_id}`");
        }
    }
    Ok(())
}

/// Validates a content-addressed Hugging Face blob ID (40-hex git SHA1 or 64-hex LFS SHA256).
///
/// # Errors
///
/// Returns an error if `blob_id` is not a strict lowercase/uppercase hex digest.
pub fn validate_blob_id(blob_id: &str) -> Result<()> {
    if !(40..=64).contains(&blob_id.len()) || !blob_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid Hugging Face blob ID `{blob_id}`");
    }
    Ok(())
}

/// Validates a single-segment snapshot directory name / commit SHA (`[A-Za-z0-9_-]{1,128}`).
///
/// # Errors
///
/// Returns an error if `sha` contains slashes, dots, or unsafe characters.
pub fn validate_snapshot_sha(sha: &str) -> Result<()> {
    if sha.is_empty()
        || sha.len() > 128
        || !sha
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        bail!("invalid Hugging Face snapshot commit SHA `{sha}`");
    }
    Ok(())
}

/// Validates a git revision / branch / commit SHA against path-traversal characters.
///
/// # Errors
///
/// Returns an error on empty, overly long, or unsafe revision strings.
pub fn validate_revision(rev: &str) -> Result<()> {
    if rev.is_empty() || rev.len() > 128 {
        bail!("invalid Hugging Face revision `{rev}`");
    }
    for seg in rev.split('/') {
        if seg.is_empty()
            || seg == "."
            || seg == ".."
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            bail!("invalid Hugging Face revision `{rev}`");
        }
    }
    Ok(())
}

/// Validates a relative file path returned by the Hugging Face API against traversal attacks.
///
/// # Errors
///
/// Returns an error if the filename escapes the snapshot root.
pub fn validate_rel_filename(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 256 || name.contains('\0') || name.contains('\\') {
        bail!("invalid remote filename `{name}`");
    }
    for comp in Path::new(name).components() {
        if !matches!(comp, Component::Normal(_)) {
            bail!("disallowed path component in remote filename `{name}`");
        }
    }
    Ok(())
}

/// Validates the Hugging Face endpoint URL (`https://` required; loopback `http://` allowed for
/// local tests only).
///
/// # Errors
///
/// Returns an error on malformed URLs or insecure non-loopback schemes.
pub fn validate_endpoint(raw: &str) -> Result<Url> {
    let url = Url::parse(raw.trim()).with_context(|| format!("invalid HF endpoint URL `{raw}`"))?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        bail!("HF endpoint must not contain credentials, query string, or fragment (`{raw}`)");
    }
    match url.scheme() {
        "https" => Ok(url),
        "http" => {
            let host = url.host_str().unwrap_or_default();
            if host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]" {
                Ok(url)
            } else {
                bail!("HF endpoint must use https:// (got `{raw}`)")
            }
        }
        other => bail!("unsupported HF endpoint scheme `{other}` (expected https://)"),
    }
}

/// Formats a byte count into a human-readable string (e.g. `28.9 GB`).
#[must_use]
pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    #[allow(clippy::cast_precision_loss)]
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use axum::{Router, routing::get};
    use serde_json::json;
    use tokio::net::TcpListener;

    use super::{
        ContentRange, DownloadFilter, HubOptions, INDEXTTS_REQUIRED_FILES, find_preset,
        format_bytes, is_complete_model_snapshot, parse_content_range, part_path_for,
        resolve_or_download_model, should_download_file, validate_endpoint, validate_rel_filename,
        validate_repo_id, validate_revision, validate_snapshot_sha,
    };

    #[test]
    fn test_should_validate_hf_inputs_strictly() {
        assert!(validate_repo_id("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").is_ok());
        assert!(validate_repo_id("../etc/passwd").is_err());
        assert!(validate_repo_id("no-slash").is_err());
        assert!(validate_repo_id("a/b/c").is_err());

        assert!(validate_revision("main").is_ok());
        assert!(validate_revision("refs/pr/42").is_ok());
        assert!(validate_revision("1818a053e7a73515b84be7661dd628c4db7e375f").is_ok());
        assert!(validate_revision(".").is_err());
        assert!(validate_revision("a/./b").is_err());
        assert!(validate_revision("a//b").is_err());
        assert!(validate_revision("../evil").is_err());
        assert!(validate_revision("").is_err());

        assert!(validate_snapshot_sha("1818a053e7a73515b84be7661dd628c4db7e375f").is_ok());
        assert!(validate_snapshot_sha(".").is_err());
        assert!(validate_snapshot_sha("a/b").is_err());
        assert!(validate_snapshot_sha("../escape").is_err());

        assert!(validate_rel_filename("model-00001-of-00007.safetensors").is_ok());
        assert!(validate_rel_filename("../escape.bin").is_err());
        assert!(validate_rel_filename("/etc/passwd").is_err());
        assert!(validate_rel_filename("a\\b").is_err());

        assert!(validate_endpoint("https://huggingface.co").is_ok());
        assert!(validate_endpoint("https://hf-mirror.com").is_ok());
        assert!(validate_endpoint("http://127.0.0.1:9999").is_ok());
        assert!(validate_endpoint("https://user:pass@huggingface.co").is_err());
        assert!(validate_endpoint("https://huggingface.co/?q=1").is_err());
        assert!(validate_endpoint("http://evil.example.com").is_err());
        assert!(validate_endpoint("file:///etc/passwd").is_err());

        assert_eq!(
            parse_content_range("bytes 100-199/500"),
            Some(ContentRange::Range {
                start: 100,
                end: 199,
                total: Some(500),
            })
        );
        assert_eq!(
            parse_content_range("bytes */500"),
            Some(ContentRange::Unsatisfied { total: 500 })
        );
        assert_eq!(parse_content_range("bytes 200-100/500"), None);

        // Extensionless `foo` must not collide with `foo.tmp`.
        assert_ne!(
            part_path_for(std::path::Path::new("/tmp/foo")),
            part_path_for(std::path::Path::new("/tmp/foo.tmp"))
        );

        assert_eq!(
            find_preset("oQ4e-mtp").map(|p| p.repo_id),
            Some("mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
        );
        assert_eq!(
            find_preset("4bit").map(|p| p.repo_id),
            Some("mlx-community/Qwen4-35B-A3B-4bit-text")
        );
        let indextts = find_preset("indextts").and_then(|p| p.required_files);
        assert_eq!(indextts, Some(INDEXTTS_REQUIRED_FILES));
        assert!(INDEXTTS_REQUIRED_FILES.contains(&"spk_proj.npz"));
        assert!(INDEXTTS_REQUIRED_FILES.contains(&"multilingual_zh_ja_yue_char_del.tiktoken"));
        assert!(INDEXTTS_REQUIRED_FILES.contains(&"raw/semantic_model.safetensors"));
        assert!(format_bytes(30 * 1024 * 1024 * 1024).contains("GiB"));
    }

    #[tokio::test]
    async fn test_should_auto_download_model_and_companion_tokenizer_then_hit_offline_cache() {
        let sha_model = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let sha_tok = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

        let mock_hub = Router::new()
            .route(
                "/api/models/org/test-mtp/revision/main",
                get(move || async move {
                    axum::Json(json!({
                        "sha": sha_model,
                        "siblings": [
                            { "rfilename": "config.json" },
                            { "rfilename": "model.safetensors.index.json" },
                            { "rfilename": "model-00001-of-00001.safetensors" },
                            { "rfilename": "README.md" }
                        ]
                    }))
                }),
            )
            .route(
                "/org/test-mtp/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/config.json",
                get(|| async { r#"{"model_type":"qwen4_moe"}"# }),
            )
            .route(
                "/org/test-mtp/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/model.safetensors.\
                 index.json",
                get(|| async { r#"{"weight_map":{"embed":"model-00001-of-00001.safetensors"}}"# }),
            )
            .route(
                "/org/test-mtp/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/\
                 model-00001-of-00001.safetensors",
                get(|| async { "FAKE_SAFETENSORS_BYTES" }),
            )
            .route(
                "/api/models/mlx-community/Qwen4-35B-A3B-4bit-text/revision/main",
                get(move || async move {
                    axum::Json(json!({
                        "sha": sha_tok,
                        "siblings": [
                            { "rfilename": "tokenizer.json" },
                            { "rfilename": "chat_template.jinja" },
                            { "rfilename": "model-00001-of-00004.safetensors" }
                        ]
                    }))
                }),
            )
            .route(
                "/mlx-community/Qwen4-35B-A3B-4bit-text/resolve/\
                 bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/tokenizer.json",
                get(|| async { r#"{"version":"1.0"}"# }),
            )
            .route(
                "/mlx-community/Qwen4-35B-A3B-4bit-text/resolve/\
                 bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/chat_template.jinja",
                get(|| async { "{{ messages }}" }),
            );

        let Ok(listener) = TcpListener::bind("127.0.0.1:0").await else {
            return;
        };
        let Ok(addr) = listener.local_addr() else {
            return;
        };
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_hub).await;
        });

        let temp_cache = std::env::temp_dir().join(format!(
            "qwen4_hub_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));

        let opts = HubOptions {
            endpoint: format!("http://{addr}"),
            token: None,
            revision: "main".to_owned(),
            cache_dir: Some(temp_cache.clone()),
            offline: false,
            check_updates: false,
        };

        // 1. Cold auto-download: fetches model + companion tokenizer (skipping companion weights)
        let first = resolve_or_download_model("org/test-mtp", None, None, &opts).await;
        assert!(first.is_ok(), "cold download failed: {first:?}");
        if let Ok(res) = first {
            assert!(!res.from_cache);
            assert!(res.model_dir.join("config.json").is_file());
            assert!(
                res.model_dir
                    .join("model-00001-of-00001.safetensors")
                    .is_file()
            );
            assert!(!res.model_dir.join("README.md").exists());
            assert!(res.tokenizer_path.as_ref().is_some_and(|p| p.is_file()));
            assert!(res.chat_template_path.as_ref().is_some_and(|p| p.is_file()));
            // Companion weights must NOT be downloaded when only tokenizer is needed!
            if let Some(tok_dir) = res
                .tokenizer_path
                .as_deref()
                .and_then(std::path::Path::parent)
            {
                assert!(!tok_dir.join("model-00001-of-00004.safetensors").exists());
            }
        }

        // 2. Second resolution in strict --offline mode must hit local cache immediately!
        let mut offline_opts = opts;
        offline_opts.offline = true;
        let second = resolve_or_download_model("org/test-mtp", None, None, &offline_opts).await;
        assert!(second.is_ok(), "offline cache hit failed: {second:?}");
        if let Ok(res2) = second {
            assert!(res2.from_cache);
        }

        server_task.abort();
        let _ = tokio::fs::remove_dir_all(&temp_cache).await;
    }

    #[tokio::test]
    async fn test_should_incrementally_update_snapshot_reusing_unchanged_blobs() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let sha_v1 = "1111111111111111111111111111111111111111";
        let sha_v2 = "2222222222222222222222222222222222222222";
        let sha_tok = "3333333333333333333333333333333333333333";

        let cfg_body = r#"{"model_type":"qwen4_moe"}"#;
        let idx_body = r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#;

        let blob_cfg = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let blob_idx = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let blob_s1 = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
        let blob_s2_v1 = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
        let blob_s2_v2 = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";

        let rev_phase = Arc::new(AtomicUsize::new(1));
        let s1_hits = Arc::new(AtomicUsize::new(0));
        let s2_hits = Arc::new(AtomicUsize::new(0));

        let phase_meta = Arc::clone(&rev_phase);
        let s1_v1 = Arc::clone(&s1_hits);
        let s1_v2 = Arc::clone(&s1_hits);
        let s2_v1 = Arc::clone(&s2_hits);
        let s2_v2 = Arc::clone(&s2_hits);

        let mock_hub = Router::new()
            .route(
                "/api/models/org/test-mtp/revision/main",
                get(move || {
                    let phase = phase_meta.load(Ordering::SeqCst);
                    async move {
                        let (sha, s2_blob) = if phase == 1 {
                            (sha_v1, blob_s2_v1)
                        } else {
                            (sha_v2, blob_s2_v2)
                        };
                        axum::Json(json!({
                            "sha": sha,
                            "siblings": [
                                { "rfilename": "config.json", "blobId": blob_cfg, "size": cfg_body.len() },
                                { "rfilename": "model.safetensors.index.json", "blobId": blob_idx, "size": idx_body.len() },
                                {
                                    "rfilename": "model-00001-of-00002.safetensors",
                                    "lfs": { "sha256": blob_s1, "size": 12 }
                                },
                                {
                                    "rfilename": "model-00002-of-00002.safetensors",
                                    "lfs": { "sha256": s2_blob, "size": 12 }
                                }
                            ]
                        }))
                    }
                }),
            )
            .route(
                "/org/test-mtp/resolve/1111111111111111111111111111111111111111/config.json",
                get(move || async move { cfg_body }),
            )
            .route(
                "/org/test-mtp/resolve/1111111111111111111111111111111111111111/model.safetensors.\
                 index.json",
                get(move || async move { idx_body }),
            )
            .route(
                "/org/test-mtp/resolve/1111111111111111111111111111111111111111/\
                 model-00001-of-00002.safetensors",
                get(move || {
                    s1_v1.fetch_add(1, Ordering::SeqCst);
                    async { "SHARD1_BYTES" }
                }),
            )
            .route(
                "/org/test-mtp/resolve/1111111111111111111111111111111111111111/\
                 model-00002-of-00002.safetensors",
                get(move || {
                    s2_v1.fetch_add(1, Ordering::SeqCst);
                    async { "SHARD2_OLD_1" }
                }),
            )
            .route(
                "/org/test-mtp/resolve/2222222222222222222222222222222222222222/\
                 model-00001-of-00002.safetensors",
                get(move || {
                    s1_v2.fetch_add(1, Ordering::SeqCst);
                    async { "SHARD1_BYTES" }
                }),
            )
            .route(
                "/org/test-mtp/resolve/2222222222222222222222222222222222222222/\
                 model-00002-of-00002.safetensors",
                get(move || {
                    s2_v2.fetch_add(1, Ordering::SeqCst);
                    async { "SHARD2_NEW_2" }
                }),
            )
            .route(
                "/api/models/mlx-community/Qwen4-35B-A3B-4bit-text/revision/main",
                get(move || async move {
                    axum::Json(json!({
                        "sha": sha_tok,
                        "siblings": [
                            { "rfilename": "tokenizer.json", "blobId": "ffffffffffffffffffffffffffffffffffffffff", "size": 17 }
                        ]
                    }))
                }),
            )
            .route(
                "/mlx-community/Qwen4-35B-A3B-4bit-text/resolve/\
                 3333333333333333333333333333333333333333/tokenizer.json",
                get(|| async { r#"{"version":"1.0"}"# }),
            );

        let Ok(listener) = TcpListener::bind("127.0.0.1:0").await else {
            return;
        };
        let Ok(addr) = listener.local_addr() else {
            return;
        };
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_hub).await;
        });

        let temp_cache = std::env::temp_dir().join(format!(
            "qwen4_hub_update_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));

        let mut opts = HubOptions {
            endpoint: format!("http://{addr}"),
            token: None,
            revision: "main".to_owned(),
            cache_dir: Some(temp_cache.clone()),
            offline: false,
            check_updates: false,
        };

        // 1. Initial pull downloads v1 shards into content-addressed `blobs/`.
        let first = resolve_or_download_model("org/test-mtp", None, None, &opts).await;
        assert!(first.is_ok(), "v1 pull failed: {first:?}");
        assert_eq!(s1_hits.load(Ordering::SeqCst), 1);
        assert_eq!(s2_hits.load(Ordering::SeqCst), 1);

        // 2. Upstream updates to v2 where only shard 2 changed.
        rev_phase.store(2, Ordering::SeqCst);
        opts.check_updates = true;
        let second = resolve_or_download_model("org/test-mtp", None, None, &opts).await;
        assert!(second.is_ok(), "v2 incremental update failed: {second:?}");
        if let Ok(res2) = second {
            assert!(!res2.from_cache);
            assert!(res2.model_dir.ends_with(sha_v2));
            assert_eq!(
                tokio::fs::read_to_string(res2.model_dir.join("model-00001-of-00002.safetensors"))
                    .await
                    .ok()
                    .as_deref(),
                Some("SHARD1_BYTES")
            );
            assert_eq!(
                tokio::fs::read_to_string(res2.model_dir.join("model-00002-of-00002.safetensors"))
                    .await
                    .ok()
                    .as_deref(),
                Some("SHARD2_NEW_2")
            );
        }
        // Shard 1 MUST have been reused from `blobs/` without a second HTTP download!
        assert_eq!(s1_hits.load(Ordering::SeqCst), 1);
        assert_eq!(s2_hits.load(Ordering::SeqCst), 2);

        // 3. Re-running `--update` when already on v2 must be a zero-download no-op.
        let third = resolve_or_download_model("org/test-mtp", None, None, &opts).await;
        assert!(third.is_ok(), "no-op update check failed: {third:?}");
        if let Ok(res3) = third {
            assert!(res3.from_cache);
        }
        assert_eq!(s1_hits.load(Ordering::SeqCst), 1);
        assert_eq!(s2_hits.load(Ordering::SeqCst), 2);

        server_task.abort();
        let _ = tokio::fs::remove_dir_all(&temp_cache).await;
    }

    #[tokio::test]
    async fn test_should_include_decision_config_and_require_it_for_strands_decider_snapshots() {
        assert!(should_download_file(
            "decision_config.json",
            DownloadFilter::FullModel
        ));

        let dir =
            std::env::temp_dir().join(format!("tensa_hub_decider_complete_{}", std::process::id()));
        let _ = tokio::fs::remove_dir_all(&dir).await;
        assert!(tokio::fs::create_dir_all(&dir).await.is_ok());
        assert!(
            tokio::fs::write(dir.join("config.json"), b"{}")
                .await
                .is_ok()
        );
        assert!(
            tokio::fs::write(dir.join("model.safetensors"), b"weights")
                .await
                .is_ok()
        );
        assert!(
            tokio::fs::write(dir.join("readout.safetensors"), b"readout")
                .await
                .is_ok()
        );

        assert!(
            !is_complete_model_snapshot(&dir),
            "snapshot with readout.safetensors but missing decision_config.json must be incomplete"
        );

        assert!(
            tokio::fs::write(dir.join("decision_config.json"), b"{}")
                .await
                .is_ok()
        );
        assert!(
            is_complete_model_snapshot(&dir),
            "snapshot with decision_config.json should be complete"
        );

        let _ = tokio::fs::remove_dir_all(&dir).await;
    }
}
