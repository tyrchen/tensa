//! Zero-Python Hugging Face Hub model resolver and resumable downloader compatible with the
//! standard `~/.cache/huggingface/hub` layout.
//!
//! - Reuses any existing local snapshots downloaded by `hf`, `mlx-lm`, or `oMLX` with zero network
//!   traffic.
//! - Automatically downloads missing weights + companion tokenizer (`tokenizer.json` &
//!   `chat_template.jinja`) with `indicatif` progress bars, atomic `.part` -> final renames, HTTP
//!   Range resume, `HF_TOKEN` auth (`secrecy::SecretString`), and `HF_ENDPOINT` mirrors.

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
pub use tensa_hub::{DEFAULT_HF_ENDPOINT, HubOptions};
use tensa_hub::{
    DownloadFilter, download_repo_files as hub_download_repo_files, find_cached_snapshot,
    find_cached_tokenizer as hub_find_cached_tokenizer, is_complete_exact_files,
    is_complete_model_snapshot, repo_cache_dirname, validate_repo_id as hub_validate_repo_id,
    validate_revision as hub_validate_revision,
};

/// Default model preset when `--model` is omitted (`64 GB Apple M5 Pro` Pareto optimum).
pub const DEFAULT_MODEL_PRESET: &str = "oq4e-mtp";

/// Companion repo providing `tokenizer.json` + `chat_template.jinja` for weights-only MTP repos.
pub const DEFAULT_TOKENIZER_REPO: &str = "mlx-community/Qwen4-35B-A3B-4bit-text";

/// Exact minimal pre-quantized 4-bit + `DSpark` drafter file set from
/// `ACE-Music/ACE-Music-V1-Flash` (~10.5 GB total: `lm-mlx-4bit/` 1.05 GB + `drafter/` 2.9 GB +
/// `dit/` + `decoder/`).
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
    "drafter/config.json",
    "drafter/model.safetensors",
    "lm-mlx-4bit/config.json",
    "lm-mlx-4bit/tokenizer.json",
    "lm-mlx-4bit/tokenizer_config.json",
    "lm-mlx-4bit/loop/config.json",
    "lm-mlx-4bit/loop/weights.safetensors",
    "lm-mlx-4bit/model.safetensors",
];

/// Legacy BF16 file set from `ACE-Music/ACE-Music-V1-Flash` (~10.5 GB) retained for existing
/// local snapshots.
pub const ACE_MUSIC_BF16_REQUIRED_FILES: &[&str] = &[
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

/// Hugging Face repository hosting GroovaMusic Producer + 48 kHz stereo MSVAE (`clade:RFC-174`).
pub const GROOVA_MUSIC_HF_REPO: &str = "inclusionAI/GroovaMusic";

/// Exact checkpoint files required from `inclusionAI/GroovaMusic` (~12.4 GB FP32 on disk;
/// quantized on first load into `~/.cache/tensa/groova-quant-v1/`).
pub const GROOVA_MUSIC_REQUIRED_FILES: &[&str] = &[
    "config.json",
    "groova/config.json",
    "groova/model.safetensors",
    "groova/tokenizer.json",
    "groova/tokenizer_config.json",
    "msvae/bigvgan_v2_48khz_25hz_base_vae64.json",
    "msvae/model.safetensors",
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

/// Hugging Face repository hosting MovieRoll checkpoints (`yunyangge/MovieRoll`).
pub const MOVIEROLL_HF_REPO: &str = "yunyangge/MovieRoll";

/// Exact file set required from `yunyangge/MovieRoll` for distilled T2V INT8 + AdaLN-128 (~6.1 GB).
pub const MOVIEROLL_T2V_INT8_REQUIRED_FILES: &[&str] = &[
    "distilled/t2v-int8/config.json",
    "distilled/t2v-int8/model.safetensors",
];

/// Exact file set required from `yunyangge/MovieRoll` for distilled I2V INT8 + AdaLN-128 (~6.1 GB).
pub const MOVIEROLL_I2V_INT8_REQUIRED_FILES: &[&str] = &[
    "distilled/i2v-int8/config.json",
    "distilled/i2v-int8/model.safetensors",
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
        name: "groova-music",
        repo_id: GROOVA_MUSIC_HF_REPO,
        companion_tokenizer_repo: None,
        required_files: Some(GROOVA_MUSIC_REQUIRED_FILES),
        requires_root_tokenizer: false,
        approx_size: "~12.4 GB",
        description: "Music (inclusionAI/GroovaMusic Producer + 48 kHz stereo BigVGAN v2 MSVAE)",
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
        name: "movieroll-t2v-int8",
        repo_id: "yunyangge/MovieRoll",
        companion_tokenizer_repo: None,
        required_files: Some(MOVIEROLL_T2V_INT8_REQUIRED_FILES),
        requires_root_tokenizer: false,
        approx_size: "~6.1 GB",
        description: "Video (MovieRoll Distilled T2V 5-step INT8+AdaLN-128 long-form 10-60s, \
                      gated Hunyuan License; requires shared HunyuanVideo-1.5 VAE + Qwen2.5-VL-7B)",
    },
    ModelPreset {
        name: "movieroll-i2v-int8",
        repo_id: "yunyangge/MovieRoll",
        companion_tokenizer_repo: None,
        required_files: Some(MOVIEROLL_I2V_INT8_REQUIRED_FILES),
        requires_root_tokenizer: false,
        approx_size: "~6.1 GB",
        description: "Video (MovieRoll Distilled I2V 5-step INT8+AdaLN-128 long-form 10-60s, \
                      gated Hunyuan License; requires shared HunyuanVideo-1.5 VAE + Qwen2.5-VL-7B)",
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
        name: "cascade3-4bit",
        repo_id: "mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~16.6 GB",
        description: "Nemotron-Labs Cascade-3-30B-A3B (hybrid Mamba-2 + ReLU^2 MoE, MLX 4-bit \
                      g64, 1M ctx)",
    },
    ModelPreset {
        name: "cascade3-nvfp4",
        repo_id: "vroomfondel/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4-ModelOpt",
        companion_tokenizer_repo: Some("nvidia/Nemotron-Labs-Cascade-3-30B-A3B"),
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~18.0 GB",
        description: "Nemotron-Labs Cascade-3-30B-A3B (NVIDIA ModelOpt NVFP4 + BF16 attention)",
    },
    ModelPreset {
        name: "cascade3-bf16",
        repo_id: "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
        companion_tokenizer_repo: None,
        required_files: None,
        requires_root_tokenizer: true,
        approx_size: "~63.2 GB",
        description: "Nemotron-Labs Cascade-3-30B-A3B (official uncompressed BF16 weights)",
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
#[cfg(any(
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr",
    feature = "tts",
    feature = "cosyvoice3",
    feature = "svg"
))]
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
    let cache_dir = opts.resolved_cache_dir();
    find_cached_snapshot(&cache_dir, repo_id, "main", |candidate| {
        is_complete_exact_files(candidate, required_files)
    })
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
fn find_cached_snapshot_for_filter(
    cache_dir: &Path,
    repo_id: &str,
    revision: &str,
    filter: DownloadFilter<'_>,
) -> Option<(PathBuf, u64)> {
    let found = find_cached_snapshot(cache_dir, repo_id, revision, |dir| match filter {
        DownloadFilter::FullModel | DownloadFilter::CausalLm => is_complete_model_snapshot(dir),
        DownloadFilter::TokenizerOnly => dir.join("tokenizer.json").is_file(),
        DownloadFilter::ExactFiles(files) => is_complete_exact_files(dir, files),
    })?;
    let bytes = tensa_hub::dir_size_bytes(&found);
    Some((found, bytes))
}

/// Checks whether a local snapshot already holds `tokenizer.json` (used for lightweight companion
/// tokenizer cache hits without requiring full model weights in that repo).
#[must_use]
pub fn find_cached_tokenizer(cache_dir: &Path, repo_id: &str, revision: &str) -> Option<PathBuf> {
    hub_find_cached_tokenizer(cache_dir, repo_id, revision)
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
    hub_validate_revision(&opts.revision).map_err(|e| anyhow::anyhow!("{e}"))?;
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
                    hub_validate_repo_id(trimmed).map_err(|e| anyhow::anyhow!("{e}"))?;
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

async fn download_repo_files(
    repo_id: &str,
    cache_dir: &Path,
    opts: &HubOptions,
    filter: DownloadFilter<'_>,
) -> Result<(PathBuf, bool)> {
    let downloaded = hub_download_repo_files(repo_id, cache_dir, opts, filter)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let label = match filter {
        DownloadFilter::FullModel | DownloadFilter::ExactFiles(_) | DownloadFilter::CausalLm => {
            "model"
        }
        DownloadFilter::TokenizerOnly => "tokenizer",
    };
    if !downloaded.was_already_latest {
        let mut stderr = std::io::stderr().lock();
        if downloaded.reused_files > 0 {
            let _ = writeln!(
                stderr,
                "Updated {label} `{repo_id}` (reused {} unchanged files [{}], downloaded {} \
                 changed files) -> {}",
                downloaded.reused_files,
                format_bytes(downloaded.reused_bytes),
                downloaded.downloaded_files,
                downloaded.snapshot_dir.display()
            );
        } else {
            let _ = writeln!(
                stderr,
                "Downloaded {label} `{repo_id}` ({} files) -> {}",
                downloaded.downloaded_files,
                downloaded.snapshot_dir.display()
            );
        }
    }
    Ok((downloaded.snapshot_dir, downloaded.was_already_latest))
}

fn looks_like_local_path(spec: &str) -> bool {
    spec.starts_with('/')
        || spec.starts_with("./")
        || spec.starts_with("../")
        || spec.starts_with("~/")
        || spec == "."
        || spec == ".."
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
    use tensa_core::RepoPath;
    use tensa_hub::{
        DownloadFilter, is_complete_model_snapshot, part_path_for, validate_endpoint,
        validate_repo_id, validate_revision, validate_snapshot_sha,
    };
    use tokio::net::TcpListener;

    use super::{
        HubOptions, INDEXTTS_REQUIRED_FILES, find_preset, format_bytes, resolve_or_download_model,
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

        assert!(RepoPath::parse("model-00001-of-00007.safetensors").is_ok());
        assert!(RepoPath::parse("alignment_tokenizer/tokenizer.json").is_ok());
        assert!(RepoPath::parse("../escape.bin").is_err());
        assert!(RepoPath::parse("/etc/passwd").is_err());
        assert!(RepoPath::parse("a\\b").is_err());

        assert!(validate_endpoint("https://huggingface.co").is_ok());
        assert!(validate_endpoint("https://hf-mirror.com").is_ok());
        assert!(validate_endpoint("http://127.0.0.1:9999").is_ok());
        assert!(validate_endpoint("https://user:pass@huggingface.co").is_err());
        assert!(validate_endpoint("https://huggingface.co/?q=1").is_err());
        assert!(validate_endpoint("http://evil.example.com").is_err());
        assert!(validate_endpoint("file:///etc/passwd").is_err());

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

        let mut opts = HubOptions::from_env(Some(format!("http://{addr}")), false);
        opts.token = None;
        opts.cache_dir = Some(temp_cache.clone());
        opts.show_progress = false;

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

        let mut opts = HubOptions::from_env(Some(format!("http://{addr}")), false);
        opts.token = None;
        opts.cache_dir = Some(temp_cache.clone());
        opts.show_progress = false;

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
        assert!(
            DownloadFilter::FullModel.matches(&RepoPath::parse("decision_config.json").unwrap())
        );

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

    #[tokio::test]
    async fn test_should_reject_traversal_sibling_and_allow_nested_subdirectory() {
        let sha = "4444444444444444444444444444444444444444";
        let mock_hub = Router::new()
            .route(
                "/api/models/org/evil-list/revision/main",
                get(move || async move {
                    axum::Json(json!({
                        "sha": sha,
                        "siblings": [
                            { "rfilename": "config.json" },
                            { "rfilename": "../escape.safetensors" }
                        ]
                    }))
                }),
            )
            .route(
                "/api/models/org/nested-ok/revision/main",
                get(move || async move {
                    axum::Json(json!({
                        "sha": sha,
                        "siblings": [
                            { "rfilename": "config.json" },
                            { "rfilename": "tokenizer.json" },
                            { "rfilename": "alignment_tokenizer/tokenizer.json" },
                            { "rfilename": "model.safetensors" }
                        ]
                    }))
                }),
            )
            .route(
                "/org/nested-ok/resolve/4444444444444444444444444444444444444444/config.json",
                get(|| async { "{}" }),
            )
            .route(
                "/org/nested-ok/resolve/4444444444444444444444444444444444444444/tokenizer.json",
                get(|| async { "{}" }),
            )
            .route(
                "/org/nested-ok/resolve/4444444444444444444444444444444444444444/\
                 alignment_tokenizer/tokenizer.json",
                get(|| async { "{}" }),
            )
            .route(
                "/org/nested-ok/resolve/4444444444444444444444444444444444444444/model.safetensors",
                get(|| async { "ST" }),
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

        let tmp = tempfile::tempdir().unwrap();
        let mut opts = HubOptions::from_env(Some(format!("http://{addr}")), false);
        opts.token = None;
        opts.cache_dir = Some(tmp.path().to_path_buf());
        opts.show_progress = false;

        let bad = resolve_or_download_model("org/evil-list", None, None, &opts).await;
        assert!(bad.is_err(), "traversal sibling must fail the entire pull");

        let ok = resolve_or_download_model("org/nested-ok", None, None, &opts).await;
        assert!(
            ok.is_ok(),
            "nested subdirectory sibling must succeed: {ok:?}"
        );
        if let Ok(res) = ok {
            assert!(
                res.model_dir
                    .join("alignment_tokenizer/tokenizer.json")
                    .is_file()
            );
        }

        server_task.abort();
    }
}
