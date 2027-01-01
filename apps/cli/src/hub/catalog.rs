//! Built-in Hugging Face model presets and required-file manifests.
#![forbid(unsafe_code)]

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
