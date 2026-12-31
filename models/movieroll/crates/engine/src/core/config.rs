//! Model configuration, built-in sampling profiles, and validated generation requests
//! matching `Tencent-Hunyuan/MovieRoll` (`clade:DES-578` §1).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::core::error::{MovieRollError, Result};

/// Canonical transformer model type identifier in `config.json`.
pub const MODEL_TYPE: &str = "MovieRoll-16164-MMDiT";

/// Spatial compression factor of the HunyuanVideo-1.5 3D Causal VAE (`16x`).
pub const VAE_SPATIAL_COMPRESSION: usize = 16;

/// Temporal compression factor of the HunyuanVideo-1.5 3D Causal VAE (`4x`).
pub const VAE_TEMPORAL_COMPRESSION: usize = 4;

/// Number of latent channels produced by the 3D Causal VAE.
pub const VAE_LATENT_CHANNELS: usize = 32;

/// Number of FlowMatch training timesteps (`t in [0, 1000]`).
pub const NUM_TRAIN_TIMESTEPS: usize = 1000;

/// Maximum supported video pixel frames (1 minute @ 24 fps: `16 * 90 + 1`).
pub const MAX_NUM_FRAMES: usize = 1441;

/// Minimum allowed pixel width / height (multiple of 16).
pub const MIN_RESOLUTION: usize = 128;

/// Maximum allowed pixel width / height (multiple of 16).
pub const MAX_RESOLUTION: usize = 1024;

/// Maximum number of sequential events in one multi-event request.
pub const MAX_EVENTS: usize = 32;

/// Maximum prompt payload size in UTF-8 bytes per event.
pub const MAX_PROMPT_BYTES: usize = 8192;

/// Sampling chain mode encoded in `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SamplingMode {
    /// 50-step multi-step supervised base model with AnnealCFG.
    Base,
    /// 5-step CuLT-DMD distilled generator with no CFG.
    Distilled,
}

/// Generation conditioning task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskMode {
    /// Text-to-video (`chunks = [1 + C, C, ...]`).
    T2v,
    /// Image-to-video (`chunks = [1, C, ...]`, chunk 0 is the VAE-encoded anchor image).
    I2v,
}

/// Fixed architectural dimensions of `MovieRoll-16164-MMDiT`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct MovieRollArchConfig {
    /// VAE latent channel count (`32`; `PatchEmbed` consumes `2 * in_channels + 1 = 65`).
    pub in_channels: usize,
    /// Transformer output channel count (`32`).
    pub out_channels: usize,
    /// Number of `MMDoubleStreamBlock` layers (`54`).
    pub mm_double_blocks_depth: usize,
    /// 3D RoPE axial frequency dimensions `[T, H, W]` (`[16, 56, 56]`, sum = `head_dim`).
    pub rope_dim_list: [usize; 3],
    /// Transformer hidden dimension (`2048`).
    pub hidden_size: usize,
    /// Number of attention heads (`16`).
    pub heads_num: usize,
    /// MLP expansion ratio (`4`).
    pub mlp_width_ratio: usize,
    /// Patchify dimensions `[T, H, W]` (`[1, 1, 1]`).
    pub patch_size: [usize; 3],
    /// Primary LLM text encoder hidden dimension (`3584` for `Qwen2.5-VL-7B`).
    pub text_states_dim: usize,
    /// RoPE base theta (`256.0` for HunyuanVideo-1.5 / MovieRoll).
    pub rope_theta: u32,
}

impl Default for MovieRollArchConfig {
    fn default() -> Self {
        Self {
            in_channels: VAE_LATENT_CHANNELS,
            out_channels: VAE_LATENT_CHANNELS,
            mm_double_blocks_depth: 54,
            rope_dim_list: [16, 56, 56],
            hidden_size: 2048,
            heads_num: 16,
            mlp_width_ratio: 4,
            patch_size: [1, 1, 1],
            text_states_dim: 3584,
            rope_theta: 256,
        }
    }
}

impl MovieRollArchConfig {
    /// Head dimension (`hidden_size / heads_num`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.hidden_size / self.heads_num
    }

    /// Input channel count for `PatchEmbed` (`2 * in_channels + 1`).
    #[must_use]
    pub const fn patch_embed_in_channels(&self) -> usize {
        self.in_channels * 2 + 1
    }

    /// Validates all architectural invariants.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if dimensions are inconsistent.
    pub fn validate(&self) -> Result<()> {
        if self.heads_num == 0 || !self.hidden_size.is_multiple_of(self.heads_num) {
            return Err(MovieRollError::InvalidConfig(format!(
                "hidden_size ({}) must be divisible by heads_num ({})",
                self.hidden_size, self.heads_num
            )));
        }
        let head_dim = self.head_dim();
        let rope_sum: usize = self.rope_dim_list.iter().sum();
        if rope_sum != head_dim {
            return Err(MovieRollError::InvalidConfig(format!(
                "sum(rope_dim_list) ({rope_sum}) must equal head_dim ({head_dim})"
            )));
        }
        if self
            .rope_dim_list
            .iter()
            .any(|&d| d == 0 || !d.is_multiple_of(2))
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "each rope_dim_list entry must be a positive even integer, got {:?}",
                self.rope_dim_list
            )));
        }
        if self.mm_double_blocks_depth == 0
            || self.in_channels == 0
            || self.out_channels == 0
            || self.mlp_width_ratio == 0
            || self.rope_theta == 0
            || self.text_states_dim == 0
            || self.patch_size.contains(&0)
        {
            return Err(MovieRollError::InvalidConfig(
                "depth, channels, mlp_width_ratio, rope_theta, text_states_dim, and patch_size \
                 must all be positive"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

/// Full checkpoint sampling & streaming configuration loaded from `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MovieRollConfig {
    /// Sampling regime (`base` or `distilled`).
    pub sampling_mode: SamplingMode,
    /// Model type string (must be `"MovieRoll-16164-MMDiT"`).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Default pixel height (multiple of 16, default `480`).
    #[serde(default = "default_height")]
    pub height: usize,
    /// Default pixel width (multiple of 16, default `864`).
    #[serde(default = "default_width")]
    pub width: usize,
    /// Default video frame rate in Hz (default `24`).
    #[serde(default = "default_fps")]
    pub video_fps: u32,
    /// Primary text encoder max token length (`1000`).
    #[serde(default = "default_text_len")]
    pub text_len: usize,
    /// ByT5 glyph encoder max byte length (`256`).
    #[serde(default = "default_byt5_max_length")]
    pub byt5_max_length: usize,
    /// Latent frames per regular chunk (`4`).
    #[serde(default = "default_chunk_size")]
    pub chunk_size: usize,
    /// Number of chunks denoised simultaneously in one rolling window (`5`).
    #[serde(default = "default_window_size")]
    pub window_size: usize,
    /// Compact RoPE frame capacity (`120`).
    #[serde(default = "default_max_num_latent_frames")]
    pub max_num_latent_frames: usize,
    /// Number of shallow blocks keeping full history (`6` of `54`).
    #[serde(default = "default_full_history_block_num")]
    pub full_history_block_num: usize,
    /// Whether periodic & event-boundary KV recomputation is enabled.
    #[serde(default = "default_true")]
    pub kv_recompute_enabled: bool,
    /// Full-history chunk count that triggers KV recomputation (`18`).
    #[serde(default = "default_kv_recompute_threshold")]
    pub kv_recompute_threshold: usize,
    /// Number of most-recent history chunks retained by KV recomputation (`3`).
    #[serde(default = "default_kv_recompute_recent_k")]
    pub kv_recompute_recent_k: usize,
    /// Streaming VAE decode chunk size in latent frames (`4`).
    #[serde(default = "default_chunk_size")]
    pub vae_stream_decode_max_chunk_size: usize,
    /// Base chain inference step count (`50`).
    #[serde(default)]
    pub num_inference_steps: Option<usize>,
    /// Base chain FlowMatch shift (`5.0`).
    #[serde(default)]
    pub flow_shift: Option<f32>,
    /// Base chain CFG toggle (`true`).
    #[serde(default)]
    pub use_cfg: Option<bool>,
    /// Base chain AnnealCFG lower bound (`1.0`).
    #[serde(default)]
    pub cfg_min: Option<f32>,
    /// Base chain AnnealCFG upper bound (`4.0`).
    #[serde(default)]
    pub cfg_max: Option<f32>,
    /// Optional base chain default negative prompt.
    #[serde(default)]
    pub negative_prompt: Option<String>,
    /// Base chain context noise enable flag.
    #[serde(default)]
    pub context_noise_enabled: Option<bool>,
    /// Base chain context noise sigma (`0.05`).
    #[serde(default)]
    pub inference_context_noise: Option<f32>,
    /// Distilled chain explicit denoising timestep ladder (`[1000, 800, 600, 400, 200]`).
    #[serde(default)]
    pub denoising_step_list: Option<Vec<usize>>,
    /// Distilled chain timestep shift (`5.0`).
    #[serde(default)]
    pub timestep_shift: Option<f32>,
    /// Distilled chain context noise sigma (`0.15` for T2V, `0.0` for I2V).
    #[serde(default)]
    pub context_noise: Option<f32>,
    /// Prompt template key for image encoding (`"li-dit-encode-image-json"`).
    #[serde(default)]
    pub prompt_template: Option<String>,
    /// Prompt template key for video encoding (`"li-dit-encode-video-json"`).
    #[serde(default)]
    pub prompt_template_video: Option<String>,
}

fn default_model_type() -> String {
    MODEL_TYPE.to_owned()
}
const fn default_height() -> usize {
    480
}
const fn default_width() -> usize {
    864
}
const fn default_fps() -> u32 {
    24
}
const fn default_text_len() -> usize {
    1000
}
const fn default_byt5_max_length() -> usize {
    256
}
const fn default_chunk_size() -> usize {
    4
}
const fn default_window_size() -> usize {
    5
}
const fn default_max_num_latent_frames() -> usize {
    120
}
const fn default_full_history_block_num() -> usize {
    6
}
const fn default_kv_recompute_threshold() -> usize {
    18
}
const fn default_kv_recompute_recent_k() -> usize {
    3
}
const fn default_true() -> bool {
    true
}

impl MovieRollConfig {
    /// Built-in default profile for `MovieRoll-Distilled` (T2V or I2V).
    #[must_use]
    pub fn distilled_default(task: TaskMode) -> Self {
        Self {
            sampling_mode: SamplingMode::Distilled,
            model_type: MODEL_TYPE.to_owned(),
            height: default_height(),
            width: default_width(),
            video_fps: default_fps(),
            text_len: default_text_len(),
            byt5_max_length: default_byt5_max_length(),
            chunk_size: default_chunk_size(),
            window_size: default_window_size(),
            max_num_latent_frames: default_max_num_latent_frames(),
            full_history_block_num: default_full_history_block_num(),
            kv_recompute_enabled: true,
            kv_recompute_threshold: default_kv_recompute_threshold(),
            kv_recompute_recent_k: default_kv_recompute_recent_k(),
            vae_stream_decode_max_chunk_size: default_chunk_size(),
            num_inference_steps: None,
            flow_shift: None,
            use_cfg: Some(false),
            cfg_min: None,
            cfg_max: None,
            negative_prompt: None,
            context_noise_enabled: None,
            inference_context_noise: None,
            denoising_step_list: Some(vec![1000, 800, 600, 400, 200]),
            timestep_shift: Some(5.0),
            context_noise: Some(match task {
                TaskMode::T2v => 0.15,
                TaskMode::I2v => 0.0,
            }),
            prompt_template: Some("li-dit-encode-image-json".to_owned()),
            prompt_template_video: Some("li-dit-encode-video-json".to_owned()),
        }
    }

    /// Built-in default profile for `MovieRoll-Base` (50 steps with AnnealCFG).
    #[must_use]
    pub fn base_default() -> Self {
        Self {
            sampling_mode: SamplingMode::Base,
            model_type: MODEL_TYPE.to_owned(),
            height: default_height(),
            width: default_width(),
            video_fps: default_fps(),
            text_len: default_text_len(),
            byt5_max_length: default_byt5_max_length(),
            chunk_size: default_chunk_size(),
            window_size: default_window_size(),
            max_num_latent_frames: default_max_num_latent_frames(),
            full_history_block_num: default_full_history_block_num(),
            kv_recompute_enabled: true,
            kv_recompute_threshold: default_kv_recompute_threshold(),
            kv_recompute_recent_k: default_kv_recompute_recent_k(),
            vae_stream_decode_max_chunk_size: default_chunk_size(),
            num_inference_steps: Some(50),
            flow_shift: Some(5.0),
            use_cfg: Some(true),
            cfg_min: Some(1.0),
            cfg_max: Some(4.0),
            negative_prompt: None,
            context_noise_enabled: Some(true),
            inference_context_noise: Some(0.05),
            denoising_step_list: None,
            timestep_shift: None,
            context_noise: None,
            prompt_template: Some("li-dit-encode-image-json".to_owned()),
            prompt_template_video: Some("li-dit-encode-video-json".to_owned()),
        }
    }

    /// Loads and validates a checkpoint `config.json` file (sync loader, invoked from
    /// `spawn_blocking`).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Io`], [`MovieRollError::Json`], or
    /// [`MovieRollError::InvalidConfig`].
    #[allow(clippy::disallowed_methods)]
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|source| MovieRollError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_json_str(&raw)
    }

    /// Parses and validates a JSON string representing `config.json`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Json`] or [`MovieRollError::InvalidConfig`].
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(raw)?;
        cfg.validate(&MovieRollArchConfig::default())?;
        Ok(cfg)
    }

    /// Effective FlowMatch shift value (`timestep_shift` for Distilled, `flow_shift` for Base).
    #[must_use]
    pub fn effective_shift(&self) -> f32 {
        match self.sampling_mode {
            SamplingMode::Distilled => self.timestep_shift.unwrap_or(5.0),
            SamplingMode::Base => self.flow_shift.unwrap_or(5.0),
        }
    }

    /// Effective context noise sigma in `[0.0, 1.0)`.
    ///
    /// Returns `0.0` when disabled so callers do not draw from the RNG.
    #[must_use]
    pub fn effective_context_noise(&self) -> f32 {
        match self.sampling_mode {
            SamplingMode::Distilled => self.context_noise.unwrap_or(0.15),
            SamplingMode::Base => {
                if self.context_noise_enabled.unwrap_or(true) {
                    self.inference_context_noise.unwrap_or(0.05)
                } else {
                    0.0
                }
            }
        }
    }

    /// Effective distilled denoising ladder (defaults to `[1000, 800, 600, 400, 200]`).
    #[must_use]
    pub fn effective_distilled_steps(&self) -> Vec<usize> {
        self.denoising_step_list
            .clone()
            .unwrap_or_else(|| vec![1000, 800, 600, 400, 200])
    }

    /// Effective base inference step count (defaults to `50`).
    #[must_use]
    pub fn effective_base_steps(&self) -> usize {
        self.num_inference_steps.unwrap_or(50)
    }

    /// Validates every geometric, RoPE capacity, and sampling invariant.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] on any violated constraint.
    pub fn validate(&self, arch: &MovieRollArchConfig) -> Result<()> {
        arch.validate()?;
        if self.model_type != MODEL_TYPE {
            return Err(MovieRollError::InvalidConfig(format!(
                "unsupported model_type `{}`; expected `{MODEL_TYPE}`",
                self.model_type
            )));
        }
        validate_resolution(self.width, self.height)?;
        if self.chunk_size == 0 || self.window_size == 0 {
            return Err(MovieRollError::InvalidConfig(
                "chunk_size and window_size must be positive".to_owned(),
            ));
        }
        if self.full_history_block_num > arch.mm_double_blocks_depth {
            return Err(MovieRollError::InvalidConfig(format!(
                "full_history_block_num ({}) exceeds mm_double_blocks_depth ({})",
                self.full_history_block_num, arch.mm_double_blocks_depth
            )));
        }
        if self.kv_recompute_enabled {
            let max_frames_before_recompute = self
                .kv_recompute_threshold
                .checked_add(self.window_size)
                .and_then(|c| c.checked_mul(self.chunk_size))
                .and_then(|f| f.checked_add(1))
                .ok_or_else(|| {
                    MovieRollError::InvalidConfig("KV recompute frame budget overflow".to_owned())
                })?;
            if max_frames_before_recompute > self.max_num_latent_frames {
                return Err(MovieRollError::InvalidConfig(format!(
                    "KV recompute threshold ({}) + window ({}) * chunk ({}) + 1 = {} exceeds \
                     max_num_latent_frames ({})",
                    self.kv_recompute_threshold,
                    self.window_size,
                    self.chunk_size,
                    max_frames_before_recompute,
                    self.max_num_latent_frames
                )));
            }
        }
        let ctx_noise = self.effective_context_noise();
        if !ctx_noise.is_finite() || !(0.0..1.0).contains(&ctx_noise) {
            return Err(MovieRollError::InvalidConfig(format!(
                "context_noise must be finite in [0.0, 1.0), got {ctx_noise}"
            )));
        }
        let shift = self.effective_shift();
        if !shift.is_finite() || shift <= 0.0 {
            return Err(MovieRollError::InvalidConfig(format!(
                "timestep/flow shift must be positive and finite, got {shift}"
            )));
        }
        match self.sampling_mode {
            SamplingMode::Distilled => {
                let steps = self.effective_distilled_steps();
                if steps.len() != self.window_size {
                    return Err(MovieRollError::InvalidConfig(format!(
                        "distilled denoising_step_list length ({}) must equal window_size ({})",
                        steps.len(),
                        self.window_size
                    )));
                }
                for (idx, &t) in steps.iter().enumerate() {
                    if t == 0 || t > NUM_TRAIN_TIMESTEPS {
                        return Err(MovieRollError::InvalidConfig(format!(
                            "denoising_step_list[{idx}] = {t} outside (0, {NUM_TRAIN_TIMESTEPS}]"
                        )));
                    }
                    if let Some(&prev) = idx.checked_sub(1).and_then(|p| steps.get(p))
                        && prev <= t
                    {
                        return Err(MovieRollError::InvalidConfig(format!(
                            "denoising_step_list must be strictly descending: {steps:?}"
                        )));
                    }
                }
            }
            SamplingMode::Base => {
                let steps = self.effective_base_steps();
                if steps == 0 || !steps.is_multiple_of(self.window_size) {
                    return Err(MovieRollError::InvalidConfig(format!(
                        "base num_inference_steps ({steps}) must be a positive multiple of \
                         window_size ({})",
                        self.window_size
                    )));
                }
                let cfg_min = self.cfg_min.unwrap_or(1.0);
                let cfg_max = self.cfg_max.unwrap_or(4.0);
                if !cfg_min.is_finite()
                    || !cfg_max.is_finite()
                    || cfg_min < 0.0
                    || cfg_max < cfg_min
                {
                    return Err(MovieRollError::InvalidConfig(format!(
                        "invalid AnnealCFG bounds: cfg_min={cfg_min}, cfg_max={cfg_max}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Validates output pixel dimensions (`128..=1024`, multiple of `16`).
///
/// # Errors
/// Returns [`MovieRollError::InvalidConfig`] when out of range or misaligned.
pub fn validate_resolution(width: usize, height: usize) -> Result<()> {
    if !(MIN_RESOLUTION..=MAX_RESOLUTION).contains(&width)
        || !width.is_multiple_of(VAE_SPATIAL_COMPRESSION)
    {
        return Err(MovieRollError::InvalidConfig(format!(
            "width ({width}) must be a multiple of {VAE_SPATIAL_COMPRESSION} within \
             {MIN_RESOLUTION}..={MAX_RESOLUTION}"
        )));
    }
    if !(MIN_RESOLUTION..=MAX_RESOLUTION).contains(&height)
        || !height.is_multiple_of(VAE_SPATIAL_COMPRESSION)
    {
        return Err(MovieRollError::InvalidConfig(format!(
            "height ({height}) must be a multiple of {VAE_SPATIAL_COMPRESSION} within \
             {MIN_RESOLUTION}..={MAX_RESOLUTION}"
        )));
    }
    Ok(())
}

/// One sequential prompt event in a single- or multi-event rollout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventPrompt {
    /// Positive text prompt describing this scene / event.
    pub prompt: String,
}

impl EventPrompt {
    /// Constructs a validated event prompt.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if empty or exceeding [`MAX_PROMPT_BYTES`].
    pub fn new(prompt: impl Into<String>) -> Result<Self> {
        let prompt = prompt.into();
        let trimmed = prompt.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_PROMPT_BYTES {
            return Err(MovieRollError::InvalidConfig(format!(
                "event prompt must be non-empty and <= {MAX_PROMPT_BYTES} bytes"
            )));
        }
        Ok(Self {
            prompt: trimmed.to_owned(),
        })
    }
}

/// Validated generation request passed into the MovieRoll pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MovieRollRequest {
    /// Ordered list of 1..=32 event prompts.
    pub events: Vec<EventPrompt>,
    /// Generation task (`T2v` or `I2v`).
    pub task: TaskMode,
    /// Output pixel width (multiple of 16).
    pub width: usize,
    /// Output pixel height (multiple of 16).
    pub height: usize,
    /// Output pixel frame count (must satisfy `16k + 1`, within `17..=1441`).
    pub num_frames: usize,
    /// Output video frame rate in Hz.
    pub fps: f32,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Optional override for context noise sigma in `[0.0, 1.0)`.
    pub context_noise_override: Option<f32>,
    /// Optional negative prompt (Base mode with CFG only).
    pub negative_prompt: Option<String>,
    /// Request concurrent streaming playback (chunk-by-chunk VAE decode + fMP4 flush).
    pub stream_playback: bool,
}

impl MovieRollRequest {
    /// Creates a new generation request with default optional fields.
    #[must_use]
    pub const fn new(
        events: Vec<EventPrompt>,
        task: TaskMode,
        width: usize,
        height: usize,
        num_frames: usize,
        fps: f32,
        seed: u64,
    ) -> Self {
        Self {
            events,
            task,
            width,
            height,
            num_frames,
            fps,
            seed,
            context_noise_override: None,
            negative_prompt: None,
            stream_playback: false,
        }
    }

    /// Overrides the checkpoint's default context noise sigma.
    #[must_use]
    pub const fn with_context_noise_override(mut self, sigma: Option<f32>) -> Self {
        self.context_noise_override = sigma;
        self
    }

    /// Sets an optional negative prompt (Base mode with CFG only).
    #[must_use]
    pub fn with_negative_prompt(mut self, prompt: Option<String>) -> Self {
        self.negative_prompt = prompt;
        self
    }

    /// Enables or disables incremental streaming playback (fMP4, requires >= 12 GiB VRAM).
    #[must_use]
    pub const fn with_stream_playback(mut self, enabled: bool) -> Self {
        self.stream_playback = enabled;
        self
    }

    /// Validates all request boundaries against `cfg`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] on any boundary violation.
    pub fn validate(&self, cfg: &MovieRollConfig) -> Result<()> {
        if self.events.is_empty() || self.events.len() > MAX_EVENTS {
            return Err(MovieRollError::InvalidConfig(format!(
                "events count ({}) must be in 1..={MAX_EVENTS}",
                self.events.len()
            )));
        }
        for (i, ev) in self.events.iter().enumerate() {
            let trimmed = ev.prompt.trim();
            if trimmed.is_empty() || trimmed.len() > MAX_PROMPT_BYTES {
                return Err(MovieRollError::InvalidConfig(format!(
                    "events[{i}] must be non-empty and <= {MAX_PROMPT_BYTES} bytes"
                )));
            }
        }
        validate_resolution(self.width, self.height)?;
        if self.num_frames == 0 || self.num_frames > MAX_NUM_FRAMES {
            return Err(MovieRollError::InvalidConfig(format!(
                "num_frames ({}) must be in 1..={MAX_NUM_FRAMES}",
                self.num_frames
            )));
        }
        let step_unit = VAE_TEMPORAL_COMPRESSION
            .checked_mul(cfg.chunk_size)
            .ok_or_else(|| MovieRollError::InvalidConfig("chunk stride overflow".to_owned()))?;
        if self.num_frames <= step_unit || !(self.num_frames - 1).is_multiple_of(step_unit) {
            return Err(MovieRollError::InvalidConfig(format!(
                "num_frames ({}) must satisfy `{step_unit} * k + 1` with k >= 1 (e.g. 17, 241, \
                 721, 1441)",
                self.num_frames
            )));
        }
        if !self.fps.is_finite() || !(1.0..=60.0).contains(&self.fps) {
            return Err(MovieRollError::InvalidConfig(format!(
                "fps ({}) must be within 1.0..=60.0",
                self.fps
            )));
        }
        if let Some(sigma) = self.context_noise_override
            && (!sigma.is_finite() || !(0.0..=0.5).contains(&sigma))
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "context_noise_override ({sigma}) must be finite in [0.0, 0.5]"
            )));
        }
        if let Some(ref neg) = self.negative_prompt
            && neg.len() > MAX_PROMPT_BYTES
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "negative_prompt exceeds {MAX_PROMPT_BYTES} bytes"
            )));
        }
        if (!cfg.kv_recompute_enabled || cfg.kv_recompute_threshold == 0)
            && self.latent_frames() > cfg.max_num_latent_frames
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "latent_frames ({}) exceeds max_num_latent_frames ({}) when KV recomputation is \
                 disabled",
                self.latent_frames(),
                cfg.max_num_latent_frames
            )));
        }
        Ok(())
    }

    /// Number of latent frames corresponding to `self.num_frames`.
    #[must_use]
    pub const fn latent_frames(&self) -> usize {
        if self.num_frames == 0 {
            0
        } else {
            (self.num_frames - 1) / VAE_TEMPORAL_COMPRESSION + 1
        }
    }

    /// Latent spatial height (`height / 16`).
    #[must_use]
    pub const fn latent_height(&self) -> usize {
        self.height / VAE_SPATIAL_COMPRESSION
    }

    /// Latent spatial width (`width / 16`).
    #[must_use]
    pub const fn latent_width(&self) -> usize {
        self.width / VAE_SPATIAL_COMPRESSION
    }

    /// Latent tokens per frame (`(height / 16) * (width / 16)`).
    #[must_use]
    pub const fn tokens_per_frame(&self) -> usize {
        self.latent_height() * self.latent_width()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_distilled_and_base_profiles_validate() {
        let arch = MovieRollArchConfig::default();
        assert_eq!(arch.head_dim(), 128);
        assert_eq!(arch.patch_embed_in_channels(), 65);
        assert!(arch.validate().is_ok());

        let t2v = MovieRollConfig::distilled_default(TaskMode::T2v);
        assert!(t2v.validate(&arch).is_ok());
        assert!((t2v.effective_context_noise() - 0.15).abs() < 1e-6);

        let i2v = MovieRollConfig::distilled_default(TaskMode::I2v);
        assert!(i2v.validate(&arch).is_ok());
        assert_eq!(i2v.effective_context_noise(), 0.0);

        let base = MovieRollConfig::base_default();
        assert!(base.validate(&arch).is_ok());
        assert!((base.effective_context_noise() - 0.05).abs() < 1e-6);
    }

    #[test]
    fn test_parse_upstream_distilled_config_json() {
        let upstream = r#"{
            "sampling_mode": "distilled",
            "model_type": "MovieRoll-16164-MMDiT",
            "height": 480,
            "width": 864,
            "video_fps": 24,
            "text_len": 1000,
            "byt5_max_length": 256,
            "chunk_size": 4,
            "window_size": 5,
            "max_num_latent_frames": 120,
            "full_history_block_num": 6,
            "kv_recompute_enabled": true,
            "kv_recompute_threshold": 18,
            "kv_recompute_recent_k": 3,
            "vae_stream_decode_max_chunk_size": 4,
            "denoising_step_list": [1000, 800, 600, 400, 200],
            "timestep_shift": 5.0,
            "context_noise": 0.15
        }"#;
        let cfg = MovieRollConfig::from_json_str(upstream);
        assert!(cfg.is_ok());
    }

    #[test]
    fn test_rejects_rope_capacity_overflow_and_bad_frames() {
        let arch = MovieRollArchConfig::default();
        let mut cfg = MovieRollConfig::distilled_default(TaskMode::T2v);
        cfg.max_num_latent_frames = 80; // (18 + 5) * 4 + 1 = 93 > 80
        assert!(cfg.validate(&arch).is_err());

        let valid_cfg = MovieRollConfig::distilled_default(TaskMode::T2v);
        let ev = EventPrompt::new("A red fox trots across snow.");
        assert!(ev.is_ok());
        let bad_req = MovieRollRequest {
            events: vec![ev.unwrap_or_else(|_| unreachable!())],
            task: TaskMode::T2v,
            width: 864,
            height: 480,
            num_frames: 100, // not 16k + 1
            fps: 24.0,
            seed: 930,
            context_noise_override: None,
            negative_prompt: None,
            stream_playback: false,
        };
        assert!(bad_req.validate(&valid_cfg).is_err());
    }
}
