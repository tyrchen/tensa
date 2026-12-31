//! Checkpoint manifest and configuration schemas matching `inclusionAI/GroovaMusic`
//! (`clade:DES-597` §1).
#![allow(
    clippy::disallowed_methods,
    reason = "synchronous checkpoint loader crate invoked inside spawn_blocking"
)]

use std::{
    fs,
    path::{Path, PathBuf},
};

use serde::Deserialize;

use crate::core::error::{GroovaError, Result};

/// Maximum JSON config file size read from disk (2 MiB DoS guard).
const MAX_CONFIG_BYTES: usize = 2 * 1024 * 1024;

/// Standard GroovaMusic MSVAE output sample rate (48 kHz).
pub const GROOVA_SAMPLE_RATE: u32 = 48_000;
/// Standard GroovaMusic MSVAE latent frame rate (25 Hz).
pub const GROOVA_FRAME_RATE: usize = 25;
/// Audio samples decoded per latent frame (`48_000 / 25 = 1,920`).
pub const GROOVA_SAMPLES_PER_FRAME: usize = (GROOVA_SAMPLE_RATE as usize) / GROOVA_FRAME_RATE;
/// Stereo output channel count (`2`).
pub const GROOVA_AUDIO_CHANNELS: usize = 2;

/// Root `config.json` manifest locating `groova/` and `msvae/` artifacts inside a checkpoint.
#[derive(Debug, Clone, Deserialize)]
pub struct RootManifest {
    /// Model family identifier (`"groovamusic"`).
    pub model_type: String,
    /// Output audio sample rate (expected `48000`).
    #[serde(default = "default_sample_rate")]
    pub sampling_rate: u32,
    /// Output audio channel count (expected `2`).
    #[serde(default = "default_audio_channels")]
    pub audio_channels: usize,
    /// Relative paths for the Producer autoregressive model.
    pub groova: GroovaPaths,
    /// Relative paths for the MSVAE BigVGAN v2 waveform decoder.
    pub msvae: MsvaePaths,
}

const fn default_sample_rate() -> u32 {
    GROOVA_SAMPLE_RATE
}

const fn default_audio_channels() -> usize {
    GROOVA_AUDIO_CHANNELS
}

/// Relative paths under the checkpoint root for Producer assets.
#[derive(Debug, Clone, Deserialize)]
pub struct GroovaPaths {
    /// Path to `groova/config.json`.
    pub config: String,
    /// Path to `groova/model.safetensors`.
    pub weights: String,
    /// Path to `groova/tokenizer.json`.
    pub tokenizer: String,
    /// Path to `groova/tokenizer_config.json`.
    pub tokenizer_config: String,
}

/// Relative paths under the checkpoint root for MSVAE BigVGAN v2 assets.
#[derive(Debug, Clone, Deserialize)]
pub struct MsvaePaths {
    /// Path to `msvae/bigvgan_v2_48khz_25hz_base_vae64.json`.
    pub config: String,
    /// Path to `msvae/model.safetensors`.
    pub weights: String,
}

/// Resolved canonical file paths and validated configs for a complete GroovaMusic checkpoint.
#[derive(Debug, Clone)]
pub struct ResolvedCheckpoint {
    /// Canonical checkpoint root directory.
    pub root_dir: PathBuf,
    /// Parsed root manifest.
    pub manifest: RootManifest,
    /// Validated Producer configuration.
    pub groova_config: GroovaConfig,
    /// Validated MSVAE BigVGAN v2 configuration.
    pub msvae_config: MsvaeConfig,
    /// Required special token IDs from `tokenizer_config.json`.
    pub special_tokens: GroovaSpecialTokens,
    /// Path to `groova/model.safetensors`.
    pub groova_weights: PathBuf,
    /// Path to `groova/tokenizer.json`.
    pub tokenizer_json: PathBuf,
    /// Path to `msvae/model.safetensors`.
    pub msvae_weights: PathBuf,
}

impl ResolvedCheckpoint {
    /// Discovers, validates, and loads all JSON configs from `checkpoint_dir` without loading
    /// tensor payloads.
    ///
    /// # Errors
    /// Returns [`GroovaError`] if paths escape `checkpoint_dir`, required files are missing, or
    /// any configuration invariant fails.
    pub fn load(checkpoint_dir: impl AsRef<Path>) -> Result<Self> {
        let root_dir = fs::canonicalize(checkpoint_dir.as_ref()).map_err(|err| {
            GroovaError::Config(format!(
                "cannot resolve checkpoint directory '{}': {err}",
                checkpoint_dir.as_ref().display()
            ))
        })?;
        let manifest_path = safe_join(&root_dir, "config.json")?;
        let manifest: RootManifest = read_json_bounded(&manifest_path)?;
        if manifest.model_type != "groovamusic" {
            return Err(GroovaError::Config(format!(
                "expected model_type 'groovamusic', got '{}'",
                manifest.model_type
            )));
        }
        if manifest.sampling_rate != GROOVA_SAMPLE_RATE {
            return Err(GroovaError::Config(format!(
                "unsupported sampling_rate {}, expected {GROOVA_SAMPLE_RATE}",
                manifest.sampling_rate
            )));
        }
        if manifest.audio_channels != GROOVA_AUDIO_CHANNELS {
            return Err(GroovaError::Config(format!(
                "unsupported audio_channels {}, expected {GROOVA_AUDIO_CHANNELS}",
                manifest.audio_channels
            )));
        }

        let groova_cfg_path = safe_join(&root_dir, &manifest.groova.config)?;
        let groova_weights = safe_join(&root_dir, &manifest.groova.weights)?;
        let tokenizer_json = safe_join(&root_dir, &manifest.groova.tokenizer)?;
        let tokenizer_cfg_path = safe_join(&root_dir, &manifest.groova.tokenizer_config)?;
        let msvae_cfg_path = safe_join(&root_dir, &manifest.msvae.config)?;
        let msvae_weights = safe_join(&root_dir, &manifest.msvae.weights)?;

        let groova_config: GroovaConfig = read_json_bounded(&groova_cfg_path)?;
        groova_config.validate()?;

        let msvae_config: MsvaeConfig = read_json_bounded(&msvae_cfg_path)?;
        msvae_config.validate(groova_config.feat_dim)?;

        let tok_cfg: TokenizerConfigFile = read_json_bounded(&tokenizer_cfg_path)?;
        let special_tokens = tok_cfg.groova_special_tokens;
        special_tokens.validate(
            groova_config.abc_enabled,
            groova_config.lm_config.vocab_size,
        )?;

        Ok(Self {
            root_dir,
            manifest,
            groova_config,
            msvae_config,
            special_tokens,
            groova_weights,
            tokenizer_json,
            msvae_weights,
        })
    }
}

/// Joins a relative manifest path under `root_dir`, rejecting traversal (`..`), absolute paths,
/// NUL bytes, and symlink escapes (`clade:RFC-159`).
pub fn safe_join(root_dir: &Path, rel: &str) -> Result<PathBuf> {
    if rel.is_empty() || rel.len() > 512 || rel.contains('\0') {
        return Err(GroovaError::Config(format!(
            "invalid relative path in manifest: '{rel}'"
        )));
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err(GroovaError::Config(format!(
            "manifest path must be relative, got '{rel}'"
        )));
    }
    for comp in rel_path.components() {
        match comp {
            std::path::Component::Normal(_) | std::path::Component::CurDir => {}
            _ => {
                return Err(GroovaError::Config(format!(
                    "manifest path contains forbidden component: '{rel}'"
                )));
            }
        }
    }
    let allowed_roots = tensa_core::allowed_checkpoint_roots(root_dir).map_err(|err| {
        GroovaError::Config(format!(
            "cannot resolve allowed checkpoint roots for '{}': {err}",
            root_dir.display()
        ))
    })?;
    let root_canon = allowed_roots.first().map_or(root_dir, PathBuf::as_path);
    let joined = root_canon.join(rel_path);
    let canon = fs::canonicalize(&joined).map_err(|err| {
        GroovaError::Config(format!(
            "required checkpoint file '{}' not accessible: {err}",
            joined.display()
        ))
    })?;
    if !allowed_roots.iter().any(|root| canon.starts_with(root)) {
        return Err(GroovaError::Config(format!(
            "manifest path '{}' escapes checkpoint root",
            rel
        )));
    }
    if !canon.is_file() {
        return Err(GroovaError::Config(format!(
            "manifest path '{}' is not a regular file",
            rel
        )));
    }
    Ok(canon)
}

fn read_json_bounded<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    let meta = fs::metadata(path)?;
    if meta.len() > MAX_CONFIG_BYTES as u64 {
        return Err(GroovaError::Config(format!(
            "config '{}' exceeds {MAX_CONFIG_BYTES} byte limit",
            path.display()
        )));
    }
    let bytes = fs::read(path)?;
    serde_json::from_slice(&bytes)
        .map_err(|err| GroovaError::Config(format!("failed to parse '{}': {err}", path.display())))
}

#[derive(Debug, Deserialize)]
struct TokenizerConfigFile {
    groova_special_tokens: GroovaSpecialTokens,
}

/// Boundary token IDs stored under `groova_special_tokens` in `tokenizer_config.json`.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
pub struct GroovaSpecialTokens {
    /// Start of style prompt section.
    pub style_start_token: u32,
    /// End of style prompt section.
    pub style_end_token: u32,
    /// Start of structured lyrics section.
    pub lyrics_start_token: u32,
    /// End of structured lyrics section.
    pub lyrics_end_token: u32,
    /// Transition marker before continuous audio patch generation.
    pub audio_start_token: u32,
    /// Optional start marker for ABC symbolic score CoT.
    pub abc_start_token: Option<u32>,
    /// Optional end marker for ABC symbolic score CoT.
    pub abc_end_token: Option<u32>,
}

impl GroovaSpecialTokens {
    /// Validates token IDs against `vocab_size` and ABC CoT requirements.
    ///
    /// # Errors
    /// Returns [`GroovaError::Config`] if any token ID is out of range or missing when ABC is
    /// enabled.
    pub fn validate(&self, abc_enabled: bool, vocab_size: usize) -> Result<()> {
        let check = |name: &str, id: u32| -> Result<()> {
            if (id as usize) >= vocab_size {
                return Err(GroovaError::Config(format!(
                    "special token '{name}' ({id}) >= vocab_size ({vocab_size})"
                )));
            }
            Ok(())
        };
        check("style_start_token", self.style_start_token)?;
        check("style_end_token", self.style_end_token)?;
        check("lyrics_start_token", self.lyrics_start_token)?;
        check("lyrics_end_token", self.lyrics_end_token)?;
        check("audio_start_token", self.audio_start_token)?;
        if abc_enabled {
            let start = self.abc_start_token.ok_or_else(|| {
                GroovaError::Config("abc_start_token is required when abc_enabled=true".to_owned())
            })?;
            let end = self.abc_end_token.ok_or_else(|| {
                GroovaError::Config("abc_end_token is required when abc_enabled=true".to_owned())
            })?;
            check("abc_start_token", start)?;
            check("abc_end_token", end)?;
        }
        Ok(())
    }
}

/// Qwen2.5 backbone configuration shared by `base_lm`, `residual_lm`, and `feat_encoder`.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen25Config {
    /// Vocabulary size (`151936` for `base_lm`, `0` for `residual_lm`).
    pub vocab_size: usize,
    /// Hidden representation width (`1536`).
    pub hidden_size: usize,
    /// SwiGLU FFN intermediate width (`8960`).
    pub intermediate_size: usize,
    /// Number of transformer decoder layers (`28` base, `8` residual).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`12`).
    pub num_attention_heads: usize,
    /// Number of KV attention heads (`2`).
    pub num_key_value_heads: usize,
    /// Optional explicit per-head dimension.
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Maximum position embeddings.
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    /// RoPE base frequency (`1_000_000.0` for Qwen2.5 LM, `10_000.0` for encoder).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    /// Whether Q/K/V projections include bias vectors (`true` for Qwen2.5).
    #[serde(default = "default_true")]
    pub attention_bias: bool,
    /// Whether to disable RoPE (`true` for `residual_lm`).
    #[serde(default)]
    pub no_rope: bool,
}

const fn default_max_pos() -> usize {
    131_072
}

const fn default_rope_theta() -> f32 {
    1_000_000.0
}

const fn default_rms_eps() -> f32 {
    1e-6
}

const fn default_true() -> bool {
    true
}

impl Qwen25Config {
    /// Effective per-head dimension.
    #[must_use]
    pub const fn resolved_head_dim(&self) -> usize {
        match self.head_dim {
            Some(d) => d,
            None => self.hidden_size / self.num_attention_heads,
        }
    }

    /// Validates head geometry and numerical parameters.
    ///
    /// # Errors
    /// Returns [`GroovaError::Config`] on invalid geometry.
    pub fn validate(&self, label: &str) -> Result<()> {
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
        {
            return Err(GroovaError::Config(format!(
                "{label}: zero dimension in transformer config"
            )));
        }
        if self.head_dim.is_none() && !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(GroovaError::Config(format!(
                "{label}: hidden_size ({}) not divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(GroovaError::Config(format!(
                "{label}: num_attention_heads ({}) not divisible by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        let hd = self.resolved_head_dim();
        if hd == 0 || !hd.is_multiple_of(2) || hd > 128 {
            return Err(GroovaError::Config(format!(
                "{label}: head_dim ({hd}) must be positive, even, and <= 128"
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(GroovaError::Config(format!(
                "{label}: invalid rms_norm_eps {}",
                self.rms_norm_eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(GroovaError::Config(format!(
                "{label}: invalid rope_theta {}",
                self.rope_theta
            )));
        }
        Ok(())
    }
}

/// Configuration for the bidirectional local acoustic patch encoder (`AudioFeatureEncoder`).
#[derive(Debug, Clone, Deserialize)]
pub struct AudioEncoderConfig {
    /// Hidden width (`1024`).
    pub hidden_dim: usize,
    /// SwiGLU FFN intermediate width (`4096`).
    pub ffn_dim: usize,
    /// Number of attention heads (`16`, MHA).
    pub num_heads: usize,
    /// Number of bidirectional Qwen2 layers (`12`).
    pub num_layers: usize,
    /// Optional explicit per-head width.
    #[serde(default)]
    pub kv_channels: Option<usize>,
}

/// Conditional Flow Matching history-noise configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct CfmConfig {
    /// Whether time-dependent Gaussian noise is injected into valid history latent frames.
    #[serde(default)]
    pub history_noise_enabled: bool,
    /// Maximum noise amplitude (`0.5` in official checkpoint).
    #[serde(default = "default_history_amax")]
    pub history_noise_amax: f32,
    /// Per-channel (len `1` or `feat_dim`) history latent mean.
    #[serde(default = "default_zero_vec")]
    pub history_noise_mean: Vec<f32>,
    /// Per-channel (len `1` or `feat_dim`) history latent std.
    #[serde(default = "default_one_vec")]
    pub history_noise_std: Vec<f32>,
}

const fn default_history_amax() -> f32 {
    0.3
}

fn default_zero_vec() -> Vec<f32> {
    vec![0.0]
}

fn default_one_vec() -> Vec<f32> {
    vec![1.0]
}

impl CfmConfig {
    /// Expands `history_noise_mean` and `history_noise_std` to exactly `feat_dim` channels.
    ///
    /// # Errors
    /// Returns [`GroovaError::Config`] if lengths, signs, or finiteness are invalid.
    pub fn resolved_stats(&self, feat_dim: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        if !self.history_noise_amax.is_finite() || !(0.0..1.0).contains(&self.history_noise_amax) {
            return Err(GroovaError::Config(format!(
                "history_noise_amax ({}) must be in [0, 1)",
                self.history_noise_amax
            )));
        }
        let expand = |vals: &[f32], name: &str, positive: bool| -> Result<Vec<f32>> {
            if vals.len() != 1 && vals.len() != feat_dim {
                return Err(GroovaError::Config(format!(
                    "{name} length {} must be 1 or feat_dim ({feat_dim})",
                    vals.len()
                )));
            }
            for &v in vals {
                if !v.is_finite() || (positive && v <= 0.0) {
                    return Err(GroovaError::Config(format!(
                        "{name} contains invalid value {v}"
                    )));
                }
            }
            if vals.len() == 1 {
                Ok(vec![vals[0]; feat_dim])
            } else {
                Ok(vals.to_vec())
            }
        };
        let mean = expand(&self.history_noise_mean, "history_noise_mean", false)?;
        let std = expand(&self.history_noise_std, "history_noise_std", true)?;
        Ok((mean, std))
    }
}

/// Configuration for the 16-layer bidirectional `FlowHead` DiT estimator.
#[derive(Debug, Clone, Deserialize)]
pub struct DiTConfig {
    /// Hidden dimension (`1536`).
    pub hidden_dim: usize,
    /// SwiGLU FFN width (`6144`).
    pub ffn_dim: usize,
    /// Number of attention heads (`16`, MHA).
    pub num_heads: usize,
    /// Number of DiT transformer layers (`16`).
    pub num_layers: usize,
    /// Optional explicit per-head width (`None` -> `hidden_dim / num_heads = 96`).
    #[serde(default)]
    pub kv_channels: Option<usize>,
    /// Mean-velocity mode (passes `dt` to `delta_time_mlp`; `false` in official checkpoint).
    #[serde(default)]
    pub dit_mean_mode: bool,
    /// Number of recent acoustic patches fed as history conditioning (`4` -> `16` frames).
    #[serde(default = "default_cond_history")]
    pub cond_history_patches: usize,
    /// Initial DiT layers where non-history tokens cannot attend to history keys (`5`).
    #[serde(default)]
    pub cond_free_layers: usize,
    /// Conditional flow matching noise parameters.
    pub cfm_config: CfmConfig,
}

const fn default_cond_history() -> usize {
    4
}

impl DiTConfig {
    /// Effective per-head dimension (`96` for official checkpoint).
    #[must_use]
    pub const fn resolved_head_dim(&self) -> usize {
        match self.kv_channels {
            Some(d) => d,
            None => self.hidden_dim / self.num_heads,
        }
    }
}

/// Full Producer configuration (`groova/config.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct GroovaConfig {
    /// Base language model configuration (28-layer Qwen2.5-1.5B).
    pub lm_config: Qwen25Config,
    /// Continuous latent frames generated per AR step (`4` frames = `0.16 s`).
    pub patch_size: usize,
    /// Acoustic latent channel dimension (`64`).
    pub feat_dim: usize,
    /// Number of layers in the residual acoustic LM (`8`).
    pub residual_lm_num_layers: usize,
    /// Whether `residual_lm` disables RoPE (`true`).
    #[serde(default)]
    pub residual_lm_no_rope: bool,
    /// Finite Scalar Quantization bottleneck dimension (`512`).
    pub scalar_quantization_latent_dim: usize,
    /// Finite Scalar Quantization rounding scale (`9`).
    pub scalar_quantization_scale: usize,
    /// Local bidirectional acoustic patch encoder configuration.
    pub encoder_config: AudioEncoderConfig,
    /// Flow matching DiT estimator configuration.
    pub dit_config: DiTConfig,
    /// Whether ABC symbolic CoT generation is supported by this checkpoint.
    #[serde(default)]
    pub abc_enabled: bool,
    /// Maximum ABC score content tokens (`8192`).
    #[serde(default = "default_abc_max_tokens")]
    pub abc_max_tokens: usize,
    /// Combined maximum sequence length (`9000`).
    #[serde(default = "default_max_length")]
    pub max_length: usize,
    /// Checkpoint nominal inference dtype (`"bfloat16"`).
    #[serde(default = "default_dtype")]
    pub dtype: String,
}

const fn default_abc_max_tokens() -> usize {
    8192
}

const fn default_max_length() -> usize {
    9000
}

fn default_dtype() -> String {
    "bfloat16".to_owned()
}

impl GroovaConfig {
    /// Derives the `residual_lm` [`Qwen25Config`].
    #[must_use]
    pub fn residual_lm_config(&self) -> Qwen25Config {
        let mut cfg = self.lm_config.clone();
        cfg.num_hidden_layers = self.residual_lm_num_layers;
        cfg.vocab_size = 0;
        cfg.no_rope = self.residual_lm_no_rope;
        cfg
    }

    /// Derives the `feat_encoder` bidirectional [`Qwen25Config`].
    #[must_use]
    pub fn encoder_qwen_config(&self) -> Qwen25Config {
        Qwen25Config {
            vocab_size: 1,
            hidden_size: self.encoder_config.hidden_dim,
            intermediate_size: self.encoder_config.ffn_dim,
            num_hidden_layers: self.encoder_config.num_layers,
            num_attention_heads: self.encoder_config.num_heads,
            num_key_value_heads: self.encoder_config.num_heads,
            head_dim: self.encoder_config.kv_channels,
            max_position_embeddings: self.max_length,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            attention_bias: true,
            no_rope: false,
        }
    }

    /// Validates all Producer architectural invariants.
    ///
    /// # Errors
    /// Returns [`GroovaError::Config`] if any field violates mathematical or runtime constraints.
    pub fn validate(&self) -> Result<()> {
        self.lm_config.validate("base_lm")?;
        if self.lm_config.vocab_size == 0 {
            return Err(GroovaError::Config(
                "base_lm vocab_size must be > 0".to_owned(),
            ));
        }
        self.residual_lm_config().validate("residual_lm")?;
        self.encoder_qwen_config().validate("feat_encoder")?;
        if self.patch_size == 0 || self.feat_dim == 0 {
            return Err(GroovaError::Config(
                "patch_size and feat_dim must be > 0".to_owned(),
            ));
        }
        if self.scalar_quantization_latent_dim == 0 || self.scalar_quantization_scale == 0 {
            return Err(GroovaError::Config(
                "FSQ latent_dim and scale must be > 0".to_owned(),
            ));
        }
        if self.dit_config.hidden_dim < 4
            || !self.dit_config.hidden_dim.is_multiple_of(2)
            || self.dit_config.ffn_dim == 0
            || self.dit_config.num_heads == 0
            || self.dit_config.num_layers == 0
            || (self.dit_config.kv_channels.is_none()
                && !self
                    .dit_config
                    .hidden_dim
                    .is_multiple_of(self.dit_config.num_heads))
        {
            return Err(GroovaError::Config(
                "invalid dit_config geometry (hidden_dim must be >= 4 and even)".to_owned(),
            ));
        }
        let dit_hd = self.dit_config.resolved_head_dim();
        if dit_hd == 0 || !dit_hd.is_multiple_of(2) || dit_hd > 128 {
            return Err(GroovaError::Config(format!(
                "dit_config head_dim ({dit_hd}) must be positive, even, and <= 128"
            )));
        }
        if self.dit_config.cond_free_layers > self.dit_config.num_layers {
            return Err(GroovaError::Config(format!(
                "cond_free_layers ({}) > dit num_layers ({})",
                self.dit_config.cond_free_layers, self.dit_config.num_layers
            )));
        }
        if self.max_length == 0 || self.abc_max_tokens == 0 {
            return Err(GroovaError::Config(
                "max_length and abc_max_tokens must be > 0".to_owned(),
            ));
        }
        let _ = self.dit_config.cfm_config.resolved_stats(self.feat_dim)?;
        Ok(())
    }
}

/// MSVAE BigVGAN v2 48 kHz stereo waveform decoder configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct MsvaeConfig {
    /// Residual block type (must be `"1"` for `AMPBlock1`).
    pub resblock: String,
    /// Input continuous latent channels (`64`).
    pub num_mels: usize,
    /// Output waveform channels (`2` stereo).
    #[serde(default = "default_audio_channels")]
    pub out_channels: usize,
    /// Upsampling stride per stage (`[5, 4, 4, 3, 2, 2, 2]`, product = `1920`).
    pub upsample_rates: Vec<usize>,
    /// Transposed convolution kernel sizes per stage (`[9, 8, 8, 5, 4, 4, 4]`).
    pub upsample_kernel_sizes: Vec<usize>,
    /// Channel count after `conv_pre` (`1536`).
    pub upsample_initial_channel: usize,
    /// AMP residual block kernel sizes (`[3, 7, 11]`).
    pub resblock_kernel_sizes: Vec<usize>,
    /// AMP residual block dilation tuples (`[[1, 3, 5]; 3]`).
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    /// Apply `tanh` after `conv_post` (`false` -> clamp to `[-1, 1]`).
    #[serde(default = "default_true")]
    pub use_tanh_at_final: bool,
    /// Whether `conv_post` includes bias (`false`).
    #[serde(default = "default_true")]
    pub use_bias_at_final: bool,
    /// Activation kind (`"snakebeta"`).
    pub activation: String,
    /// Whether SnakeBeta stores `log(alpha)` / `log(beta)` (`true`).
    #[serde(default = "default_true")]
    pub snake_logscale: bool,
}

impl MsvaeConfig {
    /// Product of all upsampling strides (samples per latent frame, `1920` for 48 kHz / 25 Hz).
    #[must_use]
    pub fn hop_length(&self) -> usize {
        self.upsample_rates.iter().copied().product()
    }

    /// Validates MSVAE decoder architecture against `expected_latent_dim`.
    ///
    /// # Errors
    /// Returns [`GroovaError::Config`] on unsupported or mismatched parameters.
    pub fn validate(&self, expected_latent_dim: usize) -> Result<()> {
        if self.resblock != "1" {
            return Err(GroovaError::Config(format!(
                "unsupported BigVGAN resblock '{}', expected '1'",
                self.resblock
            )));
        }
        if self.activation != "snakebeta" {
            return Err(GroovaError::Config(format!(
                "unsupported BigVGAN activation '{}', expected 'snakebeta'",
                self.activation
            )));
        }
        if self.num_mels != expected_latent_dim {
            return Err(GroovaError::Config(format!(
                "msvae num_mels ({}) != groova feat_dim ({expected_latent_dim})",
                self.num_mels
            )));
        }
        if self.out_channels != GROOVA_AUDIO_CHANNELS {
            return Err(GroovaError::Config(format!(
                "msvae out_channels ({}) != {GROOVA_AUDIO_CHANNELS}",
                self.out_channels
            )));
        }
        if self.upsample_rates.is_empty()
            || self.upsample_rates.len() != self.upsample_kernel_sizes.len()
        {
            return Err(GroovaError::Config(
                "msvae upsample_rates and upsample_kernel_sizes must be non-empty and equal length"
                    .to_owned(),
            ));
        }
        if self.resblock_kernel_sizes.is_empty()
            || self.resblock_kernel_sizes.len() != self.resblock_dilation_sizes.len()
        {
            return Err(GroovaError::Config(
                "msvae resblock_kernel_sizes and resblock_dilation_sizes length mismatch"
                    .to_owned(),
            ));
        }
        for (&k, dils) in self
            .resblock_kernel_sizes
            .iter()
            .zip(self.resblock_dilation_sizes.iter())
        {
            if k == 0 || k.is_multiple_of(2) {
                return Err(GroovaError::Config(format!(
                    "msvae resblock kernel size ({k}) must be positive and odd"
                )));
            }
            if dils.is_empty() || dils.contains(&0) {
                return Err(GroovaError::Config(format!(
                    "msvae resblock dilations {dils:?} must be non-empty and > 0"
                )));
            }
        }
        let shift = u32::try_from(self.upsample_rates.len())
            .ok()
            .filter(|&n| n < usize::BITS)
            .ok_or_else(|| GroovaError::Config("too many BigVGAN upsample stages".to_owned()))?;
        let divisor = 1usize
            .checked_shl(shift)
            .ok_or_else(|| GroovaError::Config("too many BigVGAN upsample stages".to_owned()))?;
        if !self.upsample_initial_channel.is_multiple_of(divisor) {
            return Err(GroovaError::Config(format!(
                "upsample_initial_channel ({}) not divisible by 2^{}",
                self.upsample_initial_channel,
                self.upsample_rates.len()
            )));
        }
        let mut hop_prod = 1usize;
        for (&u, &k) in self
            .upsample_rates
            .iter()
            .zip(self.upsample_kernel_sizes.iter())
        {
            if u == 0 || k < u || !(k - u).is_multiple_of(2) {
                return Err(GroovaError::Config(format!(
                    "invalid BigVGAN upsample pair (stride={u}, kernel={k})"
                )));
            }
            hop_prod = hop_prod
                .checked_mul(u)
                .ok_or_else(|| GroovaError::Config("msvae hop_length overflow".to_owned()))?;
        }
        let _ = hop_prod;
        Ok(())
    }
}
