//! Configuration schema and strict invariant validation for `inkling2_loop` models
//! (`clade:RES-289`, `clade:DES-525`).

use std::{collections::BTreeSet, fs, path::Path};

use serde::{Deserialize, Serialize};

use crate::error::{Inkling2Error, Result};

/// Maximum `config.json` size accepted at the load boundary (4 MiB).
const MAX_CONFIG_JSON_BYTES: u64 = 4 * 1024 * 1024;

/// Top-level `config.json` wrapper for `Inkling2LoopForConditionalGeneration` /
/// `Inkling2LoopForCausalLM`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Inkling2Config {
    /// Model architecture type tag (e.g. `"inkling2_loop"` or `"inkling2_loop_text"`).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// End-of-sequence token ID (`200006` for Inkling-2-Mini / Neutrino-2).
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,
    /// Multimodal image placeholder token ID (`200054` in official Inkling-2-Mini).
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    /// Core looped text backbone hyperparameters.
    pub text_config: Inkling2TextConfig,
    /// Optional native 3-layer MTP speculative head configuration.
    #[serde(default)]
    pub mtp_config: Option<Inkling2MtpConfig>,
    /// Optional multimodal vision tower configuration (`model.visual.*`, `clade:PLAN-121` Phase
    /// 5).
    #[serde(default)]
    pub vision_config: Option<Inkling2VisionConfig>,
}

/// Looping schedule configuration (`loop_config` inside `text_config`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoopConfig {
    /// Inclusive first physical layer of the looped core (`6` in Inkling-2-Mini).
    pub core_start: usize,
    /// Exclusive end physical layer of the looped core (`18` in Inkling-2-Mini).
    pub core_end: usize,
    /// Total number of passes through `[core_start, core_end)` (`3` in Inkling-2-Mini).
    pub num_passes: usize,
    /// Low-rank bottleneck dimension of cross-pass `MessageGate` (`64`).
    pub gate_rank: usize,
    /// Whether variable pass counts are enabled (`false` in Inkling-2-Mini).
    #[serde(default)]
    pub is_varloop: bool,
}

/// Text decoder backbone configuration for `inkling2_loop`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Inkling2TextConfig {
    /// Hidden dimension `D` (`2304`).
    pub hidden_size: usize,
    /// Number of distinct physical decoder layers stored on disk (`24`).
    pub num_hidden_layers: usize,
    /// Padded embedding/unembedding vocabulary rows (`201024`).
    pub vocab_size: usize,
    /// Active unpadded vocabulary size (`200058`); output logits are sliced to this width.
    #[serde(default)]
    pub unpadded_vocab_size: Option<usize>,
    /// Maximum context length (`1048576` for Inkling-2-Mini).
    #[serde(default = "default_max_len")]
    pub model_max_length: usize,
    /// Query attention head count for full layers (`24`).
    pub num_attention_heads: usize,
    /// Key/Value attention head count for full layers (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dimension for full layers (`128`).
    pub head_dim: usize,
    /// Optional SWA query head count (defaults to `num_attention_heads`).
    #[serde(default)]
    pub swa_num_attention_heads: Option<usize>,
    /// Optional SWA KV head count (defaults to `num_key_value_heads`).
    #[serde(default)]
    pub swa_num_key_value_heads: Option<usize>,
    /// Optional SWA head dim (defaults to `head_dim`).
    #[serde(default)]
    pub swa_head_dim: Option<usize>,
    /// Relative position projection dimension `d_rel` (`16`).
    #[serde(default = "default_d_rel")]
    pub d_rel: usize,
    /// Relative position bias backward distance extent (`1024`).
    #[serde(default = "default_rel_extent")]
    pub rel_extent: usize,
    /// Sliding window size for local SWA layers (`1024`).
    #[serde(default = "default_swa_window")]
    pub sliding_window_size: usize,
    /// Physical layer indices using sliding-window attention (all others use full attention).
    #[serde(default)]
    pub local_layer_ids: Vec<usize>,
    /// Short causal convolution kernel length (`4`).
    #[serde(default = "default_sconv_kernel")]
    pub sconv_kernel_size: usize,
    /// Number of physical layers per `AttnRes` residual block (`6`).
    #[serde(default = "default_attn_res_block")]
    pub n_layers_per_attn_res_block: usize,
    /// Whether `AttnRes` normalizes stacked states with unweighted RMSNorm (`true` in Inkling-2).
    #[serde(default = "default_true")]
    pub attn_res_normalize_values: bool,
    /// Whether attention V heads use unweighted RMSNorm (`true` in Inkling-2).
    #[serde(default = "default_true")]
    pub use_value_norm_no_gamma: bool,
    /// Full-layer log-scaling floor `n_floor` (`8192`).
    #[serde(default = "default_log_floor")]
    pub log_scaling_n_floor: usize,
    /// Full-layer log-scaling slope `alpha` (`0.1`).
    #[serde(default = "default_log_alpha")]
    pub log_scaling_alpha: f32,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    /// L2 clip threshold for Q and K heads (`22.627417 = 16 * sqrt(2)`).
    #[serde(default = "default_qk_clip")]
    pub qk_l2_clip_threshold: f32,
    /// L2 clip threshold for relative projection heads (`8.0`).
    #[serde(default = "default_rel_clip")]
    pub rel_l2_clip_threshold: f32,
    /// Final logit softcap ceiling (`30.0`, `0.0` disables softcapping).
    #[serde(default = "default_final_softcap")]
    pub final_logit_softcapping: f32,
    /// Total number of routed experts per MoE layer (`128`).
    pub n_routed_experts: usize,
    /// Active experts selected per token (`8`).
    pub num_experts_per_tok: usize,
    /// Number of always-active shared experts (`0` in Inkling-2-Mini).
    #[serde(default)]
    pub n_shared_experts: usize,
    /// Per-expert FFN intermediate width (`1152`).
    pub intermediate_size: usize,
    /// Softcap beta inside `SiTU(gate; beta)` (`4.0`).
    #[serde(default = "default_gate_softcap")]
    pub mlp_gate_softcap: f32,
    /// Softcap beta on `Softcap(up; beta)` (`25.0`).
    #[serde(default = "default_up_softcap")]
    pub mlp_up_softcap: f32,
    /// Multiplier applied to normalized top-k router weights (`8.0`).
    #[serde(default = "default_route_scale")]
    pub route_scale: f32,
    /// Whether the router adds a learned score correction bias (`true`).
    #[serde(default = "default_true")]
    pub use_gate_bias: bool,
    /// Looped core schedule parameters.
    pub loop_config: LoopConfig,
}

/// Optional native 3-layer MTP speculative decoding configuration (`clade:RES-289` §7).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Inkling2MtpConfig {
    /// Hidden width (`2304`).
    pub hidden_size: usize,
    /// MTP layer count (`3`).
    pub num_hidden_layers: usize,
    /// Draft block size (`8`).
    pub block_size: usize,
    /// Markov RNN head bottleneck rank (`256`).
    pub markov_rank: usize,
    /// 1-indexed target visit-step indices captured from the main model (`[5, 23, 41, 48]`).
    pub target_layer_ids: Vec<usize>,
    /// Optional MTP attention query heads (defaults to `text_config.num_attention_heads`).
    #[serde(default)]
    pub num_attention_heads: Option<usize>,
    /// Optional MTP attention KV heads (defaults to `text_config.num_key_value_heads`).
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    /// Optional MTP per-head dimension (defaults to `text_config.head_dim`).
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Optional MTP FFN intermediate width (defaults to `text_config.intermediate_size * 2`).
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    /// RoPE base frequency (`1_000_000.0`).
    #[serde(default = "default_mtp_rope_theta")]
    pub rope_theta: f32,
    /// Optional windowed layer IDs in the MTP drafter (official default: `[0, 2]`).
    #[serde(default)]
    pub local_layer_ids: Vec<usize>,
    /// Sliding context window for windowed MTP layers (`1024`).
    #[serde(default = "default_mtp_sliding_window")]
    pub sliding_window_size: usize,
}

impl Inkling2MtpConfig {
    /// Effective MTP query head count.
    #[inline]
    #[must_use]
    pub fn effective_num_heads(&self, tc: &Inkling2TextConfig) -> usize {
        self.num_attention_heads.unwrap_or(tc.num_attention_heads)
    }

    /// Effective MTP KV head count.
    #[inline]
    #[must_use]
    pub fn effective_num_kv_heads(&self, tc: &Inkling2TextConfig) -> usize {
        self.num_key_value_heads.unwrap_or(tc.num_key_value_heads)
    }

    /// Effective MTP per-head dimension.
    #[inline]
    #[must_use]
    pub fn effective_head_dim(&self, tc: &Inkling2TextConfig) -> usize {
        self.head_dim.unwrap_or(tc.head_dim)
    }

    /// Effective MTP dense SwiGLU intermediate width.
    #[inline]
    #[must_use]
    pub fn effective_intermediate_size(&self, tc: &Inkling2TextConfig) -> usize {
        self.intermediate_size
            .unwrap_or_else(|| tc.intermediate_size.saturating_mul(2))
    }

    /// Validates MTP configuration invariants against the host text backbone config.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidConfig`] on any violated shape or range invariant.
    pub fn validate(&self, tc: &Inkling2TextConfig) -> Result<()> {
        if self.hidden_size != tc.hidden_size {
            return Err(Inkling2Error::InvalidConfig(format!(
                "mtp hidden_size {} != text hidden_size {}",
                self.hidden_size, tc.hidden_size
            )));
        }
        if self.num_hidden_layers == 0 || self.num_hidden_layers > 8 {
            return Err(Inkling2Error::InvalidConfig(format!(
                "mtp num_hidden_layers {} must be in 1..=8",
                self.num_hidden_layers
            )));
        }
        if self.block_size == 0 || self.block_size > 16 {
            return Err(Inkling2Error::InvalidConfig(format!(
                "mtp block_size {} must be in 1..=16",
                self.block_size
            )));
        }
        if self.markov_rank == 0 || self.markov_rank > self.hidden_size {
            return Err(Inkling2Error::InvalidConfig(format!(
                "mtp markov_rank {} must be in 1..={}",
                self.markov_rank, self.hidden_size
            )));
        }
        let total_visits = tc.total_logical_layers();
        if self.target_layer_ids.is_empty() || self.target_layer_ids.len() > 8 {
            return Err(Inkling2Error::InvalidConfig(format!(
                "mtp target_layer_ids len {} must be in 1..=8",
                self.target_layer_ids.len()
            )));
        }
        for &id in &self.target_layer_ids {
            if id == 0 || id > total_visits {
                return Err(Inkling2Error::InvalidConfig(format!(
                    "mtp target_layer_id {id} out of 1..={total_visits}"
                )));
            }
        }
        let nh = self.effective_num_heads(tc);
        let nkv = self.effective_num_kv_heads(tc);
        let hd = self.effective_head_dim(tc);
        let inter = self.effective_intermediate_size(tc);
        if nh == 0
            || nkv == 0
            || !nh.is_multiple_of(nkv)
            || hd == 0
            || !hd.is_multiple_of(2)
            || inter == 0
        {
            return Err(Inkling2Error::InvalidConfig(format!(
                "invalid mtp attention geometry: nh={nh}, nkv={nkv}, hd={hd}"
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Inkling2Error::InvalidConfig(format!(
                "invalid mtp rope_theta {}",
                self.rope_theta
            )));
        }
        Ok(())
    }
}

/// Optional multimodal ViT vision tower configuration (`vision_config` in official
/// `thinkingmachines/Inkling-2-Mini/config.json`, `clade:PLAN-121` Phase 5.1).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Inkling2VisionConfig {
    /// Vision architecture tag (`"inkling2_vision"`).
    #[serde(default = "default_vision_model_type")]
    pub model_type: String,
    /// Target text decoder hidden size (`2304`).
    pub text_hidden_size: usize,
    /// Temporal patch stride (`2` in official config; single-frame RGB uses `3 * P * P`).
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    /// Spatial square patch size in pixels (`20`).
    pub native_patch_size: usize,
    /// Spatial patch merger factor (`2` -> merges `2x2` patches into `4 * hidden_size`).
    pub adapter_merge_size: usize,
    /// Hidden width of the 2-layer multimodal projector (`4096`).
    pub projection_hidden_dim: usize,
    /// Whether `proj_in` / `proj_out` include additive biases (`false` in Inkling-2-Mini).
    #[serde(default)]
    pub projector_bias: bool,
    /// Vision ViT hidden dimension (`1024`).
    pub hidden_size: usize,
    /// Number of ViT encoder layers (`23`).
    pub num_hidden_layers: usize,
    /// Bidirectional multi-head self-attention head count (`16`).
    pub num_attention_heads: usize,
    /// FFN expansion ratio (`4.0` -> `4096`).
    #[serde(default = "default_vision_mlp_ratio")]
    pub mlp_ratio: f32,
    /// Base 2D positional embedding grid side (`32` -> `32x32 = 1024` spatial positions).
    pub posemb_grid_size: usize,
    /// LayerNorm epsilon (`1e-5`).
    #[serde(default = "default_vision_ln_eps")]
    pub layer_norm_eps: f32,
    /// 2D axial rotary positional embedding base frequency (`10_000.0`).
    #[serde(default = "default_vision_rope_theta")]
    pub rope_theta: f32,
}

impl Inkling2VisionConfig {
    /// Per-head dimension (`hidden_size / num_attention_heads`).
    #[inline]
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        match self.hidden_size.checked_div(self.num_attention_heads) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Raw RGB patch vector length (`3 * native_patch_size * native_patch_size`).
    #[inline]
    #[must_use]
    pub const fn patch_dim(&self) -> usize {
        3usize
            .saturating_mul(self.native_patch_size)
            .saturating_mul(self.native_patch_size)
    }

    /// Merged spatial feature width (`adapter_merge_size^2 * hidden_size`).
    #[inline]
    #[must_use]
    pub const fn merged_dim(&self) -> usize {
        self.adapter_merge_size
            .saturating_mul(self.adapter_merge_size)
            .saturating_mul(self.hidden_size)
    }

    /// ViT FFN intermediate dimension (`round(hidden_size * mlp_ratio)`).
    #[inline]
    #[must_use]
    pub fn mlp_intermediate_size(&self) -> usize {
        if !self.mlp_ratio.is_finite() || self.mlp_ratio <= 0.0 {
            return 0;
        }
        let raw = (self.hidden_size as f64) * f64::from(self.mlp_ratio);
        if !raw.is_finite() || raw <= 0.0 || raw > (usize::MAX as f64) {
            return usize::MAX;
        }
        raw.round() as usize
    }

    /// Validates all vision tower geometry invariants against `tc`.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidConfig`] on any violated shape or numeric invariant.
    pub fn validate(&self, tc: &Inkling2TextConfig) -> Result<()> {
        if self.text_hidden_size != tc.hidden_size {
            return Err(Inkling2Error::InvalidConfig(format!(
                "vision text_hidden_size {} != text hidden_size {}",
                self.text_hidden_size, tc.hidden_size
            )));
        }
        if self.temporal_patch_size == 0 || self.temporal_patch_size > 16 {
            return Err(Inkling2Error::InvalidConfig(format!(
                "vision temporal_patch_size {} must be in 1..=16",
                self.temporal_patch_size
            )));
        }
        if self.native_patch_size == 0 || self.native_patch_size > 128 {
            return Err(Inkling2Error::InvalidConfig(format!(
                "vision native_patch_size {} must be in 1..=128",
                self.native_patch_size
            )));
        }
        if self.adapter_merge_size == 0 || self.adapter_merge_size > 8 {
            return Err(Inkling2Error::InvalidConfig(format!(
                "vision adapter_merge_size {} must be in 1..=8",
                self.adapter_merge_size
            )));
        }
        if self.hidden_size == 0
            || self.hidden_size > 16_384
            || self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
            || self.head_dim() == 0
            || self.head_dim() > 512
            || !self.head_dim().is_multiple_of(4)
        {
            return Err(Inkling2Error::InvalidConfig(format!(
                "invalid vision attention geometry: hidden={} (1..=16384), heads={}, head_dim={} \
                 (multiple of 4 in 4..=512)",
                self.hidden_size,
                self.num_attention_heads,
                self.head_dim()
            )));
        }
        if self.num_hidden_layers == 0 || self.num_hidden_layers > 64 {
            return Err(Inkling2Error::InvalidConfig(format!(
                "vision num_hidden_layers {} must be in 1..=64",
                self.num_hidden_layers
            )));
        }
        if self.posemb_grid_size == 0 || self.posemb_grid_size > 256 {
            return Err(Inkling2Error::InvalidConfig(format!(
                "vision posemb_grid_size {} must be in 1..=256",
                self.posemb_grid_size
            )));
        }
        if self.projection_hidden_dim == 0
            || self.projection_hidden_dim > 65_536
            || !self.mlp_ratio.is_finite()
            || self.mlp_ratio <= 0.0
            || self.mlp_ratio > 16.0
            || self.mlp_intermediate_size() == 0
            || self.mlp_intermediate_size() > 65_536
        {
            return Err(Inkling2Error::InvalidConfig(format!(
                "vision projector/mlp dimensions out of range: proj_dim={}, mlp_ratio={}, \
                 mlp_inter={}",
                self.projection_hidden_dim,
                self.mlp_ratio,
                self.mlp_intermediate_size()
            )));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0 {
            return Err(Inkling2Error::InvalidConfig(format!(
                "invalid vision layer_norm_eps {}",
                self.layer_norm_eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Inkling2Error::InvalidConfig(format!(
                "invalid vision rope_theta {}",
                self.rope_theta
            )));
        }
        Ok(())
    }
}

fn default_vision_model_type() -> String {
    "inkling2_vision".to_owned()
}
const fn default_temporal_patch_size() -> usize {
    2
}
const fn default_vision_mlp_ratio() -> f32 {
    4.0
}
const fn default_vision_ln_eps() -> f32 {
    1e-5
}
const fn default_vision_rope_theta() -> f32 {
    10_000.0
}

impl Inkling2Config {
    /// Loads and validates `config.json` from a checkpoint directory.
    ///
    /// Synchronous initialization I/O (async callers must wrap in `spawn_blocking`).
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::Io`], [`Inkling2Error::Json`], or [`Inkling2Error::InvalidConfig`].
    #[allow(clippy::disallowed_methods)]
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let meta = fs::metadata(&path).map_err(|source| Inkling2Error::Io {
            path: path.clone(),
            source,
        })?;
        if meta.len() > MAX_CONFIG_JSON_BYTES {
            return Err(Inkling2Error::InvalidConfig(format!(
                "config.json size {} exceeds {MAX_CONFIG_JSON_BYTES} byte limit",
                meta.len()
            )));
        }
        let bytes = fs::read(&path).map_err(|source| Inkling2Error::Io {
            path: path.clone(),
            source,
        })?;
        let cfg: Self = serde_json::from_slice(&bytes).map_err(|source| Inkling2Error::Json {
            path: path.clone(),
            source,
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all structural, alignment, and numeric invariants (`clade:RES-289`).
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidConfig`] on any violated invariant.
    pub fn validate(&self) -> Result<()> {
        self.text_config.validate()?;
        if let Some(ref mtp) = self.mtp_config {
            mtp.validate(&self.text_config)?;
        }
        if let Some(ref vis) = self.vision_config {
            vis.validate(&self.text_config)?;
        }
        Ok(())
    }
}

impl Inkling2TextConfig {
    /// Effective active vocabulary size after dropping padded rows.
    #[must_use]
    pub fn effective_vocab_size(&self) -> usize {
        self.unpadded_vocab_size.unwrap_or(self.vocab_size)
    }

    /// Returns `true` when physical layer `phys_idx` uses sliding-window attention.
    #[must_use]
    pub fn is_swa_layer(&self, phys_idx: usize) -> bool {
        self.local_layer_ids.contains(&phys_idx)
    }

    /// Returns the active relative-position bias extent for physical layer `phys_idx`:
    /// `sliding_window_size` for SWA layers and `rel_extent` for Full layers.
    #[inline]
    #[must_use]
    pub fn layer_rel_extent(&self, phys_idx: usize) -> usize {
        if self.is_swa_layer(phys_idx) {
            self.sliding_window_size
        } else {
            self.rel_extent
        }
    }

    /// Total number of logical cache slots (`num_hidden_layers + (num_passes - 1) * core_len`).
    #[must_use]
    pub fn total_logical_layers(&self) -> usize {
        let core_len = self
            .loop_config
            .core_end
            .saturating_sub(self.loop_config.core_start);
        self.num_hidden_layers
            .saturating_add(self.loop_config.num_passes.saturating_sub(1) * core_len)
    }

    /// Validates every architectural invariant required by `inkling2_loop` execution and kernels.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidConfig`] when any dimension, alignment, or positive scalar
    /// constraint fails.
    pub fn validate(&self) -> Result<()> {
        let check = |cond: bool, msg: &str| -> Result<()> {
            if cond {
                Ok(())
            } else {
                Err(Inkling2Error::InvalidConfig(msg.to_owned()))
            }
        };
        check(
            self.hidden_size > 0 && self.hidden_size.is_multiple_of(32),
            "hidden_size must be a positive multiple of 32",
        )?;
        check(
            self.intermediate_size > 0 && self.intermediate_size.is_multiple_of(32),
            "intermediate_size must be a positive multiple of 32",
        )?;
        check(
            self.num_hidden_layers > 0 && self.num_hidden_layers <= 256,
            "num_hidden_layers must be in 1..=256",
        )?;
        check(
            self.model_max_length > 0 && self.model_max_length < u32::MAX as usize,
            "model_max_length must be in 1..u32::MAX",
        )?;
        check(self.vocab_size > 0, "vocab_size must be > 0")?;
        let unpadded = self.effective_vocab_size();
        check(
            unpadded > 0 && unpadded <= self.vocab_size,
            "unpadded_vocab_size must be in 1..=vocab_size",
        )?;
        check(
            self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads)
                && (1..=256).contains(&self.head_dim),
            "invalid attention head dimensions (head_dim must be in 1..=256)",
        )?;
        if let Some(sh) = self.swa_num_attention_heads {
            check(
                sh == self.num_attention_heads,
                "swa_num_attention_heads must match num_attention_heads in M0",
            )?;
        }
        if let Some(skv) = self.swa_num_key_value_heads {
            check(
                skv == self.num_key_value_heads,
                "swa_num_key_value_heads must match num_key_value_heads in M0",
            )?;
        }
        if let Some(sd) = self.swa_head_dim {
            check(
                sd == self.head_dim,
                "swa_head_dim must match head_dim in M0",
            )?;
        }
        check(
            self.d_rel > 0 && self.rel_extent > 0 && self.sliding_window_size > 0,
            "d_rel, rel_extent, and sliding_window_size must be > 0",
        )?;
        check(
            (2..=8).contains(&self.sconv_kernel_size),
            "sconv_kernel_size must be in 2..=8",
        )?;
        check(
            self.n_layers_per_attn_res_block > 0
                && self
                    .num_hidden_layers
                    .div_ceil(self.n_layers_per_attn_res_block)
                    <= 31,
            "n_layers_per_attn_res_block must be > 0 with at most 31 residual blocks",
        )?;
        check(
            self.attn_res_normalize_values && self.use_value_norm_no_gamma,
            "attn_res_normalize_values and use_value_norm_no_gamma must be true",
        )?;
        check(
            self.n_shared_experts == 0,
            "n_shared_experts > 0 is not supported by inkling2_loop",
        )?;
        check(
            (1..=256).contains(&self.n_routed_experts)
                && (1..=16).contains(&self.num_experts_per_tok)
                && self.num_experts_per_tok <= self.n_routed_experts,
            "n_routed_experts must be in 1..=256 and num_experts_per_tok in 1..=16",
        )?;
        check(
            self.log_scaling_n_floor > 0
                && self.log_scaling_alpha.is_finite()
                && self.log_scaling_alpha >= 0.0,
            "invalid log_scaling parameters",
        )?;
        for (name, val) in [
            ("rms_norm_eps", self.rms_norm_eps),
            ("qk_l2_clip_threshold", self.qk_l2_clip_threshold),
            ("rel_l2_clip_threshold", self.rel_l2_clip_threshold),
            ("mlp_gate_softcap", self.mlp_gate_softcap),
            ("mlp_up_softcap", self.mlp_up_softcap),
            ("route_scale", self.route_scale),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(Inkling2Error::InvalidConfig(format!(
                    "{name} must be finite and positive, got {val}"
                )));
            }
        }
        check(
            self.final_logit_softcapping.is_finite() && self.final_logit_softcapping >= 0.0,
            "final_logit_softcapping must be finite and >= 0",
        )?;

        let lc = self.loop_config;
        let blk = self.n_layers_per_attn_res_block;
        let min_passes = if lc.is_varloop { 1 } else { 2 };
        check(
            lc.num_passes >= min_passes
                && lc.gate_rank > 0
                && lc.core_start > 0
                && lc.core_start < lc.core_end
                && lc.core_end <= self.num_hidden_layers
                && lc.core_start.is_multiple_of(blk)
                && lc.core_end.is_multiple_of(blk),
            "invalid loop_config bounds, block alignment, num_passes, or gate_rank",
        )?;
        let core_blocks = (lc.core_end - lc.core_start) / blk;
        check(
            core_blocks >= 1,
            "loop core must span at least one AttnRes block",
        )?;
        let mut seen = BTreeSet::new();
        for &id in &self.local_layer_ids {
            check(
                id < self.num_hidden_layers && seen.insert(id),
                "local_layer_ids must contain unique indices < num_hidden_layers",
            )?;
        }
        Ok(())
    }
}

fn default_model_type() -> String {
    "inkling2_loop".to_owned()
}
const fn default_eos_token_id() -> u32 {
    200_006
}
const fn default_image_token_id() -> u32 {
    200_054
}
const fn default_max_len() -> usize {
    1_048_576
}
const fn default_d_rel() -> usize {
    16
}
const fn default_rel_extent() -> usize {
    1024
}
const fn default_swa_window() -> usize {
    1024
}
const fn default_sconv_kernel() -> usize {
    4
}
const fn default_attn_res_block() -> usize {
    6
}
const fn default_log_floor() -> usize {
    8192
}
const fn default_log_alpha() -> f32 {
    0.1
}
const fn default_rms_eps() -> f32 {
    1e-6
}
const fn default_qk_clip() -> f32 {
    22.627_417
}
const fn default_rel_clip() -> f32 {
    8.0
}
const fn default_final_softcap() -> f32 {
    30.0
}
const fn default_gate_softcap() -> f32 {
    4.0
}
const fn default_up_softcap() -> f32 {
    25.0
}
const fn default_route_scale() -> f32 {
    8.0
}
const fn default_true() -> bool {
    true
}
const fn default_mtp_rope_theta() -> f32 {
    1_000_000.0
}
const fn default_mtp_sliding_window() -> usize {
    1024
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> Inkling2Config {
        Inkling2Config {
            model_type: "inkling2_loop".to_owned(),
            eos_token_id: 200_006,
            image_token_id: 200_054,
            text_config: Inkling2TextConfig {
                hidden_size: 2304,
                num_hidden_layers: 24,
                vocab_size: 201_024,
                unpadded_vocab_size: Some(200_058),
                model_max_length: 1_048_576,
                num_attention_heads: 24,
                num_key_value_heads: 8,
                head_dim: 128,
                swa_num_attention_heads: Some(24),
                swa_num_key_value_heads: Some(8),
                swa_head_dim: Some(128),
                d_rel: 16,
                rel_extent: 1024,
                sliding_window_size: 1024,
                local_layer_ids: vec![
                    0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
                ],
                sconv_kernel_size: 4,
                n_layers_per_attn_res_block: 6,
                attn_res_normalize_values: true,
                use_value_norm_no_gamma: true,
                log_scaling_n_floor: 8192,
                log_scaling_alpha: 0.1,
                rms_norm_eps: 1e-6,
                qk_l2_clip_threshold: 22.627_417,
                rel_l2_clip_threshold: 8.0,
                final_logit_softcapping: 30.0,
                n_routed_experts: 128,
                num_experts_per_tok: 8,
                n_shared_experts: 0,
                intermediate_size: 1152,
                mlp_gate_softcap: 4.0,
                mlp_up_softcap: 25.0,
                route_scale: 8.0,
                use_gate_bias: true,
                loop_config: LoopConfig {
                    core_start: 6,
                    core_end: 18,
                    num_passes: 3,
                    gate_rank: 64,
                    is_varloop: false,
                },
            },
            mtp_config: None,
            vision_config: None,
        }
    }

    #[test]
    fn test_should_validate_official_inkling2_mini_config() {
        let cfg = sample_config();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.text_config.total_logical_layers(), 48);
        assert_eq!(cfg.text_config.effective_vocab_size(), 200_058);
    }

    #[test]
    fn test_should_reject_misaligned_loop_and_invalid_vocab() {
        let mut cfg = sample_config();
        cfg.text_config.loop_config.core_start = 5;
        assert!(cfg.validate().is_err());

        let mut cfg2 = sample_config();
        cfg2.text_config.unpadded_vocab_size = Some(202_000);
        assert!(cfg2.validate().is_err());

        let mut cfg3 = sample_config();
        cfg3.text_config.loop_config.num_passes = 1;
        assert!(cfg3.validate().is_err());

        // Kernel ceiling & unsupported behavioral flag guards
        let mut cfg4 = sample_config();
        cfg4.text_config.sconv_kernel_size = 9;
        assert!(cfg4.validate().is_err());

        let mut cfg5 = sample_config();
        cfg5.text_config.head_dim = 512;
        cfg5.text_config.swa_head_dim = Some(512);
        assert!(cfg5.validate().is_err());

        let mut cfg6 = sample_config();
        cfg6.text_config.n_shared_experts = 1;
        assert!(cfg6.validate().is_err());

        let mut cfg7 = sample_config();
        cfg7.text_config.attn_res_normalize_values = false;
        assert!(cfg7.validate().is_err());
    }
}
