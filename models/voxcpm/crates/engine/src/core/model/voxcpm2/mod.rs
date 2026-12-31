//! Complete VoxCPM2 native Apple Metal inference model: loading, batch synthesis, and low-latency
//! streaming (`clade:DES-418`).

mod generate;
mod lora;
mod prompt_cache;
mod request;
mod synthesize;
#[cfg(test)]
mod tests;

use std::{
    cell::{Cell, RefCell},
    sync::Arc,
    time::Instant,
};

use tensa_ops::DecodeStepGraphStats;
use tracing::info;

pub use self::request::{
    AudioChunk, GenerationStats, MAX_INSTRUCT_BYTES, MAX_TEXT_BYTES, SynthesisRequest, VoicePrompt,
};
use self::{
    prompt_cache::{MAX_PROMPT_CACHE_ENTRIES, PromptCache},
    synthesize::random_seed_u64,
};
use crate::{
    core::{
        config::VoxCpmConfig,
        error::Result,
        hub::{ResolvedModelFiles, resolve_model_files},
        model::{
            metal_layers::{
                MetalFsq, MetalLinear, MetalLocDiTV2, MetalLocEnc, MetalMiniCpmModel,
                MetalUnifiedCfm,
            },
            metal_vae::MetalAudioVae,
        },
        tokenizer::VoxCpmTokenizer,
    },
    metal_runtime::{
        AudioVaeOps, DeviceContext, MetalContext, MetalOps, MetalResidencySet, SafetensorsReader,
        ScratchArena,
    },
};

/// Default pre-allocated scratch arena size (48 MiB covers typical prefill & single-patch decode
/// with zero per-step GPU buffer allocations).
const DEFAULT_ARENA_BYTES: usize = 48 * 1024 * 1024;

/// Complete VoxCPM2 Zero-MLX native Apple Metal inference model.
///
/// Owns all GPU weight buffers (pinned in a [`MetalResidencySet`] on macOS 15+), a reusable
/// [`ScratchArena`], and a bounded LRU voice-prompt latent cache. For async server workloads, wrap
/// via [`crate::core::worker::InferenceEngine`].
#[derive(Debug)]
pub struct VoxCpm2Model {
    ctx: Arc<MetalContext>,
    ops: MetalOps,
    residency: MetalResidencySet,
    arena: ScratchArena,
    config: VoxCpmConfig,
    tokenizer: VoxCpmTokenizer,
    base_lm: MetalMiniCpmModel,
    residual_lm: MetalMiniCpmModel,
    feat_encoder: MetalLocEnc,
    feat_decoder: MetalUnifiedCfm,
    fsq_layer: MetalFsq,
    enc_to_lm_proj: MetalLinear,
    lm_to_dit_proj: MetalLinear,
    res_to_dit_proj: MetalLinear,
    fusion_concat_proj: MetalLinear,
    stop_proj: MetalLinear,
    stop_head: MetalLinear,
    audio_vae: MetalAudioVae,
    prompt_cache: RefCell<PromptCache>,
    rng_state: RefCell<u64>,
    decode_graph_enabled: Cell<bool>,
    last_decode_graph_stats: Cell<DecodeStepGraphStats>,
}

impl Drop for VoxCpm2Model {
    fn drop(&mut self) {
        self.ctx.detach_residency_set(&mut self.residency);
    }
}

impl VoxCpm2Model {
    /// Load a VoxCPM2 native Metal model from either a local directory path or a HuggingFace repo
    /// ID (e.g. `"mlx-community/VoxCPM2-8bit"`, `"mlx-community/VoxCPM2-4bit"`,
    /// `"mlx-community/VoxCPM2-bf16"`).
    pub fn from_pretrained(model_spec: &str) -> Result<Self> {
        let resolved = resolve_model_files(model_spec)?;
        Self::from_resolved_files(&resolved)
    }

    /// Load a VoxCPM2 native GPU model onto a shared [`DeviceContext`] owned by
    /// `tensa-runtime`.
    pub fn from_pretrained_on(shared_ctx: Arc<DeviceContext>, model_spec: &str) -> Result<Self> {
        let resolved = resolve_model_files(model_spec)?;
        Self::from_resolved_files_on(shared_ctx, &resolved)
    }

    /// Load a VoxCPM2 native GPU model from pre-resolved local file paths.
    pub fn from_resolved_files(files: &ResolvedModelFiles) -> Result<Self> {
        let ctx = Arc::new(MetalContext::new()?);
        Self::from_resolved_files_with_ctx(ctx, files)
    }

    /// Load a VoxCPM2 native GPU model from pre-resolved local file paths onto a shared
    /// [`DeviceContext`].
    pub fn from_resolved_files_on(
        shared_ctx: Arc<DeviceContext>,
        files: &ResolvedModelFiles,
    ) -> Result<Self> {
        let ctx = Arc::new(MetalContext::from_shared(shared_ctx)?);
        Self::from_resolved_files_with_ctx(ctx, files)
    }

    fn from_resolved_files_with_ctx(
        ctx: Arc<MetalContext>,
        files: &ResolvedModelFiles,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let config = VoxCpmConfig::from_file(&files.config_path)?;
        let tokenizer = VoxCpmTokenizer::from_file(&files.tokenizer_path)?;

        let ops = MetalOps::new(Arc::clone(&ctx))?;
        let vae_ops = Arc::new(AudioVaeOps::new(Arc::clone(&ctx))?);

        let reader = SafetensorsReader::open_files(&files.weight_files)?;
        let total_tensors = reader.len();
        let mut residency = ctx.new_residency_set(total_tensors + 64)?;

        let quant = config.quantization.as_ref();
        let lm_hidden = config.lm_config.hidden_size;
        let enc_hidden = config.encoder_config.hidden_dim;
        let dit_hidden = config.dit_config.hidden_dim;

        let base_lm = MetalMiniCpmModel::load(
            &reader,
            "base_lm",
            &config.lm_config,
            quant,
            &ctx,
            Some(&mut residency),
        )?;

        let res_cfg = config.residual_lm_config();
        let residual_lm = MetalMiniCpmModel::load(
            &reader,
            "residual_lm",
            &res_cfg,
            quant,
            &ctx,
            Some(&mut residency),
        )?;

        let enc_cfg = config.loc_enc_lm_config();
        let feat_encoder = MetalLocEnc::load(
            &reader,
            "feat_encoder",
            &enc_cfg,
            config.feat_dim,
            &ctx,
            Some(&mut residency),
        )?;

        let dit_cfg = config.loc_dit_lm_config();
        let estimator = MetalLocDiTV2::load(
            &reader,
            "feat_decoder.estimator",
            &dit_cfg,
            config.feat_dim,
            &ctx,
            Some(&mut residency),
        )?;
        let feat_decoder = MetalUnifiedCfm::new(
            config.feat_dim,
            config.dit_config.cfm_config.clone(),
            estimator,
            config.dit_config.mean_mode,
        );

        let fsq_layer = MetalFsq::load(
            &reader,
            "fsq_layer",
            lm_hidden,
            lm_hidden,
            config.scalar_quantization_latent_dim,
            config.scalar_quantization_scale,
            &ctx,
            Some(&mut residency),
        )?;

        let enc_to_lm_proj = MetalLinear::load(
            &reader,
            "enc_to_lm_proj",
            enc_hidden,
            lm_hidden,
            true,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;
        let lm_to_dit_proj = MetalLinear::load(
            &reader,
            "lm_to_dit_proj",
            lm_hidden,
            dit_hidden,
            true,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;
        let res_to_dit_proj = MetalLinear::load(
            &reader,
            "res_to_dit_proj",
            lm_hidden,
            dit_hidden,
            true,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;
        let fusion_concat_proj = MetalLinear::load(
            &reader,
            "fusion_concat_proj",
            lm_hidden * 2,
            lm_hidden,
            true,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;
        let stop_proj = MetalLinear::load(
            &reader,
            "stop_proj",
            lm_hidden,
            lm_hidden,
            true,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;
        let stop_head = MetalLinear::load(
            &reader,
            "stop_head",
            lm_hidden,
            2,
            false,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;

        let audio_vae = MetalAudioVae::load(
            &reader,
            "audio_vae",
            &config.audio_vae_config,
            vae_ops,
            Some(&mut residency),
        )?;

        let arena = ScratchArena::new(&ctx, DEFAULT_ARENA_BYTES)?;
        residency.add_buffer(arena.buffer());
        residency.commit();
        ctx.attach_residency_set(&mut residency);

        info!(
            device = %ctx.device_name(),
            tier = %ctx.tier(),
            nax = ctx.supports_nax(),
            metallib_kb = ctx.aot_metallib_kb(),
            resident_mib = residency.total_mib(),
            tensors = total_tensors,
            load_ms = t0.elapsed().as_millis(),
            quant_bits = quant.map(|q| q.bits),
            out_sr = config.audio_vae_config.out_sample_rate,
            "loaded VoxCPM2 native Metal model"
        );

        Ok(Self {
            ctx,
            ops,
            residency,
            arena,
            config,
            tokenizer,
            base_lm,
            residual_lm,
            feat_encoder,
            feat_decoder,
            fsq_layer,
            enc_to_lm_proj,
            lm_to_dit_proj,
            res_to_dit_proj,
            fusion_concat_proj,
            stop_proj,
            stop_head,
            audio_vae,
            prompt_cache: RefCell::new(PromptCache::new(MAX_PROMPT_CACHE_ENTRIES)),
            rng_state: RefCell::new(random_seed_u64()),
            decode_graph_enabled: Cell::new(true),
            last_decode_graph_stats: Cell::new(DecodeStepGraphStats::default()),
        })
    }

    /// Enables or disables zero-update CUDA decode graph capture/replay across autoregressive
    /// patch steps.
    pub fn set_decode_graph_enabled(&self, enabled: bool) {
        self.decode_graph_enabled.set(enabled);
    }

    /// Returns zero-update CUDA decode graph capture/replay telemetry counters from the most
    /// recent synthesis chunk.
    #[must_use]
    pub fn last_decode_graph_stats(&self) -> DecodeStepGraphStats {
        self.last_decode_graph_stats.get()
    }

    /// Model configuration reference.
    #[must_use]
    pub fn config(&self) -> &VoxCpmConfig {
        &self.config
    }

    /// Output sample rate in Hz (48 000 for VoxCPM2).
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.audio_vae.out_sample_rate
    }

    /// Resident GPU memory tracked in bytes.
    #[must_use]
    pub const fn residency_bytes(&self) -> u64 {
        self.residency.total_bytes()
    }

    /// Underlying shared [`DeviceContext`].
    #[must_use]
    pub fn shared_ctx(&self) -> Arc<DeviceContext> {
        self.ctx.shared_context()
    }

    /// Underlying Metal GPU context reference.
    #[must_use]
    pub fn metal_context(&self) -> &MetalContext {
        &self.ctx
    }
}
