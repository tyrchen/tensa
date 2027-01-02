//! Top-level [`Qwen3Asr<B>`] engine struct, staging buffers, and AudioTower dispatch helpers
//! (`clade:DES-509`).

use std::{fs, path::Path, sync::Arc};

use half::f16;
use tensa_core::{
    Backend, DeviceBuffer, Placement, SafetensorsRepo, ScratchArena, UnifiedArenaBuilder,
};
use tensa_model_kit::{BlueprintDecoderModel, BlueprintSession, ModelWeightLoader, SamplerConfig};
use tensa_ops::{
    ActivationDType, AudioInferGemmParams, InferLoraDownParams, InferLoraUpAddParams,
    InferQuantParams, LoadTimeQuantBits, SharedAudioInferOps, SharedInferOps,
};
use tensa_qwen3::{
    QuantLinear, Qwen3Config, WeightSpan, plan_f16_norm_exact, plan_quant_linear,
    require_quant_dims,
};

use crate::{
    config::{AsrVoiceConfig, asr_feat_out_len, build_sinusoidal_pos_emb_f16, validate_asr_quant},
    error::{AsrError, Result},
    weights::{
        AsrLoraPair, AudioLayerWeights, DenseLinear, load_asr_loras, plan_audio_layers,
        plan_dense_linear, require_dense_dims, validate_asr_config,
    },
};

pub(crate) const CNN_CHUNK_BATCH: usize = 4;

/// Copies the first `count` elements from a [`Placement::Host`] buffer into a host `Vec<T>`.
pub(crate) fn read_host_vec<B: Backend, T: Copy + Default>(
    buf: &B::Buffer,
    count: usize,
) -> Result<Vec<T>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![T::default(); count];
    buf.read_into(&mut out)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_quant_matmul<B: Backend>(
    ops: &SharedInferOps<B>,
    batch: &mut B::Batch,
    x: B::View<'_>,
    wa: &B::Buffer,
    proj: &QuantLinear,
    y: B::View<'_>,
    m: usize,
    add_residual: bool,
    fused_gate_up: bool,
) -> Result<()> {
    let qp = InferQuantParams {
        m: u32::try_from(m).unwrap_or(1),
        n: proj.out_dim,
        k: proj.in_dim,
        g: proj.group_size,
        add_residual: u32::from(add_residual),
    };
    let wq = proj.w_q.view::<B>(wa)?;
    let sc = proj.scales.view::<B>(wa)?;
    let bi = proj.biases.view::<B>(wa)?;
    if fused_gate_up {
        ops.gate_up_swiglu_affine(batch, x, wq, sc, bi, y, proj.bits, qp)?;
    } else if m == 1 {
        ops.qmv_affine(batch, x, wq, sc, bi, y, proj.bits, qp)?;
    } else if m > 8 && proj.in_dim.is_multiple_of(64) {
        ops.qmm_tiled(batch, x, wq, sc, bi, y, proj.bits, qp)?;
    } else {
        ops.qmm_fixed_m(batch, x, wq, sc, bi, y, proj.bits, qp)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lora_pair<B: Backend>(
    ops: &SharedInferOps<B>,
    batch: &mut B::Batch,
    x: B::View<'_>,
    lora_arena: &B::Buffer,
    pair: AsrLoraPair,
    low_buf: B::View<'_>,
    y: B::View<'_>,
    m: usize,
    out_row_stride: u32,
    col_offset: u32,
    col_stride: u32,
) -> Result<()> {
    let m_u32 = u32::try_from(m).unwrap_or(1);
    ops.lora_down(
        batch,
        x,
        pair.a_mat.view::<B>(lora_arena)?,
        low_buf,
        InferLoraDownParams {
            m: m_u32,
            r: pair.rank,
            k: pair.in_dim,
            scale: pair.scale,
        },
    )?;
    ops.lora_up_add(
        batch,
        low_buf,
        pair.b_mat.view::<B>(lora_arena)?,
        y,
        InferLoraUpAddParams {
            m: m_u32,
            n: pair.out_dim,
            r: pair.rank,
            out_row_stride,
            col_offset,
            col_stride,
        },
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dense_gemm<B: Backend>(
    audio_ops: &SharedAudioInferOps<B>,
    batch: &mut B::Batch,
    x: B::View<'_>,
    wa: &B::Buffer,
    lin: DenseLinear,
    y: B::View<'_>,
    m: usize,
    apply_gelu: bool,
    add_residual: bool,
) -> Result<()> {
    let gp = AudioInferGemmParams {
        m: u32::try_from(m).unwrap_or(1),
        n: lin.out_dim,
        k: lin.in_dim,
        has_bias: 1,
        apply_gelu: u32::from(apply_gelu),
        add_residual: u32::from(add_residual),
    };
    audio_ops.gemm_tiled(
        batch,
        x,
        lin.weight.view::<B>(wa)?,
        lin.bias.view::<B>(wa)?,
        y,
        gp,
    )?;
    Ok(())
}

/// Complete backend-generic `Qwen3-ASR` inference engine (`AuT` 3-layer Conv2d + Windowed
/// `AudioTower` + `tensa-model-kit` Qwen3 Text Decoder + Dual-Path Audio/Decoder `LoRA` + L1/L2
/// Audio & KV Prefix Cache + Sparse Logit Biasing).
#[derive(Debug)]
pub struct Qwen3Asr<B: Backend> {
    pub(crate) ctx: Arc<B>,
    pub(crate) infer_ops: SharedInferOps<B>,
    pub(crate) audio_ops: SharedAudioInferOps<B>,
    pub(crate) cfg: AsrVoiceConfig,
    pub(crate) weight_arena: B::Buffer,
    pub(crate) lora_arena: Option<B::Buffer>,
    pub(crate) active_lora_names: Vec<String>,
    pub(crate) max_lora_rank: usize,
    // AudioTower weights
    pub(crate) conv: [DenseLinear; 3],
    pub(crate) conv_out: QuantLinear,
    pub(crate) pos_emb_buf: B::Buffer,
    pub(crate) audio_layers: Vec<AudioLayerWeights>,
    pub(crate) ln_post_w: WeightSpan,
    pub(crate) ln_post_b: WeightSpan,
    pub(crate) proj1: DenseLinear,
    pub(crate) proj2: DenseLinear,
    // Unified `tensa-model-kit` Qwen3 Text Decoder
    pub(crate) decoder_model: Arc<BlueprintDecoderModel<B>>,
    pub(crate) decoder_session: Option<BlueprintSession<B>>,
    pub(crate) max_kv_slots: usize,
    // Audio working memory (lazy allocated, released on `trim_memory`)
    pub(crate) audio_scratch_bytes: usize,
    pub(crate) audio_arena: Option<ScratchArena<B>>,
    pub(crate) mel_in_buf: B::Buffer,
    pub(crate) cnn_out_buf: B::Buffer,
    pub(crate) audio_io_buf: B::Buffer,
    // Exact causal Decoder KV prefix cache
    pub(crate) kv_prefix_ids: Vec<u32>,
    pub(crate) kv_cached_audio_feats: Vec<f16>,
}

impl<B: Backend> Qwen3Asr<B> {
    /// Loads a quantized `Qwen3-ASR` voice pack (`voice_config.json`, `model.safetensors`, and
    /// optional compatible `lora.safetensors` / `adapters/*.safetensors`) onto `ctx` using a
    /// pre-loaded `tensa-ops` kernel `ops_lib`.
    ///
    /// # Errors
    /// Returns [`AsrError`] if files are missing, quantization is unsupported, or GPU init fails.
    #[allow(clippy::disallowed_methods)]
    pub fn load_with_backend(
        ctx: Arc<B>,
        ops_lib: &B::Library,
        dir: &Path,
        max_kv_slots: usize,
    ) -> Result<Self> {
        let cfg: AsrVoiceConfig =
            serde_json::from_str(&fs::read_to_string(dir.join("voice_config.json"))?)
                .map_err(|e| AsrError::Weights(format!("invalid voice_config.json: {e}")))?;
        validate_asr_quant(cfg.quantization)?;
        validate_asr_config(&cfg)?;

        let infer_ops = SharedInferOps::from_library(ops_lib, ActivationDType::F16)?;
        let audio_ops = SharedAudioInferOps::from_library(ops_lib, ActivationDType::F16)?;

        let q = cfg.quantization;
        let base_quant_parity = format!(
            "a{}e{}d{}-g{}",
            q.audio_bits, q.embed_bits, q.decoder_bits, q.group_size
        );
        let loaded_loras = load_asr_loras(ctx.as_ref(), dir, &base_quant_parity, &cfg)?;
        let mut lora_map = loaded_loras.audio_pairs;

        let st_path = dir.join("model.safetensors");
        let repo = SafetensorsRepo::open_file(&st_path)
            .map_err(|e| AsrError::Weights(format!("invalid {}: {e}", st_path.display())))?;

        let dh = cfg.audio.downsample_hidden_size;
        let d_model = cfg.audio.d_model;
        let f3 = cfg.audio.num_mel_bins.div_ceil(2).div_ceil(2).div_ceil(2);

        let mut builder = UnifiedArenaBuilder::new();
        let conv = [
            plan_dense_linear(&mut builder, &repo, "audio_tower.conv2d1")?,
            plan_dense_linear(&mut builder, &repo, "audio_tower.conv2d2")?,
            plan_dense_linear(&mut builder, &repo, "audio_tower.conv2d3")?,
        ];
        require_dense_dims("audio_tower.conv2d1", conv[0], dh, 9)?;
        require_dense_dims("audio_tower.conv2d2", conv[1], dh, dh * 9)?;
        require_dense_dims("audio_tower.conv2d3", conv[2], dh, dh * 9)?;
        let conv_out = plan_quant_linear(
            &mut builder,
            &repo,
            &["audio_tower.conv_out".to_owned()],
            q.audio_bits,
            q.group_size,
        )?;
        require_quant_dims("audio_tower.conv_out", &conv_out, d_model, dh * f3)?;

        let audio_layers = plan_audio_layers(&mut builder, &repo, &cfg, &mut lora_map)?;
        let ln_post_w =
            plan_f16_norm_exact(&mut builder, &repo, "audio_tower.ln_post.weight", d_model)?;
        let ln_post_b =
            plan_f16_norm_exact(&mut builder, &repo, "audio_tower.ln_post.bias", d_model)?;
        let proj1 = plan_dense_linear(&mut builder, &repo, "audio_tower.proj1")?;
        require_dense_dims("audio_tower.proj1", proj1, d_model, d_model)?;
        let proj2 = plan_dense_linear(&mut builder, &repo, "audio_tower.proj2")?;
        require_dense_dims("audio_tower.proj2", proj2, cfg.text.hidden_size, d_model)?;
        let (weight_arena, _) = builder.build(ctx.as_ref(), Some(&repo))?;

        let max_slots = max_kv_slots.max(256);
        let text_cfg = Qwen3Config {
            vocab_size: cfg.text.vocab_size,
            hidden_size: cfg.text.hidden_size,
            intermediate_size: cfg.text.intermediate_size,
            num_hidden_layers: cfg.text.num_hidden_layers,
            num_attention_heads: cfg.text.num_attention_heads,
            num_key_value_heads: cfg.text.num_key_value_heads,
            head_dim: cfg.text.head_dim,
            rms_norm_eps: cfg.text.rms_norm_eps,
            rope_theta: cfg.text.rope_theta,
            tie_word_embeddings: Some(true),
            quantization: None,
            quantization_config: None,
        };
        let bp = text_cfg.to_decoder_blueprint(true, true, max_slots)?;
        let loader = ModelWeightLoader::from_repo(Arc::clone(&ctx), repo);
        let mut decoder_model = BlueprintDecoderModel::from_blueprint_and_loader(
            Arc::clone(&ctx),
            Some(ops_lib),
            bp,
            loader,
            LoadTimeQuantBits::None,
        )?;
        if let Some(overlay) = loaded_loras.decoder_overlay {
            decoder_model.mount_lora_overlay(Some(overlay))?;
        }

        let pos_emb_f16 =
            build_sinusoidal_pos_emb_f16(cfg.audio.max_source_positions, cfg.audio.d_model);
        let pos_emb_buf = ctx.device_buffer_from_slice(&pos_emb_f16)?;

        let chunk_size = cfg.audio.n_window * 2;
        let max_audio_frames = cfg.audio.max_source_positions.max(512);
        let mel_in_buf = ctx.alloc_buffer(
            CNN_CHUNK_BATCH * cfg.audio.num_mel_bins * chunk_size * 2,
            Placement::Host,
        )?;
        let cnn_out_buf = ctx.alloc_buffer(
            CNN_CHUNK_BATCH * asr_feat_out_len(chunk_size) * cfg.audio.d_model * 2,
            Placement::Host,
        )?;
        let audio_io_buf = ctx.alloc_buffer(
            max_audio_frames * cfg.audio.output_dim.max(cfg.audio.d_model) * 2,
            Placement::Host,
        )?;

        Ok(Self {
            ctx,
            infer_ops,
            audio_ops,
            cfg,
            weight_arena,
            lora_arena: loaded_loras.audio_arena,
            active_lora_names: loaded_loras.names,
            max_lora_rank: loaded_loras.max_audio_rank,
            conv,
            conv_out,
            pos_emb_buf,
            audio_layers,
            ln_post_w,
            ln_post_b,
            proj1,
            proj2,
            decoder_model: Arc::new(decoder_model),
            decoder_session: None,
            max_kv_slots: max_slots,
            audio_scratch_bytes: 52 * 1024 * 1024,
            audio_arena: None,
            mel_in_buf,
            cnn_out_buf,
            audio_io_buf,
            kv_prefix_ids: Vec::new(),
            kv_cached_audio_feats: Vec::new(),
        })
    }

    /// Returns parsed `voice_config.json` hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &AsrVoiceConfig {
        &self.cfg
    }

    /// Returns names of attached external `LoRA` adapters.
    #[must_use]
    pub fn active_lora_names(&self) -> &[String] {
        &self.active_lora_names
    }

    /// Returns active GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Releases device-private KV pool and scratchpad arenas while idle and clears prefix cache.
    pub fn trim_memory(&mut self) {
        self.ctx.with_autoreleasepool(|| {
            self.audio_arena = None;
            self.decoder_session = None;
        });
        self.kv_prefix_ids.clear();
        self.kv_cached_audio_feats.clear();
    }

    pub(crate) fn ensure_audio_arena(&mut self) -> Result<()> {
        if self.audio_arena.is_none() {
            self.audio_arena = Some(ScratchArena::new(
                self.ctx.as_ref(),
                self.audio_scratch_bytes,
                Placement::Device,
            )?);
        }
        Ok(())
    }

    pub(crate) fn ensure_decoder_session(&mut self) -> Result<&mut BlueprintSession<B>> {
        if self.decoder_session.is_none() {
            self.decoder_session = Some(
                self.decoder_model
                    .new_session(self.max_kv_slots, SamplerConfig::greedy())?,
            );
        }
        self.decoder_session.as_mut().ok_or_else(|| {
            tensa_core::BackendError::Execution("decoder session not initialized".into()).into()
        })
    }
}
