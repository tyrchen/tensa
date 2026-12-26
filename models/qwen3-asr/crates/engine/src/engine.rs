//! Top-level [`Qwen3Asr<B>`] engine struct, staging buffers, and shared ASR dispatch helpers
//! (`clade:DES-509`).

use std::{fs, path::Path, sync::Arc};

use half::f16;
use tensa_core::{
    Backend, DeviceBuffer, Placement, SafetensorsRepo, ScratchArena, UnifiedArenaBuilder,
};
use tensa_ops::{
    AudioInferGemmParams, InferLoraDownParams, InferLoraUpAddParams, InferQuantParams,
    InferSparseBiasEntry, SharedAudioInferOps, SharedInferOps,
};
use tensa_qwen3::{
    QuantLinear, Qwen3LayerWeights, WeightSpan, plan_f16_norm_exact, plan_quant_linear,
    require_quant_dims,
};

use crate::{
    config::{AsrVoiceConfig, asr_feat_out_len, build_sinusoidal_pos_emb_f16, validate_asr_quant},
    error::{AsrError, Result},
    weights::{
        AsrLoraPair, AudioLayerWeights, DecoderLoraSlot, DenseLinear, load_asr_loras,
        plan_audio_layers, plan_decoder_layers, plan_dense_linear, require_dense_dims,
        validate_asr_config,
    },
};

pub(crate) const PREFILL_CHUNK: usize = 384;
pub(crate) const CNN_CHUNK_BATCH: usize = 4;
pub(crate) const ARGMAX_BLOCKS: usize = 256;
pub(crate) const MAX_SPARSE_BIASES: usize = 4096;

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
/// `AudioTower` + Qwen3 Text Decoder + Dual-Path Audio/Decoder `LoRA` + L1/L2 Audio & KV Prefix
/// Cache + Sparse Logit Biasing + Fused GPU `argmax + LogSumExp`).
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
    // Text Decoder weights
    pub(crate) embed_tokens: QuantLinear,
    pub(crate) decoder_layers: Vec<Qwen3LayerWeights>,
    pub(crate) decoder_loras: Vec<DecoderLoraSlot>,
    pub(crate) final_norm: WeightSpan,
    // Working memory (lazy allocated, released on `trim_memory`)
    pub(crate) max_kv_slots: usize,
    pub(crate) kv_layer_bytes: usize,
    pub(crate) audio_scratch_bytes: usize,
    pub(crate) decoder_scratch_bytes: usize,
    pub(crate) audio_arena: Option<ScratchArena<B>>,
    pub(crate) decoder_arena: Option<ScratchArena<B>>,
    pub(crate) kv_pool: Option<B::Buffer>,
    // Host-visible staging buffers
    pub(crate) mel_in_buf: B::Buffer,
    pub(crate) cnn_out_buf: B::Buffer,
    pub(crate) audio_io_buf: B::Buffer,
    pub(crate) embed_in_buf: B::Buffer,
    pub(crate) token_ids_buf: B::Buffer,
    pub(crate) rope_offsets_buf: B::Buffer,
    pub(crate) write_slots_buf: B::Buffer,
    pub(crate) sparse_bias_buf: B::Buffer,
    pub(crate) argmax_ids_buf: B::Buffer,
    pub(crate) argmax_lps_buf: B::Buffer,
    // Exact causal Decoder KV prefix cache
    pub(crate) kv_prefix_ids: Vec<u32>,
    pub(crate) kv_cached_audio_feats: Vec<f16>,
}

impl<B: Backend> Qwen3Asr<B> {
    /// Loads a quantized `Qwen3-ASR` voice pack (`voice_config.json`, `model.safetensors`, and
    /// optional compatible `lora.safetensors` / `adapters/*.safetensors`) onto an existing backend
    /// `ctx` with pre-compiled `infer_ops` and `audio_ops`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError`] if files are missing, quantization is unsupported, or GPU init fails.
    #[allow(clippy::disallowed_methods)]
    pub fn load_with_backend(
        ctx: Arc<B>,
        infer_ops: SharedInferOps<B>,
        audio_ops: SharedAudioInferOps<B>,
        dir: &Path,
        max_kv_slots: usize,
    ) -> Result<Self> {
        let cfg_raw = fs::read_to_string(dir.join("voice_config.json"))?;
        let cfg: AsrVoiceConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| AsrError::Weights(format!("invalid voice_config.json: {e}")))?;
        validate_asr_quant(cfg.quantization)?;
        validate_asr_config(&cfg)?;

        let q = cfg.quantization;
        let base_quant_parity = format!(
            "a{}e{}d{}-g{}",
            q.audio_bits, q.embed_bits, q.decoder_bits, q.group_size
        );
        let (lora_arena, mut lora_map, active_lora_names, max_lora_rank) =
            load_asr_loras(ctx.as_ref(), dir, &base_quant_parity, cfg.text.vocab_size)?;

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

        let embed_tokens = plan_quant_linear(
            &mut builder,
            &repo,
            &["model.embed_tokens".to_owned()],
            q.embed_bits,
            q.group_size,
        )?;
        require_quant_dims(
            "model.embed_tokens",
            &embed_tokens,
            cfg.text.vocab_size,
            cfg.text.hidden_size,
        )?;
        let (decoder_layers, decoder_loras) =
            plan_decoder_layers(&mut builder, &repo, &cfg, &mut lora_map)?;
        let final_norm = plan_f16_norm_exact(
            &mut builder,
            &repo,
            "model.norm.weight",
            cfg.text.hidden_size,
        )?;
        let (weight_arena, _) = builder.build(ctx.as_ref(), Some(&repo))?;

        let pos_emb_f16 =
            build_sinusoidal_pos_emb_f16(cfg.audio.max_source_positions, cfg.audio.d_model);
        let pos_emb_buf = ctx.device_buffer_from_slice(&pos_emb_f16)?;

        let max_slots = max_kv_slots.max(256);
        let kv_layer_bytes = max_slots * cfg.text.num_key_value_heads * cfg.text.head_dim * 2;
        let audio_scratch_bytes = 52 * 1024 * 1024;
        let decoder_scratch_bytes = compute_asr_decoder_scratch_bytes(&cfg, max_lora_rank);
        let io = AsrStagingBuffers::alloc(ctx.as_ref(), &cfg)?;

        Ok(Self {
            ctx,
            infer_ops,
            audio_ops,
            cfg,
            weight_arena,
            lora_arena,
            active_lora_names,
            max_lora_rank,
            conv,
            conv_out,
            pos_emb_buf,
            audio_layers,
            ln_post_w,
            ln_post_b,
            proj1,
            proj2,
            embed_tokens,
            decoder_layers,
            decoder_loras,
            final_norm,
            max_kv_slots: max_slots,
            kv_layer_bytes,
            audio_scratch_bytes,
            decoder_scratch_bytes,
            audio_arena: None,
            decoder_arena: None,
            kv_pool: None,
            mel_in_buf: io.mel_in,
            cnn_out_buf: io.cnn_out,
            audio_io_buf: io.audio_io,
            embed_in_buf: io.embed_in,
            token_ids_buf: io.token_ids,
            rope_offsets_buf: io.rope_offsets,
            write_slots_buf: io.write_slots,
            sparse_bias_buf: io.sparse_bias,
            argmax_ids_buf: io.argmax_ids,
            argmax_lps_buf: io.argmax_lps,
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
            self.decoder_arena = None;
            self.kv_pool = None;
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

    pub(crate) fn ensure_decoder_memory(&mut self) -> Result<()> {
        if self.decoder_arena.is_none() {
            self.decoder_arena = Some(ScratchArena::new(
                self.ctx.as_ref(),
                self.decoder_scratch_bytes,
                Placement::Device,
            )?);
        }
        if self.kv_pool.is_none() {
            let total = self.cfg.text.num_hidden_layers * 2 * self.kv_layer_bytes;
            self.kv_pool = Some(self.ctx.alloc_buffer(total, Placement::Device)?);
        }
        Ok(())
    }
}

fn compute_asr_decoder_scratch_bytes(cfg: &AsrVoiceConfig, max_lora_rank: usize) -> usize {
    let q_dim = cfg.text.num_attention_heads * cfg.text.head_dim;
    let kv_dim = cfg.text.num_key_value_heads * cfg.text.head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let dec_base = PREFILL_CHUNK
        * (cfg.text.hidden_size * 2 + qkv_dim + q_dim * 2 + cfg.text.intermediate_size * 3)
        * 2;
    let dec_logits = 16 * cfg.text.vocab_size * 2 + 16 * ARGMAX_BLOCKS * 12;
    let dec_lora = PREFILL_CHUNK * max_lora_rank.max(32) * 4 + 4096;
    (dec_base + dec_logits + dec_lora + 4 * 1024 * 1024).max(24 * 1024 * 1024)
}

struct AsrStagingBuffers<B: Backend> {
    mel_in: B::Buffer,
    cnn_out: B::Buffer,
    audio_io: B::Buffer,
    embed_in: B::Buffer,
    token_ids: B::Buffer,
    rope_offsets: B::Buffer,
    write_slots: B::Buffer,
    sparse_bias: B::Buffer,
    argmax_ids: B::Buffer,
    argmax_lps: B::Buffer,
}

impl<B: Backend> AsrStagingBuffers<B> {
    fn alloc(ctx: &B, cfg: &AsrVoiceConfig) -> Result<Self> {
        let chunk_size = cfg.audio.n_window * 2;
        let max_audio_frames = cfg.audio.max_source_positions.max(512);
        Ok(Self {
            mel_in: ctx.alloc_buffer(
                CNN_CHUNK_BATCH * cfg.audio.num_mel_bins * chunk_size * 2,
                Placement::Host,
            )?,
            cnn_out: ctx.alloc_buffer(
                CNN_CHUNK_BATCH * asr_feat_out_len(chunk_size) * cfg.audio.d_model * 2,
                Placement::Host,
            )?,
            audio_io: ctx.alloc_buffer(
                max_audio_frames * cfg.audio.output_dim.max(cfg.audio.d_model) * 2,
                Placement::Host,
            )?,
            embed_in: ctx
                .alloc_buffer(PREFILL_CHUNK * cfg.text.hidden_size * 2, Placement::Host)?,
            token_ids: ctx.alloc_buffer(PREFILL_CHUNK * 4, Placement::Host)?,
            rope_offsets: ctx.alloc_buffer(PREFILL_CHUNK * 4, Placement::Host)?,
            write_slots: ctx.alloc_buffer(PREFILL_CHUNK * 4, Placement::Host)?,
            sparse_bias: ctx.alloc_buffer(
                MAX_SPARSE_BIASES * std::mem::size_of::<InferSparseBiasEntry>(),
                Placement::Host,
            )?,
            argmax_ids: ctx.alloc_buffer(PREFILL_CHUNK * 4, Placement::Host)?,
            argmax_lps: ctx.alloc_buffer(PREFILL_CHUNK * 4, Placement::Host)?,
        })
    }
}
