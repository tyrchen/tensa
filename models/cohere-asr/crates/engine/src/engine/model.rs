//! GPU-resident `CohereAsrV2` model weights, static KV caches, and single-CommandBuffer execution
//! for FastConformer Encoder, Alignment Heads (FP32), and GQA Transformer Decoder
//! (`clade:DES-405`).

use std::{path::Path, sync::Arc, time::Instant};

use rand::Rng as _;
use tensa_ops::{DecodeStepGraph, DecodeStepGraphStats, decode_graph_key};

use crate::{
    core::{MelSpectrogram, Precision},
    engine::{
        EngineError,
        config::ModelConfig,
        lora_train::{AsrLoraInfo, load_asr_lora_adapter},
    },
    metal_runtime::{
        DeviceContext, MetalBuffer, MetalContext, MetalError, MetalOps, MetalResidencySet,
        SafetensorsReader, ScratchArena, WeightMatrix,
    },
};

/// Maximum Mel frames in a single chunk (40 s = 4001 frames; official max_audio_clip_s = 35 s).
const MAX_MEL_FRAMES: usize = 4096;
/// Maximum subsampled encoder frames per chunk (`ceil(4096 / 8) + 2`).
const MAX_ENC_FRAMES: usize = 520;
/// Maximum decoder tokens per chunk (`prompt + max_new_tokens`).
const MAX_DEC_TOKENS: usize = 1024;
/// Maximum concurrent decoder tracks (`2` for lockstep `verbatim + clean` dual decode).
const MAX_DEC_BATCH: usize = 2;
/// Output length of one stride-2, kernel-3, pad-1 subsampling stage.
const fn subsampled_len(x: usize) -> usize {
    (x + 2 - 3) / 2 + 1
}

/// Worst-case bytes one arena allocation occupies (256-byte aligned, 16-byte minimum).
const fn arena_slot(byte_len: usize) -> usize {
    (if byte_len < 16 { 16 } else { byte_len } + 255) & !255
}

/// Scratch arena capacity derived from the model config: the larger of the encoder pass over a
/// maximum-size chunk (with the alignment head) and a batched decoder pass over a maximum-length
/// prompt. A fixed 96 MiB arena overflows on full 35 s chunks (`clade:IDEA-471`).
fn scratch_arena_bytes(config: &ModelConfig) -> usize {
    let enc = &config.encoder_config;
    let dec = &config.decoder_config;
    let (d_enc, d_ff, d_dec, c_sub) = (
        enc.hidden_size,
        enc.intermediate_size,
        dec.hidden_size,
        enc.subsampling_conv_channels,
    );

    let t0 = MAX_MEL_FRAMES;
    let f0 = enc.num_mel_bins;
    let (t1, f1) = (subsampled_len(t0), subsampled_len(f0));
    let (t2, f2) = (subsampled_len(t1), subsampled_len(f1));
    let (t3, f3) = (subsampled_len(t2), subsampled_len(f2));
    let c_align = config.alignment_head_config.hidden_size;
    let encoder = arena_slot(t0 * f0 * 2)
        + arena_slot(c_sub * t1 * f1 * 2)
        + 2 * arena_slot(c_sub * t2 * f2 * 2)
        + 2 * arena_slot(c_sub * t3 * f3 * 2)
        + arena_slot(t3 * c_sub * f3 * 2)
        + 6 * arena_slot(t3 * d_enc * 2)
        + 2 * arena_slot(t3 * d_ff * 2)
        + arena_slot(t3 * 2 * d_enc * 2)
        + arena_slot(t3 * d_dec * 2)
        + 4 * arena_slot(t0 * c_align * 4);

    let seq = MAX_DEC_BATCH * MAX_DEC_TOKENS;
    let kv_dim = dec.num_key_value_heads * dec.head_dim;
    let decoder = 5 * arena_slot(seq * d_dec * 2)
        + 2 * arena_slot(seq * kv_dim * 2)
        + 2 * arena_slot(seq * dec.intermediate_size * 2)
        + arena_slot(MAX_DEC_BATCH * dec.vocab_size * 2);

    encoder.max(decoder)
}

struct SubsamplerWeights {
    conv0_w: MetalBuffer,
    conv0_b: MetalBuffer,
    conv2_w: MetalBuffer,
    conv2_b: MetalBuffer,
    conv3_w: MetalBuffer,
    conv3_b: MetalBuffer,
    conv5_w: MetalBuffer,
    conv5_b: MetalBuffer,
    conv6_w: MetalBuffer,
    conv6_b: MetalBuffer,
    out_w: WeightMatrix,
    out_b: MetalBuffer,
}

struct EncoderFfnWeights {
    gate_up_w: WeightMatrix,
    gate_up_b: MetalBuffer,
    down_w: WeightMatrix,
    down_b: MetalBuffer,
}

struct EncoderLayerWeights {
    norm_ff1: MetalBuffer,
    ff1: EncoderFfnWeights,
    norm_self_att: MetalBuffer,
    linear_qkv: WeightMatrix,
    q_norm: MetalBuffer,
    k_norm: MetalBuffer,
    linear_out_w: WeightMatrix,
    linear_out_b: MetalBuffer,
    norm_conv: MetalBuffer,
    pw_conv1_w: WeightMatrix,
    pw_conv1_b: MetalBuffer,
    dw_conv_folded_w: MetalBuffer,
    dw_conv_folded_b: MetalBuffer,
    pw_conv2_w: WeightMatrix,
    pw_conv2_b: MetalBuffer,
    norm_ff2: MetalBuffer,
    ff2: EncoderFfnWeights,
}

struct DecoderLayerWeights {
    self_norm: MetalBuffer,
    self_qkv: WeightMatrix,
    self_o: WeightMatrix,
    self_q_norm: MetalBuffer,
    self_k_norm: MetalBuffer,
    cross_norm: MetalBuffer,
    cross_q: WeightMatrix,
    cross_k: WeightMatrix,
    cross_v: WeightMatrix,
    cross_o: WeightMatrix,
    cross_q_norm: MetalBuffer,
    cross_k_norm: MetalBuffer,
    ffn_norm: MetalBuffer,
    ffn_gate_up: WeightMatrix,
    ffn_down: WeightMatrix,
}

struct BoundaryBlockWeights {
    norm_w: MetalBuffer,
    norm_b: MetalBuffer,
    conv_w_t: MetalBuffer,
    conv_b: MetalBuffer,
    pw_w: MetalBuffer,
    pw_b: MetalBuffer,
    dilation: usize,
}

struct AlignmentHeadWeights {
    ctc_w: MetalBuffer,
    ctc_b: MetalBuffer,
    enc_proj_w: MetalBuffer,
    enc_proj_b: MetalBuffer,
    sub: MetalBuffer,
    mel_proj_w_t: MetalBuffer,
    mel_proj_b: MetalBuffer,
    blocks: Vec<BoundaryBlockWeights>,
    out_w: MetalBuffer,
    out_b: MetalBuffer,
}

struct StaticCaches {
    // Self-attention KV caches per decoder layer: [MAX_DEC_BATCH, MAX_DEC_TOKENS, n_kv_heads *
    // head_dim] bf16
    self_k: Vec<MetalBuffer>,
    self_v: Vec<MetalBuffer>,
    // Cross-attention KV caches per decoder layer: [MAX_ENC_FRAMES, d_dec] bf16 (reused across
    // verbatim & clean!)
    cross_k: Vec<MetalBuffer>,
    cross_v: Vec<MetalBuffer>,
    // Persistent scratch buffers for encoder hidden states captured for alignment
    h_ctc: MetalBuffer,
    h_wb: MetalBuffer,
    // Input / output buffers for mel, alignment logits, token IDs, and argmax
    mel_f32: MetalBuffer,
    ctc_logits_f32: MetalBuffer,
    boundary_logits_f32: MetalBuffer,
    token_ids_u32: MetalBuffer,
    pos_offset_u32: MetalBuffer,
    argmax_vals: MetalBuffer,
    argmax_idxs: MetalBuffer,
    argmax_out: MetalBuffer,
    logits_f32: MetalBuffer,
    valid_enc_frames: usize,
}

/// Output returned by [`CohereAsrModel::encode_chunk`].
#[derive(Debug)]
pub struct EncodedChunk {
    /// Number of valid subsampled encoder frames.
    pub valid_enc_frames: usize,
    /// Number of valid spectrogram frames (`10 ms`).
    pub valid_mel_frames: usize,
    /// Raw FP32 CTC logits `[valid_enc_frames, ctc_vocab]` (when `with_alignment == true`).
    pub ctc_logits: Option<Vec<f32>>,
    /// Raw FP32 word-boundary logits `[valid_mel_frames, 2]` (when `with_alignment == true`).
    pub boundary_logits: Option<Vec<f32>>,
    /// Encoder + alignment head wall time in milliseconds.
    pub encoder_ms: f64,
}

/// Output returned by [`CohereAsrModel::decode_cached`].
#[derive(Debug)]
pub struct DecodedSequence {
    /// Generated token IDs (excluding the prompt and terminating EOS).
    pub token_ids: Vec<u32>,
    /// Decoder wall time in milliseconds.
    pub decoder_ms: f64,
}

/// Complete GPU-resident `CohereAsrV2` Metal 4 model.
pub struct CohereAsrModel {
    ctx: Arc<MetalContext>,
    ops: MetalOps,
    residency: MetalResidencySet,
    arena: ScratchArena,
    config: ModelConfig,
    precision: Precision,
    load_ms: f64,

    subsampler: SubsamplerWeights,
    encoder_layers: Vec<EncoderLayerWeights>,
    encoder_final_norm: MetalBuffer,
    encoder_bridge: WeightMatrix,

    embed_table: MetalBuffer,
    lm_head: WeightMatrix,
    decoder_layers: Vec<DecoderLayerWeights>,
    decoder_final_norm: MetalBuffer,

    alignment: AlignmentHeadWeights,
    caches: StaticCaches,
    decode_graph: DecodeStepGraph<DeviceContext>,
}

impl std::fmt::Debug for CohereAsrModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CohereAsrModel")
            .field("device", &self.ctx.device_name())
            .field("precision", &self.precision)
            .field("residency_mib", &self.residency.total_mib())
            .field("enc_layers", &self.encoder_layers.len())
            .field("dec_layers", &self.decoder_layers.len())
            .finish()
    }
}

impl Drop for CohereAsrModel {
    fn drop(&mut self) {
        self.ctx.detach_residency_set(&mut self.residency);
    }
}

impl CohereAsrModel {
    /// Loads `CohereAsrV2` weights from `model_dir` onto a standalone Metal context.
    ///
    /// # Errors
    /// Returns [`EngineError`] if safetensors or Metal initialization fails.
    pub fn load(
        model_dir: &Path,
        config: ModelConfig,
        precision: Precision,
    ) -> Result<Self, EngineError> {
        let ctx = Arc::new(MetalContext::new()?);
        Self::load_with_context(ctx, model_dir, config, precision)
    }

    /// Loads `CohereAsrV2` weights from `model_dir` onto a shared [`DeviceContext`]
    /// owned by `tensa-runtime`.
    ///
    /// # Errors
    /// Returns [`EngineError`] if safetensors or GPU initialization fails.
    pub fn load_on(
        shared_ctx: Arc<DeviceContext>,
        model_dir: &Path,
        config: ModelConfig,
        precision: Precision,
    ) -> Result<Self, EngineError> {
        let ctx = Arc::new(MetalContext::from_shared(shared_ctx)?);
        Self::load_with_context(ctx, model_dir, config, precision)
    }

    fn load_with_context(
        ctx: Arc<MetalContext>,
        model_dir: &Path,
        config: ModelConfig,
        precision: Precision,
    ) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let ops = MetalOps::new(ctx.clone())?;
        let reader = SafetensorsReader::open_dir(model_dir)?;
        let mut residency = ctx.new_residency_set(1024)?;

        // Subsampler (always BF16 — tiny ~3.5M params)
        let subsampler = SubsamplerWeights {
            conv0_w: reader
                .load_bf16(&ctx, &mut residency, "encoder.pre_encode.conv.0.weight")?
                .0,
            conv0_b: reader
                .load_bf16(&ctx, &mut residency, "encoder.pre_encode.conv.0.bias")?
                .0,
            conv2_w: reader
                .load_bf16(&ctx, &mut residency, "encoder.pre_encode.conv.2.weight")?
                .0,
            conv2_b: reader
                .load_bf16(&ctx, &mut residency, "encoder.pre_encode.conv.2.bias")?
                .0,
            conv3_w: reader
                .load_bf16(&ctx, &mut residency, "encoder.pre_encode.conv.3.weight")?
                .0,
            conv3_b: reader
                .load_bf16(&ctx, &mut residency, "encoder.pre_encode.conv.3.bias")?
                .0,
            conv5_w: reader
                .load_bf16(&ctx, &mut residency, "encoder.pre_encode.conv.5.weight")?
                .0,
            conv5_b: reader
                .load_bf16(&ctx, &mut residency, "encoder.pre_encode.conv.5.bias")?
                .0,
            conv6_w: reader
                .load_bf16(&ctx, &mut residency, "encoder.pre_encode.conv.6.weight")?
                .0,
            conv6_b: reader
                .load_bf16(&ctx, &mut residency, "encoder.pre_encode.conv.6.bias")?
                .0,
            out_w: reader.load_weight_matrix(
                &ctx,
                &ops,
                &mut residency,
                "encoder.pre_encode.out.weight",
                Precision::Bf16,
            )?,
            out_b: reader
                .load_bf16(&ctx, &mut residency, "encoder.pre_encode.out.bias")?
                .0,
        };

        // FastConformer Encoder layers
        let mut encoder_layers = Vec::with_capacity(config.encoder_config.num_hidden_layers);
        for i in 0..config.encoder_config.num_hidden_layers {
            let p = format!("encoder.layers.{i}");
            let ff1 = load_enc_ffn(
                &reader,
                &ctx,
                &ops,
                &mut residency,
                &format!("{p}.feed_forward1"),
                precision,
            )?;
            let ff2 = load_enc_ffn(
                &reader,
                &ctx,
                &ops,
                &mut residency,
                &format!("{p}.feed_forward2"),
                precision,
            )?;
            let (dw_conv_folded_w, dw_conv_folded_b) = reader.load_folded_dw_conv1d(
                &ctx,
                &mut residency,
                &format!("{p}.conv.depthwise_conv"),
                &format!("{p}.conv.batch_norm"),
            )?;
            encoder_layers.push(EncoderLayerWeights {
                norm_ff1: reader
                    .load_bf16(
                        &ctx,
                        &mut residency,
                        &format!("{p}.norm_feed_forward1.weight"),
                    )?
                    .0,
                ff1,
                norm_self_att: reader
                    .load_bf16(&ctx, &mut residency, &format!("{p}.norm_self_att.weight"))?
                    .0,
                linear_qkv: reader.load_stacked_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &[
                        &format!("{p}.self_attn.linear_q.weight"),
                        &format!("{p}.self_attn.linear_k.weight"),
                        &format!("{p}.self_attn.linear_v.weight"),
                    ],
                    precision,
                )?,
                q_norm: reader
                    .load_bf16(
                        &ctx,
                        &mut residency,
                        &format!("{p}.self_attn.q_norm.weight"),
                    )?
                    .0,
                k_norm: reader
                    .load_bf16(
                        &ctx,
                        &mut residency,
                        &format!("{p}.self_attn.k_norm.weight"),
                    )?
                    .0,
                linear_out_w: reader.load_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &format!("{p}.self_attn.linear_out.weight"),
                    precision,
                )?,
                linear_out_b: reader
                    .load_bf16(
                        &ctx,
                        &mut residency,
                        &format!("{p}.self_attn.linear_out.bias"),
                    )?
                    .0,
                norm_conv: reader
                    .load_bf16(&ctx, &mut residency, &format!("{p}.norm_conv.weight"))?
                    .0,
                pw_conv1_w: reader.load_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &format!("{p}.conv.pointwise_conv1.weight"),
                    precision,
                )?,
                pw_conv1_b: reader
                    .load_bf16(
                        &ctx,
                        &mut residency,
                        &format!("{p}.conv.pointwise_conv1.bias"),
                    )?
                    .0,
                dw_conv_folded_w,
                dw_conv_folded_b,
                pw_conv2_w: reader.load_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &format!("{p}.conv.pointwise_conv2.weight"),
                    precision,
                )?,
                pw_conv2_b: reader
                    .load_bf16(
                        &ctx,
                        &mut residency,
                        &format!("{p}.conv.pointwise_conv2.bias"),
                    )?
                    .0,
                norm_ff2: reader
                    .load_bf16(
                        &ctx,
                        &mut residency,
                        &format!("{p}.norm_feed_forward2.weight"),
                    )?
                    .0,
                ff2,
            });
        }

        let encoder_final_norm = reader
            .load_bf16(&ctx, &mut residency, "encoder.final_norm.weight")?
            .0;
        let encoder_bridge = reader.load_weight_matrix(
            &ctx,
            &ops,
            &mut residency,
            "transf_decoder._decoder.encoder_bridge.weight",
            Precision::Bf16,
        )?;

        // Tied embedding table (BF16 for lookup, plus quantized/BF16 lm_head)
        let embed_name = "transf_decoder._decoder.embedding.token_embedding.weight";
        let (embed_table, _) = reader.load_bf16(&ctx, &mut residency, embed_name)?;
        let lm_head =
            reader.load_weight_matrix(&ctx, &ops, &mut residency, embed_name, precision)?;

        // Transformer Decoder layers
        let mut decoder_layers = Vec::with_capacity(config.decoder_config.num_hidden_layers);
        for i in 0..config.decoder_config.num_hidden_layers {
            let p = format!("transf_decoder._decoder.layers.{i}");
            decoder_layers.push(DecoderLayerWeights {
                self_norm: reader
                    .load_bf16(&ctx, &mut residency, &format!("{p}.self_norm.weight"))?
                    .0,
                self_qkv: reader.load_stacked_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &[
                        &format!("{p}.self_attention.q_proj.weight"),
                        &format!("{p}.self_attention.k_proj.weight"),
                        &format!("{p}.self_attention.v_proj.weight"),
                    ],
                    precision,
                )?,
                self_o: reader.load_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &format!("{p}.self_attention.o_proj.weight"),
                    precision,
                )?,
                self_q_norm: reader
                    .load_bf16(
                        &ctx,
                        &mut residency,
                        &format!("{p}.self_attention.q_norm.weight"),
                    )?
                    .0,
                self_k_norm: reader
                    .load_bf16(
                        &ctx,
                        &mut residency,
                        &format!("{p}.self_attention.k_norm.weight"),
                    )?
                    .0,
                cross_norm: reader
                    .load_bf16(&ctx, &mut residency, &format!("{p}.cross_norm.weight"))?
                    .0,
                cross_q: reader.load_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &format!("{p}.cross_attention.q_proj.weight"),
                    precision,
                )?,
                cross_k: reader.load_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &format!("{p}.cross_attention.k_proj.weight"),
                    precision,
                )?,
                cross_v: reader.load_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &format!("{p}.cross_attention.v_proj.weight"),
                    precision,
                )?,
                cross_o: reader.load_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &format!("{p}.cross_attention.o_proj.weight"),
                    precision,
                )?,
                cross_q_norm: reader
                    .load_bf16(
                        &ctx,
                        &mut residency,
                        &format!("{p}.cross_attention.q_norm.weight"),
                    )?
                    .0,
                cross_k_norm: reader
                    .load_bf16(
                        &ctx,
                        &mut residency,
                        &format!("{p}.cross_attention.k_norm.weight"),
                    )?
                    .0,
                ffn_norm: reader
                    .load_bf16(&ctx, &mut residency, &format!("{p}.ffn_norm.weight"))?
                    .0,
                ffn_gate_up: reader.load_stacked_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &[
                        &format!("{p}.ffn.gate_proj.weight"),
                        &format!("{p}.ffn.up_proj.weight"),
                    ],
                    precision,
                )?,
                ffn_down: reader.load_weight_matrix(
                    &ctx,
                    &ops,
                    &mut residency,
                    &format!("{p}.ffn.down_proj.weight"),
                    precision,
                )?,
            });
        }
        let decoder_final_norm = reader
            .load_bf16(
                &ctx,
                &mut residency,
                "transf_decoder._decoder.final_norm.weight",
            )?
            .0;

        // Alignment heads (always BF16 storage, computed in FP32)
        let ts_layer = config.alignment_head_config.word_timestamp_layer;
        let mut blocks =
            Vec::with_capacity(config.alignment_head_config.word_boundary_dilations.len());
        for (idx, &dilation) in config
            .alignment_head_config
            .word_boundary_dilations
            .iter()
            .enumerate()
        {
            let bp = format!("aux_ctc.boundary_head.blocks.{idx}");
            blocks.push(BoundaryBlockWeights {
                norm_w: reader
                    .load_bf16(&ctx, &mut residency, &format!("{bp}.norm.weight"))?
                    .0,
                norm_b: reader
                    .load_bf16(&ctx, &mut residency, &format!("{bp}.norm.bias"))?
                    .0,
                conv_w_t: reader.load_conv1d_transposed_bf16(
                    &ctx,
                    &mut residency,
                    &format!("{bp}.conv.weight"),
                )?,
                conv_b: reader
                    .load_bf16(&ctx, &mut residency, &format!("{bp}.conv.bias"))?
                    .0,
                pw_w: reader
                    .load_bf16(&ctx, &mut residency, &format!("{bp}.pw.weight"))?
                    .0,
                pw_b: reader
                    .load_bf16(&ctx, &mut residency, &format!("{bp}.pw.bias"))?
                    .0,
                dilation,
            });
        }
        let alignment = AlignmentHeadWeights {
            ctc_w: reader
                .load_bf16(
                    &ctx,
                    &mut residency,
                    &format!("aux_ctc.heads.{ts_layer}.net.1.weight"),
                )?
                .0,
            ctc_b: reader
                .load_bf16(
                    &ctx,
                    &mut residency,
                    &format!("aux_ctc.heads.{ts_layer}.net.1.bias"),
                )?
                .0,
            enc_proj_w: reader
                .load_bf16(
                    &ctx,
                    &mut residency,
                    "aux_ctc.boundary_head.enc_proj.weight",
                )?
                .0,
            enc_proj_b: reader
                .load_bf16(&ctx, &mut residency, "aux_ctc.boundary_head.enc_proj.bias")?
                .0,
            sub: reader
                .load_bf16(&ctx, &mut residency, "aux_ctc.boundary_head.sub")?
                .0,
            mel_proj_w_t: reader.load_conv1d_transposed_bf16(
                &ctx,
                &mut residency,
                "aux_ctc.boundary_head.mel_proj.weight",
            )?,
            mel_proj_b: reader
                .load_bf16(&ctx, &mut residency, "aux_ctc.boundary_head.mel_proj.bias")?
                .0,
            blocks,
            out_w: reader
                .load_bf16(&ctx, &mut residency, "aux_ctc.boundary_head.out.weight")?
                .0,
            out_b: reader
                .load_bf16(&ctx, &mut residency, "aux_ctc.boundary_head.out.bias")?
                .0,
        };

        // Pre-allocate static KV caches & scratch arena
        let n_dec = config.decoder_config.num_hidden_layers;
        let dec_kv_dim = config.decoder_config.num_key_value_heads * config.decoder_config.head_dim;
        let dec_cross_dim =
            config.decoder_config.num_attention_heads * config.decoder_config.head_dim;
        let d_enc = config.encoder_config.hidden_size;

        let mut self_k = Vec::with_capacity(n_dec);
        let mut self_v = Vec::with_capacity(n_dec);
        let mut cross_k = Vec::with_capacity(n_dec);
        let mut cross_v = Vec::with_capacity(n_dec);
        for _ in 0..n_dec {
            let sk = ctx.alloc_buffer(MAX_DEC_BATCH * MAX_DEC_TOKENS * dec_kv_dim * 2)?;
            let sv = ctx.alloc_buffer(MAX_DEC_BATCH * MAX_DEC_TOKENS * dec_kv_dim * 2)?;
            let ck = ctx.alloc_buffer(MAX_ENC_FRAMES * dec_cross_dim * 2)?;
            let cv = ctx.alloc_buffer(MAX_ENC_FRAMES * dec_cross_dim * 2)?;
            residency.add_buffer(&sk);
            residency.add_buffer(&sv);
            residency.add_buffer(&ck);
            residency.add_buffer(&cv);
            self_k.push(sk);
            self_v.push(sv);
            cross_k.push(ck);
            cross_v.push(cv);
        }

        let h_ctc = ctx.alloc_buffer(MAX_ENC_FRAMES * d_enc * 2)?;
        let h_wb = ctx.alloc_buffer(MAX_ENC_FRAMES * d_enc * 2)?;
        let mel_f32 = ctx.alloc_buffer(MAX_MEL_FRAMES * config.encoder_config.num_mel_bins * 4)?;
        let ctc_logits_f32 =
            ctx.alloc_buffer(MAX_ENC_FRAMES * config.alignment_head_config.vocab_size * 4)?;
        let boundary_logits_f32 = ctx.alloc_buffer(MAX_MEL_FRAMES * 2 * 4)?;
        let token_ids_u32 = ctx.alloc_buffer(MAX_DEC_BATCH * 64 * 4)?;
        let pos_offset_u32 = ctx.alloc_buffer(16)?;
        let argmax_vals = ctx.alloc_buffer(MAX_DEC_BATCH * 64 * 4)?;
        let argmax_idxs = ctx.alloc_buffer(MAX_DEC_BATCH * 64 * 4)?;
        let argmax_out = ctx.alloc_buffer(16)?;
        let logits_f32 = ctx.alloc_buffer(MAX_DEC_BATCH * config.decoder_config.vocab_size * 4)?;

        for b in [
            &h_ctc,
            &h_wb,
            &mel_f32,
            &ctc_logits_f32,
            &boundary_logits_f32,
            &token_ids_u32,
            &pos_offset_u32,
            &argmax_vals,
            &argmax_idxs,
            &argmax_out,
            &logits_f32,
        ] {
            residency.add_buffer(b);
        }

        let arena = ScratchArena::new(&ctx, scratch_arena_bytes(&config))?;
        residency.add_buffer(arena.buffer());
        residency.commit();
        ctx.attach_residency_set(&mut residency);

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let decode_graph = DecodeStepGraph::new(ctx.shared_context());
        Ok(Self {
            ctx,
            ops,
            residency,
            arena,
            config,
            precision,
            load_ms,
            subsampler,
            encoder_layers,
            encoder_final_norm,
            encoder_bridge,
            embed_table,
            lm_head,
            decoder_layers,
            decoder_final_norm,
            alignment,
            caches: StaticCaches {
                self_k,
                self_v,
                cross_k,
                cross_v,
                h_ctc,
                h_wb,
                mel_f32,
                ctc_logits_f32,
                boundary_logits_f32,
                token_ids_u32,
                pos_offset_u32,
                argmax_vals,
                argmax_idxs,
                argmax_out,
                logits_f32,
                valid_enc_frames: 0,
            },
            decode_graph,
        })
    }

    /// Zero-update CUDA decode graph capture/replay telemetry counters.
    #[must_use]
    pub const fn decode_graph_stats(&self) -> DecodeStepGraphStats {
        self.decode_graph.stats()
    }

    /// Enables or disables zero-update CUDA decode graph capture/replay.
    pub fn set_decode_graph_enabled(&mut self, enabled: bool) {
        self.decode_graph.set_enabled(enabled);
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Active weight precision.
    #[must_use]
    pub const fn precision(&self) -> Precision {
        self.precision
    }

    /// GPU device name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.ctx.device_name()
    }

    /// Embedded AOT `.metallib` size in KiB.
    #[must_use]
    pub fn aot_metallib_kb(&self) -> usize {
        self.ctx.aot_metallib_kb()
    }

    /// Resident GPU memory in MiB (weights + static KV caches + scratch arena).
    #[must_use]
    pub fn residency_mib(&self) -> u64 {
        self.residency.total_mib()
    }

    /// Resident GPU memory in bytes (weights + static KV caches + scratch arena).
    #[must_use]
    pub const fn residency_bytes(&self) -> u64 {
        self.residency.total_bytes()
    }

    /// Underlying shared [`DeviceContext`].
    #[must_use]
    pub fn shared_ctx(&self) -> Arc<DeviceContext> {
        self.ctx.shared_context()
    }

    /// Initial model cold load time in milliseconds.
    #[must_use]
    pub const fn load_ms(&self) -> f64 {
        self.load_ms
    }

    /// Runs the FastConformer Encoder once for `mel`, populates the static Cross-Attention KV
    /// caches for all decoder layers, and optionally computes FP32 CTC + word-boundary logits in
    /// the exact same GPU pass.
    ///
    /// # Errors
    /// Returns [`EngineError`] if `mel` exceeds chunk capacity or GPU execution fails.
    pub fn encode_chunk(
        &mut self,
        mel: &MelSpectrogram,
        with_alignment: bool,
    ) -> Result<EncodedChunk, EngineError> {
        let t0 = Instant::now();
        if mel.total_frames > MAX_MEL_FRAMES {
            return Err(EngineError::Metal(MetalError::Shape(format!(
                "mel chunk has {} frames > max {MAX_MEL_FRAMES}",
                mel.total_frames
            ))));
        }

        let enc_cfg = &self.config.encoder_config;
        let dec_cfg = &self.config.decoder_config;
        let d_enc = enc_cfg.hidden_size;
        let d_ff = enc_cfg.intermediate_size;
        let d_dec = dec_cfg.hidden_size;
        let c_sub = enc_cfg.subsampling_conv_channels;
        let n_heads_enc = enc_cfg.num_attention_heads;
        let head_dim_enc = enc_cfg.head_dim();
        let eps = enc_cfg.rms_norm_eps;
        let rope_theta = enc_cfg.rope_parameters.rope_theta;
        let ffn_scale = enc_cfg.feed_forward_residual_scale;

        // Upload FP32 Mel spectrogram
        self.caches.mel_f32.write_slice(0, &mel.data)?;

        self.arena.reset();

        // 1. Subsampler (3 stride-2 stages)
        let sub_len = |x: usize| (x + 2 - 3) / 2 + 1;
        let (t0_len, f0_len, v0_len) = (mel.total_frames, mel.num_mel_bins, mel.valid_frames);
        let (t1, f1, v1) = (sub_len(t0_len), sub_len(f0_len), sub_len(v0_len));
        let (t2, f2, v2) = (sub_len(t1), sub_len(f1), sub_len(v1));
        let (t3, f3, v3) = (sub_len(t2), sub_len(f2), sub_len(v2));
        if t3 > MAX_ENC_FRAMES {
            return Err(EngineError::Metal(MetalError::Shape(format!(
                "subsampled frames {t3} > max {MAX_ENC_FRAMES}"
            ))));
        }

        let mel_bf16_off = self.arena.alloc(t0_len * f0_len * 2)?;
        let s1_off = self.arena.alloc(c_sub * t1 * f1 * 2)?;
        let s2_a_off = self.arena.alloc(c_sub * t2 * f2 * 2)?;
        let s2_b_off = self.arena.alloc(c_sub * t2 * f2 * 2)?;
        let s3_a_off = self.arena.alloc(c_sub * t3 * f3 * 2)?;
        let s3_b_off = self.arena.alloc(c_sub * t3 * f3 * 2)?;
        let flat_off = self.arena.alloc(t3 * c_sub * f3 * 2)?;

        // Encoder hidden state ping-pong + reusable work buffers
        let h_a_off = self.arena.alloc(t3 * d_enc * 2)?;
        let h_b_off = self.arena.alloc(t3 * d_enc * 2)?;
        let norm_off = self.arena.alloc(t3 * d_enc * 2)?;
        let gate_up_off = self.arena.alloc(t3 * 2 * d_ff * 2)?;
        let gate_off = self.arena.alloc(t3 * d_ff * 2)?;
        let qkv_off = self.arena.alloc(t3 * 3 * d_enc * 2)?;
        let q_off = self.arena.alloc(t3 * d_enc * 2)?;
        let k_off = self.arena.alloc(t3 * d_enc * 2)?;
        let v_off = self.arena.alloc(t3 * d_enc * 2)?;
        let attn_off = self.arena.alloc(t3 * d_enc * 2)?;
        let pw1_off = self.arena.alloc(t3 * 2 * d_enc * 2)?;
        let enc_dec_off = self.arena.alloc(t3 * d_dec * 2)?;

        // Optional FP32 alignment head arena slots
        let wb_offs = if with_alignment {
            let c_align = self.config.alignment_head_config.hidden_size;
            Some((
                self.arena.alloc(t3 * c_align * 4)?,
                self.arena.alloc(t0_len * c_align * 4)?,
                self.arena.alloc(t0_len * c_align * 4)?,
                self.arena.alloc(t0_len * c_align * 4)?,
                self.arena.alloc(t0_len * c_align * 4)?,
            ))
        } else {
            None
        };

        let abuf = self.arena.buffer();
        let batch = self.ctx.begin_unretained_batch()?;

        self.ops.f32_to_bf16(
            &batch,
            &self.caches.mel_f32,
            abuf,
            mel_bf16_off,
            t0_len * f0_len,
        )?;

        self.ops.subsampler_conv0(
            &batch,
            abuf,
            mel_bf16_off,
            &self.subsampler.conv0_w,
            &self.subsampler.conv0_b,
            abuf,
            s1_off,
            t0_len,
            f0_len,
            c_sub,
            t1,
            f1,
            v1,
        )?;
        self.ops.subsampler_dw_conv2d(
            &batch,
            abuf,
            s1_off,
            &self.subsampler.conv2_w,
            &self.subsampler.conv2_b,
            abuf,
            s2_a_off,
            c_sub,
            t1,
            f1,
            t2,
            f2,
            v2,
        )?;
        self.ops.subsampler_pw_conv2d_silu(
            &batch,
            abuf,
            s2_a_off,
            &self.subsampler.conv3_w,
            &self.subsampler.conv3_b,
            abuf,
            s2_b_off,
            c_sub,
            t2,
            f2,
            v2,
        )?;
        self.ops.subsampler_dw_conv2d(
            &batch,
            abuf,
            s2_b_off,
            &self.subsampler.conv5_w,
            &self.subsampler.conv5_b,
            abuf,
            s3_a_off,
            c_sub,
            t2,
            f2,
            t3,
            f3,
            v3,
        )?;
        self.ops.subsampler_pw_conv2d_silu(
            &batch,
            abuf,
            s3_a_off,
            &self.subsampler.conv6_w,
            &self.subsampler.conv6_b,
            abuf,
            s3_b_off,
            c_sub,
            t3,
            f3,
            v3,
        )?;
        self.ops
            .subsampler_flatten(&batch, abuf, s3_b_off, abuf, flat_off, c_sub, t3, f3)?;
        self.ops.linear(
            &batch,
            abuf,
            flat_off,
            &self.subsampler.out_w,
            Some(&self.subsampler.out_b),
            abuf,
            h_a_off,
            t3,
        )?;

        // 2. 24 FastConformer Blocks (fused gate+up, fused QKV, fused add+RMSNorm)
        let ts_layer = self.config.alignment_head_config.word_timestamp_layer;
        let wb_layer = self.config.alignment_head_config.word_boundary_layer;
        let mut cur_h = h_a_off;
        let mut alt_h = h_b_off;

        if let Some(first_layer) = self.encoder_layers.first() {
            self.ops.rmsnorm(
                &batch,
                abuf,
                cur_h,
                &first_layer.norm_ff1,
                abuf,
                norm_off,
                t3,
                d_enc,
                eps,
            )?;
        } else {
            self.ops.rmsnorm(
                &batch,
                abuf,
                cur_h,
                &self.encoder_final_norm,
                abuf,
                norm_off,
                t3,
                d_enc,
                eps,
            )?;
        }

        let n_enc = self.encoder_layers.len();
        for (layer_idx, layer) in self.encoder_layers.iter().enumerate() {
            // 2a. FFN1 (0.5 residual) -> fused add + norm_self_att
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.ff1.gate_up_w,
                Some(&layer.ff1.gate_up_b),
                abuf,
                gate_up_off,
                t3,
            )?;
            self.ops
                .swiglu_split(&batch, abuf, gate_up_off, abuf, gate_off, t3, d_ff)?;
            self.ops.linear(
                &batch,
                abuf,
                gate_off,
                &layer.ff1.down_w,
                Some(&layer.ff1.down_b),
                abuf,
                attn_off,
                t3,
            )?;
            self.ops.add_rmsnorm(
                &batch,
                abuf,
                cur_h,
                abuf,
                attn_off,
                &layer.norm_self_att,
                abuf,
                alt_h,
                abuf,
                norm_off,
                ffn_scale,
                t3,
                d_enc,
                eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            // 2b. Self-Attention (fused QKV + QK-Norm + RoPE + NAX/FA2 FlashAttention) -> fused add
            // + norm_conv
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.linear_qkv,
                None,
                abuf,
                qkv_off,
                t3,
            )?;
            self.ops.enc_qkv_split_norm_rope(
                &batch,
                abuf,
                qkv_off,
                &layer.q_norm,
                &layer.k_norm,
                abuf,
                q_off,
                abuf,
                k_off,
                abuf,
                v_off,
                t3,
                n_heads_enc,
                head_dim_enc,
                rope_theta,
                eps,
            )?;
            self.ops.encoder_flash_attn(
                &batch,
                abuf,
                q_off,
                abuf,
                k_off,
                abuf,
                v_off,
                abuf,
                attn_off,
                t3,
                v3,
                n_heads_enc,
                head_dim_enc,
            )?;
            self.ops.linear(
                &batch,
                abuf,
                attn_off,
                &layer.linear_out_w,
                Some(&layer.linear_out_b),
                abuf,
                q_off,
                t3,
            )?;
            self.ops.add_rmsnorm(
                &batch,
                abuf,
                cur_h,
                abuf,
                q_off,
                &layer.norm_conv,
                abuf,
                alt_h,
                abuf,
                norm_off,
                1.0,
                t3,
                d_enc,
                eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            // 2c. Conformer Convolution Module -> fused add + norm_ff2
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.pw_conv1_w,
                Some(&layer.pw_conv1_b),
                abuf,
                pw1_off,
                t3,
            )?;
            self.ops
                .conformer_glu_mask(&batch, abuf, pw1_off, abuf, q_off, t3, d_enc, v3)?;
            self.ops.conformer_dw_conv1d_silu(
                &batch,
                abuf,
                q_off,
                &layer.dw_conv_folded_w,
                &layer.dw_conv_folded_b,
                abuf,
                k_off,
                t3,
                d_enc,
                enc_cfg.conv_kernel_size,
            )?;
            self.ops.linear(
                &batch,
                abuf,
                k_off,
                &layer.pw_conv2_w,
                Some(&layer.pw_conv2_b),
                abuf,
                attn_off,
                t3,
            )?;
            self.ops.add_rmsnorm(
                &batch,
                abuf,
                cur_h,
                abuf,
                attn_off,
                &layer.norm_ff2,
                abuf,
                alt_h,
                abuf,
                norm_off,
                1.0,
                t3,
                d_enc,
                eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            // 2d. FFN2 (0.5 residual) -> fused add + next layer's norm_ff1 (or encoder_final_norm)
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.ff2.gate_up_w,
                Some(&layer.ff2.gate_up_b),
                abuf,
                gate_up_off,
                t3,
            )?;
            self.ops
                .swiglu_split(&batch, abuf, gate_up_off, abuf, gate_off, t3, d_ff)?;
            self.ops.linear(
                &batch,
                abuf,
                gate_off,
                &layer.ff2.down_w,
                Some(&layer.ff2.down_b),
                abuf,
                attn_off,
                t3,
            )?;
            let next_norm = if layer_idx + 1 < n_enc {
                &self.encoder_layers[layer_idx + 1].norm_ff1
            } else {
                &self.encoder_final_norm
            };
            self.ops.add_rmsnorm(
                &batch, abuf, cur_h, abuf, attn_off, next_norm, abuf, alt_h, abuf, norm_off,
                ffn_scale, t3, d_enc, eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            // Capture intermediate states for CTC & Word Boundary alignment heads
            if with_alignment && layer_idx == ts_layer {
                self.ops.add_scaled(
                    &batch,
                    abuf,
                    cur_h,
                    abuf,
                    cur_h,
                    &self.caches.h_ctc,
                    0,
                    0.0,
                    t3 * d_enc,
                )?;
            }
            if with_alignment && layer_idx == wb_layer {
                self.ops.add_scaled(
                    &batch,
                    abuf,
                    cur_h,
                    abuf,
                    cur_h,
                    &self.caches.h_wb,
                    0,
                    0.0,
                    t3 * d_enc,
                )?;
            }
        }

        // 3. Bridge (norm_off already holds encoder_final_norm(cur_h)!) -> Cross-Attention KV
        //    caches
        self.ops.linear(
            &batch,
            abuf,
            norm_off,
            &self.encoder_bridge,
            None,
            abuf,
            enc_dec_off,
            t3,
        )?;

        for (l, dlayer) in self.decoder_layers.iter().enumerate() {
            self.ops.linear(
                &batch,
                abuf,
                enc_dec_off,
                &dlayer.cross_k,
                None,
                &self.caches.cross_k[l],
                0,
                t3,
            )?;
            self.ops.qk_norm_only(
                &batch,
                &self.caches.cross_k[l],
                0,
                &dlayer.cross_k_norm,
                t3,
                dec_cfg.num_attention_heads,
                dec_cfg.head_dim,
                dec_cfg.rms_norm_eps,
            )?;
            self.ops.linear(
                &batch,
                abuf,
                enc_dec_off,
                &dlayer.cross_v,
                None,
                &self.caches.cross_v[l],
                0,
                t3,
            )?;
        }

        // 4. Optional FP32 Alignment Heads (NAX/TC CTC + Pre-projected Dilated Boundary Head)
        if let Some((wb_enc_proj_off, wb_a_off, wb_b_off, wb_norm_off, wb_conv_off)) = wb_offs {
            let c_align = self.config.alignment_head_config.hidden_size;
            let ctc_vocab = self.config.alignment_head_config.vocab_size;
            self.ops.ctc_head(
                &batch,
                &self.caches.h_ctc,
                0,
                &self.alignment.ctc_w,
                &self.alignment.ctc_b,
                &self.caches.ctc_logits_f32,
                v3,
                d_enc,
                ctc_vocab,
            )?;

            self.ops.boundary_enc_proj(
                &batch,
                &self.caches.h_wb,
                0,
                &self.alignment.enc_proj_w,
                &self.alignment.enc_proj_b,
                abuf,
                wb_enc_proj_off,
                t3,
                d_enc,
                c_align,
            )?;
            self.ops.boundary_projector_preproj(
                &batch,
                abuf,
                wb_enc_proj_off,
                &self.alignment.sub,
                &self.caches.mel_f32,
                &self.alignment.mel_proj_w_t,
                &self.alignment.mel_proj_b,
                abuf,
                wb_a_off,
                t0_len,
                t3,
                enc_cfg.num_mel_bins,
                c_align,
                enc_cfg.subsampling_factor,
            )?;

            let mut cur_wb = wb_a_off;
            let mut nxt_wb = wb_b_off;
            for blk in &self.alignment.blocks {
                self.ops.masked_groupnorm1(
                    &batch,
                    abuf,
                    cur_wb,
                    &blk.norm_w,
                    &blk.norm_b,
                    abuf,
                    wb_norm_off,
                    t0_len,
                    v0_len,
                    c_align,
                )?;
                self.ops.boundary_dilated_conv_gelu_v4(
                    &batch,
                    abuf,
                    wb_norm_off,
                    &blk.conv_w_t,
                    &blk.conv_b,
                    abuf,
                    wb_conv_off,
                    t0_len,
                    c_align,
                    blk.dilation,
                )?;
                self.ops.boundary_pw_conv(
                    &batch,
                    abuf,
                    wb_conv_off,
                    &blk.pw_w,
                    &blk.pw_b,
                    abuf,
                    cur_wb,
                    abuf,
                    nxt_wb,
                    t0_len,
                    v0_len,
                    c_align,
                    c_align,
                    true,
                    false,
                )?;
                std::mem::swap(&mut cur_wb, &mut nxt_wb);
            }
            self.ops.boundary_pw_conv(
                &batch,
                abuf,
                cur_wb,
                &self.alignment.out_w,
                &self.alignment.out_b,
                abuf,
                cur_wb,
                &self.caches.boundary_logits_f32,
                0,
                t0_len,
                v0_len,
                c_align,
                2,
                false,
                true,
            )?;
        }

        batch.commit_and_wait()?;
        self.caches.valid_enc_frames = v3;

        let (ctc_logits, boundary_logits) = if with_alignment {
            let ctc = self
                .caches
                .ctc_logits_f32
                .read_vec::<f32>(0, v3 * self.config.alignment_head_config.vocab_size)?;
            let wb = self
                .caches
                .boundary_logits_f32
                .read_vec::<f32>(0, v0_len * 2)?;
            (Some(ctc), Some(wb))
        } else {
            (None, None)
        };

        let encoder_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(EncodedChunk {
            valid_enc_frames: v3,
            valid_mel_frames: v0_len,
            ctc_logits,
            boundary_logits,
            encoder_ms,
        })
    }

    /// Runs the 4-layer GQA Transformer Decoder against the already-encoded chunk's Cross-Attention
    /// KV caches. Can be called multiple times (e.g. `verbatim` then `clean`) with zero
    /// re-encoding!
    ///
    /// # Errors
    /// Returns [`EngineError`] on GPU dispatch or buffer failure.
    pub fn decode_cached(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        mut on_token: Option<&mut dyn FnMut(u32) -> bool>,
    ) -> Result<DecodedSequence, EngineError> {
        let t0 = Instant::now();
        let valid_enc = self.caches.valid_enc_frames;
        let max_steps = max_new_tokens.min(MAX_DEC_TOKENS.saturating_sub(prompt_ids.len()));
        if prompt_ids.is_empty() || max_steps == 0 {
            return Ok(DecodedSequence {
                token_ids: Vec::new(),
                decoder_ms: 0.0,
            });
        }

        let eos = self.config.eos_token_id;
        let mut generated = Vec::with_capacity(max_steps.min(256));

        // 1. Prefill prompt tokens in one CommandBuffer -> first predicted token
        let mut next_tok = self.decoder_step_batched(
            prompt_ids,
            1,
            prompt_ids.len(),
            0,
            0,
            valid_enc,
            temperature,
        )?[0];

        for pos in (prompt_ids.len()..).take(max_steps) {
            if next_tok == eos {
                break;
            }
            generated.push(next_tok);
            if let Some(ref mut cb) = on_token
                && !cb(next_tok)
            {
                break;
            }
            if pos + 1 >= MAX_DEC_TOKENS {
                break;
            }
            next_tok =
                self.decoder_step_batched(&[next_tok], 1, 1, pos, 0, valid_enc, temperature)?[0];
        }

        let decoder_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(DecodedSequence {
            token_ids: generated,
            decoder_ms,
        })
    }

    /// Runs a single teacher-forcing decoder pass over `input_ids` against the already-encoded
    /// chunk's Cross-Attention KV caches and returns `(final_norm_hidden_f32 [S, D],
    /// base_logits_f32 [S, V])` for every token position `0..S`.
    ///
    /// # Errors
    /// Returns [`EngineError`] if `input_ids` is empty/too long or GPU dispatch fails.
    #[allow(clippy::too_many_lines)]
    pub fn extract_decoder_teacher_forcing_states(
        &mut self,
        input_ids: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > MAX_DEC_TOKENS {
            return Err(EngineError::Config(format!(
                "teacher-forcing input length must be in 1..={MAX_DEC_TOKENS}, got {seq_len}"
            )));
        }
        let valid_enc = self.caches.valid_enc_frames;
        let dec_cfg = &self.config.decoder_config;
        let d_dec = dec_cfg.hidden_size;
        let d_ff = dec_cfg.intermediate_size;
        let n_q = dec_cfg.num_attention_heads;
        let n_kv = dec_cfg.num_key_value_heads;
        let head_dim = dec_cfg.head_dim;
        let kv_dim = n_kv * head_dim;
        let qkv_dim = n_q * head_dim + 2 * kv_dim;
        let vocab = dec_cfg.vocab_size;
        let eps = dec_cfg.rms_norm_eps;
        let rope_theta = dec_cfg.rope_parameters.rope_theta;

        self.caches.token_ids_u32.write_slice(0, input_ids)?;

        self.arena.reset();
        let h_a_off = self.arena.alloc(seq_len * d_dec * 2)?;
        let h_b_off = self.arena.alloc(seq_len * d_dec * 2)?;
        let norm_off = self.arena.alloc(seq_len * d_dec * 2)?;
        let qkv_off = self.arena.alloc(seq_len * qkv_dim * 2)?;
        let q_off = self.arena.alloc(seq_len * d_dec * 2)?;
        let attn_off = self.arena.alloc(seq_len * d_dec * 2)?;
        let gate_up_off = self.arena.alloc(seq_len * 2 * d_ff * 2)?;
        let gate_off = self.arena.alloc(seq_len * d_ff * 2)?;
        let logits_off = self.arena.alloc(seq_len * vocab * 2)?;
        let abuf = self.arena.buffer();

        let batch = self.ctx.begin_unretained_batch()?;
        self.ops.embed_lookup(
            &batch,
            &self.caches.token_ids_u32,
            &self.embed_table,
            abuf,
            h_a_off,
            seq_len,
            d_dec,
        )?;

        let mut cur_h = h_a_off;
        let mut alt_h = h_b_off;
        let n_dec = self.decoder_layers.len();

        if let Some(first_layer) = self.decoder_layers.first() {
            self.ops.rmsnorm(
                &batch,
                abuf,
                cur_h,
                &first_layer.self_norm,
                abuf,
                norm_off,
                seq_len,
                d_dec,
                eps,
            )?;
        }

        for (l, layer) in self.decoder_layers.iter().enumerate() {
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.self_qkv,
                None,
                abuf,
                qkv_off,
                seq_len,
            )?;
            self.ops.dec_qkv_split_norm_rope_kv(
                &batch,
                abuf,
                qkv_off,
                &layer.self_q_norm,
                &layer.self_k_norm,
                abuf,
                q_off,
                &self.caches.self_k[l],
                &self.caches.self_v[l],
                1,
                seq_len,
                n_q,
                n_kv,
                head_dim,
                0,
                MAX_DEC_TOKENS,
                0,
                rope_theta,
                eps,
            )?;
            self.ops.decoder_causal_gqa_batched(
                &batch,
                abuf,
                q_off,
                &self.caches.self_k[l],
                &self.caches.self_v[l],
                abuf,
                attn_off,
                1,
                seq_len,
                0,
                MAX_DEC_TOKENS,
                0,
                n_q,
                n_kv,
                head_dim,
            )?;
            self.ops.linear(
                &batch,
                abuf,
                attn_off,
                &layer.self_o,
                None,
                abuf,
                q_off,
                seq_len,
            )?;
            self.ops.add_rmsnorm(
                &batch,
                abuf,
                cur_h,
                abuf,
                q_off,
                &layer.cross_norm,
                abuf,
                alt_h,
                abuf,
                norm_off,
                1.0,
                seq_len,
                d_dec,
                eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.cross_q,
                None,
                abuf,
                q_off,
                seq_len,
            )?;
            self.ops.qk_norm_only(
                &batch,
                abuf,
                q_off,
                &layer.cross_q_norm,
                seq_len,
                n_q,
                head_dim,
                eps,
            )?;
            self.ops.decoder_cross_attn(
                &batch,
                abuf,
                q_off,
                &self.caches.cross_k[l],
                &self.caches.cross_v[l],
                abuf,
                attn_off,
                seq_len,
                valid_enc,
                n_q,
                head_dim,
            )?;
            self.ops.linear(
                &batch,
                abuf,
                attn_off,
                &layer.cross_o,
                None,
                abuf,
                q_off,
                seq_len,
            )?;
            self.ops.add_rmsnorm(
                &batch,
                abuf,
                cur_h,
                abuf,
                q_off,
                &layer.ffn_norm,
                abuf,
                alt_h,
                abuf,
                norm_off,
                1.0,
                seq_len,
                d_dec,
                eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.ffn_gate_up,
                None,
                abuf,
                gate_up_off,
                seq_len,
            )?;
            self.ops
                .swiglu_split(&batch, abuf, gate_up_off, abuf, gate_off, seq_len, d_ff)?;
            self.ops.linear(
                &batch,
                abuf,
                gate_off,
                &layer.ffn_down,
                None,
                abuf,
                attn_off,
                seq_len,
            )?;
            let next_norm = if l + 1 < n_dec {
                &self.decoder_layers[l + 1].self_norm
            } else {
                &self.decoder_final_norm
            };
            self.ops.add_rmsnorm(
                &batch, abuf, cur_h, abuf, attn_off, next_norm, abuf, alt_h, abuf, norm_off, 1.0,
                seq_len, d_dec, eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);
        }

        self.ops.linear(
            &batch,
            abuf,
            norm_off,
            &self.lm_head,
            None,
            abuf,
            logits_off,
            seq_len,
        )?;
        batch.commit_and_wait()?;

        let hidden_u16 = abuf.read_vec::<u16>(norm_off, seq_len * d_dec)?;
        let logits_u16 = abuf.read_vec::<u16>(logits_off, seq_len * vocab)?;
        let hidden_f32: Vec<f32> = hidden_u16
            .into_iter()
            .map(|bits| half::bf16::from_bits(bits).to_f32())
            .collect();
        let logits_f32: Vec<f32> = logits_u16
            .into_iter()
            .map(|bits| half::bf16::from_bits(bits).to_f32())
            .collect();
        Ok((hidden_f32, logits_f32))
    }

    /// Loads a BLAKE3-verified LM-Head LoRA adapter and fuses `scale * (B @ A)` directly into the
    /// GPU `lm_head` matrix (`0.00 ms` runtime overhead, leaving `embed_table` untouched).
    ///
    /// # Errors
    /// Returns [`EngineError`] on invalid adapter files, checksum mismatch, or shape mismatch.
    #[allow(clippy::cast_precision_loss)]
    pub fn apply_lm_head_lora(&mut self, adapter_dir: &Path) -> Result<AsrLoraInfo, EngineError> {
        let (info, a, b) = load_asr_lora_adapter(adapter_dir)?;
        let d = self.config.decoder_config.hidden_size;
        let v = self.config.decoder_config.vocab_size;
        if info.hidden_size != d || info.vocab_size != v {
            return Err(EngineError::Config(format!(
                "ASR LoRA dims ({}, {}) do not match loaded model ({d}, {v})",
                info.hidden_size, info.vocab_size
            )));
        }

        // Read existing BF16 base weights (from `lm_head` when BF16, or untied `embed_table` when
        // quantized) so fusion works seamlessly for both BF16 and Q4/Q8 models.
        let mut base_u16 = match &self.lm_head {
            WeightMatrix::Bf16 { weights, .. } => weights.read_vec::<u16>(0, v * d)?,
            WeightMatrix::Q8 { .. } | WeightMatrix::Q4 { .. } => {
                self.embed_table.read_vec::<u16>(0, v * d)?
            }
        };

        let r = info.rank;
        let scale = info.alpha / (r as f32);
        for row in 0..v {
            let b_row = &b[row * r..(row + 1) * r];
            let w_row = &mut base_u16[row * d..(row + 1) * d];
            for col in 0..d {
                let mut delta = 0.0_f32;
                for k in 0..r {
                    delta += b_row[k] * a[k * d + col];
                }
                if delta != 0.0 {
                    let cur = half::bf16::from_bits(w_row[col]).to_f32();
                    w_row[col] = half::bf16::from_f32(cur + scale * delta).to_bits();
                }
            }
        }

        match &mut self.lm_head {
            WeightMatrix::Bf16 { weights, .. } => {
                weights.write_slice(0, &base_u16)?;
            }
            WeightMatrix::Q8 { .. } | WeightMatrix::Q4 { .. } => {
                let mut buf = self.ctx.alloc_buffer(v * d * 2)?;
                buf.write_slice(0, &base_u16)?;
                self.residency.add_buffer(&buf);
                self.lm_head = WeightMatrix::Bf16 {
                    weights: buf,
                    out_dim: v,
                    in_dim: d,
                };
            }
        }
        Ok(info)
    }

    /// Runs two decoder tracks (`prompt_a` and `prompt_b`, e.g. `verbatim` + `clean`) in lockstep
    /// `B = 2` against the shared static Cross-Attention KV caches, reading all decoder layer and
    /// tied `lm_head` weights ONCE per step. When one track emits `eos`, seamlessly finishes the
    /// remaining active track at `B = 1` in its own self-KV slot.
    ///
    /// # Errors
    /// Returns [`EngineError`] on GPU dispatch or buffer failure.
    pub fn decode_cached_dual(
        &mut self,
        prompt_a: &[u32],
        prompt_b: &[u32],
        max_new_tokens: usize,
        temperature: f32,
    ) -> Result<(DecodedSequence, DecodedSequence), EngineError> {
        if prompt_a.is_empty() || prompt_b.is_empty() || prompt_a.len() != prompt_b.len() {
            let a = self.decode_cached(prompt_a, max_new_tokens, temperature, None)?;
            let b = self.decode_cached(prompt_b, max_new_tokens, temperature, None)?;
            return Ok((a, b));
        }

        let t0 = Instant::now();
        let valid_enc = self.caches.valid_enc_frames;
        let prompt_len = prompt_a.len();
        let max_steps = max_new_tokens.min(MAX_DEC_TOKENS.saturating_sub(prompt_len));
        if max_steps == 0 {
            return Ok((
                DecodedSequence {
                    token_ids: Vec::new(),
                    decoder_ms: 0.0,
                },
                DecodedSequence {
                    token_ids: Vec::new(),
                    decoder_ms: 0.0,
                },
            ));
        }

        let eos = self.config.eos_token_id;
        let mut gen_a = Vec::with_capacity(max_steps.min(256));
        let mut gen_b = Vec::with_capacity(max_steps.min(256));

        // 1. Lockstep B=2 prefill of both prompts
        let mut stacked_prompt = Vec::with_capacity(prompt_len * 2);
        stacked_prompt.extend_from_slice(prompt_a);
        stacked_prompt.extend_from_slice(prompt_b);
        let first = self.decoder_step_batched(
            &stacked_prompt,
            2,
            prompt_len,
            0,
            0,
            valid_enc,
            temperature,
        )?;
        let mut tok_a = first[0];
        let mut tok_b = first[1];
        let mut done_a = false;
        let mut done_b = false;

        for pos in (prompt_len..).take(max_steps) {
            if !done_a {
                if tok_a == eos {
                    done_a = true;
                } else {
                    gen_a.push(tok_a);
                }
            }
            if !done_b {
                if tok_b == eos {
                    done_b = true;
                } else {
                    gen_b.push(tok_b);
                }
            }
            if (done_a && done_b) || pos + 1 >= MAX_DEC_TOKENS {
                break;
            }

            if !done_a && !done_b {
                let next = self.decoder_step_batched(
                    &[tok_a, tok_b],
                    2,
                    1,
                    pos,
                    0,
                    valid_enc,
                    temperature,
                )?;
                tok_a = next[0];
                tok_b = next[1];
            } else if !done_a {
                tok_a =
                    self.decoder_step_batched(&[tok_a], 1, 1, pos, 0, valid_enc, temperature)?[0];
            } else {
                tok_b =
                    self.decoder_step_batched(&[tok_b], 1, 1, pos, 1, valid_enc, temperature)?[0];
            }
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((
            DecodedSequence {
                token_ids: gen_a,
                decoder_ms: total_ms * 0.5,
            },
            DecodedSequence {
                token_ids: gen_b,
                decoder_ms: total_ms * 0.5,
            },
        ))
    }

    /// Runs one single-CommandBuffer decoder forward pass for `batch_size * seq_len` tokens
    /// starting at `pos_offset` (writing self-KV into slots `[batch_slot_offset .. +batch_size)`),
    /// returning `batch_size` sampled or greedy next token IDs.
    #[allow(clippy::too_many_arguments)]
    fn decoder_step_batched(
        &mut self,
        input_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        pos_offset: usize,
        batch_slot_offset: usize,
        valid_enc: usize,
        temperature: f32,
    ) -> Result<Vec<u32>, EngineError> {
        let dec_cfg = &self.config.decoder_config;
        let vocab = dec_cfg.vocab_size;

        self.caches.token_ids_u32.write_slice(0, input_ids)?;
        if seq_len == 1 {
            self.caches
                .pos_offset_u32
                .write_slice(0, &[pos_offset as u32])?;
        }

        let greedy = temperature <= 1e-4;
        if seq_len == 1 {
            let graph_key = decode_graph_key(&[
                batch_size as u64,
                batch_slot_offset as u64,
                valid_enc as u64,
                u64::from(greedy),
            ]);
            let mut graph = std::mem::replace(
                &mut self.decode_graph,
                DecodeStepGraph::new(self.ctx.shared_context()),
            );
            let res = graph.run_or_capture_sync(graph_key, || {
                self.encode_decoder_step_batched(
                    batch_size,
                    1,
                    pos_offset,
                    batch_slot_offset,
                    valid_enc,
                    greedy,
                )
            });
            self.decode_graph = graph;
            res?;
        } else {
            self.encode_decoder_step_batched(
                batch_size,
                seq_len,
                pos_offset,
                batch_slot_offset,
                valid_enc,
                greedy,
            )?;
        }

        if greedy {
            let ids = self.caches.argmax_out.read_vec::<u32>(0, batch_size)?;
            Ok(ids)
        } else {
            let logits = self
                .caches
                .logits_f32
                .read_vec::<f32>(0, batch_size * vocab)?;
            let mut out = Vec::with_capacity(batch_size);
            for b in 0..batch_size {
                out.push(sample_temperature(
                    &logits[b * vocab..(b + 1) * vocab],
                    temperature,
                ));
            }
            Ok(out)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_decoder_step_batched(
        &self,
        batch_size: usize,
        seq_len: usize,
        pos_offset: usize,
        batch_slot_offset: usize,
        valid_enc: usize,
        greedy: bool,
    ) -> Result<(), EngineError> {
        let total_rows = batch_size * seq_len;
        let dec_cfg = &self.config.decoder_config;
        let d_dec = dec_cfg.hidden_size;
        let d_ff = dec_cfg.intermediate_size;
        let n_q = dec_cfg.num_attention_heads;
        let n_kv = dec_cfg.num_key_value_heads;
        let head_dim = dec_cfg.head_dim;
        let kv_dim = n_kv * head_dim;
        let qkv_dim = n_q * head_dim + 2 * kv_dim;
        let vocab = dec_cfg.vocab_size;
        let eps = dec_cfg.rms_norm_eps;
        let rope_theta = dec_cfg.rope_parameters.rope_theta;

        self.arena.reset();
        let h_a_off = self.arena.alloc(total_rows * d_dec * 2)?;
        let h_b_off = self.arena.alloc(total_rows * d_dec * 2)?;
        let norm_off = self.arena.alloc(total_rows * d_dec * 2)?;
        let qkv_off = self.arena.alloc(total_rows * qkv_dim * 2)?;
        let q_off = self.arena.alloc(total_rows * d_dec * 2)?;
        let attn_off = self.arena.alloc(total_rows * d_dec * 2)?;
        let gate_up_off = self.arena.alloc(total_rows * 2 * d_ff * 2)?;
        let gate_off = self.arena.alloc(total_rows * d_ff * 2)?;
        let logits_off = self.arena.alloc(batch_size * vocab * 2)?;
        let abuf = self.arena.buffer();

        let batch = self.ctx.begin_unretained_batch()?;
        self.ops.embed_lookup(
            &batch,
            &self.caches.token_ids_u32,
            &self.embed_table,
            abuf,
            h_a_off,
            total_rows,
            d_dec,
        )?;

        let mut cur_h = h_a_off;
        let mut alt_h = h_b_off;
        let n_dec = self.decoder_layers.len();

        if let Some(first_layer) = self.decoder_layers.first() {
            self.ops.rmsnorm(
                &batch,
                abuf,
                cur_h,
                &first_layer.self_norm,
                abuf,
                norm_off,
                total_rows,
                d_dec,
                eps,
            )?;
        }

        for (l, layer) in self.decoder_layers.iter().enumerate() {
            // 1. Causal GQA Self-Attention (fused QKV + QK-Norm + RoPE + KV write -> 4-warp GQA)
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.self_qkv,
                None,
                abuf,
                qkv_off,
                total_rows,
            )?;
            if seq_len == 1 {
                // Single-token decode reads `pos_offset` from device buffer `pos_offset_u32` so
                // CUDA Graph replay needs ZERO `cuGraphExecKernelNodeSetParams` calls per step.
                self.ops.dec_qkv_split_norm_rope_kv_devpos(
                    &batch,
                    abuf,
                    qkv_off,
                    &layer.self_q_norm,
                    &layer.self_k_norm,
                    abuf,
                    q_off,
                    &self.caches.self_k[l],
                    &self.caches.self_v[l],
                    &self.caches.pos_offset_u32,
                    batch_size,
                    1,
                    n_q,
                    n_kv,
                    head_dim,
                    MAX_DEC_TOKENS,
                    batch_slot_offset,
                    rope_theta,
                    eps,
                )?;
                self.ops.decoder_causal_gqa_batched_devpos(
                    &batch,
                    abuf,
                    q_off,
                    &self.caches.self_k[l],
                    &self.caches.self_v[l],
                    abuf,
                    attn_off,
                    &self.caches.pos_offset_u32,
                    batch_size,
                    1,
                    MAX_DEC_TOKENS,
                    batch_slot_offset,
                    n_q,
                    n_kv,
                    head_dim,
                )?;
            } else {
                self.ops.dec_qkv_split_norm_rope_kv(
                    &batch,
                    abuf,
                    qkv_off,
                    &layer.self_q_norm,
                    &layer.self_k_norm,
                    abuf,
                    q_off,
                    &self.caches.self_k[l],
                    &self.caches.self_v[l],
                    batch_size,
                    seq_len,
                    n_q,
                    n_kv,
                    head_dim,
                    pos_offset,
                    MAX_DEC_TOKENS,
                    batch_slot_offset,
                    rope_theta,
                    eps,
                )?;
                self.ops.decoder_causal_gqa_batched(
                    &batch,
                    abuf,
                    q_off,
                    &self.caches.self_k[l],
                    &self.caches.self_v[l],
                    abuf,
                    attn_off,
                    batch_size,
                    seq_len,
                    pos_offset,
                    MAX_DEC_TOKENS,
                    batch_slot_offset,
                    n_q,
                    n_kv,
                    head_dim,
                )?;
            }
            self.ops.linear(
                &batch,
                abuf,
                attn_off,
                &layer.self_o,
                None,
                abuf,
                q_off,
                total_rows,
            )?;
            self.ops.add_rmsnorm(
                &batch,
                abuf,
                cur_h,
                abuf,
                q_off,
                &layer.cross_norm,
                abuf,
                alt_h,
                abuf,
                norm_off,
                1.0,
                total_rows,
                d_dec,
                eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            // 2. Cross-Attention over static Encoder KV caches (4-warp Split-KV)
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.cross_q,
                None,
                abuf,
                q_off,
                total_rows,
            )?;
            self.ops.qk_norm_only(
                &batch,
                abuf,
                q_off,
                &layer.cross_q_norm,
                total_rows,
                n_q,
                head_dim,
                eps,
            )?;
            self.ops.decoder_cross_attn(
                &batch,
                abuf,
                q_off,
                &self.caches.cross_k[l],
                &self.caches.cross_v[l],
                abuf,
                attn_off,
                total_rows,
                valid_enc,
                n_q,
                head_dim,
            )?;
            self.ops.linear(
                &batch,
                abuf,
                attn_off,
                &layer.cross_o,
                None,
                abuf,
                q_off,
                total_rows,
            )?;
            self.ops.add_rmsnorm(
                &batch,
                abuf,
                cur_h,
                abuf,
                q_off,
                &layer.ffn_norm,
                abuf,
                alt_h,
                abuf,
                norm_off,
                1.0,
                total_rows,
                d_dec,
                eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            // 3. Fused SwiGLU FFN -> fused add + next layer self_norm (or decoder_final_norm)
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.ffn_gate_up,
                None,
                abuf,
                gate_up_off,
                total_rows,
            )?;
            self.ops
                .swiglu_split(&batch, abuf, gate_up_off, abuf, gate_off, total_rows, d_ff)?;
            self.ops.linear(
                &batch,
                abuf,
                gate_off,
                &layer.ffn_down,
                None,
                abuf,
                attn_off,
                total_rows,
            )?;
            if l + 1 < n_dec {
                self.ops.add_rmsnorm(
                    &batch,
                    abuf,
                    cur_h,
                    abuf,
                    attn_off,
                    &self.decoder_layers[l + 1].self_norm,
                    abuf,
                    alt_h,
                    abuf,
                    norm_off,
                    1.0,
                    total_rows,
                    d_dec,
                    eps,
                )?;
                std::mem::swap(&mut cur_h, &mut alt_h);
            } else if seq_len == 1 {
                self.ops.add_rmsnorm(
                    &batch,
                    abuf,
                    cur_h,
                    abuf,
                    attn_off,
                    &self.decoder_final_norm,
                    abuf,
                    alt_h,
                    abuf,
                    norm_off,
                    1.0,
                    batch_size,
                    d_dec,
                    eps,
                )?;
                std::mem::swap(&mut cur_h, &mut alt_h);
            } else {
                self.ops.add_scaled(
                    &batch,
                    abuf,
                    cur_h,
                    abuf,
                    attn_off,
                    abuf,
                    alt_h,
                    1.0,
                    total_rows * d_dec,
                )?;
                std::mem::swap(&mut cur_h, &mut alt_h);
                if batch_size == 1 {
                    let last_off = cur_h + (seq_len - 1) * d_dec * 2;
                    self.ops.rmsnorm(
                        &batch,
                        abuf,
                        last_off,
                        &self.decoder_final_norm,
                        abuf,
                        norm_off,
                        1,
                        d_dec,
                        eps,
                    )?;
                } else {
                    self.ops.gather_last_rows(
                        &batch, abuf, cur_h, abuf, q_off, batch_size, seq_len, d_dec,
                    )?;
                    self.ops.rmsnorm(
                        &batch,
                        abuf,
                        q_off,
                        &self.decoder_final_norm,
                        abuf,
                        norm_off,
                        batch_size,
                        d_dec,
                        eps,
                    )?;
                }
            }
        }

        // Tied lm_head -> GPU Argmax (or F32 sampling)
        self.ops.linear(
            &batch,
            abuf,
            norm_off,
            &self.lm_head,
            None,
            abuf,
            logits_off,
            batch_size,
        )?;

        if greedy {
            if batch_size == 1 {
                self.ops.argmax_bf16(
                    &batch,
                    abuf,
                    logits_off,
                    &self.caches.argmax_vals,
                    &self.caches.argmax_idxs,
                    &self.caches.argmax_out,
                    vocab,
                )?;
            } else {
                self.ops.argmax_batched_bf16(
                    &batch,
                    abuf,
                    logits_off,
                    &self.caches.argmax_vals,
                    &self.caches.argmax_idxs,
                    &self.caches.argmax_out,
                    batch_size,
                    vocab,
                )?;
            }
        } else {
            self.ops.logits_bf16_to_f32(
                &batch,
                abuf,
                logits_off,
                &self.caches.logits_f32,
                batch_size * vocab,
            )?;
        }
        batch.commit_and_wait()?;
        Ok(())
    }
}

fn load_enc_ffn(
    reader: &SafetensorsReader,
    ctx: &MetalContext,
    ops: &MetalOps,
    residency: &mut MetalResidencySet,
    prefix: &str,
    precision: Precision,
) -> Result<EncoderFfnWeights, MetalError> {
    Ok(EncoderFfnWeights {
        gate_up_w: reader.load_stacked_weight_matrix(
            ctx,
            ops,
            residency,
            &[
                &format!("{prefix}.gate_proj.weight"),
                &format!("{prefix}.up_proj.weight"),
            ],
            precision,
        )?,
        gate_up_b: reader.load_stacked_bf16(
            ctx,
            residency,
            &[
                &format!("{prefix}.gate_proj.bias"),
                &format!("{prefix}.up_proj.bias"),
            ],
        )?,
        down_w: reader.load_weight_matrix(
            ctx,
            ops,
            residency,
            &format!("{prefix}.down_proj.weight"),
            precision,
        )?,
        down_b: reader
            .load_bf16(ctx, residency, &format!("{prefix}.down_proj.bias"))?
            .0,
    })
}

fn sample_temperature(logits: &[f32], temperature: f32) -> u32 {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let inv_t = 1.0 / temperature.max(1e-4);
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f64;
    for &v in logits {
        let p = f64::from((v - max_v) * inv_t).exp();
        probs.push(p);
        sum += p;
    }
    let mut rng = rand::rng();
    let r = rng.random::<f64>() * sum;
    let mut acc = 0.0_f64;
    for (idx, &p) in probs.iter().enumerate() {
        acc += p;
        if acc >= r {
            return idx as u32;
        }
    }
    (logits.len().saturating_sub(1)) as u32
}
