use std::{path::Path, sync::Arc, time::Instant};

use tensa_ops::DecodeStepGraph;

use super::{
    CohereAsrModel, MAX_DEC_BATCH, MAX_DEC_TOKENS, MAX_ENC_FRAMES, MAX_MEL_FRAMES,
    scratch_arena_bytes,
    weights::{
        AlignmentHeadWeights, BoundaryBlockWeights, DecoderLayerWeights, EncoderFfnWeights,
        EncoderLayerWeights, StaticCaches, SubsamplerWeights,
    },
};
use crate::{
    core::Precision,
    engine::{EngineError, config::ModelConfig},
    metal_runtime::{
        DeviceContext, MetalContext, MetalError, MetalOps, MetalResidencySet, SafetensorsReader,
        ScratchArena,
    },
};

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
