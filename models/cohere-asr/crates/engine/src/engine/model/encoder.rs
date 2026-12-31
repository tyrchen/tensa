use std::time::Instant;

use super::{CohereAsrModel, EncodedChunk, MAX_ENC_FRAMES, MAX_MEL_FRAMES};
use crate::{core::MelSpectrogram, engine::EngineError, metal_runtime::MetalError};

impl CohereAsrModel {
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
}
