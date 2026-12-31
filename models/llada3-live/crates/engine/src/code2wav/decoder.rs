//! Streaming GPU execution entry point for [`Code2WavDecoder`].

use std::{fmt, sync::Arc};

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    AudioInferAdaLnZeroParams, AudioInferAddCtParams, AudioInferBiasActParams,
    AudioInferBtdBctParams, AudioInferCausalConv1dParams, AudioInferCausalTransConv1dParams,
    AudioInferConv1dIm2ColParams, AudioInferElemActParams, AudioInferGemmOutToCtParams,
    AudioInferSnakeBetaParams,
};

use super::{
    state::{Code2WavScratch, Code2WavStreamState},
    weights::Code2WavWeights,
};
use crate::{
    config::Code2WavConfig,
    error::{Llada3Error, Result},
    ops::Llada3Ops,
};

/// GPU-accelerated 12 Hz -> 24 kHz causal streaming `Code2Wav` neural vocoder.
pub struct Code2WavDecoder<B: Backend> {
    dev: Arc<B>,
    ops: Arc<Llada3Ops<B>>,
    weights: Arc<Code2WavWeights<B>>,
    scratch: Code2WavScratch<B>,
}

impl<B: Backend> fmt::Debug for Code2WavDecoder<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Code2WavDecoder")
            .field("max_frames", &self.scratch.max_frames)
            .field("total_upsample", &self.weights.cfg.total_upsample())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> Code2WavDecoder<B> {
    /// Creates a new streaming Code2Wav decoder supporting up to `max_step_frames` per call.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new(
        dev: Arc<B>,
        ops: Arc<Llada3Ops<B>>,
        weights: impl Into<Arc<Code2WavWeights<B>>>,
        max_step_frames: usize,
    ) -> Result<Self> {
        let weights = weights.into();
        let max_f = max_step_frames.max(1);
        let scratch = Code2WavScratch::new(dev.as_ref(), &weights.cfg, max_f)?;
        Ok(Self {
            dev,
            ops,
            weights,
            scratch,
        })
    }

    /// Returns the Code2Wav configuration.
    #[must_use]
    pub fn config(&self) -> &Code2WavConfig {
        &self.weights.cfg
    }

    /// Returns the underlying Code2Wav weights.
    #[must_use]
    pub fn weights(&self) -> &Code2WavWeights<B> {
        &self.weights
    }

    /// Allocates a fresh streaming state bound to this decoder.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn create_state(&self) -> Result<Code2WavStreamState<B>> {
        Code2WavStreamState::new(self.dev.as_ref(), &self.weights, self.scratch.max_frames)
    }

    /// Decodes `num_frames` acoustic frames (`codes` of length `num_frames * num_quantizers`)
    /// causally into `num_frames * total_upsample` FP32 PCM samples clamped to `[-1.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on shape mismatch or propagates GPU errors.
    pub fn decode_step(
        &mut self,
        codes: &[u32],
        num_frames: usize,
        state: &mut Code2WavStreamState<B>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.weights.cfg;
        if num_frames == 0 || num_frames > self.scratch.max_frames {
            return Err(Llada3Error::invalid_arg(
                "num_frames",
                format!("must be in 1..={}", self.scratch.max_frames),
            ));
        }
        let expected_codes = num_frames * cfg.num_quantizers;
        if codes.len() != expected_codes {
            return Err(Llada3Error::invalid_arg(
                "codes",
                format!("expected {expected_codes} codes, got {}", codes.len()),
            ));
        }

        // 1. Host SplitRVQ decode -> upload [codebook_dim, T] FP32
        let rvq = self
            .weights
            .quantizer
            .decode_frames(codes, num_frames, cfg.num_quantizers);
        let mut rvq_bytes = Vec::with_capacity(rvq.len() * 4);
        for v in rvq {
            rvq_bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.scratch.rvq_in.write_slice(&rvq_bytes)?;

        // Prepare sliding-window slot tables for Pre-Transformer (`sw = cfg.sliding_window`)
        let sw = cfg.sliding_window;
        let ring = state.ring_cap;
        let mut slot_bytes = vec![0u8; num_frames * sw * 4];
        let mut len_bytes = Vec::with_capacity(num_frames * 4);
        for qi in 0..num_frames {
            let pos = state.frame_index + qi;
            let win_start = pos.saturating_sub(sw - 1);
            let win_len = pos - win_start + 1;
            len_bytes.extend_from_slice(&(win_len as u32).to_le_bytes());
            for (j, k_pos) in (win_start..=pos).enumerate() {
                let slot = (k_pos % ring) as u32;
                let off = (qi * sw + j) * 4;
                slot_bytes[off..off + 4].copy_from_slice(&slot.to_le_bytes());
            }
        }
        self.scratch.slot_tables.write_slice(&slot_bytes)?;
        self.scratch.seq_lens.write_slice(&len_bytes)?;

        // 2. Single GPU CommandList: pre_conv -> 8L Pre-Transformer -> Upsample+ConvNeXt -> BigVGAN
        let mut batch = self.dev.begin_batch()?;
        let mut conv_idx = 0usize;

        // 2a. pre_conv: rvq_in [codebook_dim, T] -> ct_a [latent_dim, T]
        Self::encode_causal_conv1d(
            &self.ops,
            &self.scratch,
            &self.weights.pre_conv,
            self.scratch
                .rvq_in
                .slice(0, cfg.codebook_dim * num_frames * 4)?,
            self.scratch
                .ct_a
                .slice(0, cfg.latent_dim * num_frames * 4)?,
            &mut state.conv_caches[conv_idx],
            num_frames,
            state.frame_index > 0,
            &mut batch,
        )?;
        conv_idx += 1;

        // Transpose ct_a [latent_dim, T] -> pt_btd [T, latent_dim]
        self.ops.audio.elem_act_f32(
            &mut batch,
            self.ops.dummy_view(),
            self.scratch
                .pt_btd
                .slice(0, num_frames * cfg.latent_dim * 4)?,
            AudioInferElemActParams {
                count: (num_frames * cfg.latent_dim) as u32,
                mode: 4,
                alpha: 0.0,
                pad: 0,
            },
        )?;
        batch.barrier()?;
        self.ops.audio.bct_add_to_btd_f32(
            &mut batch,
            self.scratch
                .ct_a
                .slice(0, cfg.latent_dim * num_frames * 4)?,
            self.scratch
                .pt_btd
                .slice(0, num_frames * cfg.latent_dim * 4)?,
            AudioInferBtdBctParams {
                batch: 1,
                seq_len: num_frames as u32,
                channels: cfg.latent_dim as u32,
                pad: 0,
            },
        )?;
        batch.barrier()?;

        // 2b. 8-layer Sliding-Window Pre-Transformer
        Self::encode_pre_transformer(
            &self.ops,
            &self.weights,
            &self.scratch,
            state,
            num_frames,
            &mut batch,
        )?;

        // Convert pt_out_btd [T, latent_dim] -> ct_a [latent_dim, T]
        self.ops.f32_to_bf16(
            &mut batch,
            self.scratch
                .pt_out_btd
                .slice(0, num_frames * cfg.latent_dim * 4)?,
            self.scratch
                .pt_out_bf16
                .slice(0, num_frames * cfg.latent_dim * 2)?,
            num_frames * cfg.latent_dim,
        )?;
        batch.barrier()?;
        self.ops.audio.btd_act_to_f32_bct(
            &mut batch,
            self.scratch
                .pt_out_bf16
                .slice(0, num_frames * cfg.latent_dim * 2)?,
            self.scratch
                .pt_btd
                .slice(0, num_frames * cfg.latent_dim * 4)?,
            self.scratch
                .ct_a
                .slice(0, cfg.latent_dim * num_frames * 4)?,
            AudioInferBtdBctParams {
                batch: 1,
                seq_len: num_frames as u32,
                channels: cfg.latent_dim as u32,
                pad: 0,
            },
        )?;
        batch.barrier()?;

        // 2c. Upsample stages: 2x (CausalTransConv1d + ConvNeXtBlock)
        let mut cur_t = num_frames;
        let has_prev = state.frame_index > 0;
        for (tc, cn) in &self.weights.upsample {
            let next_t = cur_t * tc.stride;
            let bias_v = tc
                .bias
                .as_ref()
                .map_or_else(|| self.ops.dummy_view(), DeviceBuffer::view);
            self.ops.audio.causal_transconv1d_step_f32(
                &mut batch,
                self.scratch.ct_a.slice(0, tc.c_in * cur_t * 4)?,
                tc.weight.view(),
                bias_v,
                self.ops.dummy_view(),
                self.scratch.ct_b.slice(0, tc.c_out * next_t * 4)?,
                self.ops.dummy_view(),
                AudioInferCausalTransConv1dParams {
                    c_in: tc.c_in as u32,
                    c_out: tc.c_out as u32,
                    t_in: cur_t as u32,
                    kernel_size: tc.kernel_size as u32,
                    stride: tc.stride as u32,
                    right_pad: tc.right_pad() as u32,
                    has_bias: u32::from(tc.bias.is_some()),
                    pad0: 0,
                },
            )?;
            batch.barrier()?;

            // ConvNeXt residual: inp = ct_b; dwconv -> ct_a -> BTD -> LN -> pw1 -> GELU -> pw2 ->
            // gamma * x + inp -> ct_a
            Self::encode_causal_conv1d(
                &self.ops,
                &self.scratch,
                &cn.dwconv,
                self.scratch.ct_b.slice(0, cfg.latent_dim * next_t * 4)?,
                self.scratch.ct_a.slice(0, cfg.latent_dim * next_t * 4)?,
                &mut state.conv_caches[conv_idx],
                next_t,
                has_prev,
                &mut batch,
            )?;
            conv_idx += 1;

            // Transpose dwconv out ct_a [C, T] -> cn_btd [T, C]
            self.ops.audio.elem_act_f32(
                &mut batch,
                self.ops.dummy_view(),
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                AudioInferElemActParams {
                    count: (next_t * cfg.latent_dim) as u32,
                    mode: 4,
                    alpha: 0.0,
                    pad: 0,
                },
            )?;
            batch.barrier()?;
            self.ops.audio.bct_add_to_btd_f32(
                &mut batch,
                self.scratch.ct_a.slice(0, cfg.latent_dim * next_t * 4)?,
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                AudioInferBtdBctParams {
                    batch: 1,
                    seq_len: next_t as u32,
                    channels: cfg.latent_dim as u32,
                    pad: 0,
                },
            )?;
            batch.barrier()?;

            // LayerNorm -> pwconv1 -> GELU -> pwconv2
            self.ops.layernorm_f32(
                &mut batch,
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                cn.norm_w.view(),
                cn.norm_b.view(),
                self.scratch.cn_ln.slice(0, next_t * cfg.latent_dim * 4)?,
                next_t,
                cfg.latent_dim,
                1e-6,
            )?;
            batch.barrier()?;
            self.ops.linear_f32(
                &mut batch,
                self.scratch.cn_ln.slice(0, next_t * cfg.latent_dim * 4)?,
                cn.pwconv1_w.view(),
                Some(cn.pwconv1_b.view()),
                self.scratch
                    .cn_pw1_f32
                    .slice(0, next_t * 4 * cfg.latent_dim * 4)?,
                next_t,
                cfg.latent_dim,
                4 * cfg.latent_dim,
            )?;
            batch.barrier()?;
            self.ops.f32_to_bf16(
                &mut batch,
                self.scratch
                    .cn_pw1_f32
                    .slice(0, next_t * 4 * cfg.latent_dim * 4)?,
                self.scratch
                    .cn_pw1_bf16
                    .slice(0, next_t * 4 * cfg.latent_dim * 2)?,
                next_t * 4 * cfg.latent_dim,
            )?;
            batch.barrier()?;
            self.ops.audio.add_bias_act(
                &mut batch,
                self.scratch
                    .cn_pw1_bf16
                    .slice(0, next_t * 4 * cfg.latent_dim * 2)?,
                self.scratch.zero_bf16.view(),
                self.ops.dummy_view(),
                AudioInferBiasActParams {
                    m: next_t as u32,
                    n: (4 * cfg.latent_dim) as u32,
                    mode: 1,
                },
            )?;
            batch.barrier()?;
            self.ops.bf16_to_f32(
                &mut batch,
                self.scratch
                    .cn_pw1_bf16
                    .slice(0, next_t * 4 * cfg.latent_dim * 2)?,
                self.scratch
                    .cn_pw1_f32
                    .slice(0, next_t * 4 * cfg.latent_dim * 4)?,
                next_t * 4 * cfg.latent_dim,
            )?;
            batch.barrier()?;
            self.ops.linear_f32(
                &mut batch,
                self.scratch
                    .cn_pw1_f32
                    .slice(0, next_t * 4 * cfg.latent_dim * 4)?,
                cn.pwconv2_w.view(),
                Some(cn.pwconv2_b.view()),
                self.scratch
                    .cn_pw2_f32
                    .slice(0, next_t * cfg.latent_dim * 4)?,
                next_t,
                4 * cfg.latent_dim,
                cfg.latent_dim,
            )?;
            batch.barrier()?;

            // gamma * pwconv2_out + 0 -> transpose back to ct_a + residual ct_b
            self.ops.audio.elem_act_f32(
                &mut batch,
                self.ops.dummy_view(),
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                AudioInferElemActParams {
                    count: (next_t * cfg.latent_dim) as u32,
                    mode: 4,
                    alpha: 0.0,
                    pad: 0,
                },
            )?;
            batch.barrier()?;
            self.ops.audio.adaln_zero_f32(
                &mut batch,
                self.scratch
                    .cn_pw2_f32
                    .slice(0, next_t * cfg.latent_dim * 4)?,
                cn.gamma.view(),
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                self.scratch.cn_ln.slice(0, next_t * cfg.latent_dim * 4)?,
                AudioInferAdaLnZeroParams {
                    rows: next_t as u32,
                    dim: cfg.latent_dim as u32,
                    eps: 1e-6,
                    mode: 1,
                },
            )?;
            batch.barrier()?;
            self.ops.f32_to_bf16(
                &mut batch,
                self.scratch.cn_ln.slice(0, next_t * cfg.latent_dim * 4)?,
                self.scratch
                    .cn_out_bf16
                    .slice(0, next_t * cfg.latent_dim * 2)?,
                next_t * cfg.latent_dim,
            )?;
            batch.barrier()?;
            self.ops.audio.btd_act_to_f32_bct(
                &mut batch,
                self.scratch
                    .cn_out_bf16
                    .slice(0, next_t * cfg.latent_dim * 2)?,
                self.scratch.cn_btd.slice(0, next_t * cfg.latent_dim * 4)?,
                self.scratch.ct_a.slice(0, cfg.latent_dim * next_t * 4)?,
                AudioInferBtdBctParams {
                    batch: 1,
                    seq_len: next_t as u32,
                    channels: cfg.latent_dim as u32,
                    pad: 0,
                },
            )?;
            batch.barrier()?;
            self.ops.audio.add_ct_f32(
                &mut batch,
                self.scratch.ct_a.slice(0, cfg.latent_dim * next_t * 4)?,
                self.scratch.ct_b.slice(0, cfg.latent_dim * next_t * 4)?,
                AudioInferAddCtParams {
                    channels: cfg.latent_dim as u32,
                    dst_t: next_t as u32,
                    src_t: next_t as u32,
                    copy_t: next_t as u32,
                },
            )?;
            batch.barrier()?;
            cur_t = next_t;
        }

        // 2d. BigVGAN init_conv: ct_a [latent_dim, cur_t] -> ct_b [decoder_dim, cur_t]
        Self::encode_causal_conv1d(
            &self.ops,
            &self.scratch,
            &self.weights.init_conv,
            self.scratch.ct_a.slice(0, cfg.latent_dim * cur_t * 4)?,
            self.scratch.ct_b.slice(0, cfg.decoder_dim * cur_t * 4)?,
            &mut state.conv_caches[conv_idx],
            cur_t,
            has_prev,
            &mut batch,
        )?;
        conv_idx += 1;

        // Current active tensor is in `ct_b` (`cur_c = decoder_dim, cur_t`).
        // 2e. 4 BigVGAN blocks
        for (blk_idx, blk) in self.weights.decoder_blocks.iter().enumerate() {
            let in_c = blk.transconv.c_in;
            let out_c = blk.transconv.c_out;
            // SnakeBeta: ct_b -> ct_a
            self.ops.audio.snake_beta_f32(
                &mut batch,
                self.scratch.ct_b.slice(0, in_c * cur_t * 4)?,
                blk.snake.alpha.view(),
                blk.snake.beta.view(),
                self.scratch.ct_a.slice(0, in_c * cur_t * 4)?,
                AudioInferSnakeBetaParams {
                    channels: in_c as u32,
                    seq_len: cur_t as u32,
                    log_scale: 1,
                    pad0: 0,
                },
            )?;
            batch.barrier()?;

            // CausalTransConv1d with double-buffered overlap-add: ct_a -> ct_b
            // Uses Metal 4 NAX / CUDA Tensor Core GEMM + col2im when `weight_bf16` is present.
            let next_t = cur_t * blk.transconv.stride;
            let bias_v = blk
                .transconv
                .bias
                .as_ref()
                .map_or_else(|| self.ops.dummy_view(), DeviceBuffer::view);
            {
                let (ov_in, ov_out) = state.transconv_overlaps[blk_idx].views();
                let tc_params = AudioInferCausalTransConv1dParams {
                    c_in: in_c as u32,
                    c_out: out_c as u32,
                    t_in: cur_t as u32,
                    kernel_size: blk.transconv.kernel_size as u32,
                    stride: blk.transconv.stride as u32,
                    right_pad: blk.transconv.right_pad() as u32,
                    has_bias: u32::from(blk.transconv.bias.is_some()),
                    pad0: 0,
                };
                if let Some(ref w_bf16) = blk.transconv.weight_bf16
                    && cur_t >= 4
                {
                    let x_bf16_bytes = cur_t * in_c * 2;
                    let z_cols = blk.transconv.kernel_size * out_c;
                    let z_bytes = cur_t * z_cols * 2;
                    self.ops.audio.conv1d_im2col_f32_to_act(
                        &mut batch,
                        self.scratch.ct_a.slice(0, in_c * cur_t * 4)?,
                        self.ops.dummy_view(),
                        self.scratch.conv_col_bf16.slice(0, x_bf16_bytes)?,
                        AudioInferConv1dIm2ColParams {
                            c_in: in_c as u32,
                            seq_len: cur_t as u32,
                            t_start: 0,
                            t_count: cur_t as u32,
                            cache_len: 0,
                            kernel_size: 1,
                            dilation: 1,
                            right_pad: 0,
                        },
                    )?;
                    batch.barrier()?;
                    self.ops.linear_bf16(
                        &mut batch,
                        self.scratch.conv_col_bf16.slice(0, x_bf16_bytes)?,
                        w_bf16.view(),
                        self.scratch.conv_out_bf16.slice(0, z_bytes)?,
                        cur_t,
                        in_c,
                        z_cols,
                    )?;
                    batch.barrier()?;
                    self.ops.audio.transconv1d_col2im(
                        &mut batch,
                        self.scratch.conv_out_bf16.slice(0, z_bytes)?,
                        bias_v,
                        ov_in,
                        self.scratch.ct_b.slice(0, out_c * next_t * 4)?,
                        ov_out,
                        tc_params,
                    )?;
                } else {
                    self.ops.audio.causal_transconv1d_step_f32(
                        &mut batch,
                        self.scratch.ct_a.slice(0, in_c * cur_t * 4)?,
                        blk.transconv.weight.view(),
                        bias_v,
                        ov_in,
                        self.scratch.ct_b.slice(0, out_c * next_t * 4)?,
                        ov_out,
                        tc_params,
                    )?;
                }
            }
            batch.barrier()?;
            cur_t = next_t;

            // 3 dilated residual units (input/output in `ct_b`)
            for ru in &blk.res_units {
                // Save residual in `ct_res`? No, SnakeBeta reads ct_b -> ct_a, conv1 ct_a ->
                // ct_res, act2 ct_res -> ct_a, conv2 ct_a -> ct_res, ct_b += ct_res! ZERO extra
                // residual copy!
                self.ops.audio.snake_beta_f32(
                    &mut batch,
                    self.scratch.ct_b.slice(0, out_c * cur_t * 4)?,
                    ru.act1.alpha.view(),
                    ru.act1.beta.view(),
                    self.scratch.ct_a.slice(0, out_c * cur_t * 4)?,
                    AudioInferSnakeBetaParams {
                        channels: out_c as u32,
                        seq_len: cur_t as u32,
                        log_scale: 1,
                        pad0: 0,
                    },
                )?;
                batch.barrier()?;
                Self::encode_causal_conv1d(
                    &self.ops,
                    &self.scratch,
                    &ru.conv1,
                    self.scratch.ct_a.slice(0, out_c * cur_t * 4)?,
                    self.scratch.ct_res.slice(0, out_c * cur_t * 4)?,
                    &mut state.conv_caches[conv_idx],
                    cur_t,
                    has_prev,
                    &mut batch,
                )?;
                conv_idx += 1;
                self.ops.audio.snake_beta_f32(
                    &mut batch,
                    self.scratch.ct_res.slice(0, out_c * cur_t * 4)?,
                    ru.act2.alpha.view(),
                    ru.act2.beta.view(),
                    self.scratch.ct_a.slice(0, out_c * cur_t * 4)?,
                    AudioInferSnakeBetaParams {
                        channels: out_c as u32,
                        seq_len: cur_t as u32,
                        log_scale: 1,
                        pad0: 0,
                    },
                )?;
                batch.barrier()?;
                // conv2 has k=1 (use Metal 4 NAX / CUDA Tensor Core GEMM when weight_bf16 present)
                let c2_bias = ru
                    .conv2
                    .bias
                    .as_ref()
                    .map_or_else(|| self.ops.dummy_view(), DeviceBuffer::view);
                if let Some(ref w_bf16) = ru.conv2.weight_bf16
                    && cur_t >= 4
                {
                    let col_bytes = cur_t * out_c * 2;
                    let out_bytes = cur_t * out_c * 2;
                    self.ops.audio.conv1d_im2col_f32_to_act(
                        &mut batch,
                        self.scratch.ct_a.slice(0, out_c * cur_t * 4)?,
                        self.ops.dummy_view(),
                        self.scratch.conv_col_bf16.slice(0, col_bytes)?,
                        AudioInferConv1dIm2ColParams {
                            c_in: out_c as u32,
                            seq_len: cur_t as u32,
                            t_start: 0,
                            t_count: cur_t as u32,
                            cache_len: 0,
                            kernel_size: 1,
                            dilation: 1,
                            right_pad: 0,
                        },
                    )?;
                    batch.barrier()?;
                    self.ops.linear_bf16(
                        &mut batch,
                        self.scratch.conv_col_bf16.slice(0, col_bytes)?,
                        w_bf16.view(),
                        self.scratch.conv_out_bf16.slice(0, out_bytes)?,
                        cur_t,
                        out_c,
                        out_c,
                    )?;
                    batch.barrier()?;
                    self.ops.audio.gemm_out_to_ct_f32(
                        &mut batch,
                        self.scratch.conv_out_bf16.slice(0, out_bytes)?,
                        c2_bias,
                        self.scratch.ct_res.slice(0, out_c * cur_t * 4)?,
                        AudioInferGemmOutToCtParams {
                            c_out: out_c as u32,
                            seq_len: cur_t as u32,
                            t_start: 0,
                            t_count: cur_t as u32,
                            has_bias: u32::from(ru.conv2.bias.is_some()),
                            pad: 0,
                        },
                    )?;
                } else {
                    self.ops.audio.causal_conv1d_step_f32(
                        &mut batch,
                        self.scratch.ct_a.slice(0, out_c * cur_t * 4)?,
                        self.ops.dummy_view(),
                        ru.conv2.weight.view(),
                        c2_bias,
                        self.scratch.ct_res.slice(0, out_c * cur_t * 4)?,
                        AudioInferCausalConv1dParams {
                            c_in: out_c as u32,
                            c_out: out_c as u32,
                            seq_len: cur_t as u32,
                            kernel_size: 1,
                            dilation: 1,
                            groups: 1,
                            cache_len: 0,
                            right_pad: 0,
                            has_bias: u32::from(ru.conv2.bias.is_some()),
                        },
                    )?;
                }
                batch.barrier()?;
                self.ops.audio.add_ct_f32(
                    &mut batch,
                    self.scratch.ct_b.slice(0, out_c * cur_t * 4)?,
                    self.scratch.ct_res.slice(0, out_c * cur_t * 4)?,
                    AudioInferAddCtParams {
                        channels: out_c as u32,
                        dst_t: cur_t as u32,
                        src_t: cur_t as u32,
                        copy_t: cur_t as u32,
                    },
                )?;
                batch.barrier()?;
            }
        }

        // 2f. Final SnakeBeta + final_conv -> wav_out [cur_t]
        let final_c = self.weights.final_snake.channels;
        self.ops.audio.snake_beta_f32(
            &mut batch,
            self.scratch.ct_b.slice(0, final_c * cur_t * 4)?,
            self.weights.final_snake.alpha.view(),
            self.weights.final_snake.beta.view(),
            self.scratch.ct_a.slice(0, final_c * cur_t * 4)?,
            AudioInferSnakeBetaParams {
                channels: final_c as u32,
                seq_len: cur_t as u32,
                log_scale: 1,
                pad0: 0,
            },
        )?;
        batch.barrier()?;
        Self::encode_causal_conv1d(
            &self.ops,
            &self.scratch,
            &self.weights.final_conv,
            self.scratch.ct_a.slice(0, final_c * cur_t * 4)?,
            self.scratch.wav_out.slice(0, cur_t * 4)?,
            &mut state.conv_caches[conv_idx],
            cur_t,
            has_prev,
            &mut batch,
        )?;
        batch.commit_and_wait()?;

        // Commit double-buffered state flips atomically ONLY after GPU execution succeeds.
        for c in &mut state.conv_caches {
            if c.elems > 0 {
                c.swap();
            }
        }
        for o in &mut state.transconv_overlaps {
            if o.elems > 0 {
                o.swap();
            }
        }
        state.frame_index += num_frames;

        // Read back waveform & clamp to [-1.0, 1.0]
        let mut raw = vec![0u8; cur_t * 4];
        self.dev
            .read_device_bytes_at(&self.scratch.wav_out, 0, &mut raw)?;
        let wav = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b).clamp(-1.0, 1.0))
            .collect();
        Ok(wav)
    }
}
