//! Fused HiFT vocoder, Snake/SnakeBeta, streaming Conv1d/TransConv1d, im2col/col2im, and
//! channel-major audio inference dispatch methods on [`SharedAudioInferOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, Result};

use super::{
    AudioInferAddCtParams, AudioInferCacheExtractParams, AudioInferCausalTransConv1dParams,
    AudioInferConv1dIm2ColParams, AudioInferElemActParams, AudioInferGemmOutToCtParams,
    AudioInferReflectPad1Params, AudioInferSnakeBetaParams, AudioInferSnakeParams,
    AudioInferStridedConv1dParams, AudioInferUpsampleParams,
};
use crate::audio::infer::SharedAudioInferOps;

impl<B: Backend> SharedAudioInferOps<B> {
    /// Encodes FP32 elementwise activation / accumulation (`0=SiLU, 1=Mish, 2=LeakyReLU,
    /// 3=dst+=alpha*src, 4=zero`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `mode > 4`.
    pub fn elem_act_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        params: AudioInferElemActParams,
    ) -> Result<()> {
        if params.count == 0 {
            return Ok(());
        }
        if params.mode > 5 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::elem_act_f32",
                reason: format!("invalid mode {}, expected 0..=5", params.mode),
            });
        }
        let n = params.count as usize;
        enc.set_kernel(&self.elem_act_f32)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes FP32 channel-major Snake activation `y = x + sin^2(a*x)/a` over `[C, T]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn snake_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        alpha: B::View<'_>,
        y: B::View<'_>,
        params: AudioInferSnakeParams,
    ) -> Result<()> {
        if params.channels == 0 || params.seq_len == 0 {
            return Ok(());
        }
        let t = params.seq_len as usize;
        let c = params.channels as usize;
        enc.set_kernel(&self.snake_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, alpha)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((t, c, 1), (t.min(64), c.min(4), 1))
    }

    /// Encodes FP32 nearest-neighbor temporal upsampling `[C, T_in] -> [C, T_in * stride]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `stride == 0`.
    pub fn nearest_upsample_ct_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        params: AudioInferUpsampleParams,
    ) -> Result<()> {
        if params.channels == 0 || params.in_len == 0 {
            return Ok(());
        }
        if params.stride == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::nearest_upsample_ct_f32",
                reason: "stride must be >= 1".to_owned(),
            });
        }
        let out_len = (params.in_len as usize).saturating_mul(params.stride as usize);
        let c = params.channels as usize;
        enc.set_kernel(&self.nearest_upsample_ct_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((out_len, c, 1), (out_len.min(64), c.min(4), 1))
    }

    /// Encodes channel-major accumulation `dst[c, t] += src[c, t]` for `t < copy_t`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn add_ct_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dst: B::View<'_>,
        src: B::View<'_>,
        params: AudioInferAddCtParams,
    ) -> Result<()> {
        if params.channels == 0 || params.copy_t == 0 {
            return Ok(());
        }
        let t = params.copy_t as usize;
        let c = params.channels as usize;
        enc.set_kernel(&self.add_ct_f32)?;
        enc.set_buffer(0, dst)?;
        enc.set_buffer(1, src)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((t, c, 1), (t.min(64), c.min(4), 1))
    }

    /// Extracts trailing `cache_len` samples ending at `commit_len` per channel for streaming conv.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn extract_conv_cache_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        prev_cache: B::View<'_>,
        next_cache: B::View<'_>,
        params: AudioInferCacheExtractParams,
    ) -> Result<()> {
        if params.c_in == 0 || params.cache_len == 0 || params.commit_len == 0 {
            return Ok(());
        }
        let k = params.cache_len as usize;
        let c = params.c_in as usize;
        enc.set_kernel(&self.extract_conv_cache_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, prev_cache)?;
        enc.set_buffer(2, next_cache)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((k, c, 1), (k.min(32), c.min(8), 1))
    }

    /// Encodes FP32 strided causal 1D convolution (`[C_in, T_in] -> [C_out, T_out]`) for HiFT
    /// source-branch downsampling.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `stride == 0` or `kernel_size == 0`.
    pub fn strided_conv1d_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        bias: B::View<'_>,
        y: B::View<'_>,
        params: AudioInferStridedConv1dParams,
    ) -> Result<()> {
        if params.t_out == 0 || params.c_out == 0 {
            return Ok(());
        }
        if params.stride == 0 || params.kernel_size == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::strided_conv1d_f32",
                reason: "stride and kernel_size must be >= 1".to_owned(),
            });
        }
        let t = params.t_out as usize;
        let co = params.c_out as usize;
        enc.set_kernel(&self.strided_conv1d_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, weight)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((t, co, 1), (t.min(64), co.min(4), 1))
    }

    /// Left-pads `[C, T]` by 1 reflected frame -> `[C, T + 1]` matching `hift.rs`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn reflect_pad_left_1_ct_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        params: AudioInferReflectPad1Params,
    ) -> Result<()> {
        if params.channels == 0 || params.seq_len == 0 {
            return Ok(());
        }
        let t_out = (params.seq_len as usize).saturating_add(1);
        let c = params.channels as usize;
        enc.set_kernel(&self.reflect_pad_left_1_ct_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((t_out, c, 1), (t_out.min(64), c.min(4), 1))
    }

    /// Packs a `[t_start..t_start+t_count]` time tile of `[C_in, seq_len]` FP32 (+ optional causal
    /// cache) into `[t_count, C_in * K]` `ActT` (`BF16`/`F16`) for hardware-matrix Conv1d GEMM.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `kernel_size == 0` or `dilation == 0`.
    pub fn conv1d_im2col_f32_to_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        cache: B::View<'_>,
        col_out: B::View<'_>,
        params: AudioInferConv1dIm2ColParams,
    ) -> Result<()> {
        if params.c_in == 0 || params.t_count == 0 {
            return Ok(());
        }
        if params.kernel_size == 0 || params.dilation == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::conv1d_im2col_f32_to_act",
                reason: "kernel_size and dilation must be >= 1".to_owned(),
            });
        }
        let k_eff = (params.c_in as usize).saturating_mul(params.kernel_size as usize);
        let m = params.t_count as usize;
        enc.set_kernel(&self.conv1d_im2col_f32_to_act)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, cache)?;
        enc.set_buffer(2, col_out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((k_eff, m, 1), (k_eff.min(64), m.min(4), 1))
    }

    /// Transposes Conv1d GEMM output `[t_count, C_out]` `ActT` (+ optional FP32 bias) into
    /// `[C_out, seq_len]` FP32 at columns `[t_start..t_start+t_count]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn gemm_out_to_ct_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        y_act: B::View<'_>,
        bias: B::View<'_>,
        y_ct: B::View<'_>,
        params: AudioInferGemmOutToCtParams,
    ) -> Result<()> {
        if params.c_out == 0 || params.t_count == 0 {
            return Ok(());
        }
        let m = params.t_count as usize;
        let co = params.c_out as usize;
        enc.set_kernel(&self.gemm_out_to_ct_f32)?;
        enc.set_buffer(0, y_act)?;
        enc.set_buffer(1, bias)?;
        enc.set_buffer(2, y_ct)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((m, co, 1), (m.min(64), co.min(4), 1))
    }

    /// Applies SnakeBeta activation in FP32: `y = x + sin^2(a * x) / (b + 1e-9)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on undersized buffers or propagates dispatch errors.
    pub fn snake_beta_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        alpha: B::View<'_>,
        beta: B::View<'_>,
        y: B::View<'_>,
        params: AudioInferSnakeBetaParams,
    ) -> Result<()> {
        const K: &str = "SharedAudioInferOps::snake_beta_f32";
        if params.channels == 0 || params.seq_len == 0 {
            return Ok(());
        }
        let ct_bytes = (params.channels as usize)
            .checked_mul(params.seq_len as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "buffer byte length overflow".to_owned(),
            })?;
        let c_bytes =
            (params.channels as usize)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "channel byte length overflow".to_owned(),
                })?;
        for (name, actual, req) in [
            ("x", x.len_bytes(), ct_bytes),
            ("alpha", alpha.len_bytes(), c_bytes),
            ("beta", beta.len_bytes(), c_bytes),
            ("y", y.len_bytes(), ct_bytes),
        ] {
            if actual < req {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("buffer `{name}` too small: {actual} < required {req} bytes"),
                });
            }
        }
        enc.set_kernel(&self.snake_beta_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, alpha)?;
        enc.set_buffer(2, beta)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups(
            (
                (params.seq_len as usize).div_ceil(64),
                params.channels as usize,
                1,
            ),
            (64, 1, 1),
        )
    }

    /// Streaming causal transposed 1D convolution with overlap-add state update.
    ///
    /// Callers must pass non-aliasing `overlap_in` and `overlap_out` views when `right_pad > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `stride == 0`, `kernel_size < stride`, or any
    /// buffer is undersized.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_transconv1d_step_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        bias: B::View<'_>,
        overlap_in: B::View<'_>,
        y: B::View<'_>,
        overlap_out: B::View<'_>,
        params: AudioInferCausalTransConv1dParams,
    ) -> Result<()> {
        const K: &str = "SharedAudioInferOps::causal_transconv1d_step_f32";
        if params.c_in == 0 || params.c_out == 0 || params.t_in == 0 {
            return Ok(());
        }
        if params.stride == 0 || params.kernel_size < params.stride {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "stride must be > 0 and kernel_size >= stride".to_owned(),
            });
        }
        let t_out = (params.t_in as usize)
            .checked_mul(params.stride as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "output length overflow".to_owned(),
            })?;
        let raw_len = t_out
            .checked_add(params.right_pad as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "output length overflow".to_owned(),
            })?;
        let x_bytes = (params.c_in as usize)
            .checked_mul(params.t_in as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "x byte length overflow".to_owned(),
            })?;
        let w_bytes = (params.c_in as usize)
            .checked_mul(params.c_out as usize)
            .and_then(|n| n.checked_mul(params.kernel_size as usize))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "weight byte length overflow".to_owned(),
            })?;
        let y_bytes = (params.c_out as usize)
            .checked_mul(t_out)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "y byte length overflow".to_owned(),
            })?;
        let ov_bytes = (params.c_out as usize)
            .checked_mul(params.right_pad as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "overlap byte length overflow".to_owned(),
            })?;
        let b_bytes = if params.has_bias != 0 {
            (params.c_out as usize) * 4
        } else {
            0
        };
        for (name, actual, req) in [
            ("x", x.len_bytes(), x_bytes),
            ("weight", weight.len_bytes(), w_bytes),
            ("bias", bias.len_bytes(), b_bytes),
            ("overlap_in", overlap_in.len_bytes(), ov_bytes),
            ("y", y.len_bytes(), y_bytes),
            ("overlap_out", overlap_out.len_bytes(), ov_bytes),
        ] {
            if actual < req {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("buffer `{name}` too small: {actual} < required {req} bytes"),
                });
            }
        }
        enc.set_kernel(&self.causal_transconv1d_step_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, weight)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, overlap_in)?;
        enc.set_buffer(4, y)?;
        enc.set_buffer(5, overlap_out)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((raw_len.div_ceil(64), params.c_out as usize, 1), (64, 1, 1))
    }

    /// Overlap-add col2im scatter after GEMM `Z[t_in, k * c_out] = X[t_in, c_in] @ W^T` for
    /// Tensor Core / NAX-accelerated causal transposed 1D convolution.
    ///
    /// Callers must pass non-aliasing `overlap_in` and `overlap_out` views when `right_pad > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `stride == 0`, `kernel_size < stride`, or any
    /// buffer is undersized.
    #[allow(clippy::too_many_arguments)]
    pub fn transconv1d_col2im<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        z_act: B::View<'_>,
        bias: B::View<'_>,
        overlap_in: B::View<'_>,
        y: B::View<'_>,
        overlap_out: B::View<'_>,
        params: AudioInferCausalTransConv1dParams,
    ) -> Result<()> {
        const K: &str = "SharedAudioInferOps::transconv1d_col2im";
        if params.c_out == 0 || params.t_in == 0 {
            return Ok(());
        }
        if params.stride == 0 || params.kernel_size < params.stride {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "stride must be > 0 and kernel_size >= stride".to_owned(),
            });
        }
        let t_out = (params.t_in as usize)
            .checked_mul(params.stride as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "output length overflow".to_owned(),
            })?;
        let raw_len = t_out
            .checked_add(params.right_pad as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "output length overflow".to_owned(),
            })?;
        let z_bytes = (params.t_in as usize)
            .checked_mul(params.kernel_size as usize)
            .and_then(|n| n.checked_mul(params.c_out as usize))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "z_act byte length overflow".to_owned(),
            })?;
        let y_bytes = (params.c_out as usize)
            .checked_mul(t_out)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "y byte length overflow".to_owned(),
            })?;
        let ov_bytes = (params.c_out as usize)
            .checked_mul(params.right_pad as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "overlap byte length overflow".to_owned(),
            })?;
        let b_bytes = if params.has_bias != 0 {
            (params.c_out as usize) * 4
        } else {
            0
        };
        for (name, actual, req) in [
            ("z_act", z_act.len_bytes(), z_bytes),
            ("bias", bias.len_bytes(), b_bytes),
            ("overlap_in", overlap_in.len_bytes(), ov_bytes),
            ("y", y.len_bytes(), y_bytes),
            ("overlap_out", overlap_out.len_bytes(), ov_bytes),
        ] {
            if actual < req {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("buffer `{name}` too small: {actual} < required {req} bytes"),
                });
            }
        }
        enc.set_kernel(&self.transconv1d_col2im)?;
        enc.set_buffer(0, z_act)?;
        enc.set_buffer(1, bias)?;
        enc.set_buffer(2, overlap_in)?;
        enc.set_buffer(3, y)?;
        enc.set_buffer(4, overlap_out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((raw_len.div_ceil(64), params.c_out as usize, 1), (64, 1, 1))
    }
}
