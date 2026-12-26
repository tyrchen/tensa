//! Backend-generic audio encoder inference frontend compute primitives (`clade:DES-509`).
//!
//! [`SharedAudioInferOps<B>`] binds `shaders/audio_infer.metal` (Apple Metal 2.4/3.1/4.0 & iOS
//! Metal 3.1) or `cuda/audio_infer.cu` (NVIDIA CUDA) for both [`ActivationDType::F16`] and
//! [`ActivationDType::Bf16`]:
//! - NHWC 3x3 stride-2 pad-1 `im2col` for audio spectrogram CNN stems
//! - Dense tiled GEMM with optional bias, exact erf GELU, and residual add
//! - `[B, F, T, C]` -> `[B, T, C * F]` channel-frequency reorder
//! - Sinusoidal chunked positional embedding addition + valid-frame compaction
//! - Single-simdgroup zero-barrier LayerNorm & fused bias/GELU/residual-add
//! - Block-diagonal bidirectional windowed multi-head self-attention
#![forbid(unsafe_code)]

use std::{
    fmt,
    mem::{align_of, size_of},
};

use tensa_core::{Backend, BackendError, KernelEncoder, KernelLibrary, Result};

use crate::infer::ActivationDType;

/// Parameters for `audio_infer_im2col_3x3_s2_p1_{f16,bf16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferIm2ColParams {
    /// Batch size `B`.
    pub b: u32,
    /// Input height `H_in`.
    pub h_in: u32,
    /// Input width `W_in`.
    pub w_in: u32,
    /// Input channels `C_in`.
    pub c_in: u32,
    /// Output height `H_out`.
    pub h_out: u32,
    /// Output width `W_out`.
    pub w_out: u32,
}

/// Parameters for `audio_infer_gemm_tiled_{f16,bf16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferGemmParams {
    /// Output rows `M`.
    pub m: u32,
    /// Output columns `N`.
    pub n: u32,
    /// Inner reduction dimension `K`.
    pub k: u32,
    /// `1` to add `bias[N]`, `0` otherwise.
    pub has_bias: u32,
    /// `1` to apply exact erf GELU after bias, `0` otherwise.
    pub apply_gelu: u32,
    /// `1` to add into existing `y` (`y += val`), `0` to overwrite `y`.
    pub add_residual: u32,
}

/// Parameters for `audio_infer_conv_reorder_{f16,bf16}` (`[B, F, T, C]` -> `[B, T, C * F]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferConvReorderParams {
    /// Batch size `B`.
    pub b: u32,
    /// Frequency bins `F`.
    pub f: u32,
    /// Time frames `T`.
    pub t: u32,
    /// Channels `C`.
    pub c: u32,
}

/// Parameters for `audio_infer_add_pos_emb_chunks_{f16,bf16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferPosEmbChunkParams {
    /// Number of chunks `B`.
    pub b: u32,
    /// Full frames per chunk `T`.
    pub t: u32,
    /// Feature dimension `D`.
    pub d: u32,
    /// Number of valid frames in the final chunk (`<= t`).
    pub last_valid_t: u32,
}

/// Parameters for `audio_infer_layer_norm_{f16,bf16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferNormParams {
    /// Number of rows `M`.
    pub m: u32,
    /// Feature width `D`.
    pub d: u32,
    /// Numerical stability epsilon.
    pub eps: f32,
}

/// Parameters for `audio_infer_add_bias_act_{f16,bf16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferBiasActParams {
    /// Number of rows `M`.
    pub m: u32,
    /// Width `N`.
    pub n: u32,
    /// `0`: `y += bias`, `1`: `y = gelu(y + bias)`, `2`: `y = y + delta + bias`.
    pub mode: u32,
}

/// Parameters for `audio_infer_windowed_mha_{f16,bf16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferWindowedMhaParams {
    /// Sequence length `S`.
    pub seq_len: u32,
    /// Number of attention heads.
    pub n_heads: u32,
    /// Per-head dimension (`32`, `64`, `96`, or `128`).
    pub head_dim: u32,
    /// Block-diagonal attention window size.
    pub win_size: u32,
    /// Attention scaling factor (`1.0 / sqrt(head_dim)`).
    pub scale: f32,
}

const _: () = {
    assert!(size_of::<AudioInferIm2ColParams>() == 24 && align_of::<AudioInferIm2ColParams>() == 4);
    assert!(size_of::<AudioInferGemmParams>() == 24 && align_of::<AudioInferGemmParams>() == 4);
    assert!(
        size_of::<AudioInferConvReorderParams>() == 16
            && align_of::<AudioInferConvReorderParams>() == 4
    );
    assert!(
        size_of::<AudioInferPosEmbChunkParams>() == 16
            && align_of::<AudioInferPosEmbChunkParams>() == 4
    );
    assert!(size_of::<AudioInferNormParams>() == 12 && align_of::<AudioInferNormParams>() == 4);
    assert!(
        size_of::<AudioInferBiasActParams>() == 12 && align_of::<AudioInferBiasActParams>() == 4
    );
    assert!(
        size_of::<AudioInferWindowedMhaParams>() == 20
            && align_of::<AudioInferWindowedMhaParams>() == 4
    );
};

/// Pre-compiled backend-generic audio encoder inference frontend compute pipelines.
pub struct SharedAudioInferOps<B: Backend> {
    dtype: ActivationDType,
    im2col_3x3_s2_p1: B::Kernel,
    gemm_tiled: B::Kernel,
    conv_reorder: B::Kernel,
    add_pos_emb_chunks: B::Kernel,
    layer_norm: B::Kernel,
    add_bias_act: B::Kernel,
    windowed_mha: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedAudioInferOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedAudioInferOps")
            .field("dtype", &self.dtype)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedAudioInferOps<B> {
    /// Resolves and caches all audio inference frontend pipelines for `dtype` (`F16` or `Bf16`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing from `lib` or fails compilation.
    pub fn from_library(lib: &B::Library, dtype: ActivationDType) -> Result<Self> {
        let s = dtype.kernel_suffix();
        Ok(Self {
            dtype,
            im2col_3x3_s2_p1: lib.kernel(&format!("audio_infer_im2col_3x3_s2_p1_{s}"))?,
            gemm_tiled: lib.kernel(&format!("audio_infer_gemm_tiled_{s}"))?,
            conv_reorder: lib.kernel(&format!("audio_infer_conv_reorder_{s}"))?,
            add_pos_emb_chunks: lib.kernel(&format!("audio_infer_add_pos_emb_chunks_{s}"))?,
            layer_norm: lib.kernel(&format!("audio_infer_layer_norm_{s}"))?,
            add_bias_act: lib.kernel(&format!("audio_infer_add_bias_act_{s}"))?,
            windowed_mha: lib.kernel(&format!("audio_infer_windowed_mha_{s}"))?,
        })
    }

    /// Activation dtype (`F16` or `Bf16`) bound to this dispatcher instance.
    #[must_use]
    pub const fn dtype(&self) -> ActivationDType {
        self.dtype
    }

    /// Expands NHWC `[b, h_in, w_in, c_in]` with 3x3 kernel, stride=2, pad=1 into
    /// `[b * h_out * w_out, 9 * c_in]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn im2col_3x3_s2_p1<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        inp: B::View<'_>,
        out: B::View<'_>,
        params: AudioInferIm2ColParams,
    ) -> Result<()> {
        let k = (9 * params.c_in) as usize;
        let m = (params.b * params.h_out * params.w_out) as usize;
        if k == 0 || m == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.im2col_3x3_s2_p1)?;
        enc.set_buffer(0, inp)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((k, m, 1), (k.min(256), 1, 1))
    }

    /// Encodes dense tiled GEMM `y = x @ W^T [+ bias] [-> gelu] [+ y]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn gemm_tiled<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        y: B::View<'_>,
        params: AudioInferGemmParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 || params.k == 0 {
            return Ok(());
        }
        let m = params.m as usize;
        let n = params.n as usize;
        enc.set_kernel(&self.gemm_tiled)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Reorders `[b, f, t, c]` -> `[b, t, c * f]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn conv_reorder<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        inp: B::View<'_>,
        out: B::View<'_>,
        params: AudioInferConvReorderParams,
    ) -> Result<()> {
        let cf = (params.c * params.f) as usize;
        let bt = (params.b * params.t) as usize;
        if cf == 0 || bt == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.conv_reorder)?;
        enc.set_buffer(0, inp)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((cf, bt, 1), (cf.min(256), 1, 1))
    }

    /// Adds sinusoidal `pos_emb[t, d]` to `[b, t, d]` and compacts valid rows into
    /// `[(b - 1) * t + last_valid_t, d]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `t == 0`.
    pub fn add_pos_emb_chunks<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        inp: B::View<'_>,
        pos_emb: B::View<'_>,
        out: B::View<'_>,
        params: AudioInferPosEmbChunkParams,
    ) -> Result<()> {
        let total_rows = if params.b > 1 {
            (params.b - 1) * params.t + params.last_valid_t
        } else {
            params.last_valid_t
        };
        if total_rows == 0 || params.d == 0 {
            return Ok(());
        }
        if params.t == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::add_pos_emb_chunks",
                reason: "chunk length t must be >= 1".to_owned(),
            });
        }
        let d = params.d as usize;
        enc.set_kernel(&self.add_pos_emb_chunks)?;
        enc.set_buffer(0, inp)?;
        enc.set_buffer(1, pos_emb)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((d, total_rows as usize, 1), (d.min(256), 1, 1))
    }

    /// Encodes single-simdgroup zero-barrier LayerNorm over `[m, d]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn layer_norm<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        params: AudioInferNormParams,
    ) -> Result<()> {
        if params.m == 0 || params.d == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.layer_norm)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, b)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((params.m as usize, 1, 1), (32, 1, 1))
    }

    /// Encodes in-place bias add (`mode=0`), bias + exact GELU (`mode=1`), or residual + delta +
    /// bias (`mode=2`).
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn add_bias_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        y: B::View<'_>,
        bias: B::View<'_>,
        delta: B::View<'_>,
        params: AudioInferBiasActParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 {
            return Ok(());
        }
        let n = params.n as usize;
        enc.set_kernel(&self.add_bias_act)?;
        enc.set_buffer(0, y)?;
        enc.set_buffer(1, bias)?;
        enc.set_buffer(2, delta)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, params.m as usize, 1), (n.min(256), 1, 1))
    }

    /// Encodes block-diagonal bidirectional windowed multi-head self-attention over packed
    /// `qkv[seq_len, 3 * n_heads * head_dim]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `win_size == 0` or `head_dim` is not a multiple of
    /// 32 in `32..=128`.
    pub fn windowed_mha<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        qkv: B::View<'_>,
        out: B::View<'_>,
        params: AudioInferWindowedMhaParams,
    ) -> Result<()> {
        if params.seq_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.win_size == 0
            || params.head_dim == 0
            || params.head_dim > 128
            || !params.head_dim.is_multiple_of(32)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::windowed_mha",
                reason: format!(
                    "invalid windowed_mha geometry: head_dim={}, win_size={}",
                    params.head_dim, params.win_size
                ),
            });
        }
        enc.set_kernel(&self.windowed_mha)?;
        enc.set_buffer(0, qkv)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.seq_len as usize, 1),
            (32, 1, 1),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;

    #[test]
    fn audio_infer_param_field_offsets_match_shader_abi() {
        assert_eq!(offset_of!(AudioInferIm2ColParams, b), 0);
        assert_eq!(offset_of!(AudioInferIm2ColParams, w_out), 20);
        assert_eq!(offset_of!(AudioInferGemmParams, has_bias), 12);
        assert_eq!(offset_of!(AudioInferGemmParams, add_residual), 20);
        assert_eq!(offset_of!(AudioInferConvReorderParams, c), 12);
        assert_eq!(offset_of!(AudioInferPosEmbChunkParams, last_valid_t), 12);
        assert_eq!(offset_of!(AudioInferNormParams, eps), 8);
        assert_eq!(offset_of!(AudioInferBiasActParams, mode), 8);
        assert_eq!(offset_of!(AudioInferWindowedMhaParams, scale), 16);
    }
}
