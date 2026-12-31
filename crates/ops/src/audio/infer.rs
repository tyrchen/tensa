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

/// Parameters for `audio_infer_adaln_zero_f32` (`clade:DES-526`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferAdaLnZeroParams {
    /// Number of token rows (`B * T`).
    pub rows: u32,
    /// Hidden channel dimension (`D`).
    pub dim: u32,
    /// LayerNorm numerical stability epsilon (typically `1e-6`).
    pub eps: f32,
    /// `0`: `LN(x) * (1 + scale) + shift`; `1`: `residual + gate * x`.
    pub mode: u32,
}

/// Parameters for `audio_infer_causal_conv1d_step_f32` (`clade:DES-526`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferCausalConv1dParams {
    /// Input channels (`C_in`).
    pub c_in: u32,
    /// Output channels (`C_out`).
    pub c_out: u32,
    /// Sequence length (`T`).
    pub seq_len: u32,
    /// Convolution kernel width (`K`).
    pub kernel_size: u32,
    /// Convolution dilation factor (`>= 1`).
    pub dilation: u32,
    /// Convolution group count (`c_in % groups == 0`, `c_out % groups == 0`).
    pub groups: u32,
    /// Explicit cache length (`(K - 1) * dilation` when streaming, or `0` for zero padding).
    pub cache_len: u32,
    /// `0`: left-causal `[cache, x]`; `1`: right-lookahead `[x, cache]`.
    pub right_pad: u32,
    /// `1` if `bias[c_out]` is added, `0` otherwise.
    pub has_bias: u32,
}

/// Parameters for `audio_infer_nsf_sine_source_f32` (`clade:DES-526`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferNsfSineParams {
    /// Number of F0 frames (`n_frames`).
    pub n_frames: u32,
    /// Upsample scale from frames to waveform samples (e.g. `480`).
    pub upsample_scale: u32,
    /// Total harmonic tracks (`nb_harmonics + 1`, e.g. `9`).
    pub n_harmonics: u32,
    /// Target audio sample rate in Hz (e.g. `24000.0`).
    pub sample_rate: f32,
    /// Sine excitation amplitude (`nsf_alpha`, e.g. `0.1`).
    pub sine_amp: f32,
    /// Voiced additive noise std (`nsf_sigma`, e.g. `0.003`).
    pub noise_std: f32,
    /// F0 voiced threshold in Hz (`nsf_voiced_threshold`, e.g. `10.0`).
    pub voiced_threshold: f32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_chunk_causal_sdpa_f32` (`clade:DES-526`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferChunkCausalSdpaParams {
    /// Batch size (`B`).
    pub batch: u32,
    /// Sequence length (`T`).
    pub seq_len: u32,
    /// Number of attention heads (`H`).
    pub n_heads: u32,
    /// Per-head dimension (`D`, `1..=128`).
    pub head_dim: u32,
    /// `0` for full bidirectional attention; `> 0` for static block-chunk causal masking.
    pub chunk_size: u32,
    /// Number of left chunks visible (`< 0` means all historical chunks).
    pub num_left_chunks: i32,
    /// Attention scale (`1.0 / sqrt(head_dim)`).
    pub scale: f32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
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
    assert!(
        size_of::<AudioInferAdaLnZeroParams>() == 16
            && align_of::<AudioInferAdaLnZeroParams>() == 4
    );
    assert!(
        size_of::<AudioInferCausalConv1dParams>() == 36
            && align_of::<AudioInferCausalConv1dParams>() == 4
    );
    assert!(
        size_of::<AudioInferNsfSineParams>() == 32 && align_of::<AudioInferNsfSineParams>() == 4
    );
    assert!(
        size_of::<AudioInferChunkCausalSdpaParams>() == 32
            && align_of::<AudioInferChunkCausalSdpaParams>() == 4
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
    adaln_zero_f32: B::Kernel,
    causal_conv1d_step_f32: B::Kernel,
    nsf_sine_source_f32: B::Kernel,
    chunk_causal_sdpa_f32: B::Kernel,
    pub(super) adaln_mod_f32_to_act: B::Kernel,
    pub(super) adaln_gate_act_to_f32: B::Kernel,
    pub(super) dit_qkv_rope_act_to_f32: B::Kernel,
    pub(super) bhtd_to_btd_f32_to_act: B::Kernel,
    pub(super) dit_pack_input_act: B::Kernel,
    pub(super) cfg_euler_step_act: B::Kernel,
    pub(super) silu_act: B::Kernel,
    pub(super) btd_act_to_f32_bct: B::Kernel,
    pub(super) bct_add_to_btd_f32: B::Kernel,
    pub(super) elem_act_f32: B::Kernel,
    pub(super) snake_f32: B::Kernel,
    pub(super) nearest_upsample_ct_f32: B::Kernel,
    pub(super) add_ct_f32: B::Kernel,
    pub(super) extract_conv_cache_f32: B::Kernel,
    pub(super) strided_conv1d_f32: B::Kernel,
    pub(super) reflect_pad_left_1_ct_f32: B::Kernel,
    pub(super) conv1d_im2col_f32_to_act: B::Kernel,
    pub(super) gemm_out_to_ct_f32: B::Kernel,
    pub(super) dit_qkv_rope_act_to_cache: B::Kernel,
    pub(super) chunk_causal_flash_sdpa_act: B::Kernel,
    pub(super) snake_beta_f32: B::Kernel,
    pub(super) causal_transconv1d_step_f32: B::Kernel,
    pub(super) transconv1d_col2im: B::Kernel,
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
            adaln_zero_f32: lib.kernel("audio_infer_adaln_zero_f32")?,
            causal_conv1d_step_f32: lib.kernel("audio_infer_causal_conv1d_step_f32")?,
            nsf_sine_source_f32: lib.kernel("audio_infer_nsf_sine_source_f32")?,
            chunk_causal_sdpa_f32: lib.kernel("audio_infer_chunk_causal_sdpa_f32")?,
            adaln_mod_f32_to_act: lib.kernel(&format!("audio_infer_adaln_mod_f32_to_act_{s}"))?,
            adaln_gate_act_to_f32: lib.kernel(&format!("audio_infer_adaln_gate_act_to_f32_{s}"))?,
            dit_qkv_rope_act_to_f32: lib
                .kernel(&format!("audio_infer_dit_qkv_rope_act_to_f32_{s}"))?,
            bhtd_to_btd_f32_to_act: lib
                .kernel(&format!("audio_infer_bhtd_to_btd_f32_to_act_{s}"))?,
            dit_pack_input_act: lib.kernel(&format!("audio_infer_dit_pack_input_act_{s}"))?,
            cfg_euler_step_act: lib.kernel(&format!("audio_infer_cfg_euler_step_act_{s}"))?,
            silu_act: lib.kernel(&format!("audio_infer_silu_act_{s}"))?,
            btd_act_to_f32_bct: lib.kernel(&format!("audio_infer_btd_act_to_f32_bct_{s}"))?,
            bct_add_to_btd_f32: lib.kernel("audio_infer_bct_add_to_btd_f32")?,
            elem_act_f32: lib.kernel("audio_infer_elem_act_f32")?,
            snake_f32: lib.kernel("audio_infer_snake_f32")?,
            nearest_upsample_ct_f32: lib.kernel("audio_infer_nearest_upsample_ct_f32")?,
            add_ct_f32: lib.kernel("audio_infer_add_ct_f32")?,
            extract_conv_cache_f32: lib.kernel("audio_infer_extract_conv_cache_f32")?,
            strided_conv1d_f32: lib.kernel("audio_infer_strided_conv1d_f32")?,
            reflect_pad_left_1_ct_f32: lib.kernel("audio_infer_reflect_pad_left_1_ct_f32")?,
            conv1d_im2col_f32_to_act: lib
                .kernel(&format!("audio_infer_conv1d_im2col_f32_to_act_{s}"))?,
            gemm_out_to_ct_f32: lib.kernel(&format!("audio_infer_gemm_out_to_ct_f32_{s}"))?,
            dit_qkv_rope_act_to_cache: lib
                .kernel(&format!("audio_infer_dit_qkv_rope_act_to_cache_{s}"))?,
            chunk_causal_flash_sdpa_act: lib
                .kernel(&format!("audio_infer_chunk_causal_flash_sdpa_act_{s}"))?,
            snake_beta_f32: lib.kernel("audio_infer_snake_beta_f32")?,
            causal_transconv1d_step_f32: lib.kernel("audio_infer_causal_transconv1d_step_f32")?,
            transconv1d_col2im: lib.kernel(&format!("audio_infer_transconv1d_col2im_{s}"))?,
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

    /// Encodes FP32 `AdaLN-Zero` modulation (`mode=0`) or gated residual add (`mode=1`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `mode > 1`.
    pub fn adaln_zero_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        scale_or_gate: B::View<'_>,
        shift_or_res: B::View<'_>,
        y: B::View<'_>,
        params: AudioInferAdaLnZeroParams,
    ) -> Result<()> {
        if params.rows == 0 || params.dim == 0 {
            return Ok(());
        }
        if params.mode > 1 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::adaln_zero_f32",
                reason: format!("invalid adaln_zero mode {}, expected 0 or 1", params.mode),
            });
        }
        enc.set_kernel(&self.adaln_zero_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, scale_or_gate)?;
        enc.set_buffer(2, shift_or_res)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((params.rows as usize, 1, 1), (32, 1, 1))
    }

    /// Encodes FP32 grouped causal/lookahead 1D convolution with optional explicit boundary cache.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `groups == 0`, `dilation == 0`, `kernel_size == 0`,
    /// or channel counts are not divisible by `groups`.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_step_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        cache: B::View<'_>,
        weight: B::View<'_>,
        bias: B::View<'_>,
        y: B::View<'_>,
        params: AudioInferCausalConv1dParams,
    ) -> Result<()> {
        if params.seq_len == 0 || params.c_out == 0 {
            return Ok(());
        }
        if params.groups == 0
            || params.dilation == 0
            || params.kernel_size == 0
            || !params.c_in.is_multiple_of(params.groups)
            || !params.c_out.is_multiple_of(params.groups)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::causal_conv1d_step_f32",
                reason: format!(
                    "invalid causal conv1d geometry: c_in={}, c_out={}, groups={}, k={}, d={}",
                    params.c_in, params.c_out, params.groups, params.kernel_size, params.dilation
                ),
            });
        }
        let t = params.seq_len as usize;
        let co = params.c_out as usize;
        enc.set_kernel(&self.causal_conv1d_step_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, cache)?;
        enc.set_buffer(2, weight)?;
        enc.set_buffer(3, bias)?;
        enc.set_buffer(4, y)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((t, co, 1), (t.min(64), co.min(4), 1))
    }

    /// Encodes FP32 multi-harmonic NSF sine excitation + voiced/unvoiced mask (`SineGen2`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `upsample_scale == 0` or `n_harmonics == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn nsf_sine_source_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        f0_frames: B::View<'_>,
        phase_cum: B::View<'_>,
        noise_in: B::View<'_>,
        sine_out: B::View<'_>,
        uv_out: B::View<'_>,
        params: AudioInferNsfSineParams,
    ) -> Result<()> {
        if params.n_frames == 0 {
            return Ok(());
        }
        if params.upsample_scale == 0 || params.n_harmonics == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::nsf_sine_source_f32",
                reason: format!(
                    "invalid nsf_sine geometry: upsample_scale={}, n_harmonics={}",
                    params.upsample_scale, params.n_harmonics
                ),
            });
        }
        let total = (params.n_frames as usize).saturating_mul(params.upsample_scale as usize);
        let nh = params.n_harmonics as usize;
        enc.set_kernel(&self.nsf_sine_source_f32)?;
        enc.set_buffer(0, f0_frames)?;
        enc.set_buffer(1, phase_cum)?;
        enc.set_buffer(2, noise_in)?;
        enc.set_buffer(3, sine_out)?;
        enc.set_buffer(4, uv_out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((nh, total, 1), (nh.min(16), total.min(16), 1))
    }

    /// Encodes FP32 bidirectional (`chunk_size=0`) or block-chunk causal (`chunk_size>0`) SDPA
    /// over `[B, H, T, D]` tensors.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0 || head_dim > 128`.
    pub fn chunk_causal_sdpa_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        params: AudioInferChunkCausalSdpaParams,
    ) -> Result<()> {
        if params.batch == 0 || params.seq_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.head_dim == 0 || params.head_dim > 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::chunk_causal_sdpa_f32",
                reason: format!(
                    "invalid chunk_causal_sdpa head_dim={}, expected 1..=128",
                    params.head_dim
                ),
            });
        }
        enc.set_kernel(&self.chunk_causal_sdpa_f32)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups(
            (
                params.n_heads as usize,
                params.seq_len as usize,
                params.batch as usize,
            ),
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
        assert_eq!(offset_of!(AudioInferAdaLnZeroParams, mode), 12);
        assert_eq!(offset_of!(AudioInferCausalConv1dParams, has_bias), 32);
        assert_eq!(offset_of!(AudioInferNsfSineParams, voiced_threshold), 24);
        assert_eq!(offset_of!(AudioInferChunkCausalSdpaParams, scale), 24);
    }
}
