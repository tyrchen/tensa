//! Fused single-batch DiT & HiFT GPU audio inference dispatch primitives (`clade:DES-526`).
//!
//! Eliminates per-block host synchronization and BF16↔FP32 host roundtrips across 22-layer DiT
//! flow matching ODEs and multi-stage `CausalHiFTGenerator` vocoders on both Apple Metal and
//! NVIDIA CUDA.
#![forbid(unsafe_code)]

use std::mem::{align_of, size_of};

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, Result};

use super::infer::{AudioInferAdaLnZeroParams, SharedAudioInferOps};

/// Parameters for `audio_infer_dit_qkv_rope_act_to_f32_*` and
/// `audio_infer_bhtd_to_btd_f32_to_act_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferDitQkvRopeParams {
    /// Batch size (`B`, e.g. `2` for CFG).
    pub batch: u32,
    /// Sequence length (`T`).
    pub seq_len: u32,
    /// Number of attention heads (`H`).
    pub n_heads: u32,
    /// Per-head dimension (`D`, even).
    pub head_dim: u32,
    /// Rotary positional embedding base (`10_000.0`).
    pub rope_theta: f32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_dit_pack_input_act_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferDitPackParams {
    /// Sequence length (`T`).
    pub seq_len: u32,
    /// Mel channel width (`80`).
    pub mel_dim: u32,
    /// Semantic token projection width (`80`).
    pub mu_dim: u32,
    /// Speaker conditioning width (`80`).
    pub spk_dim: u32,
}

/// Parameters for `audio_infer_cfg_euler_step_act_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferCfgEulerParams {
    /// Total mel elements (`seq_len * mel_dim`).
    pub n: u32,
    /// Euler step size `dt`.
    pub dt: f32,
    /// Classifier-free guidance rate (`0.7`).
    pub cfg_rate: f32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_btd_act_to_f32_bct_*` and `audio_infer_bct_add_to_btd_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferBtdBctParams {
    /// Batch size (`B`).
    pub batch: u32,
    /// Sequence length (`T`).
    pub seq_len: u32,
    /// Channel width (`C`).
    pub channels: u32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_elem_act_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferElemActParams {
    /// Element count.
    pub count: u32,
    /// `0`: SiLU, `1`: Mish, `2`: LeakyReLU(`alpha`), `3`: `dst += alpha * src`, `4`: zero-fill.
    pub mode: u32,
    /// Slope (`mode=2`) or scale (`mode=3`).
    pub alpha: f32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_snake_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferSnakeParams {
    /// Channel count (`C`).
    pub channels: u32,
    /// Sequence length (`T`).
    pub seq_len: u32,
}

/// Parameters for `audio_infer_snake_beta_f32` (`clade:RFC-175`, `clade:DES-598`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferSnakeBetaParams {
    /// Channel count (`C`).
    pub channels: u32,
    /// Sequence length (`T`).
    pub seq_len: u32,
    /// `1` if `alpha` and `beta` are stored in log-scale (`exp(alpha)`, `exp(beta)`), `0` linear.
    pub log_scale: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}
const _: () = assert!(size_of::<AudioInferSnakeBetaParams>() == 16);

/// Parameters for `audio_infer_causal_transconv1d_step_f32` (`clade:RFC-175`, `clade:DES-598`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferCausalTransConv1dParams {
    /// Input channels (`C_in`).
    pub c_in: u32,
    /// Output channels (`C_out`).
    pub c_out: u32,
    /// Input temporal length (`T_in`).
    pub t_in: u32,
    /// Transposed convolution kernel width (`K`).
    pub kernel_size: u32,
    /// Temporal upsampling stride (`S`).
    pub stride: u32,
    /// Right causal overlap length (`K - S`).
    pub right_pad: u32,
    /// `1` to add `bias[c_out]` to emitted outputs, `0` otherwise.
    pub has_bias: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}
const _: () = assert!(size_of::<AudioInferCausalTransConv1dParams>() == 32);

/// Parameters for `audio_infer_nearest_upsample_ct_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferUpsampleParams {
    /// Channel count (`C`).
    pub channels: u32,
    /// Input temporal length (`T_in`).
    pub in_len: u32,
    /// Integer nearest-neighbor repeat factor (`stride`).
    pub stride: u32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_add_ct_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferAddCtParams {
    /// Channel count (`C`).
    pub channels: u32,
    /// Destination stride `T_dst`.
    pub dst_t: u32,
    /// Source stride `T_src`.
    pub src_t: u32,
    /// Number of valid frames to accumulate (`min(dst_t, src_t)`).
    pub copy_t: u32,
}

/// Parameters for `audio_infer_extract_conv_cache_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferCacheExtractParams {
    /// Channel count (`C_in`).
    pub c_in: u32,
    /// Total input sequence length (`seq_len`).
    pub seq_len: u32,
    /// Committed frame prefix ending position (`<= seq_len`).
    pub commit_len: u32,
    /// Cache length (`dilation * (kernel_size - 1)`).
    pub cache_len: u32,
    /// `1` if `prev_cache` contains valid prior state when `commit_len < cache_len`.
    pub has_prev: u32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_strided_conv1d_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferStridedConv1dParams {
    /// Input channel count (`C_in`).
    pub c_in: u32,
    /// Output channel count (`C_out`).
    pub c_out: u32,
    /// Input temporal length (`T_in`).
    pub t_in: u32,
    /// Output temporal length (`T_out`).
    pub t_out: u32,
    /// Kernel size (`K`).
    pub kernel_size: u32,
    /// Temporal downsample stride (`S`).
    pub stride: u32,
    /// Left causal padding (`left_pad`).
    pub left_pad: u32,
}

/// Parameters for `audio_infer_reflect_pad_left_1_ct_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferReflectPad1Params {
    /// Channel count (`C`).
    pub channels: u32,
    /// Input temporal length (`T`). Output has length `T + 1`.
    pub seq_len: u32,
}

/// Parameters for `audio_infer_conv1d_im2col_f32_to_act_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferConv1dIm2ColParams {
    /// Input channels in the active group (`c_in_group`).
    pub c_in: u32,
    /// Full sequence length of `x`.
    pub seq_len: u32,
    /// Starting output frame of this tile (`0..seq_len`).
    pub t_start: u32,
    /// Number of output frames in this tile (`M = t_count`).
    pub t_count: u32,
    /// Causal or right-lookahead cache length (`0` for zero padding).
    pub cache_len: u32,
    /// Convolution kernel width (`K`).
    pub kernel_size: u32,
    /// Convolution dilation (`>= 1`).
    pub dilation: u32,
    /// `0`: left-causal `[cache, x]`; `1`: right-lookahead `[x, cache]`.
    pub right_pad: u32,
}

/// Parameters for `audio_infer_gemm_out_to_ct_f32_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferGemmOutToCtParams {
    /// Output channels in the active group (`c_out_group`).
    pub c_out: u32,
    /// Full sequence length of destination `y_ct`.
    pub seq_len: u32,
    /// Starting output frame of this tile (`0..seq_len`).
    pub t_start: u32,
    /// Number of output frames in this tile (`M = t_count`).
    pub t_count: u32,
    /// `1` to add `bias[oc]`, `0` otherwise.
    pub has_bias: u32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_dit_qkv_rope_act_to_cache_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferDitQkvCacheParams {
    /// Batch size (`B`, e.g. `2` for CFG).
    pub batch: u32,
    /// Query sequence length for this step (`q_len`).
    pub q_len: u32,
    /// Stride (capacity in frames) of `k_cache` and `v_cache`.
    pub kv_stride: u32,
    /// Starting position offset in the KV cache (`q_offset`).
    pub q_offset: u32,
    /// Number of attention heads (`H`).
    pub n_heads: u32,
    /// Per-head dimension (`D`, even, `<= 128`).
    pub head_dim: u32,
    /// Rotary positional embedding base (`10_000.0`).
    pub rope_theta: f32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_chunk_causal_flash_sdpa_act_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferFlashChunkSdpaParams {
    /// Batch size (`B`).
    pub batch: u32,
    /// Query length (`q_len`).
    pub q_len: u32,
    /// Total valid KV length (`kv_len <= kv_stride`).
    pub kv_len: u32,
    /// Stride (capacity in frames) of `k_cache` and `v_cache`.
    pub kv_stride: u32,
    /// Starting global position of queries (`q_offset`, `q_offset + q_len <= kv_len`).
    pub q_offset: u32,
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
}

const _: () = {
    assert!(
        size_of::<AudioInferReflectPad1Params>() == 8
            && align_of::<AudioInferReflectPad1Params>() == 4
    );
    assert!(
        size_of::<AudioInferConv1dIm2ColParams>() == 32
            && align_of::<AudioInferConv1dIm2ColParams>() == 4
    );
    assert!(
        size_of::<AudioInferGemmOutToCtParams>() == 24
            && align_of::<AudioInferGemmOutToCtParams>() == 4
    );
    assert!(
        size_of::<AudioInferDitQkvCacheParams>() == 32
            && align_of::<AudioInferDitQkvCacheParams>() == 4
    );
    assert!(
        size_of::<AudioInferFlashChunkSdpaParams>() == 40
            && align_of::<AudioInferFlashChunkSdpaParams>() == 4
    );
    assert!(
        size_of::<AudioInferStridedConv1dParams>() == 28
            && align_of::<AudioInferStridedConv1dParams>() == 4
    );
    assert!(
        size_of::<AudioInferDitQkvRopeParams>() == 24
            && align_of::<AudioInferDitQkvRopeParams>() == 4
    );
    assert!(
        size_of::<AudioInferDitPackParams>() == 16 && align_of::<AudioInferDitPackParams>() == 4
    );
    assert!(
        size_of::<AudioInferCfgEulerParams>() == 16 && align_of::<AudioInferCfgEulerParams>() == 4
    );
    assert!(size_of::<AudioInferBtdBctParams>() == 16 && align_of::<AudioInferBtdBctParams>() == 4);
    assert!(
        size_of::<AudioInferElemActParams>() == 16 && align_of::<AudioInferElemActParams>() == 4
    );
    assert!(size_of::<AudioInferSnakeParams>() == 8 && align_of::<AudioInferSnakeParams>() == 4);
    assert!(
        size_of::<AudioInferUpsampleParams>() == 16 && align_of::<AudioInferUpsampleParams>() == 4
    );
    assert!(size_of::<AudioInferAddCtParams>() == 16 && align_of::<AudioInferAddCtParams>() == 4);
    assert!(
        size_of::<AudioInferCacheExtractParams>() == 24
            && align_of::<AudioInferCacheExtractParams>() == 4
    );
};

impl<B: Backend> SharedAudioInferOps<B> {
    /// Encodes FP32 LayerNorm + AdaLN modulation writing directly to `ActT` (`BF16`/`F16`).
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn adaln_mod_f32_to_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_f32: B::View<'_>,
        scale_act: B::View<'_>,
        shift_act: B::View<'_>,
        y_act: B::View<'_>,
        params: AudioInferAdaLnZeroParams,
    ) -> Result<()> {
        if params.rows == 0 || params.dim == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.adaln_mod_f32_to_act)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, scale_act)?;
        enc.set_buffer(2, shift_act)?;
        enc.set_buffer(3, y_act)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((params.rows as usize, 1, 1), (32, 1, 1))
    }

    /// Encodes gated residual add reading `delta` and `gate` in `ActT` and accumulating into FP32.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn adaln_gate_act_to_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        delta_act: B::View<'_>,
        gate_act: B::View<'_>,
        residual_f32: B::View<'_>,
        y_f32: B::View<'_>,
        params: AudioInferAdaLnZeroParams,
    ) -> Result<()> {
        if params.rows == 0 || params.dim == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.adaln_gate_act_to_f32)?;
        enc.set_buffer(0, delta_act)?;
        enc.set_buffer(1, gate_act)?;
        enc.set_buffer(2, residual_f32)?;
        enc.set_buffer(3, y_f32)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((params.rows as usize, 1, 1), (32, 1, 1))
    }

    /// Unpacks `qkv_act [B*T, 3*H*D]` to `[B, H, T, D]` FP32 `q, k, v` with interleaved RoPE.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or odd.
    pub fn dit_qkv_rope_act_to_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        qkv_act: B::View<'_>,
        q_out: B::View<'_>,
        k_out: B::View<'_>,
        v_out: B::View<'_>,
        params: AudioInferDitQkvRopeParams,
    ) -> Result<()> {
        if params.batch == 0 || params.seq_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.head_dim == 0 || !params.head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::dit_qkv_rope_act_to_f32",
                reason: format!(
                    "head_dim must be positive and even, got {}",
                    params.head_dim
                ),
            });
        }
        let half_d = (params.head_dim / 2) as usize;
        let t = params.seq_len as usize;
        let bh = (params.batch as usize).saturating_mul(params.n_heads as usize);
        enc.set_kernel(&self.dit_qkv_rope_act_to_f32)?;
        enc.set_buffer(0, qkv_act)?;
        enc.set_buffer(1, q_out)?;
        enc.set_buffer(2, k_out)?;
        enc.set_buffer(3, v_out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((half_d, t, bh), (half_d.min(32), t.min(8), 1))
    }

    /// Transposes `[B, H, T, D]` FP32 SDPA output into `[B*T, H*D]` `ActT` (`BF16`/`F16`).
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn bhtd_to_btd_f32_to_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_f32: B::View<'_>,
        dst_act: B::View<'_>,
        params: AudioInferDitQkvRopeParams,
    ) -> Result<()> {
        if params.batch == 0 || params.seq_len == 0 || params.n_heads == 0 || params.head_dim == 0 {
            return Ok(());
        }
        let d = params.head_dim as usize;
        let t = params.seq_len as usize;
        let bh = (params.batch as usize).saturating_mul(params.n_heads as usize);
        enc.set_kernel(&self.bhtd_to_btd_f32_to_act)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_act)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((d, t, bh), (d.min(32), t.min(8), 1))
    }

    /// Packs `[x_mel, cond, mu, spks]` (batch 0) and `[x_mel, 0, 0, 0]` (batch 1) into `ActT`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn dit_pack_input_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_mel: B::View<'_>,
        cond: B::View<'_>,
        mu: B::View<'_>,
        spks: B::View<'_>,
        cat_out: B::View<'_>,
        params: AudioInferDitPackParams,
    ) -> Result<()> {
        let in_cat = (2 * params.mel_dim + params.mu_dim + params.spk_dim) as usize;
        if params.seq_len == 0 || in_cat == 0 {
            return Ok(());
        }
        let t = params.seq_len as usize;
        enc.set_kernel(&self.dit_pack_input_act)?;
        enc.set_buffer(0, x_mel)?;
        enc.set_buffer(1, cond)?;
        enc.set_buffer(2, mu)?;
        enc.set_buffer(3, spks)?;
        enc.set_buffer(4, cat_out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((in_cat, t, 2), (in_cat.min(64), t.min(4), 1))
    }

    /// Applies one classifier-free guidance Euler ODE update `x += dt * ((1+cfg)*vc - cfg*vu)`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn cfg_euler_step_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        v_both_act: B::View<'_>,
        x_mel_f32: B::View<'_>,
        params: AudioInferCfgEulerParams,
    ) -> Result<()> {
        if params.n == 0 {
            return Ok(());
        }
        let n = params.n as usize;
        enc.set_kernel(&self.cfg_euler_step_act)?;
        enc.set_buffer(0, v_both_act)?;
        enc.set_buffer(1, x_mel_f32)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Applies in-place SiLU activation on `count` `ActT` elements.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn silu_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_act: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let n = count as usize;
        enc.set_kernel(&self.silu_act)?;
        enc.set_buffer(0, x_act)?;
        enc.set_bytes(1, &count)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Widens `src_act [B, T, C]` to both `dst_btd_f32 [B, T, C]` and `dst_bct_f32 [B, C, T]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn btd_act_to_f32_bct<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_act: B::View<'_>,
        dst_btd_f32: B::View<'_>,
        dst_bct_f32: B::View<'_>,
        params: AudioInferBtdBctParams,
    ) -> Result<()> {
        if params.batch == 0 || params.seq_len == 0 || params.channels == 0 {
            return Ok(());
        }
        let c = params.channels as usize;
        let t = params.seq_len as usize;
        let b = params.batch as usize;
        enc.set_kernel(&self.btd_act_to_f32_bct)?;
        enc.set_buffer(0, src_act)?;
        enc.set_buffer(1, dst_btd_f32)?;
        enc.set_buffer(2, dst_bct_f32)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((c, t, b), (c.min(64), t.min(4), 1))
    }

    /// Transposes `src_bct [B, C, T]` and accumulates it into `dst_btd [B, T, C]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn bct_add_to_btd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_bct_f32: B::View<'_>,
        dst_btd_f32: B::View<'_>,
        params: AudioInferBtdBctParams,
    ) -> Result<()> {
        if params.batch == 0 || params.seq_len == 0 || params.channels == 0 {
            return Ok(());
        }
        let c = params.channels as usize;
        let t = params.seq_len as usize;
        let b = params.batch as usize;
        enc.set_kernel(&self.bct_add_to_btd_f32)?;
        enc.set_buffer(0, src_bct_f32)?;
        enc.set_buffer(1, dst_btd_f32)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((c, t, b), (c.min(64), t.min(4), 1))
    }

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

    /// Unpacks `qkv [B*q_len, 3*H*D]` `ActT` with RoPE at `q_offset + t` directly into `ActT`
    /// `q_out [B, H, q_len, D]` and `k_cache/v_cache [B, H, kv_stride, D]` at `[q_offset..]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or odd.
    pub fn dit_qkv_rope_act_to_cache<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        qkv_act: B::View<'_>,
        q_out: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: AudioInferDitQkvCacheParams,
    ) -> Result<()> {
        if params.batch == 0 || params.q_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.head_dim == 0 || !params.head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::dit_qkv_rope_act_to_cache",
                reason: format!(
                    "head_dim must be positive and even, got {}",
                    params.head_dim
                ),
            });
        }
        let half_d = (params.head_dim / 2) as usize;
        let t = params.q_len as usize;
        let bh = (params.batch as usize).saturating_mul(params.n_heads as usize);
        enc.set_kernel(&self.dit_qkv_rope_act_to_cache)?;
        enc.set_buffer(0, qkv_act)?;
        enc.set_buffer(1, q_out)?;
        enc.set_buffer(2, k_cache)?;
        enc.set_buffer(3, v_cache)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((half_d, t, bh), (half_d.min(32), t.min(8), 1))
    }

    /// Threadgroup-tiled FlashAttention chunk-causal SDPA reading `ActT` Q/K/V cache and writing
    /// `[B * q_len, H * D]` `ActT` directly (fused transpose + KV cache support).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0 || head_dim > 128`.
    pub fn chunk_causal_flash_sdpa_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q_act: B::View<'_>,
        k_cache_act: B::View<'_>,
        v_cache_act: B::View<'_>,
        out_btd_act: B::View<'_>,
        params: AudioInferFlashChunkSdpaParams,
    ) -> Result<()> {
        if params.batch == 0 || params.q_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.head_dim == 0 || params.head_dim > 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::chunk_causal_flash_sdpa_act",
                reason: format!("head_dim must be in 1..=128, got {}", params.head_dim),
            });
        }
        enc.set_kernel(&self.chunk_causal_flash_sdpa_act)?;
        enc.set_buffer(0, q_act)?;
        enc.set_buffer(1, k_cache_act)?;
        enc.set_buffer(2, v_cache_act)?;
        enc.set_buffer(3, out_btd_act)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups(
            (
                params.n_heads as usize,
                params.q_len as usize,
                params.batch as usize,
            ),
            (32, 1, 1),
        )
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

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;

    #[test]
    fn fused_audio_infer_param_offsets_match_shader_abi() {
        assert_eq!(offset_of!(AudioInferDitQkvRopeParams, rope_theta), 16);
        assert_eq!(offset_of!(AudioInferDitPackParams, spk_dim), 12);
        assert_eq!(offset_of!(AudioInferCfgEulerParams, cfg_rate), 8);
        assert_eq!(offset_of!(AudioInferBtdBctParams, channels), 8);
        assert_eq!(offset_of!(AudioInferElemActParams, alpha), 8);
        assert_eq!(offset_of!(AudioInferSnakeParams, seq_len), 4);
        assert_eq!(offset_of!(AudioInferUpsampleParams, stride), 8);
        assert_eq!(offset_of!(AudioInferAddCtParams, copy_t), 12);
        assert_eq!(offset_of!(AudioInferCacheExtractParams, has_prev), 16);
    }
}
