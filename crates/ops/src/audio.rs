//! Backend-neutral GPU multimodal & audio training compute dispatchers
//! (`clade:RFC-146`, `clade:DES-481`).
//!
//! [`SharedAudioOps<B>`] binds all Stage-D multimodal training kernels from `TENSA_OPS_METALLIB`
//! (Apple Metal 2/3/4) or `TENSA_OPS_CUDA_BUNDLE` (NVIDIA CUDA) with static monomorphization and
//! zero heap allocations on the hot path:
//! - Tiled FP32 GEMM (`NT` / `NN` / `TN`) + bias column reduction
//! - Channel-last Depthwise Conv1d (`fwd`, `bwd_dx`, atomic-free `bwd_dw`)
//! - 1D & 2D `im2col` / atomic-free `col2im` + `WeightNorm` (`fwd` / `bwd`)
//! - FP32 `LayerNorm`, `RMSNorm`, `GELU`, `SiLU`, `SwiGLU`, `LeakyReLU`, fused `ResidualScaleAdd`
//! - FP32 `RoPE` & FullBidir `SDPA` (`fwd`, `bwd_dq`, `bwd_dkv`)
//! - Shared-memory Batched Radix-2 `STFT` / `iSTFT` (`fwd` & exact adjoint `bwd`) + Vocos head
//! - `LengthRegulator` (`fwd` & atomic-free segment-sum `bwd`) + L1 / SmoothL1 / Hinge / SpecMag
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, BackendError, KernelEncoder, KernelLibrary, Result};

/// `#[repr(C)]` parameters for [`SharedAudioOps::gemm_nt`], [`SharedAudioOps::gemm_nn`], and
/// [`SharedAudioOps::gemm_tn`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AudioGemmParams {
    /// Output row count `M`.
    pub m: u32,
    /// Reduction dimension `K`.
    pub k: u32,
    /// Output column count `N`.
    pub n: u32,
    /// `1` when adding optional bias `[N]` in `gemm_nt`, `0` otherwise.
    pub has_bias: u32,
    /// Matrix product scale.
    pub alpha: f32,
    /// Destination accumulate scale (`0.0` overwrite, `1.0` add).
    pub beta: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for channel-last depthwise Conv1d kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Conv1dDwParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Sequence length `T`.
    pub t_len: u32,
    /// Channel count `C`.
    pub channels: u32,
    /// Convolution kernel width `K`.
    pub kernel_size: u32,
    /// Symmetric zero-padding size.
    pub pad: u32,
    /// `1` if bias is active, `0` otherwise.
    pub has_bias: u32,
    /// Destination accumulate scale (`0.0` overwrite, `1.0` add).
    pub beta: f32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// `#[repr(C)]` parameters for 1D `im2col` / `col2im`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Im2Col1dParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Input length `T_in`.
    pub t_in: u32,
    /// Input channel count `C_in`.
    pub c_in: u32,
    /// Kernel size `K`.
    pub kernel_size: u32,
    /// Stride.
    pub stride: u32,
    /// Zero padding on each side.
    pub pad: u32,
    /// Dilation.
    pub dilation: u32,
    /// Output length `T_out`.
    pub t_out: u32,
}

/// `#[repr(C)]` parameters for 2D `im2col` / `col2im`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Im2Col2dParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Input channels `C_in`.
    pub c_in: u32,
    /// Input height.
    pub h_in: u32,
    /// Input width.
    pub w_in: u32,
    /// Kernel height.
    pub kh: u32,
    /// Kernel width.
    pub kw: u32,
    /// Vertical stride.
    pub sh: u32,
    /// Horizontal stride.
    pub sw: u32,
    /// Vertical padding.
    pub ph: u32,
    /// Horizontal padding.
    pub pw: u32,
    /// Output height.
    pub h_out: u32,
    /// Output width.
    pub w_out: u32,
}

/// `#[repr(C)]` parameters for per-channel `InstanceNorm1d` / `AdaIN1d` over time `T`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AdaIn1dParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Time length `T`.
    pub t_len: u32,
    /// Channel width `C`.
    pub channels: u32,
    /// `1` for StyleTTS2/Kokoro `(1 + gamma) * norm(x) + beta`, `0` for standard `gamma * norm(x)
    /// + beta`.
    pub add_one: u32,
    /// Normalization variance epsilon (`1e-5`).
    pub eps: f32,
    /// Alignment padding.
    pub _pad0: f32,
    /// Alignment padding.
    pub _pad1: f32,
    /// Alignment padding.
    pub _pad2: f32,
}

/// `#[repr(C)]` parameters for `WeightNorm` kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WeightNormParams {
    /// Number of output channels `C_out`.
    pub out_c: u32,
    /// Elements per output channel (`C_in * KH * KW`).
    pub fan_in: u32,
    /// Numerical stability epsilon.
    pub eps: f32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// `#[repr(C)]` parameters for `LayerNorm`, `RMSNorm`, and column-reduction kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NormParams {
    /// Number of rows.
    pub rows: u32,
    /// Number of columns.
    pub cols: u32,
    /// Epsilon (for norm kernels).
    pub eps: f32,
    /// Destination accumulate scale.
    pub beta: f32,
}

/// `#[repr(C)]` parameters for elementwise activation and loss kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ElemParams {
    /// Number of elements.
    pub n: u32,
    /// Kernel-specific scalar (e.g. negative slope, loss scale, eps).
    pub param: f32,
    /// Secondary scalar (e.g. Huber beta, hinge sign, accumulate beta).
    pub beta: f32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// `#[repr(C)]` parameters for fused `ResidualScaleAdd` kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ResScaleParams {
    /// Number of rows (`B * T`).
    pub rows: u32,
    /// Channel width `C`.
    pub cols: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for FP32 RoPE kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AudioRopeParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Sequence length `T`.
    pub t_len: u32,
    /// Attention head count `H`.
    pub heads: u32,
    /// Per-head dimension `D` (even).
    pub head_dim: u32,
}

/// `#[repr(C)]` parameters for FP32 FullBidir SDPA kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AudioSdpaParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Sequence length `T`.
    pub t_len: u32,
    /// Attention head count `H`.
    pub heads: u32,
    /// Per-head dimension `D <= 64`.
    pub head_dim: u32,
    /// Attention scale `1 / sqrt(D)`.
    pub scale: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for batched shared-memory Radix-2 STFT / iSTFT kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StftParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Waveform sample length `L`.
    pub wav_len: u32,
    /// FFT size (`256`, `512`, `1024`, or `2048`).
    pub n_fft: u32,
    /// Hop length in samples.
    pub hop: u32,
    /// Number of frames `T_s`.
    pub n_frames: u32,
    /// Single-sided frequency bin count `n_fft / 2 + 1`.
    pub n_freq: u32,
    /// `log2(n_fft)`.
    pub log2_n: u32,
    /// `1` for PyTorch-matching `center=True` reflect padding, `0` for uncentered.
    pub center: u32,
}

/// `#[repr(C)]` parameters for Vocos magnitude/phase synthesis head.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VocosHeadParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Frame count `T`.
    pub t_len: u32,
    /// Single-sided frequency bin count `F`.
    pub n_freq: u32,
    /// Minimum clamped log magnitude.
    pub min_log: f32,
    /// Maximum clamped log magnitude.
    pub max_log: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for `LengthRegulator` forward & segment-sum backward.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LengthRegParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Phoneme sequence length `P`.
    pub p_len: u32,
    /// Frame sequence length `T`.
    pub t_len: u32,
    /// Feature dimension `D`.
    pub dim: u32,
}

/// `#[repr(C)]` parameters for GPU log-Mel clamp & crop.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MelCropParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Full STFT frame count.
    pub n_frames: u32,
    /// Cropped frame count `wav_len / hop`.
    pub t_out: u32,
    /// Mel channel count.
    pub n_mel: u32,
    /// Clamp floor before `ln`.
    pub min_val: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for fused multi-resolution STFT loss reduction and gradients.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpecLossParams {
    /// Total magnitude elements (`B * n_frames * n_freq`).
    pub mag_len: u32,
    /// Total Mel elements (`B * n_frames * n_mels`).
    pub mel_len: u32,
    /// External scalar loss weight.
    pub loss_weight: f32,
    /// Number of STFT resolutions.
    pub n_res: f32,
}

/// `#[repr(C)]` parameters for 4D NHWC <-> NCHW layout transpose.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Layout4dParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Channel count `C`.
    pub c: u32,
    /// Height `H`.
    pub h: u32,
    /// Width `W`.
    pub w: u32,
}

/// `#[repr(C)]` parameters for MRD log-power spectrum transform.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PowerSpecParams {
    /// Batch size `B`.
    pub batch: u32,
    /// STFT frame count.
    pub n_frames: u32,
    /// Frequency bin count.
    pub n_freq: u32,
    /// Power epsilon (`1e-5`).
    pub eps: f32,
    /// Log scale (`0.25`).
    pub scale: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for MPD 1D right reflect-padding.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Pad1dParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Original waveform length.
    pub wav_len: u32,
    /// Padded length (multiple of period).
    pub out_len: u32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// `#[repr(C)]` parameters for Split-K GEMM TN and Split-K bias backward.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SplitKGemmParams {
    /// Output row count `M` (1 for bias reduction).
    pub m: u32,
    /// Reduction dimension `K` (rows for bias reduction).
    pub k: u32,
    /// Output column count `N`.
    pub n: u32,
    /// Number of parallel K-splits.
    pub splits: u32,
    /// Matrix product scale.
    pub alpha: f32,
    /// Destination accumulate scale.
    pub beta: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for zero-materialization Implicit-GEMM Conv2d kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ImplicitConv2dParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Input channels `C_in`.
    pub c_in: u32,
    /// Output channels `C_out`.
    pub c_out: u32,
    /// Input height.
    pub h_in: u32,
    /// Input width.
    pub w_in: u32,
    /// Kernel height.
    pub kh: u32,
    /// Kernel width.
    pub kw: u32,
    /// Vertical stride.
    pub sh: u32,
    /// Horizontal stride.
    pub sw: u32,
    /// Vertical padding.
    pub ph: u32,
    /// Horizontal padding.
    pub pw: u32,
    /// Output height.
    pub h_out: u32,
    /// Output width.
    pub w_out: u32,
    /// Split-K slices for backward `dw` and NCHW bias backward.
    pub splits: u32,
    /// `1` to fuse LeakyReLU output into `act_nchw`, `0` otherwise.
    pub has_act: u32,
    /// Negative slope for fused LeakyReLU (`0.1`).
    pub act_slope: f32,
}

/// `#[repr(C)]` parameters for per-parameter GPU L2 norm squared reduction.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ParamNormParams {
    /// Number of FP32 elements in parameter gradient.
    pub count: u32,
    /// Output slot index in `out_norms`.
    pub slot: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for device-side global grad-norm clip scale computation.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GradScaleParams {
    /// Number of parameters reduced in `in_norms`.
    pub num_params: u32,
    /// Maximum L2 norm (`<= 0.0` disables clipping).
    pub max_grad_norm: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for device-scaled zero-sync FP32 AdamW.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AudioAdamWParams {
    /// Number of FP32 elements.
    pub count: u32,
    /// Learning rate.
    pub lr: f32,
    /// AdamW beta1.
    pub beta1: f32,
    /// AdamW beta2.
    pub beta2: f32,
    /// AdamW epsilon.
    pub eps: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Bias correction `1 - beta1^t`.
    pub bc1: f32,
    /// Bias correction `1 - beta2^t`.
    pub bc2: f32,
}

/// `#[repr(C)]` parameters for GPU embedding + domain broadcast kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmbedDomParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Sequence length `S`.
    pub seq_len: u32,
    /// Feature width `D`.
    pub dim: u32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// Pre-compiled Stage-D multimodal & audio training kernels bound to a [`Backend`].
pub struct SharedAudioOps<B: Backend> {
    gemm_nt: B::Kernel,
    gemm_nn: B::Kernel,
    gemm_tn: B::Kernel,
    bias_bwd: B::Kernel,
    conv1d_dw_fwd: B::Kernel,
    conv1d_dw_bwd_dx: B::Kernel,
    conv1d_dw_bwd_dw: B::Kernel,
    im2col_1d: B::Kernel,
    col2im_1d: B::Kernel,
    im2col_2d: B::Kernel,
    col2im_2d: B::Kernel,
    weight_norm_fwd: B::Kernel,
    weight_norm_bwd: B::Kernel,
    layernorm_fwd: B::Kernel,
    layernorm_bwd_dx: B::Kernel,
    layernorm_bwd_dw: B::Kernel,
    rmsnorm_fwd: B::Kernel,
    rmsnorm_bwd_dx: B::Kernel,
    rmsnorm_bwd_dw: B::Kernel,
    gelu_fwd: B::Kernel,
    gelu_bwd: B::Kernel,
    silu_fwd: B::Kernel,
    silu_bwd: B::Kernel,
    swiglu_fwd: B::Kernel,
    swiglu_bwd: B::Kernel,
    leaky_relu_fwd: B::Kernel,
    leaky_relu_bwd: B::Kernel,
    res_scale_add_fwd: B::Kernel,
    res_scale_add_bwd_dy: B::Kernel,
    res_scale_add_bwd_dg: B::Kernel,
    rope_fwd: B::Kernel,
    rope_bwd: B::Kernel,
    sdpa_fwd: B::Kernel,
    sdpa_bwd_dq: B::Kernel,
    sdpa_bwd_dkv: B::Kernel,
    stft_fwd: B::Kernel,
    stft_bwd_frames: B::Kernel,
    ola_reflect_gather: B::Kernel,
    istft_fwd_frames: B::Kernel,
    istft_ola: B::Kernel,
    istft_bwd: B::Kernel,
    vocos_head_fwd: B::Kernel,
    vocos_head_bwd: B::Kernel,
    len_reg_fwd: B::Kernel,
    len_reg_bwd: B::Kernel,
    l1_loss: B::Kernel,
    smooth_l1_loss: B::Kernel,
    hinge_disc: B::Kernel,
    spec_mag_fwd: B::Kernel,
    spec_mag_bwd: B::Kernel,
    axpby: B::Kernel,
    qkv_split: B::Kernel,
    qkv_merge: B::Kernel,
    log_mel_crop: B::Kernel,
    spec_stats: B::Kernel,
    spec_grad_mag: B::Kernel,
    spec_grad_mel: B::Kernel,
    nhwc_to_nchw: B::Kernel,
    nchw_to_nhwc: B::Kernel,
    power_log_spec_fwd: B::Kernel,
    power_log_spec_bwd: B::Kernel,
    reflect_pad_1d_fwd: B::Kernel,
    reflect_pad_1d_bwd: B::Kernel,
    l1_grad_acc: B::Kernel,
    mean_reduce: B::Kernel,
    l1_mean_reduce: B::Kernel,
    fill: B::Kernel,
    gemm_tn_splitk: B::Kernel,
    splitk_reduce: B::Kernel,
    bias_bwd_splitk: B::Kernel,
    spec_stats_p1: B::Kernel,
    spec_stats_p2: B::Kernel,
    conv2d_implicit_fwd: B::Kernel,
    conv2d_implicit_bwd_dw_splitk: B::Kernel,
    conv2d_implicit_bwd_dx: B::Kernel,
    conv2d_implicit_fwd_f16acc: B::Kernel,
    conv2d_implicit_bwd_dw_splitk_f16acc: B::Kernel,
    conv2d_implicit_bwd_dx_f16acc: B::Kernel,
    bias_bwd_nchw_splitk: B::Kernel,
    param_norm_sq: B::Kernel,
    grad_scale_compute: B::Kernel,
    adamw_devscale: B::Kernel,
    sdpa_flash_fwd: B::Kernel,
    sdpa_flash_bwd_dq: B::Kernel,
    sdpa_flash_bwd_dkv: B::Kernel,
    gemm_nt_gelu: B::Kernel,
    gemm_nt_res_scale: B::Kernel,
    stft_fwd_mag: B::Kernel,
    embed_dom_fwd: B::Kernel,
    add_dom: B::Kernel,
    col2im_1d_bias: B::Kernel,
    snake1d_fwd: B::Kernel,
    snake1d_bwd_dx: B::Kernel,
    snake1d_bwd_dalpha: B::Kernel,
    lsgan: B::Kernel,
    pad_last_frame_fwd: B::Kernel,
    pad_last_frame_bwd: B::Kernel,
    ada_mod_fwd: B::Kernel,
    ada_mod_bwd: B::Kernel,
    ada_gate_res_fwd: B::Kernel,
    ada_gate_res_bwd: B::Kernel,
    bce_logits: B::Kernel,
    adain1d_fwd: B::Kernel,
    adain1d_bwd: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedAudioOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedAudioOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedAudioOps<B> {
    /// Resolves all Stage-D multimodal/audio training kernels from a loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing or fails pipeline compilation.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            gemm_nt: lib.kernel("audio_f32_gemm_nt")?,
            gemm_nn: lib.kernel("audio_f32_gemm_nn")?,
            gemm_tn: lib.kernel("audio_f32_gemm_tn")?,
            bias_bwd: lib.kernel("audio_bias_bwd_f32")?,
            conv1d_dw_fwd: lib.kernel("audio_conv1d_dw_fwd_f32")?,
            conv1d_dw_bwd_dx: lib.kernel("audio_conv1d_dw_bwd_dx_f32")?,
            conv1d_dw_bwd_dw: lib.kernel("audio_conv1d_dw_bwd_dw_f32")?,
            im2col_1d: lib.kernel("audio_im2col_1d_f32")?,
            col2im_1d: lib.kernel("audio_col2im_1d_f32")?,
            im2col_2d: lib.kernel("audio_im2col_2d_f32")?,
            col2im_2d: lib.kernel("audio_col2im_2d_f32")?,
            weight_norm_fwd: lib.kernel("audio_weight_norm_fwd_f32")?,
            weight_norm_bwd: lib.kernel("audio_weight_norm_bwd_f32")?,
            layernorm_fwd: lib.kernel("audio_layernorm_fwd_f32")?,
            layernorm_bwd_dx: lib.kernel("audio_layernorm_bwd_dx_f32")?,
            layernorm_bwd_dw: lib.kernel("audio_layernorm_bwd_dw_f32")?,
            rmsnorm_fwd: lib.kernel("audio_rmsnorm_fwd_f32")?,
            rmsnorm_bwd_dx: lib.kernel("audio_rmsnorm_bwd_dx_f32")?,
            rmsnorm_bwd_dw: lib.kernel("audio_rmsnorm_bwd_dw_f32")?,
            gelu_fwd: lib.kernel("audio_gelu_fwd_f32")?,
            gelu_bwd: lib.kernel("audio_gelu_bwd_f32")?,
            silu_fwd: lib.kernel("audio_silu_fwd_f32")?,
            silu_bwd: lib.kernel("audio_silu_bwd_f32")?,
            swiglu_fwd: lib.kernel("audio_swiglu_fwd_f32")?,
            swiglu_bwd: lib.kernel("audio_swiglu_bwd_f32")?,
            leaky_relu_fwd: lib.kernel("audio_leaky_relu_fwd_f32")?,
            leaky_relu_bwd: lib.kernel("audio_leaky_relu_bwd_f32")?,
            res_scale_add_fwd: lib.kernel("audio_res_scale_add_fwd_f32")?,
            res_scale_add_bwd_dy: lib.kernel("audio_res_scale_add_bwd_dy_f32")?,
            res_scale_add_bwd_dg: lib.kernel("audio_res_scale_add_bwd_dg_f32")?,
            rope_fwd: lib.kernel("audio_rope_fwd_f32")?,
            rope_bwd: lib.kernel("audio_rope_bwd_f32")?,
            sdpa_fwd: lib.kernel("audio_sdpa_fwd_f32")?,
            sdpa_bwd_dq: lib.kernel("audio_sdpa_bwd_dq_f32")?,
            sdpa_bwd_dkv: lib.kernel("audio_sdpa_bwd_dkv_f32")?,
            stft_fwd: lib.kernel("audio_stft_fwd_f32")?,
            stft_bwd_frames: lib.kernel("audio_stft_bwd_frames_f32")?,
            ola_reflect_gather: lib.kernel("audio_ola_reflect_gather_f32")?,
            istft_fwd_frames: lib.kernel("audio_istft_fwd_frames_f32")?,
            istft_ola: lib.kernel("audio_istft_ola_f32")?,
            istft_bwd: lib.kernel("audio_istft_bwd_f32")?,
            vocos_head_fwd: lib.kernel("audio_vocos_head_fwd_f32")?,
            vocos_head_bwd: lib.kernel("audio_vocos_head_bwd_f32")?,
            len_reg_fwd: lib.kernel("audio_len_reg_fwd_f32")?,
            len_reg_bwd: lib.kernel("audio_len_reg_bwd_f32")?,
            l1_loss: lib.kernel("audio_l1_loss_f32")?,
            smooth_l1_loss: lib.kernel("audio_smooth_l1_loss_f32")?,
            hinge_disc: lib.kernel("audio_hinge_disc_f32")?,
            spec_mag_fwd: lib.kernel("audio_spec_mag_fwd_f32")?,
            spec_mag_bwd: lib.kernel("audio_spec_mag_bwd_f32")?,
            axpby: lib.kernel("audio_axpby_f32")?,
            qkv_split: lib.kernel("audio_qkv_split_f32")?,
            qkv_merge: lib.kernel("audio_qkv_merge_f32")?,
            log_mel_crop: lib.kernel("audio_log_mel_crop_f32")?,
            spec_stats: lib.kernel("audio_spec_stats_f32")?,
            spec_grad_mag: lib.kernel("audio_spec_grad_mag_f32")?,
            spec_grad_mel: lib.kernel("audio_spec_grad_mel_f32")?,
            nhwc_to_nchw: lib.kernel("audio_nhwc_to_nchw_f32")?,
            nchw_to_nhwc: lib.kernel("audio_nchw_to_nhwc_f32")?,
            power_log_spec_fwd: lib.kernel("audio_power_log_spec_fwd_f32")?,
            power_log_spec_bwd: lib.kernel("audio_power_log_spec_bwd_f32")?,
            reflect_pad_1d_fwd: lib.kernel("audio_reflect_pad_1d_fwd_f32")?,
            reflect_pad_1d_bwd: lib.kernel("audio_reflect_pad_1d_bwd_f32")?,
            l1_grad_acc: lib.kernel("audio_l1_grad_acc_f32")?,
            mean_reduce: lib.kernel("audio_mean_reduce_f32")?,
            l1_mean_reduce: lib.kernel("audio_l1_mean_reduce_f32")?,
            fill: lib.kernel("audio_fill_f32")?,
            gemm_tn_splitk: lib.kernel("audio_f32_gemm_tn_splitk")?,
            splitk_reduce: lib.kernel("audio_splitk_reduce_f32")?,
            bias_bwd_splitk: lib.kernel("audio_bias_bwd_splitk_f32")?,
            spec_stats_p1: lib.kernel("audio_spec_stats_p1_f32")?,
            spec_stats_p2: lib.kernel("audio_spec_stats_p2_f32")?,
            conv2d_implicit_fwd: lib.kernel("audio_conv2d_implicit_fwd_f32")?,
            conv2d_implicit_bwd_dw_splitk: lib.kernel("audio_conv2d_implicit_bwd_dw_splitk_f32")?,
            conv2d_implicit_bwd_dx: lib.kernel("audio_conv2d_implicit_bwd_dx_f32")?,
            conv2d_implicit_fwd_f16acc: lib.kernel("audio_conv2d_implicit_fwd_f16acc")?,
            conv2d_implicit_bwd_dw_splitk_f16acc: lib
                .kernel("audio_conv2d_implicit_bwd_dw_splitk_f16acc")?,
            conv2d_implicit_bwd_dx_f16acc: lib.kernel("audio_conv2d_implicit_bwd_dx_f16acc")?,
            bias_bwd_nchw_splitk: lib.kernel("audio_bias_bwd_nchw_splitk_f32")?,
            param_norm_sq: lib.kernel("audio_param_norm_sq_f32")?,
            grad_scale_compute: lib.kernel("audio_grad_scale_compute_f32")?,
            adamw_devscale: lib.kernel("audio_adamw_devscale_f32")?,
            sdpa_flash_fwd: lib.kernel("audio_sdpa_flash_fwd_f32")?,
            sdpa_flash_bwd_dq: lib.kernel("audio_sdpa_flash_bwd_dq_f32")?,
            sdpa_flash_bwd_dkv: lib.kernel("audio_sdpa_flash_bwd_dkv_f32")?,
            gemm_nt_gelu: lib.kernel("audio_f32_gemm_nt_gelu")?,
            gemm_nt_res_scale: lib.kernel("audio_f32_gemm_nt_res_scale")?,
            stft_fwd_mag: lib.kernel("audio_stft_fwd_mag_f32")?,
            embed_dom_fwd: lib.kernel("audio_embed_dom_fwd_f32")?,
            add_dom: lib.kernel("audio_add_dom_f32")?,
            col2im_1d_bias: lib.kernel("audio_col2im_1d_bias_f32")?,
            snake1d_fwd: lib.kernel("audio_snake1d_fwd_f32")?,
            snake1d_bwd_dx: lib.kernel("audio_snake1d_bwd_dx_f32")?,
            snake1d_bwd_dalpha: lib.kernel("audio_snake1d_bwd_dalpha_f32")?,
            lsgan: lib.kernel("audio_lsgan_f32")?,
            pad_last_frame_fwd: lib.kernel("audio_pad_last_frame_f32")?,
            pad_last_frame_bwd: lib.kernel("audio_pad_last_frame_bwd_f32")?,
            ada_mod_fwd: lib.kernel("audio_ada_mod_fwd_f32")?,
            ada_mod_bwd: lib.kernel("audio_ada_mod_bwd_f32")?,
            ada_gate_res_fwd: lib.kernel("audio_ada_gate_res_fwd_f32")?,
            ada_gate_res_bwd: lib.kernel("audio_ada_gate_res_bwd_f32")?,
            bce_logits: lib.kernel("audio_bce_logits_f32")?,
            adain1d_fwd: lib.kernel("audio_adain1d_fwd_f32")?,
            adain1d_bwd: lib.kernel("audio_adain1d_bwd_f32")?,
        })
    }

    /// Encodes `C[M, N] = beta * C + alpha * A[M, K] @ B[N, K]^T + bias[N]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        has_bias: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: u32::from(has_bias),
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_nt)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, c)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes `C[M, N] = beta * C + alpha * A[M, K] @ B[K, N]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nn<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 0,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_nn)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes `C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tn<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 0,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_tn)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes column sum bias backward `db[cols] = beta * db + sum_r dy[r, cols]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn bias_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        db: B::View<'_>,
        rows: usize,
        cols: usize,
        beta: f32,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let params = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta,
        };
        enc.set_kernel(&self.bias_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, db)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((cols, 1, 1), (256, 1, 1))
    }

    /// Encodes channel-last depthwise Conv1d forward (`[B, T, C]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_dw_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        y: B::View<'_>,
        params: Conv1dDwParams,
    ) -> Result<()> {
        enc.set_kernel(&self.conv1d_dw_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads(
            (
                params.channels as usize,
                params.t_len as usize,
                params.batch as usize,
            ),
            ((params.channels as usize).min(32), 8, 1),
        )
    }

    /// Encodes channel-last depthwise Conv1d backward `dx`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn conv1d_dw_bwd_dx<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        w: B::View<'_>,
        dx: B::View<'_>,
        params: Conv1dDwParams,
    ) -> Result<()> {
        enc.set_kernel(&self.conv1d_dw_bwd_dx)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads(
            (
                params.channels as usize,
                params.t_len as usize,
                params.batch as usize,
            ),
            ((params.channels as usize).min(32), 8, 1),
        )
    }

    /// Encodes atomic-free depthwise Conv1d backward `dw[C, K]` and `db[C]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn conv1d_dw_bwd_dw<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        params: Conv1dDwParams,
    ) -> Result<()> {
        enc.set_kernel(&self.conv1d_dw_bwd_dw)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dw)?;
        enc.set_buffer(3, db)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups(
            (params.channels as usize, params.kernel_size as usize, 1),
            (256, 1, 1),
        )
    }

    /// Encodes 1D `im2col` (`[B, T_in, C_in] -> [B * T_out, C_in * K]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn im2col_1d<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        col: B::View<'_>,
        params: Im2Col1dParams,
    ) -> Result<()> {
        let cols = (params.c_in * params.kernel_size) as usize;
        let rows = (params.batch * params.t_out) as usize;
        enc.set_kernel(&self.im2col_1d)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, col)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))
    }

    /// Encodes atomic-free 1D `col2im` (`[B * T_out, C_in * K] -> [B, T_in, C_in]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn col2im_1d<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        col: B::View<'_>,
        dx: B::View<'_>,
        params: Im2Col1dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.col2im_1d)?;
        enc.set_buffer(0, col)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.c_in as usize,
                params.t_in as usize,
                params.batch as usize,
            ),
            ((params.c_in as usize).min(32), 8, 1),
        )
    }

    /// Encodes 2D `im2col` (`[B, C_in, H_in, W_in] -> [B * H_out * W_out, C_in * KH * KW]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn im2col_2d<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        col: B::View<'_>,
        params: Im2Col2dParams,
    ) -> Result<()> {
        let cols = (params.c_in * params.kh * params.kw) as usize;
        let rows = (params.batch * params.h_out * params.w_out) as usize;
        enc.set_kernel(&self.im2col_2d)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, col)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))
    }

    /// Encodes atomic-free 2D `col2im`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn col2im_2d<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        col: B::View<'_>,
        dx: B::View<'_>,
        params: Im2Col2dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.col2im_2d)?;
        enc.set_buffer(0, col)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.w_in as usize,
                params.h_in as usize,
                (params.batch * params.c_in) as usize,
            ),
            (
                (params.w_in as usize).min(16),
                (params.h_in as usize).min(16),
                1,
            ),
        )
    }

    /// Encodes `WeightNorm` forward (`w = g * v / ||v||_2`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn weight_norm_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        v: B::View<'_>,
        g: B::View<'_>,
        w: B::View<'_>,
        out_c: usize,
        fan_in: usize,
        eps: f32,
    ) -> Result<()> {
        let params = WeightNormParams {
            out_c: out_c as u32,
            fan_in: fan_in as u32,
            eps,
            _pad0: 0,
        };
        enc.set_kernel(&self.weight_norm_fwd)?;
        enc.set_buffer(0, v)?;
        enc.set_buffer(1, g)?;
        enc.set_buffer(2, w)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((out_c, 1, 1), (256, 1, 1))
    }

    /// Encodes `WeightNorm` backward (`dv`, `dg`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn weight_norm_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        v: B::View<'_>,
        g: B::View<'_>,
        dw: B::View<'_>,
        dv: B::View<'_>,
        dg: B::View<'_>,
        out_c: usize,
        fan_in: usize,
        eps: f32,
    ) -> Result<()> {
        let params = WeightNormParams {
            out_c: out_c as u32,
            fan_in: fan_in as u32,
            eps,
            _pad0: 0,
        };
        enc.set_kernel(&self.weight_norm_bwd)?;
        enc.set_buffer(0, v)?;
        enc.set_buffer(1, g)?;
        enc.set_buffer(2, dw)?;
        enc.set_buffer(3, dv)?;
        enc.set_buffer(4, dg)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((out_c, 1, 1), (256, 1, 1))
    }

    /// Encodes FP32 `LayerNorm` forward storing per-row `mean` and `rstd`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        mean_out: B::View<'_>,
        rstd_out: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let params = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            beta: 0.0,
        };
        enc.set_kernel(&self.layernorm_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, b)?;
        enc.set_buffer(3, y)?;
        enc.set_buffer(4, mean_out)?;
        enc.set_buffer(5, rstd_out)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Encodes FP32 `LayerNorm` backward (`dx`, `dw`, `db`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        mean_in: B::View<'_>,
        rstd_in: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        rows: usize,
        cols: usize,
        beta_dx: f32,
        beta_dw: f32,
    ) -> Result<()> {
        let p_dx = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta: beta_dx,
        };
        enc.set_kernel(&self.layernorm_bwd_dx)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, mean_in)?;
        enc.set_buffer(3, rstd_in)?;
        enc.set_buffer(4, dy)?;
        enc.set_buffer(5, dx)?;
        enc.set_bytes(6, &p_dx)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))?;

        let p_dw = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta: beta_dw,
        };
        enc.set_kernel(&self.layernorm_bwd_dw)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, mean_in)?;
        enc.set_buffer(2, rstd_in)?;
        enc.set_buffer(3, dy)?;
        enc.set_buffer(4, dw)?;
        enc.set_buffer(5, db)?;
        enc.set_bytes(6, &p_dw)?;
        enc.dispatch_threadgroups((cols, 1, 1), (256, 1, 1))
    }

    /// Encodes FP32 `RMSNorm` forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        y: B::View<'_>,
        rstd_out: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let params = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            beta: 0.0,
        };
        enc.set_kernel(&self.rmsnorm_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, y)?;
        enc.set_buffer(3, rstd_out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Encodes FP32 `RMSNorm` backward (`dx` and `dw`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        rstd_in: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dw: B::View<'_>,
        rows: usize,
        cols: usize,
        beta_dx: f32,
        beta_dw: f32,
    ) -> Result<()> {
        let p_dx = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta: beta_dx,
        };
        enc.set_kernel(&self.rmsnorm_bwd_dx)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, rstd_in)?;
        enc.set_buffer(3, dy)?;
        enc.set_buffer(4, dx)?;
        enc.set_bytes(5, &p_dx)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))?;

        let p_dw = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta: beta_dw,
        };
        enc.set_kernel(&self.rmsnorm_bwd_dw)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, rstd_in)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dw)?;
        enc.set_bytes(4, &p_dw)?;
        enc.dispatch_threadgroups((cols, 1, 1), (256, 1, 1))
    }

    /// Encodes exact erf-based `GELU` forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn gelu_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.gelu_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes exact erf-based `GELU` backward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn gelu_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.gelu_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `SiLU` forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn silu_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.silu_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `SiLU` backward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn silu_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.silu_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `SwiGLU` forward (`silu(gate) * up`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn swiglu_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        y: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.swiglu_fwd)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `SwiGLU` backward (`dgate`, `dup`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        dy: B::View<'_>,
        dgate: B::View<'_>,
        dup: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.swiglu_bwd)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dgate)?;
        enc.set_buffer(4, dup)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `LeakyReLU` forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn leaky_relu_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        n: usize,
        neg_slope: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: neg_slope,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.leaky_relu_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `LeakyReLU` backward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn leaky_relu_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        n: usize,
        neg_slope: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: neg_slope,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.leaky_relu_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes fused ConvNeXt `out = res + y * gamma`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn res_scale_add_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        res: B::View<'_>,
        y: B::View<'_>,
        gamma: B::View<'_>,
        out: B::View<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let params = ResScaleParams {
            rows: rows as u32,
            cols: cols as u32,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.res_scale_add_fwd)?;
        enc.set_buffer(0, res)?;
        enc.set_buffer(1, y)?;
        enc.set_buffer(2, gamma)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))
    }

    /// Encodes ConvNeXt `ResidualScaleAdd` backward (`dy` and `dgamma`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn res_scale_add_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dout: B::View<'_>,
        y: B::View<'_>,
        gamma: B::View<'_>,
        dy: B::View<'_>,
        dgamma: B::View<'_>,
        rows: usize,
        cols: usize,
        beta_dg: f32,
    ) -> Result<()> {
        let p_dy = ResScaleParams {
            rows: rows as u32,
            cols: cols as u32,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.res_scale_add_bwd_dy)?;
        enc.set_buffer(0, dout)?;
        enc.set_buffer(1, gamma)?;
        enc.set_buffer(2, dy)?;
        enc.set_bytes(3, &p_dy)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))?;

        let p_dg = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta: beta_dg,
        };
        enc.set_kernel(&self.res_scale_add_bwd_dg)?;
        enc.set_buffer(0, dout)?;
        enc.set_buffer(1, y)?;
        enc.set_buffer(2, dgamma)?;
        enc.set_bytes(3, &p_dg)?;
        enc.dispatch_threadgroups((cols, 1, 1), (256, 1, 1))
    }

    /// Encodes FP32 RoPE forward on `[B, T, H, D]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let params = AudioRopeParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
        };
        let half_d = head_dim / 2;
        enc.set_kernel(&self.rope_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, cos_tbl)?;
        enc.set_buffer(2, sin_tbl)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads(
            (half_d, heads, batch * t_len),
            (half_d.min(32), heads.min(8), 1),
        )
    }

    /// Encodes FP32 RoPE backward on `[B, T, H, D]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let params = AudioRopeParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
        };
        let half_d = head_dim / 2;
        enc.set_kernel(&self.rope_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, cos_tbl)?;
        enc.set_buffer(2, sin_tbl)?;
        enc.set_buffer(3, dx)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads(
            (half_d, heads, batch * t_len),
            (half_d.min(32), heads.min(8), 1),
        )
    }

    /// Encodes FP32 FullBidir SDPA forward.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if `head_dim > 64`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        mask: B::View<'_>,
        out: B::View<'_>,
        lse: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if head_dim > 64 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_sdpa_fwd_f32",
                reason: format!("head_dim must be <= 64, got {head_dim}"),
            });
        }
        let params = AudioSdpaParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.sdpa_fwd)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, lse)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(4), heads, batch), (128, 1, 1))
    }

    /// Encodes FP32 FullBidir SDPA 2-pass atomic-free backward (`dQ`, `dK`, `dV`).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if `head_dim > 64`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        mask: B::View<'_>,
        out: B::View<'_>,
        dout: B::View<'_>,
        lse: B::View<'_>,
        d_buf: B::View<'_>,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if head_dim > 64 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_sdpa_bwd_f32",
                reason: format!("head_dim must be <= 64, got {head_dim}"),
            });
        }
        let params = AudioSdpaParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.sdpa_bwd_dq)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, dout)?;
        enc.set_buffer(6, lse)?;
        enc.set_buffer(7, dq)?;
        enc.set_buffer(8, d_buf)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(4), heads, batch), (128, 1, 1))?;

        enc.set_kernel(&self.sdpa_bwd_dkv)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, dout)?;
        enc.set_buffer(5, lse)?;
        enc.set_buffer(6, d_buf)?;
        enc.set_buffer(7, dk)?;
        enc.set_buffer(8, dv)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(4), heads, batch), (128, 1, 1))
    }

    /// Validates `n_fft` and builds [`StftParams`].
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if `n_fft` is not a power of two in `256..=2048`.
    pub fn stft_params(
        batch: usize,
        wav_len: usize,
        n_fft: usize,
        hop: usize,
        center: bool,
    ) -> Result<StftParams> {
        if !n_fft.is_power_of_two() || !(16..=2048).contains(&n_fft) {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_stft",
                reason: format!("n_fft must be power-of-two in 16..=2048, got {n_fft}"),
            });
        }
        if hop == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_stft",
                reason: "hop must be > 0".into(),
            });
        }
        if center && wav_len <= n_fft / 2 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_stft",
                reason: format!(
                    "centered reflect-padded STFT requires wav_len > n_fft / 2 (got \
                     wav_len={wav_len}, n_fft={n_fft})"
                ),
            });
        }
        let n_frames = if center {
            wav_len / hop + 1
        } else if wav_len >= n_fft {
            (wav_len - n_fft) / hop + 1
        } else {
            0
        };
        Ok(StftParams {
            batch: batch as u32,
            wav_len: wav_len as u32,
            n_fft: n_fft as u32,
            hop: hop as u32,
            n_frames: n_frames as u32,
            n_freq: (n_fft / 2 + 1) as u32,
            log2_n: n_fft.trailing_zeros(),
            center: u32::from(center),
        })
    }

    /// Encodes shared-memory Radix-2 STFT forward (`wav[B, L] -> spec[B, n_frames, n_freq, 2]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn stft_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        wav: B::View<'_>,
        win: B::View<'_>,
        spec: B::View<'_>,
        params: StftParams,
    ) -> Result<()> {
        enc.set_kernel(&self.stft_fwd)?;
        enc.set_buffer(0, wav)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, spec)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.n_frames as usize, params.batch as usize, 1),
            (256, 1, 1),
        )
    }

    /// Encodes exact adjoint STFT backward (`d_spec -> d_wav`), using scratch `frames[B, n_frames,
    /// n_fft]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn stft_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_spec: B::View<'_>,
        win: B::View<'_>,
        frames_scratch: B::View<'_>,
        d_wav: B::View<'_>,
        params: StftParams,
    ) -> Result<()> {
        enc.set_kernel(&self.stft_bwd_frames)?;
        enc.set_buffer(0, d_spec)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, frames_scratch)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.n_frames as usize, params.batch as usize, 1),
            (256, 1, 1),
        )?;

        enc.set_kernel(&self.ola_reflect_gather)?;
        enc.set_buffer(0, frames_scratch)?;
        enc.set_buffer(1, d_wav)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (params.wav_len as usize, params.batch as usize, 1),
            ((params.wav_len as usize).min(256), 1, 1),
        )
    }

    /// Encodes shared-memory Radix-2 iSTFT forward (`spec -> wav`), using scratch `frames[B,
    /// n_frames, n_fft]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn istft_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        spec: B::View<'_>,
        win: B::View<'_>,
        frames_scratch: B::View<'_>,
        wav: B::View<'_>,
        params: StftParams,
    ) -> Result<()> {
        enc.set_kernel(&self.istft_fwd_frames)?;
        enc.set_buffer(0, spec)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, frames_scratch)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.n_frames as usize, params.batch as usize, 1),
            (256, 1, 1),
        )?;

        enc.set_kernel(&self.istft_ola)?;
        enc.set_buffer(0, frames_scratch)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, wav)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads(
            (params.wav_len as usize, params.batch as usize, 1),
            ((params.wav_len as usize).min(256), 1, 1),
        )
    }

    /// Encodes exact adjoint iSTFT backward (`d_wav -> d_spec`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn istft_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_wav: B::View<'_>,
        win: B::View<'_>,
        d_spec: B::View<'_>,
        params: StftParams,
    ) -> Result<()> {
        enc.set_kernel(&self.istft_bwd)?;
        enc.set_buffer(0, d_wav)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, d_spec)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.n_frames as usize, params.batch as usize, 1),
            (256, 1, 1),
        )
    }

    /// Encodes Vocos magnitude/phase synthesis head forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn vocos_head_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        raw: B::View<'_>,
        spec: B::View<'_>,
        params: VocosHeadParams,
    ) -> Result<()> {
        let rows = (params.batch * params.t_len) as usize;
        let nf = params.n_freq as usize;
        enc.set_kernel(&self.vocos_head_fwd)?;
        enc.set_buffer(0, raw)?;
        enc.set_buffer(1, spec)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((nf, rows, 1), (nf.min(32), rows.min(8), 1))
    }

    /// Encodes Vocos magnitude/phase synthesis head backward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn vocos_head_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        raw: B::View<'_>,
        d_spec: B::View<'_>,
        d_raw: B::View<'_>,
        params: VocosHeadParams,
    ) -> Result<()> {
        let rows = (params.batch * params.t_len) as usize;
        let nf = params.n_freq as usize;
        enc.set_kernel(&self.vocos_head_bwd)?;
        enc.set_buffer(0, raw)?;
        enc.set_buffer(1, d_spec)?;
        enc.set_buffer(2, d_raw)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((nf, rows, 1), (nf.min(32), rows.min(8), 1))
    }

    /// Encodes `LengthRegulator` forward gather (`h[B, P, D] -> h_exp[B, T, D]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn len_reg_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        h: B::View<'_>,
        idx: B::View<'_>,
        h_exp: B::View<'_>,
        params: LengthRegParams,
    ) -> Result<()> {
        enc.set_kernel(&self.len_reg_fwd)?;
        enc.set_buffer(0, h)?;
        enc.set_buffer(1, idx)?;
        enc.set_buffer(2, h_exp)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads(
            (
                params.dim as usize,
                params.t_len as usize,
                params.batch as usize,
            ),
            ((params.dim as usize).min(32), 8, 1),
        )
    }

    /// Encodes atomic-free `LengthRegulator` segment-sum backward (`d_h_exp -> d_h`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn len_reg_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_h_exp: B::View<'_>,
        tok_start: B::View<'_>,
        tok_dur: B::View<'_>,
        d_h: B::View<'_>,
        params: LengthRegParams,
    ) -> Result<()> {
        enc.set_kernel(&self.len_reg_bwd)?;
        enc.set_buffer(0, d_h_exp)?;
        enc.set_buffer(1, tok_start)?;
        enc.set_buffer(2, tok_dur)?;
        enc.set_buffer(3, d_h)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads(
            (
                params.dim as usize,
                params.p_len as usize,
                params.batch as usize,
            ),
            ((params.dim as usize).min(32), 8, 1),
        )
    }

    /// Encodes L1 loss elementwise value and gradient.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn l1_loss<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        dx: B::View<'_>,
        elem_loss: B::View<'_>,
        n: usize,
        grad_scale: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: grad_scale,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.l1_loss)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_buffer(2, dx)?;
        enc.set_buffer(3, elem_loss)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes Smooth L1 (Huber) loss elementwise value and gradient.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn smooth_l1_loss<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        dx: B::View<'_>,
        elem_loss: B::View<'_>,
        n: usize,
        beta: f32,
        grad_scale: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: grad_scale,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.smooth_l1_loss)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_buffer(2, dx)?;
        enc.set_buffer(3, elem_loss)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes Hinge discriminator loss (`sign = +1.0` for real, `-1.0` for fake).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn hinge_disc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        dlogits: B::View<'_>,
        elem_loss: B::View<'_>,
        n: usize,
        sign: f32,
        grad_scale: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: grad_scale,
            beta: sign,
            _pad0: 0,
        };
        enc.set_kernel(&self.hinge_disc)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, dlogits)?;
        enc.set_buffer(2, elem_loss)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes complex spectrum magnitude `sqrt(re^2 + im^2 + eps)`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn spec_mag_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        spec: B::View<'_>,
        mag: B::View<'_>,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: eps,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.spec_mag_fwd)?;
        enc.set_buffer(0, spec)?;
        enc.set_buffer(1, mag)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes complex spectrum magnitude backward (`d_mag -> d_spec`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_mag_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        spec: B::View<'_>,
        mag: B::View<'_>,
        d_mag: B::View<'_>,
        d_spec: B::View<'_>,
        n: usize,
        beta: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.spec_mag_bwd)?;
        enc.set_buffer(0, spec)?;
        enc.set_buffer(1, mag)?;
        enc.set_buffer(2, d_mag)?;
        enc.set_buffer(3, d_spec)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `out = alpha * a + beta * b` (aliasing `out == a` supported).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn axpby<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        out: B::View<'_>,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let params = ElemParams {
            n: n as u32,
            param: alpha,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.axpby)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Splits fused `qkv[rows, 3*d]` into `(q, k, v)[rows, d]` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_split<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        qkv: B::View<'_>,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        rows: usize,
        d: usize,
    ) -> Result<()> {
        let params = NormParams {
            rows: rows as u32,
            cols: d as u32,
            eps: 0.0,
            beta: 0.0,
        };
        enc.set_kernel(&self.qkv_split)?;
        enc.set_buffer(0, qkv)?;
        enc.set_buffer(1, q)?;
        enc.set_buffer(2, k)?;
        enc.set_buffer(3, v)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((d, rows, 1), (d.min(32), rows.min(8), 1))
    }

    /// Merges `(dq, dk, dv)[rows, d]` into `dqkv[rows, 3*d]` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_merge<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        dqkv: B::View<'_>,
        rows: usize,
        d: usize,
    ) -> Result<()> {
        let params = NormParams {
            rows: rows as u32,
            cols: d as u32,
            eps: 0.0,
            beta: 0.0,
        };
        enc.set_kernel(&self.qkv_merge)?;
        enc.set_buffer(0, dq)?;
        enc.set_buffer(1, dk)?;
        enc.set_buffer(2, dv)?;
        enc.set_buffer(3, dqkv)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((d, rows, 1), (d.min(32), rows.min(8), 1))
    }

    /// Applies `ln(max(raw_mel, min_val))` and crops frames `[B, n_frames, n_mel] -> [B, t_out,
    /// n_mel]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn log_mel_crop<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        raw_mel: B::View<'_>,
        out_mel: B::View<'_>,
        params: MelCropParams,
    ) -> Result<()> {
        enc.set_kernel(&self.log_mel_crop)?;
        enc.set_buffer(0, raw_mel)?;
        enc.set_buffer(1, out_mel)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.n_mel as usize,
                params.t_out as usize,
                params.batch as usize,
            ),
            (
                (params.n_mel as usize).min(32),
                (params.t_out as usize).min(8),
                1,
            ),
        )
    }

    /// Reduces multi-res spectral stats `[loss_contrib, diff_norm, gt_norm, log_mel_l1]` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_stats<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        mg_p: B::View<'_>,
        mg_g: B::View<'_>,
        ml_p: B::View<'_>,
        ml_g: B::View<'_>,
        stats_out: B::View<'_>,
        params: SpecLossParams,
    ) -> Result<()> {
        enc.set_kernel(&self.spec_stats)?;
        enc.set_buffer(0, mg_p)?;
        enc.set_buffer(1, mg_g)?;
        enc.set_buffer(2, ml_p)?;
        enc.set_buffer(3, ml_g)?;
        enc.set_buffer(4, stats_out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Computes magnitude loss gradient `d_mag` directly on GPU using `stats_in`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn spec_grad_mag<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        mg_p: B::View<'_>,
        mg_g: B::View<'_>,
        stats_in: B::View<'_>,
        d_mag: B::View<'_>,
        params: SpecLossParams,
    ) -> Result<()> {
        let n = params.mag_len as usize;
        enc.set_kernel(&self.spec_grad_mag)?;
        enc.set_buffer(0, mg_p)?;
        enc.set_buffer(1, mg_g)?;
        enc.set_buffer(2, stats_in)?;
        enc.set_buffer(3, d_mag)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Computes log-Mel L1 loss gradient `d_ml` directly on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn spec_grad_mel<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        ml_p: B::View<'_>,
        ml_g: B::View<'_>,
        d_ml: B::View<'_>,
        params: SpecLossParams,
    ) -> Result<()> {
        let n = params.mel_len as usize;
        enc.set_kernel(&self.spec_grad_mel)?;
        enc.set_buffer(0, ml_p)?;
        enc.set_buffer(1, ml_g)?;
        enc.set_buffer(2, d_ml)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Transposes `[B, H, W, C]` -> `[B, C, H, W]` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn nhwc_to_nchw<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        params: Layout4dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.nhwc_to_nchw)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.w as usize,
                params.h as usize,
                (params.batch * params.c) as usize,
            ),
            ((params.w as usize).min(16), (params.h as usize).min(16), 1),
        )
    }

    /// Transposes `[B, C, H, W]` -> `[B, H, W, C]` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn nchw_to_nhwc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        params: Layout4dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.nchw_to_nhwc)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.w as usize,
                params.h as usize,
                (params.batch * params.c) as usize,
            ),
            ((params.w as usize).min(16), (params.h as usize).min(16), 1),
        )
    }

    /// Encodes MRD log-power spectrum `spec[B, T, F, 2] -> out_nchw[B, 1, F, T]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn power_log_spec_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        spec: B::View<'_>,
        out_nchw: B::View<'_>,
        params: PowerSpecParams,
    ) -> Result<()> {
        enc.set_kernel(&self.power_log_spec_fwd)?;
        enc.set_buffer(0, spec)?;
        enc.set_buffer(1, out_nchw)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.n_frames as usize,
                params.n_freq as usize,
                params.batch as usize,
            ),
            (
                (params.n_frames as usize).min(16),
                (params.n_freq as usize).min(16),
                1,
            ),
        )
    }

    /// Encodes MRD log-power spectrum backward `d_out_nchw[B, 1, F, T] -> d_spec[B, T, F, 2]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn power_log_spec_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        spec: B::View<'_>,
        d_out_nchw: B::View<'_>,
        d_spec: B::View<'_>,
        params: PowerSpecParams,
    ) -> Result<()> {
        enc.set_kernel(&self.power_log_spec_bwd)?;
        enc.set_buffer(0, spec)?;
        enc.set_buffer(1, d_out_nchw)?;
        enc.set_buffer(2, d_spec)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads(
            (
                params.n_frames as usize,
                params.n_freq as usize,
                params.batch as usize,
            ),
            (
                (params.n_frames as usize).min(16),
                (params.n_freq as usize).min(16),
                1,
            ),
        )
    }

    /// Encodes MPD 1D right reflect-pad forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn reflect_pad_1d_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        wav: B::View<'_>,
        out: B::View<'_>,
        params: Pad1dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.reflect_pad_1d_fwd)?;
        enc.set_buffer(0, wav)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (params.out_len as usize, params.batch as usize, 1),
            ((params.out_len as usize).min(256), 1, 1),
        )
    }

    /// Encodes atomic-free MPD 1D right reflect-pad backward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn reflect_pad_1d_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_out: B::View<'_>,
        d_wav: B::View<'_>,
        params: Pad1dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.reflect_pad_1d_bwd)?;
        enc.set_buffer(0, d_out)?;
        enc.set_buffer(1, d_wav)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (params.wav_len as usize, params.batch as usize, 1),
            ((params.wav_len as usize).min(256), 1, 1),
        )
    }

    /// Accumulates L1 gradient `d_a = beta * d_a + grad_scale * sign(a - b)` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn l1_grad_acc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        d_a: B::View<'_>,
        n: usize,
        grad_scale: f32,
        beta: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: grad_scale,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.l1_grad_acc)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, d_a)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Reduces `out[0] = beta * out[0] + scale * mean(x[0..n])` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn mean_reduce<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        out: B::View<'_>,
        n: usize,
        scale: f32,
        beta: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: scale,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.mean_reduce)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Reduces `out[0] = beta * out[0] + scale * mean(|a - b|)` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn l1_mean_reduce<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        out: B::View<'_>,
        n: usize,
        scale: f32,
        beta: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: scale,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.l1_mean_reduce)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Fills `out[0..n] = val` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn fill<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        out: B::View<'_>,
        n: usize,
        val: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: val,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.fill)?;
        enc.set_buffer(0, out)?;
        enc.set_bytes(1, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes Split-K high-occupancy `C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]` using
    /// `partial[splits * M * N]` scratch buffer (saturates all GPU cores when `K >> M, N`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tn_splitk<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        partial: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let params = SplitKGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            splits: splits.max(1) as u32,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_tn_splitk)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, partial)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), splits.max(1)), (128, 1, 1))?;

        let mn = m * n;
        enc.set_kernel(&self.splitk_reduce)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, c)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((mn, 1, 1), (mn.min(256), 1, 1))
    }

    /// Encodes Split-K parallel bias column reduction using `partial[splits * cols]` scratch.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bias_bwd_splitk<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        partial: B::View<'_>,
        db: B::View<'_>,
        rows: usize,
        cols: usize,
        splits: usize,
        beta: f32,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let params = SplitKGemmParams {
            m: 1,
            k: rows as u32,
            n: cols as u32,
            splits: splits.max(1) as u32,
            alpha: 1.0,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.bias_bwd_splitk)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, partial)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((cols, splits.max(1), 1), (256, 1, 1))?;

        enc.set_kernel(&self.splitk_reduce)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, db)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((cols, 1, 1), (cols.min(256), 1, 1))
    }

    /// Encodes 64-threadgroup parallel multi-resolution spectral stats reduction using
    /// `partial[256]` scratch into `stats_out[4]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_stats_parallel<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        mg_p: B::View<'_>,
        mg_g: B::View<'_>,
        ml_p: B::View<'_>,
        ml_g: B::View<'_>,
        partial: B::View<'_>,
        stats_out: B::View<'_>,
        params: SpecLossParams,
    ) -> Result<()> {
        enc.set_kernel(&self.spec_stats_p1)?;
        enc.set_buffer(0, mg_p)?;
        enc.set_buffer(1, mg_g)?;
        enc.set_buffer(2, ml_p)?;
        enc.set_buffer(3, ml_g)?;
        enc.set_buffer(4, partial)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((64, 1, 1), (256, 1, 1))?;

        enc.set_kernel(&self.spec_stats_p2)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, stats_out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (64, 1, 1))
    }

    /// Encodes zero-materialization Implicit-GEMM Conv2d forward with fused NCHW store and
    /// optional fused LeakyReLU activation (`params.has_act = 1`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_implicit_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_nchw: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        y_nchw: B::View<'_>,
        act_nchw: B::View<'_>,
        params: ImplicitConv2dParams,
    ) -> Result<()> {
        let m_tot = (params.batch * params.h_out * params.w_out) as usize;
        let c_out = params.c_out as usize;
        enc.set_kernel(&self.conv2d_implicit_fwd)?;
        enc.set_buffer(0, x_nchw)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, y_nchw)?;
        enc.set_buffer(4, act_nchw)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((c_out.div_ceil(32), m_tot.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes zero-materialization Implicit-GEMM Conv2d backward `dw` (Split-K Pass 1 + Pass 2)
    /// directly from NCHW `dy_nchw` and `x_nchw` using `partial[splits * C_out * fan_in]` scratch.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_implicit_bwd_dw<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy_nchw: B::View<'_>,
        x_nchw: B::View<'_>,
        partial: B::View<'_>,
        dw: B::View<'_>,
        params: ImplicitConv2dParams,
        beta: f32,
    ) -> Result<()> {
        let c_out = params.c_out as usize;
        let fan_in = (params.c_in * params.kh * params.kw) as usize;
        let splits = params.splits.max(1) as usize;
        enc.set_kernel(&self.conv2d_implicit_bwd_dw_splitk)?;
        enc.set_buffer(0, dy_nchw)?;
        enc.set_buffer(1, x_nchw)?;
        enc.set_buffer(2, partial)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (fan_in.div_ceil(64), c_out.div_ceil(32), splits),
            (128, 1, 1),
        )?;

        let rp = SplitKGemmParams {
            m: c_out as u32,
            k: params.batch * params.h_out * params.w_out,
            n: fan_in as u32,
            splits: splits as u32,
            alpha: 1.0,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        let mn = c_out * fan_in;
        enc.set_kernel(&self.splitk_reduce)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, dw)?;
        enc.set_bytes(2, &rp)?;
        enc.dispatch_threads((mn, 1, 1), (mn.min(256), 1, 1))
    }

    /// Encodes Split-K bias backward directly on NCHW `dy_nchw[B, C_out, H_out, W_out]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bias_bwd_nchw_splitk<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy_nchw: B::View<'_>,
        partial: B::View<'_>,
        db: B::View<'_>,
        params: ImplicitConv2dParams,
        beta: f32,
    ) -> Result<()> {
        let c_out = params.c_out as usize;
        let splits = params.splits.max(1) as usize;
        enc.set_kernel(&self.bias_bwd_nchw_splitk)?;
        enc.set_buffer(0, dy_nchw)?;
        enc.set_buffer(1, partial)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((c_out, splits, 1), (256, 1, 1))?;

        let rp = SplitKGemmParams {
            m: 1,
            k: params.batch * params.h_out * params.w_out,
            n: c_out as u32,
            splits: splits as u32,
            alpha: 1.0,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.splitk_reduce)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, db)?;
        enc.set_bytes(2, &rp)?;
        enc.dispatch_threads((c_out, 1, 1), (c_out.min(256), 1, 1))
    }

    /// Encodes zero-materialization Implicit-GEMM Conv2d backward `dx` directly into NCHW
    /// `dx_nchw[B, C_in, H_in, W_in]` (eliminates the `d_col` buffer completely!).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn conv2d_implicit_bwd_dx<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy_nchw: B::View<'_>,
        w: B::View<'_>,
        dx_nchw: B::View<'_>,
        params: ImplicitConv2dParams,
        f16_acc: bool,
    ) -> Result<()> {
        let sh = params.sh.max(1) as usize;
        let max_h_phase = (params.h_in as usize).div_ceil(sh);
        let m_phase_max = (params.batch as usize) * max_h_phase * (params.w_in as usize);
        let c_in = params.c_in as usize;
        enc.set_kernel(if f16_acc {
            &self.conv2d_implicit_bwd_dx_f16acc
        } else {
            &self.conv2d_implicit_bwd_dx
        })?;
        enc.set_buffer(0, dy_nchw)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, dx_nchw)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (c_in.div_ceil(32), m_phase_max.div_ceil(32), sh),
            (128, 1, 1),
        )
    }

    /// Encodes mixed-precision FP16-input/FP32-acc Implicit-GEMM Conv2d forward (`f16_acc = true`)
    /// or exact FP32 (`f16_acc = false`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_implicit_fwd_prec<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_nchw: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        y_nchw: B::View<'_>,
        act_nchw: B::View<'_>,
        params: ImplicitConv2dParams,
        f16_acc: bool,
    ) -> Result<()> {
        let m_tot = (params.batch * params.h_out * params.w_out) as usize;
        let c_out = params.c_out as usize;
        enc.set_kernel(if f16_acc {
            &self.conv2d_implicit_fwd_f16acc
        } else {
            &self.conv2d_implicit_fwd
        })?;
        enc.set_buffer(0, x_nchw)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, y_nchw)?;
        enc.set_buffer(4, act_nchw)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((c_out.div_ceil(32), m_tot.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes mixed-precision FP16-input/FP32-acc Implicit-GEMM Conv2d backward `dw`
    /// (`f16_acc = true`) or exact FP32 (`f16_acc = false`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_implicit_bwd_dw_prec<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy_nchw: B::View<'_>,
        x_nchw: B::View<'_>,
        partial: B::View<'_>,
        dw: B::View<'_>,
        params: ImplicitConv2dParams,
        beta: f32,
        f16_acc: bool,
    ) -> Result<()> {
        let c_out = params.c_out as usize;
        let fan_in = (params.c_in * params.kh * params.kw) as usize;
        let splits = params.splits.max(1) as usize;
        enc.set_kernel(if f16_acc {
            &self.conv2d_implicit_bwd_dw_splitk_f16acc
        } else {
            &self.conv2d_implicit_bwd_dw_splitk
        })?;
        enc.set_buffer(0, dy_nchw)?;
        enc.set_buffer(1, x_nchw)?;
        enc.set_buffer(2, partial)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (
                fan_in.div_ceil(64),
                c_out.div_ceil(if f16_acc { 64 } else { 32 }),
                splits,
            ),
            (128, 1, 1),
        )?;

        let rp = SplitKGemmParams {
            m: c_out as u32,
            k: params.batch * params.h_out * params.w_out,
            n: fan_in as u32,
            splits: splits as u32,
            alpha: 1.0,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        let mn = c_out * fan_in;
        enc.set_kernel(&self.splitk_reduce)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, dw)?;
        enc.set_bytes(2, &rp)?;
        enc.dispatch_threads((mn, 1, 1), (mn.min(256), 1, 1))
    }

    /// Encodes atomic-free per-parameter L2 norm squared into `out_norms[slot]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn param_norm_sq<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        g: B::View<'_>,
        out_norms: B::View<'_>,
        count: usize,
        slot: usize,
    ) -> Result<()> {
        let params = ParamNormParams {
            count: count as u32,
            slot: slot as u32,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.param_norm_sq)?;
        enc.set_buffer(0, g)?;
        enc.set_buffer(1, out_norms)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Computes global `grad_scale` and `grad_norm` directly on GPU into `scale_out[2]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn grad_scale_compute<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        in_norms: B::View<'_>,
        scale_out: B::View<'_>,
        num_params: usize,
        max_grad_norm: f32,
    ) -> Result<()> {
        let params = GradScaleParams {
            num_params: num_params as u32,
            max_grad_norm,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.grad_scale_compute)?;
        enc.set_buffer(0, in_norms)?;
        enc.set_buffer(1, scale_out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Encodes zero-sync device-scaled AdamW + `zero_grad = 1`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_devscale<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        w: B::View<'_>,
        g: B::View<'_>,
        m: B::View<'_>,
        v: B::View<'_>,
        scale_in: B::View<'_>,
        params: AudioAdamWParams,
    ) -> Result<()> {
        let n = params.count as usize;
        enc.set_kernel(&self.adamw_devscale)?;
        enc.set_buffer(0, w)?;
        enc.set_buffer(1, g)?;
        enc.set_buffer(2, m)?;
        enc.set_buffer(3, v)?;
        enc.set_buffer(4, scale_in)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes FlashAttention-2 Tiled 32x32 Matrix SDPA forward (`head_dim <= 64`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_flash_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        mask: B::View<'_>,
        out: B::View<'_>,
        lse: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if head_dim > 64 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_sdpa_flash_fwd_f32",
                reason: format!("head_dim must be <= 64, got {head_dim}"),
            });
        }
        let params = AudioSdpaParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.sdpa_flash_fwd)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, lse)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(16), heads, batch), (64, 1, 1))
    }

    /// Encodes FlashAttention-2 Tiled 32x32 Matrix SDPA backward (`dQ`, `dK`, `dV`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_flash_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        mask: B::View<'_>,
        out: B::View<'_>,
        dout: B::View<'_>,
        lse: B::View<'_>,
        d_buf: B::View<'_>,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if head_dim > 64 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_sdpa_flash_bwd_f32",
                reason: format!("head_dim must be <= 64, got {head_dim}"),
            });
        }
        let params = AudioSdpaParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.sdpa_flash_bwd_dq)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, dout)?;
        enc.set_buffer(6, lse)?;
        enc.set_buffer(7, dq)?;
        enc.set_buffer(8, d_buf)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(16), heads, batch), (64, 1, 1))?;

        enc.set_kernel(&self.sdpa_flash_bwd_dkv)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, dout)?;
        enc.set_buffer(5, lse)?;
        enc.set_buffer(6, d_buf)?;
        enc.set_buffer(7, dk)?;
        enc.set_buffer(8, dv)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(16), heads, batch), (64, 1, 1))
    }

    /// Encodes epilogue-fused `pre = A @ B^T + bias; gelu = GELU(pre)`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt_gelu<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        pre_out: B::View<'_>,
        gelu_out: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 1,
            alpha: 1.0,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_nt_gelu)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, pre_out)?;
        enc.set_buffer(4, gelu_out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes epilogue-fused `raw = A @ B^T + bias; fused = res + raw * gamma`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt_res_scale<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        res: B::View<'_>,
        gamma: B::View<'_>,
        raw_out: B::View<'_>,
        fused_out: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 1,
            alpha: 1.0,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_nt_res_scale)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, res)?;
        enc.set_buffer(4, gamma)?;
        enc.set_buffer(5, raw_out)?;
        enc.set_buffer(6, fused_out)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes fused STFT forward + magnitude write (`mag = sqrt(re^2 + im^2 + 1e-7)`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn stft_fwd_mag<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        wav: B::View<'_>,
        win: B::View<'_>,
        spec: B::View<'_>,
        mag: B::View<'_>,
        params: StftParams,
    ) -> Result<()> {
        enc.set_kernel(&self.stft_fwd_mag)?;
        enc.set_buffer(0, wav)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, spec)?;
        enc.set_buffer(3, mag)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups(
            (params.n_frames as usize, params.batch as usize, 1),
            (256, 1, 1),
        )
    }

    /// Encodes GPU embedding + domain broadcast addition.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_dom_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        emb: B::View<'_>,
        dom_emb: B::View<'_>,
        ids: B::View<'_>,
        domains: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        seq_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: seq_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.embed_dom_fwd)?;
        enc.set_buffer(0, emb)?;
        enc.set_buffer(1, dom_emb)?;
        enc.set_buffer(2, ids)?;
        enc.set_buffer(3, domains)?;
        enc.set_buffer(4, out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((dim, seq_len, batch), (dim.min(32), seq_len.min(8), 1))
    }

    /// Encodes in-place GPU domain broadcast addition onto `x[B, S, D]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn add_dom<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dom_emb: B::View<'_>,
        domains: B::View<'_>,
        x: B::View<'_>,
        batch: usize,
        seq_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: seq_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.add_dom)?;
        enc.set_buffer(0, dom_emb)?;
        enc.set_buffer(1, domains)?;
        enc.set_buffer(2, x)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((dim, seq_len, batch), (dim.min(32), seq_len.min(8), 1))
    }

    /// Encodes 1D `col2im` with fused per-channel bias addition (`ConvTranspose1d` forward).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn col2im_1d_bias<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        col: B::View<'_>,
        bias: B::View<'_>,
        out: B::View<'_>,
        params: Im2Col1dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.col2im_1d_bias)?;
        enc.set_buffer(0, col)?;
        enc.set_buffer(1, bias)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads(
            (
                params.c_in as usize,
                params.t_in as usize,
                params.batch as usize,
            ),
            (
                (params.c_in as usize).min(16),
                (params.t_in as usize).min(16),
                1,
            ),
        )
    }

    /// Encodes channel-last `ConvTranspose1d` forward: `x[B, T_in, C_in]` -> `y[B, T_out, C_out]`,
    /// where `w` has PyTorch layout `[C_in, C_out * K]` and `col_scratch` has `[B * T_in, C_out *
    /// K]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose_1d_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        col_scratch: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        t_in: usize,
        c_in: usize,
        c_out: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<()> {
        let t_out = (t_in - 1) * stride + k - 2 * pad;
        let rows = batch * t_in;
        let cols = c_out * k;
        self.gemm_nn(enc, x, w, col_scratch, rows, c_in, cols, 1.0, 0.0)?;
        let params = Im2Col1dParams {
            batch: batch as u32,
            t_in: t_out as u32,
            c_in: c_out as u32,
            kernel_size: k as u32,
            stride: stride as u32,
            pad: pad as u32,
            dilation: 1,
            t_out: t_in as u32,
        };
        self.col2im_1d_bias(enc, col_scratch, bias, out, params)
    }

    /// Encodes channel-last `ConvTranspose1d` backward (`dx`, `dw`, `db`) from `dy[B, T_out,
    /// C_out]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose_1d_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        dy: B::View<'_>,
        dcol_scratch: B::View<'_>,
        dx: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        batch: usize,
        t_in: usize,
        c_in: usize,
        c_out: usize,
        k: usize,
        stride: usize,
        pad: usize,
        beta_dx: f32,
        beta_dw: f32,
    ) -> Result<()> {
        let t_out = (t_in - 1) * stride + k - 2 * pad;
        let rows = batch * t_in;
        let cols = c_out * k;
        let params = Im2Col1dParams {
            batch: batch as u32,
            t_in: t_out as u32,
            c_in: c_out as u32,
            kernel_size: k as u32,
            stride: stride as u32,
            pad: pad as u32,
            dilation: 1,
            t_out: t_in as u32,
        };
        self.im2col_1d(enc, dy, dcol_scratch, params)?;
        self.gemm_nt(
            enc,
            dcol_scratch,
            w,
            w,
            dx,
            rows,
            cols,
            c_in,
            false,
            1.0,
            beta_dx,
        )?;
        self.gemm_tn(enc, x, dcol_scratch, dw, c_in, rows, cols, 1.0, beta_dw)?;
        self.bias_bwd(enc, dy, db, batch * t_out, c_out, beta_dw)
    }

    /// Encodes BigVGAN `Snake1d` forward (`y = x + sin^2(a*x)/a`, `a = exp(clamp(log_alpha, -4,
    /// 4))`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn snake1d_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        log_alpha: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
        cols: usize,
        clamp_abs: f32,
    ) -> Result<()> {
        let params = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: clamp_abs,
            beta: 0.0,
        };
        enc.set_kernel(&self.snake1d_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, log_alpha)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))
    }

    /// Encodes BigVGAN `Snake1d` backward (`dx` and atomic-free `dlog_alpha`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn snake1d_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        log_alpha: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dlog_alpha: B::View<'_>,
        rows: usize,
        cols: usize,
        clamp_abs: f32,
        beta_dx: f32,
        beta_da: f32,
    ) -> Result<()> {
        let p_dx = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: clamp_abs,
            beta: beta_dx,
        };
        enc.set_kernel(&self.snake1d_bwd_dx)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, log_alpha)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dx)?;
        enc.set_bytes(4, &p_dx)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))?;

        let p_da = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: clamp_abs,
            beta: beta_da,
        };
        enc.set_kernel(&self.snake1d_bwd_dalpha)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, log_alpha)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dlog_alpha)?;
        enc.set_bytes(4, &p_da)?;
        enc.dispatch_threadgroups((cols, 1, 1), (256, 1, 1))
    }

    /// Encodes elementwise LSGAN loss `(v - target)^2` and gradient `2 * scale * (v - target)`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn lsgan_loss<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        dlogits: B::View<'_>,
        elem_loss: B::View<'_>,
        n: usize,
        scale: f32,
        target: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: scale,
            beta: target,
            _pad0: 0,
        };
        enc.set_kernel(&self.lsgan)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, dlogits)?;
        enc.set_buffer(2, elem_loss)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (256, 1, 1))
    }

    /// Encodes replicate-padding the last frame: `inp[B, T, D]` -> `out[B, T + 1, D]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn pad_last_frame_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        inp: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.pad_last_frame_fwd)?;
        enc.set_buffer(0, inp)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (dim, t_len + 1, batch),
            (dim.min(32), (t_len + 1).min(8), 1),
        )
    }

    /// Encodes adjoint of `pad_last_frame_fwd`: `dout[B, T + 1, D]` -> `dinp[B, T, D]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn pad_last_frame_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dout: B::View<'_>,
        dinp: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.pad_last_frame_bwd)?;
        enc.set_buffer(0, dout)?;
        enc.set_buffer(1, dinp)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((dim, t_len, batch), (dim.min(32), t_len.min(8), 1))
    }

    /// Encodes AdaLN modulation forward: `out[b,t,c] = h[b,t,c]*(1+scale[b,c]) + shift[b,c]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn ada_mod_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        h: B::View<'_>,
        ada: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.ada_mod_fwd)?;
        enc.set_buffer(0, h)?;
        enc.set_buffer(1, ada)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((dim, t_len, batch), (dim.min(32), t_len.min(8), 1))
    }

    /// Encodes AdaLN modulation backward (`dh` and `shift`/`scale` slots of `dada[B, 3*D]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn ada_mod_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        h: B::View<'_>,
        ada: B::View<'_>,
        dout: B::View<'_>,
        dh: B::View<'_>,
        dada: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.ada_mod_bwd)?;
        enc.set_buffer(0, h)?;
        enc.set_buffer(1, ada)?;
        enc.set_buffer(2, dout)?;
        enc.set_buffer(3, dh)?;
        enc.set_buffer(4, dada)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((dim, batch, 1), (256, 1, 1))
    }

    /// Encodes AdaLN gated residual forward: `out = res + h * tanh(gate[b,c])`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn ada_gate_res_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        res: B::View<'_>,
        h: B::View<'_>,
        ada: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.ada_gate_res_fwd)?;
        enc.set_buffer(0, res)?;
        enc.set_buffer(1, h)?;
        enc.set_buffer(2, ada)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((dim, t_len, batch), (dim.min(32), t_len.min(8), 1))
    }

    /// Encodes AdaLN gated residual backward (`dh` and `gate` slot of `dada[B, 3*D]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn ada_gate_res_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        h: B::View<'_>,
        ada: B::View<'_>,
        dout: B::View<'_>,
        dh: B::View<'_>,
        dada: B::View<'_>,
        batch: usize,
        t_len: usize,
        dim: usize,
    ) -> Result<()> {
        let params = EmbedDomParams {
            batch: batch as u32,
            seq_len: t_len as u32,
            dim: dim as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.ada_gate_res_bwd)?;
        enc.set_buffer(0, h)?;
        enc.set_buffer(1, ada)?;
        enc.set_buffer(2, dout)?;
        enc.set_buffer(3, dh)?;
        enc.set_buffer(4, dada)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((dim, batch, 1), (256, 1, 1))
    }

    /// Encodes masked binary cross-entropy with logits loss and gradient.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bce_logits_masked<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        target: B::View<'_>,
        mask: B::View<'_>,
        dlogits: B::View<'_>,
        elem_loss: B::View<'_>,
        n: usize,
        scale: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: scale,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.bce_logits)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, target)?;
        enc.set_buffer(2, mask)?;
        enc.set_buffer(3, dlogits)?;
        enc.set_buffer(4, elem_loss)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((n, 1, 1), (256, 1, 1))
    }

    /// Encodes per-channel `InstanceNorm1d` / `AdaIN1d` forward on `[B, T, C]` with `gb[B, 2*C]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn adain1d_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        gb: B::View<'_>,
        y: B::View<'_>,
        mean_out: B::View<'_>,
        rstd_out: B::View<'_>,
        batch: usize,
        t_len: usize,
        channels: usize,
        add_one: bool,
        eps: f32,
    ) -> Result<()> {
        let params = AdaIn1dParams {
            batch: batch as u32,
            t_len: t_len as u32,
            channels: channels as u32,
            add_one: u32::from(add_one),
            eps,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        enc.set_kernel(&self.adain1d_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, gb)?;
        enc.set_buffer(2, y)?;
        enc.set_buffer(3, mean_out)?;
        enc.set_buffer(4, rstd_out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((channels, batch, 1), (256, 1, 1))
    }

    /// Encodes atomic-free `InstanceNorm1d` / `AdaIN1d` backward producing `dx[B, T, C]` and
    /// `dgb[B, 2*C]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn adain1d_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        gb: B::View<'_>,
        mean_in: B::View<'_>,
        rstd_in: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dgb: B::View<'_>,
        batch: usize,
        t_len: usize,
        channels: usize,
        add_one: bool,
        eps: f32,
    ) -> Result<()> {
        let params = AdaIn1dParams {
            batch: batch as u32,
            t_len: t_len as u32,
            channels: channels as u32,
            add_one: u32::from(add_one),
            eps,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        enc.set_kernel(&self.adain1d_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, gb)?;
        enc.set_buffer(2, mean_in)?;
        enc.set_buffer(3, rstd_in)?;
        enc.set_buffer(4, dy)?;
        enc.set_buffer(5, dx)?;
        enc.set_buffer(6, dgb)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((channels, batch, 1), (256, 1, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::SharedAudioOps;

    #[test]
    fn test_should_reject_centered_stft_shorter_than_half_nfft() {
        assert!(
            SharedAudioOps::<tensa_cpu::CpuContext>::stft_params(1, 300, 1024, 300, true).is_err()
        );
        assert!(
            SharedAudioOps::<tensa_cpu::CpuContext>::stft_params(1, 512, 1024, 300, true).is_err()
        );
        assert!(
            SharedAudioOps::<tensa_cpu::CpuContext>::stft_params(1, 513, 1024, 300, true).is_ok()
        );
        assert!(
            SharedAudioOps::<tensa_cpu::CpuContext>::stft_params(1, 1024, 1024, 0, true).is_err()
        );
    }
}
