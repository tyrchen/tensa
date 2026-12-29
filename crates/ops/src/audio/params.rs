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

/// `#[repr(C)]` parameters for NHWC-reordered `WeightNorm` kernels (`[C_out, C_in, KH, KW]` <->
/// `[C_out, KH, KW, C_in]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WeightNormNhwcParams {
    /// Number of output channels `C_out`.
    pub out_c: u32,
    /// Number of input channels `C_in`.
    pub c_in: u32,
    /// Kernel height `KH`.
    pub kh: u32,
    /// Kernel width `KW`.
    pub kw: u32,
    /// Numerical stability epsilon.
    pub eps: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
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
    /// Minimum linear Mel clamp before `ln` (`<= 0.0` defaults to `1e-5`).
    pub mel_min: f32,
    /// Reserved alignment padding.
    pub _pad0: u32,
    /// Reserved alignment padding.
    pub _pad1: u32,
    /// Reserved alignment padding.
    pub _pad2: u32,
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
