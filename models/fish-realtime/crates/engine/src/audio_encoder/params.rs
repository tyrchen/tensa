//! `#[repr(C)]` uniform parameter structs shared between Metal and CUDA Fish Audio kernels.

/// Uniform parameters for `conv2d_3x3_s2_gelu_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Conv2dParams {
    /// Batch size (number of 100-frame mel blocks).
    pub batch: u32,
    /// Input channels (`1` for conv1, `480` for conv2/conv3).
    pub c_in: u32,
    /// Output channels (`480`).
    pub c_out: u32,
    /// Input height (frequency axis: `128`, `64`, `32`).
    pub h_in: u32,
    /// Input width (time axis: `<= 100`, `<= 50`, `<= 25`).
    pub w_in: u32,
    /// Output height (`(h_in + 1) / 2`).
    pub h_out: u32,
    /// Output width (`(w_in + 1) / 2`).
    pub w_out: u32,
}

/// Uniform parameters for `conv2d_permute_pack_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ConvPackParams {
    /// Number of CNN blocks.
    pub num_blocks: u32,
    /// Output channels (`480`).
    pub channels: u32,
    /// Frequency bins after conv3 (`16`).
    pub freq_dim: u32,
    /// Padded time width after conv3 (`13`).
    pub t_padded: u32,
}

/// Uniform parameters for `bf16_linear_bias`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LinearParams {
    /// Number of input rows `M`.
    pub m: u32,
    /// Output dimension `N`.
    pub n: u32,
    /// Input dimension `K`.
    pub k: u32,
    /// Non-zero when bias buffer is bound and should be added.
    pub has_bias: u32,
    /// Non-zero to apply exact GELU after bias addition.
    pub apply_gelu: u32,
}

/// Uniform parameters for `layernorm_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LayerNormParams {
    /// Number of rows `S`.
    pub s: u32,
    /// Row width `D` (`1280`).
    pub d: u32,
    /// Epsilon (`1e-5`).
    pub eps: f32,
}

/// Uniform parameters for `audio_rope_interleaved_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AudioRopeParams {
    /// Total packed sequence length `S`.
    pub s: u32,
    /// Attention head count (`20`).
    pub num_heads: u32,
    /// Head dimension (`64`).
    pub head_dim: u32,
    /// `-2.0 * log2(rope_base) / head_dim`.
    pub log_base_inv: f32,
}

/// Uniform parameters for `audio_window_sdpa_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AudioSdpaParams {
    /// Total packed sequence length `S`.
    pub s: u32,
    /// Attention head count (`20`).
    pub num_heads: u32,
    /// Head dimension (`64`).
    pub head_dim: u32,
    /// Left sliding-window radius (`255`, or `-1` for unlimited).
    pub win_left: i32,
    /// Right sliding-window radius (`0` for causal, or `-1` for unlimited).
    pub win_right: i32,
    /// Softmax scale `1.0 / sqrt(head_dim)`.
    pub scale: f32,
}

/// Uniform parameters for elementwise bias / GELU / residual kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ElemParams {
    /// Number of rows `S`.
    pub s: u32,
    /// Row width `D`.
    pub d: u32,
    /// Non-zero to apply exact GELU.
    pub apply_gelu: u32,
}
