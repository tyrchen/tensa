//! Dynamic reverse-mode automatic differentiation with arbitrary-order derivatives
//! (`create_graph = true`), fused `tensa-ops` [`CustomFunction`] super-ops, and full cross-modal
//! differentiable operator suite (`clade:DES-497`, M1-PR2 & M3-PR1).
#![forbid(unsafe_code)]

pub mod adaln;
pub mod affine_scan;
pub mod amp;
pub mod anomaly;
pub mod audio;
pub mod context;
pub mod conv_pool;
pub mod custom;
pub mod error;
pub mod families;
pub mod fp8;
pub mod fused_blocks;
pub mod linear_tdt;
pub mod moe;
pub mod norm_seq;
pub mod pool_grid;
pub mod qat;
mod sdpa_bf16;
pub mod seq_block;
pub mod seq_loss;
pub mod variable;
pub mod vq4d_qat;

pub use adaln::{
    adaln_modulate, gate_residual_add, mish, rope_half_split_bshd, rope_interleaved_bshd, sdpa_bshd,
};
pub use affine_scan::affine_scan_1d;
pub use amp::{autocast_compute_dtype, autocast_var, cached_autocast_tensor, clear_autocast_cache};
pub use anomaly::{
    AnomalyDetectGuard, check_tensor_finite, detect_anomaly, is_anomaly_detection_enabled,
    set_anomaly_detection,
};
pub use audio::{
    FusedAdaIn1dFn, FusedAdaIn1dLeakyReluFn, FusedSnake1dFn, FusedStftFn, MelSpecConfig, adain1d,
    mel_spectrogram, multi_res_stft_loss, snake1d,
};
pub use context::{GradModeGuard, enable_grad, is_grad_enabled, no_grad, set_grad_enabled};
pub use conv_pool::{
    Conv1dConfig, Conv2dConfig, Conv3dConfig, adaptive_avg_pool2d, avg_pool2d, conv_transpose1d,
    conv_transpose2d, conv1d, conv1d_gelu_btc, conv2d, conv3d, grid_sample_2d, max_pool2d,
};
pub use custom::{
    CustomFunction, FunctionCtx, FusedAppleCceFn, FusedAppleCceOptions, FusedCausalSdpaFn,
    FusedRmsNormFn, FusedSwiGluFn, apply_custom,
};
pub use error::{AutogradError, Result};
pub use families::{
    axial_rope_2d, clamp_act, gdn_chunked, hc_mix, mamba2_chunked_ssd, mamba2_conv1d_silu,
    mamba2_grouped_rmsnorm_gated, partial_rope, qsa_sparse_attn,
};
pub use fp8::{
    Fp8ExecutionPath, Fp8LinearConfig, Fp8LinearState, Fp8LinearStats, Fp8ScaleSnapshot,
    LinearFp8Fn, linear_fp8,
};
pub use fused_blocks::{gelu_mlp_bias, mha_qkv_sdpa, swiglu_mlp};
pub use linear_tdt::{FusedLinearTdtLossFn, linear_tdt_loss};
pub use moe::{GroupedMoeOutput, MoeActivation, grouped_moe_ffn};
pub use norm_seq::{
    MoeOutput, batch_norm, dora_linear, group_norm, gru_forward, layer_norm, lstm_forward,
    moe_grouped_ffn, rms_norm, rope_1d, rope_2d, rope_3d, scaled_dot_product_attention,
    sdpa_general, selective_scan_ssm, spectral_norm, stft_diff, swiglu, weight_norm,
};
pub use qat::{FusedGroupQatSteFn, fake_quantize_group_ste, fake_quantize_ste};
pub use seq_block::{
    FusedBiasNormFn, FusedDepthwiseConv1dFn, FusedRelPosSdpaFn, FusedSwooshFn, RelPosSdpaConfig,
    bias_norm, depthwise_conv1d_btc, rel_pos_sdpa, swash, swoosh_l, swoosh_r,
};
pub use seq_loss::{
    CtcLossConfig, FusedCtcLossFn, FusedTdtLossFn, SeqLossReduction, TdtLossConfig, ctc_loss,
    tdt_loss,
};
pub use tensa_ops::{
    BiasNormParams, CtcLossParams, DepthwiseConv1dParams, QatScheme, RelPosSdpaParams,
    SharedSeqBlockFwdOps, SharedSeqBlockOps, SharedSeqLossOps, SwooshMode, SwooshParams,
    TdtLossParams, TrainBackend, Vq4dQatParams,
};
pub use variable::{GradHook, GradNode, VarId, Variable, grad, unbroadcast_var};
pub use vq4d_qat::{FusedVq4dQatFn, Vq4dQatConfig, fake_quantize_vq4d_ste};
