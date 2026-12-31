//! Qwen4-35B-A3B GPU kernel contract, launch heuristics, and shader libraries built on
//! [`tensa_core`] (`clade:RFC-109`, `clade:DES-439`).
//!
//! Core backend traits (`Backend`, `DeviceBuffer`, `CommandList`, `ScratchArena`, `QuantWeight`,
//! `SafetensorsRepo`, etc.) live in [`tensa_core`] and are re-exported here for compatibility.
#![forbid(unsafe_code)]

pub mod kernels;
pub mod mxfp;
pub mod params;
pub mod quant_ext;
pub mod qwen4_backend;
pub mod weights_ext;

pub use kernels::{MarlinView, MarlinWeight, Qwen4Kernels};
pub use mxfp::{
    FP4_E2M1_LUT, MxfpFormat, MxfpMatParams, MxfpWeight, MxfpWeightView, RequantMxParams,
    compute_full_vocab_kld, quantize_mxfp4_cpu, should_requantize_shared_tensor, ue8m0_to_f32,
};
pub use params::{
    BatchedMtpSampleParams, BatchedSampleSlotDesc, DFlashAttnParams, DFlashCaptureParams,
    DFlashConvParams, DFlashGemmParams, DFlashNormParams, DFlashRopeParams, DFlashSelectorParams,
    DFlashTopKEntry, DFlashTopKParams, EmbedParams, ExpertPagedLayout, GdnParams, GdnSlotDesc,
    GdnVarlenPrefillSlotDesc, GdnVerify2SlotDesc, GdnVerify3SlotDesc, HcMixParams, HcNormParams,
    IndexerMropeParams, IndexerParams, IndexerRopeOffsetParams, LoraParams, MTP_SPARSE_DIST_M,
    MoeParams, PleGateParams, PleHashParams, PleSlotDesc, QsaDenseIdxParams, QsaKvQ8Params,
    QsaMropeParams, QsaParams, QsaRemapParams, QsaRopeOffsetParams, QsaSlotDesc, QsaSplitKvParams,
    RequantParams, SampleParams, SpecTreeMetaW8, SpecTreeSampleW8, TreeDeltaPenaltyParams,
    VisionAttnParams, VisionGemmEpilogue, VisionGemmParams, VisionNormParams,
    VisionPosInterpParams, VisionRope2dParams, VisionScatterParams,
};
pub use quant_ext::Qwen4QuantExt;
pub use qwen4_backend::{LaunchTuning, Qwen4Backend, SimdgroupRows};
pub use tensa_core::{
    ARENA_ALIGN, ArenaSlot, Backend, BackendError, BatchOptions, CommandList, CudaSourceBundle,
    DeviceBuffer, DeviceCaps, DeviceKind, DeviceView, GgmlType, GgufRepo, GgufTensorInfo,
    GgufValue, KernelEncoder, KernelLibrary, MetalTier, PendingWork, Placement, PodElement,
    QuantView, QuantWeight, ResidencySet, Result, SafetensorsRepo, ScratchArena, ShardTensorMeta,
    TieredMetallib, dequantize_gguf_bytes_to_f32, dequantize_iq4_nl_block, dequantize_q8_0_block,
};
pub use tensa_ops::{GgufMoeView, GgufMoeWeight, SharedGgufMoeOps};
pub use weights_ext::Qwen4WeightsExt;
