//! Shared cross-model GPU compute kernels for Tensa (`clade:RFC-109`).
//!
//! `tensa-ops` consolidates the core dense, quantized, normalization, embedding, and elementwise
//! GPU kernels shared across Tensa model crates on both Apple Metal 2/3/4 NAX and NVIDIA CUDA
//! (SM80+ Tensor Cores):
//! - **BF16 + MLX affine Q8/Q4** (`SharedBf16Ops`): `bf16_gemv`, `bf16_gemm`, `bf16_gemm_nax`,
//!   `qmv_affine_{8b,4b}`, `qmm_affine_{8b,4b}`, `qmm_nax_{8b,4b}`, `embed_lookup_{bf16,q8,q4}`,
//!   `rmsnorm_bf16`, `swiglu_bf16`, `silu_bf16`, `add_scaled_bf16`, `f32_to_bf16`, `bf16_to_f32`.
//! - **FP32 + MLX affine Q8** (`SharedF32Ops`): `f32_gemv`, `f32_gemm`, `f32_gemm_nax`,
//!   `qmv_affine_8b_f32`, `qmm_affine_8b_f32`, `layernorm_f32`, `rmsnorm_f32`, `swiglu_f32`.
//!
//! All pipelines are compiled once at load time and cached directly in struct fields so hot-path
//! dispatches incur zero allocations, zero locks, and zero string lookups.
#![forbid(unsafe_code)]

pub mod attn_nope;
pub mod audio;
pub mod autotune;
pub mod awq_gptq;
#[cfg(feature = "cpu")]
pub mod cpu;
#[cfg(feature = "cpu")]
mod cpu_diffusion;
#[cfg(feature = "cpu")]
mod cpu_distill;
#[cfg(feature = "cpu")]
mod cpu_fp8_train;
#[cfg(feature = "cpu")]
mod cpu_gdn_bwd;
#[cfg(feature = "cpu")]
mod cpu_gemma4_bwd;
#[cfg(feature = "cpu")]
mod cpu_gguf;
#[cfg(feature = "cpu")]
mod cpu_mamba2_bwd;
#[cfg(feature = "cpu")]
mod cpu_moe_train;
#[cfg(feature = "cpu")]
mod cpu_optim_fused;
#[cfg(feature = "cpu")]
mod cpu_paged_infer;
#[cfg(feature = "cpu")]
mod cpu_qat;
#[cfg(feature = "cpu")]
mod cpu_seq_block;
#[cfg(feature = "cpu")]
mod cpu_seq_loss;
#[cfg(feature = "cpu")]
mod cpu_sparse_attn;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod delta_attn;
pub mod dense_bf16_ops;
pub mod devpos;
pub mod diffusion_ops;
pub mod distill;
pub mod fa4;
pub mod fp8_train;
pub mod gdn_bwd;
pub mod gemma4_bwd;
pub mod gguf_moe;
pub mod gguf_quant;
pub mod infer;
pub mod kv_rot;
pub mod linear_weight;
pub mod lowbit;
pub mod mamba2;
pub mod mamba2_bwd;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod metal;
pub mod mla;
pub mod moe_relu2;
pub mod moe_router;
pub mod moe_swiglu;
pub mod moe_train;
pub mod mrope;
pub mod nvfp;
mod nvfp_moe_grouped;
pub mod optim_fused;
pub mod paged_infer;
pub mod qat;
pub mod quant_ops;
pub mod rope_shift;
pub mod seq_block;
pub mod seq_loss;
#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
mod shared_gpu_ops;
pub mod sparse_attn;
pub mod speculative;
pub mod train;
pub mod vision;
mod vision_bf16;
pub mod vision_bf16_train;
pub mod vision_implicit;
pub mod vision_train;
pub mod vq4d_qat;

pub use attn_nope::{
    NOPE_ATTN_MAX_HEAD_DIM, NopeAttnParams, NopeKvAppendParams, SharedNopeAttnOps,
};
pub use audio::{
    AudioAdamWParams, AudioConvReorderBwdParams, AudioGemmParams, AudioInferAdaLnZeroParams,
    AudioInferAddCtParams, AudioInferBiasActParams, AudioInferBtdBctParams,
    AudioInferCacheExtractParams, AudioInferCausalConv1dParams, AudioInferCausalTransConv1dParams,
    AudioInferCfgEulerParams, AudioInferChunkCausalSdpaParams, AudioInferConv1dIm2ColParams,
    AudioInferConvReorderParams, AudioInferDitPackParams, AudioInferDitQkvCacheParams,
    AudioInferDitQkvRopeParams, AudioInferElemActParams, AudioInferFlashChunkSdpaParams,
    AudioInferGemmOutToCtParams, AudioInferGemmParams, AudioInferIm2ColParams,
    AudioInferNormParams, AudioInferNsfSineParams, AudioInferPosEmbChunkParams,
    AudioInferReflectPad1Params, AudioInferSnakeBetaParams, AudioInferSnakeParams,
    AudioInferStridedConv1dParams, AudioInferUpsampleParams, AudioInferWindowedMhaParams,
    AudioRopeParams, AudioSdpaParams, AudioTowerBwdOps, CAMP_EMB_DIM, CAMP_FEAT_DIM, CampPlus,
    CampPlusFbank, CampTensor, Conv1dDwParams, ElemParams, EmbedDomParams, GradScaleParams,
    Im2Col1dParams, Im2Col2dParams, ImplicitConv2dParams, Layout4dParams, LengthRegParams,
    MelCropParams, NormParams, Pad1dParams, ParamNormParams, PowerSpecParams, ResScaleParams,
    SharedAudioInferOps, SharedAudioOps, SpecLossParams, SplitKGemmParams, StftParams,
    VocosHeadParams, WeightNormParams, campplus_fbank,
};
pub use autotune::{DEFAULT_BM64_MIN_M, TrainAutotuneProfile};
pub use awq_gptq::{
    AwqPackedRef, GptqPackedRef, GptqZeroOffset, RepackedAffine4, repack_awq_to_affine4,
    repack_gptq_to_affine4,
};
#[cfg(feature = "cpu")]
pub use cpu::{CpuOpsLibrary, build_cpu_train_library};
#[cfg(feature = "cuda")]
pub use cuda::{
    SharedBf16Ops, SharedCudaOps, SharedF32Ops, SharedOpsLibrary, TENSA_CUDA_PRELUDE,
    TENSA_OPS_CUDA_BUNDLE,
};
pub use delta_attn::{
    KDA_MAX_HEAD_DIM, KdaCommitParams, KdaConvParams, KdaGatedNormParams, KdaRecurrentParams,
    KdaSplitQkvfgParams, SharedDeltaAttnOps,
};
pub use dense_bf16_ops::SharedDenseBf16Ops;
pub use devpos::{
    DecodeStepGraph, DecodeStepGraphStats, DevicePosTable, PendingDecodeStep, decode_graph_key,
};
pub use diffusion_ops::{
    AdaLnModulateParams, GatedResidualAddParams, RopeNdParams, SharedDiffusionOps,
    TimestepSinusoidalParams,
};
pub use distill::{
    ChunkedKlParams, DISTILL_IGNORE_ID, DISTILL_MAX_TOP_K, DistillKlTileParams, DistillScratch,
    SharedDistillOps,
};
pub use fa4::{FA4_RESCALE_TAU, Fa4SdpaStats, fa4_causal_sdpa_reference_f32, fa4_fast_exp2_f32};
pub use fp8_train::{
    Fp8DelayedUpdateParams, Fp8Format, Fp8QuantParams, Fp8TransposeQuantParams, SharedFp8TrainOps,
};
pub use gdn_bwd::{
    GDN_MAX_DK, GdnTrainParams, HcMixTrainParams, QsaSparseAttnParams, SharedGdnBwdOps,
};
pub use gemma4_bwd::{
    AxialRope2dParams, ClampActParams, GEMMA4_MAX_HEAD_DIM, PartialRopeParams, SharedGemma4BwdOps,
};
pub use gguf_moe::{GgufMoeParams, GgufMoeView, GgufMoeWeight, SharedGgufMoeOps};
pub use gguf_quant::{
    BlockFp8MatParams, GgufEmbedParams, GgufMatParams, GgufView, GgufWeight, SharedGgufOps,
};
pub use infer::{
    ActivationDType, InferArgmaxParams, InferCausalAttnParams, InferEmbedParams,
    InferLoraDownParams, InferLoraUpAddParams, InferNormParams, InferPagedAttnParams,
    InferQkRopeParams, InferQuantParams, InferSampleCodec0Params, InferSampleTopKParams,
    InferSparseBiasEntry, InferSparseBiasParams, InferSwiGluParams, SharedInferOps,
};
pub use kv_rot::{
    KvHadamardParams, KvRotDequant4bParams, KvRotQuant4bParams, SharedKvRotOps, fwht_f32_inplace,
    is_valid_kv_rot_head_dim, kv_rot_4b_group_size,
};
pub use linear_weight::{
    LoadTimeQuantBits, NvfpWeight, RuntimeLoraOverlay, SharedLinearWeight, UnifiedLinearOps,
};
pub use lowbit::{
    BlockHadamardParams, LowBitMode, Q2EoraMatParams, Q2EoraMoeParams, Q2EoraQuantizedMatrix,
    SharedLowBitOps, block_hadamard_ortho_rot_f32_inplace, is_valid_hadamard_block_size,
    quantize_matrix_q2_eora_cpu, rademacher_sign,
};
pub use mamba2::{
    MAMBA2_MAX_CHUNK_SIZE, MAMBA2_MAX_STATE_SIZE, Mamba2ConvParams, Mamba2NormParams,
    Mamba2SsmParams, SharedMamba2Ops,
};
pub use mamba2_bwd::{
    MAMBA2_BWD_CHUNK_MAX, Mamba2ConvTrainParams, Mamba2GatedNormTrainParams, Mamba2SsdTrainParams,
    SharedMamba2BwdOps,
};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "cuda"))]
pub use metal::TENSA_OPS_METALLIB;
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
pub use metal::{SharedBf16Ops, SharedF32Ops, SharedOpsLibrary, TENSA_OPS_METALLIB};
pub use mla::{
    MLA_MAX_KV_LORA_RANK, MLA_MAX_ROPE_DIM, MlaAttnParams, MlaBatchedHeadProjParams,
    MlaHeadGateParams, MlaKvAppendParams, MlaRopeLayout, MlaRopeParams, MlaSplit2dParams,
    SharedMlaOps,
};
pub use moe_relu2::{
    Add3RmsNormParams, Nvfp4QuantRowsParams, Relu2ElemParams, Relu2MoeParams, SharedRelu2MoeOps,
    nvfp4_moe_preq_scratch_bytes,
};
pub use moe_router::{
    LOGITS_TOPK_CHUNK_SIZE, LOGITS_TOPK_MAX_K, LogitsTopKParams, MOE_ROUTER_MAX_EXPERTS,
    MOE_ROUTER_MAX_TOP_K, MoeFusedRouterParams, MoeSigmoidRouterParams, SharedMoeRouterOps,
};
pub use moe_swiglu::{SharedSwiGluMoeOps, SwiGluMoeParams, SwiGluMoeQ4Bank};
pub use moe_train::{
    MOE_TRAIN_MAX_EXPERTS, MOE_TRAIN_MAX_TOP_K, MOE_TRAIN_TILE_M, MOE_TRAIN_TILE_N,
    MoeGroupedGemmParams, MoePermuteParams, MoeRouterTrainParams, SharedMoeTrainOps, moe_max_tiles,
};
pub use mrope::{
    MRoPeMode, MRoPeParams, MRoPePositions, MRoPeSectionSpec, MultimodalSpan, SharedMRoPeOps,
    build_mrope_3d_positions, build_vit_2d_positions, encode_mrope_bf16, mrope_bf16_cpu,
};
pub use nvfp::{
    Mxfp8MatParams, Mxfp8View, NVFP_NAX_MIN_M, Nvfp4MatParams, Nvfp4View, Nvfp4W4a4MatParams,
    NvfpMoeParams, QkL2ClipLogScaleParams, SharedNvfpOps, SituGluParams, SoftcapParams,
    nvfp4_dense_preq_scratch_bytes, repack_nvfp4_marlin_2d,
};
pub use nvfp_moe_grouped::{NVFP_MOE_GROUPED_MAX_EXPERTS, NVFP_MOE_TILE_BYTES};
pub use optim_fused::{
    MULTI_TENSOR_ADAMW_BLOCK_ELEMS, MULTI_TENSOR_ADAMW_FLAG_BF16_GRAD,
    MULTI_TENSOR_ADAMW_FLAG_WRITE_BF16_PARAM, MultiTensorAdamWEntry, MultiTensorAdamWParams,
    OPTIM_Q8_BLOCK_SIZE, OptimAdamWGuardedParams, OptimGuardParams, OptimNormParams,
    OptimScaleParams, OptimStepParams, SharedOptimFusedOps,
};
pub use paged_infer::{
    ArgmaxRowsParams, GatherRowsParams, GumbelMaxRowsParams, PAGED_INFER_MAX_HEAD_DIM,
    PAGED_KV_BLOCK_SIZE, PAGED_SCATTER_SKIP_SLOT, PAGED_SPLITKV_MAX_SPLITS, PagedGqaDecodeParams,
    PagedGqaPrefillParams, PagedGqaSplitKvParams, PagedInferBackend, PagedKvScatterParams,
    PagedQkvNormRopeScatterParams, SharedPagedInferOps, recommended_argmax_blocks,
    recommended_splitkv_splits,
};
pub use qat::{
    GroupQatParams, QatScheme, QatSteBwdParams, SharedQatOps, VQ4D_MAX_CODEBOOK_SIZE,
    Vq4dQatParams, qat_clip_mask_words, validate_group_qat_spec, validate_vq4d_qat_params,
};
pub use quant_ops::{
    LM_HEAD_ARGMAX_MAX_TGS, MarlinAffineParams, MarlinAffineView, MarlinAffineWeight,
    RepackedMarlinAffine, SharedQuantOps, repack_affine_marlin_2d, repack_affine_marlin_3d,
    should_repack_affine_marlin,
};
pub use rope_shift::{RopeShiftParams, SharedRopeShiftOps};
pub use seq_block::{
    BiasNormParams, DepthwiseConv1dParams, REL_POS_SDPA_MAX_HEAD_DIM, REL_POS_SDPA_MAX_POS_DIM,
    RelPosSdpaParams, SEQ_DWCONV_MAX_KERNEL, SharedSeqBlockFwdOps, SharedSeqBlockOps, SwooshMode,
    SwooshParams,
};
pub use seq_loss::{
    CTC_MAX_TARGET_LEN, CtcLossParams, SharedSeqLossOps, TDT_MAX_DURATIONS, TdtLossParams,
};
pub use sparse_attn::{
    SPARSE_ATTN_MAX_HEAD_DIM, SPARSE_ATTN_MAX_TOP_K, SharedSparseAttnOps, SparseBlockGqaParams,
    SparsePoolBlockKeysParams, SparseScoreTopkParams,
};
pub use speculative::{
    DEFAULT_MAX_SPEC_DRAFTS, MAX_SPEC_DRAFTS, NgramSpecDrafter, SpeculativeDecoderConfig,
    SpeculativeError, SpeculativeRng, SpeculativeSamplingMode, SpeculativeStats,
    SpeculativeVerifyOutcome, sample_from_probs, topk_distribution_from_logits,
    verify_draft_tokens, verify_draft_tokens_full_logits, verify_draft_tokens_with_draft_probs,
    verify_draft_tokens_with_provider,
};
pub use train::{
    ADAMW_Q8_BLOCK_SIZE, AdamWStepParams, BiasBwdParams, CCE_IGNORE_INDEX, CceParams, CceScratch,
    CceTileParams, CopyRowsParams, EmbedBwdParams, GatedSplitBwdParams, GemmTrainParams,
    QuantTrainParams, ReadoutCeBwdParams, ReadoutLossMode, RmsNormBwdParams, RopeBwdParams,
    SampleTopKTopPParams, SdpaBwdParams, SdpaFwdParams, SdpaMaskMode, SdpaVarlenParams,
    SharedTrainOps,
};
pub use vision::{ChannelModMode, Conv2dSpec, SharedVisionOps, VisionActivation, VisionBackend};
pub use vision_bf16_train::{SharedVisionBf16TrainOps, VisionBf16TrainBackend};
pub use vision_implicit::quantize_conv2d_weights_per_channel_i8;
pub use vision_train::{SharedVisionTrainOps, VisionTrainBackend};

/// Backend extension loading the shared `tensa-ops` training & forward library generically across
/// Apple Metal and NVIDIA CUDA without per-backend `#[cfg]` branching in downstream trainers.
pub trait TrainBackend: tensa_core::Backend {
    /// Loads and autotunes [`SharedTrainOps`] bound to this GPU context.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_train_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedTrainOps<Self>>;

    /// Loads [`SharedAudioOps`] (Stage-D multimodal & audio training kernels) bound to this GPU.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_audio_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedAudioOps<Self>>;

    /// Loads [`SharedQatOps`] (GPU-first Group-STE QAT kernels) bound to this device.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_qat_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedQatOps<Self>>;

    /// Loads [`SharedOptimFusedOps`] (zero-sync device clip/guard & FP32/Q8 AdamW kernels) bound
    /// to this device.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_optim_fused_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedOptimFusedOps<Self>>;

    /// Loads [`SharedDistillOps`] (1 MiB chunked Top-K KL distillation kernels) bound to this
    /// device.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_distill_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedDistillOps<Self>>;

    /// Loads [`AudioTowerBwdOps`] (`AudioTower` BF16 conv-reorder & varlen windowed SDPA backward)
    /// bound to this device.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_audio_tower_bwd_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<AudioTowerBwdOps<Self>>;

    /// Loads [`SharedMoeTrainOps`] (zero-sync GPU Grouped-MoE forward & backward kernels) bound
    /// to this device.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_moe_train_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedMoeTrainOps<Self>>;

    /// Loads [`SharedGemma4BwdOps`] (Gemma 4 Partial/2D Axial RoPE & Clipped Linear kernels).
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_gemma4_bwd_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedGemma4BwdOps<Self>>;

    /// Loads [`SharedMamba2BwdOps`] (Mamba-2 Conv1d/Chunked SSD/Gated RMSNorm training kernels).
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_mamba2_bwd_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedMamba2BwdOps<Self>>;

    /// Loads [`SharedGdnBwdOps`] (Qwen4 Gated DeltaNet/Hyper-Connections/QSA training kernels).
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_gdn_bwd_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedGdnBwdOps<Self>>;

    /// Loads [`SharedFp8TrainOps`] (fused E4M3/E5M2 quantization, tiled transpose, amax, and
    /// zero-D2H delayed scaling kernels).
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_fp8_train_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedFp8TrainOps<Self>>;

    /// Loads [`SharedSeqLossOps`] (fused CTC, RNN-T, and Pruned/Full TDT sequence-transduction
    /// loss kernels) bound to this device.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_seq_loss_ops(self: &std::sync::Arc<Self>)
    -> tensa_core::Result<SharedSeqLossOps<Self>>;

    /// Loads [`SharedSeqBlockOps`] (fused Conformer/Zipformer/Zapformer Depthwise Conv1d,
    /// `SwooshR/L/Swash`, `BiasNorm`, and $O(T)$-memory Relative-Position FlashAttention kernels)
    /// bound to this device.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_seq_block_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedSeqBlockOps<Self>> {
        Err(tensa_core::BackendError::Pipeline {
            name: "seq_block_ops".into(),
            reason: "seq_block_ops not implemented for this backend".into(),
        })
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl TrainBackend for tensa_metal::MetalContext {
    fn load_train_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedTrainOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedTrainOps::from_library_autotuned(self.as_ref(), lib.library())
    }

    fn load_audio_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedAudioOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedAudioOps::from_library(lib.library())
    }

    fn load_qat_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedQatOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedQatOps::from_library(lib.library())
    }

    fn load_optim_fused_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedOptimFusedOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedOptimFusedOps::from_library(lib.library())
    }

    fn load_distill_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedDistillOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedDistillOps::from_library(lib.library())
    }

    fn load_audio_tower_bwd_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<AudioTowerBwdOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        AudioTowerBwdOps::from_library(lib.library())
    }

    fn load_moe_train_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedMoeTrainOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedMoeTrainOps::from_library(lib.library())
    }

    fn load_gemma4_bwd_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedGemma4BwdOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedGemma4BwdOps::from_library(lib.library())
    }

    fn load_mamba2_bwd_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedMamba2BwdOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedMamba2BwdOps::from_library(lib.library())
    }

    fn load_gdn_bwd_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedGdnBwdOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedGdnBwdOps::from_library(lib.library())
    }

    fn load_fp8_train_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedFp8TrainOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedFp8TrainOps::from_library(lib.library())
    }

    fn load_seq_loss_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedSeqLossOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedSeqLossOps::from_library(lib.library())
    }

    fn load_seq_block_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedSeqBlockOps<Self>> {
        let lib = metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedSeqBlockOps::from_library(lib.library())
    }
}

#[cfg(feature = "cuda")]
impl TrainBackend for tensa_cuda::CudaContext {
    fn load_train_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedTrainOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedTrainOps::from_library_autotuned(self.as_ref(), lib.library())
    }

    fn load_audio_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedAudioOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedAudioOps::from_library(lib.library())
    }

    fn load_qat_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedQatOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedQatOps::from_library_for_device(lib.library(), true)
    }

    fn load_optim_fused_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedOptimFusedOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedOptimFusedOps::from_library_for_device(lib.library(), true)
    }

    fn load_distill_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedDistillOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedDistillOps::from_library(lib.library())
    }

    fn load_audio_tower_bwd_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<AudioTowerBwdOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        AudioTowerBwdOps::from_library(lib.library())
    }

    fn load_moe_train_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedMoeTrainOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedMoeTrainOps::from_library_for_device(lib.library(), true)
    }

    fn load_gemma4_bwd_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedGemma4BwdOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedGemma4BwdOps::from_library_for_device(lib.library(), true)
    }

    fn load_mamba2_bwd_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedMamba2BwdOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedMamba2BwdOps::from_library_for_device(lib.library(), true)
    }

    fn load_gdn_bwd_ops(self: &std::sync::Arc<Self>) -> tensa_core::Result<SharedGdnBwdOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedGdnBwdOps::from_library_for_device(lib.library(), true)
    }

    fn load_fp8_train_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedFp8TrainOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedFp8TrainOps::from_library_for_device(lib.library(), true)
    }

    fn load_seq_loss_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedSeqLossOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedSeqLossOps::from_library(lib.library())
    }

    fn load_seq_block_ops(
        self: &std::sync::Arc<Self>,
    ) -> tensa_core::Result<SharedSeqBlockOps<Self>> {
        let lib = cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedSeqBlockOps::from_library(lib.library())
    }
}
