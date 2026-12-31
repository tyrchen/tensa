//! The Qwen4 kernel set (`clade:DES-439` §4.3): every kernel of the forward pass, MTP
//! speculative decoding, sampling, and load-time weight re-quantization.
//!
//! The launchers here are shared by every backend. Each backend compiles kernels with the same
//! names, argument order, and launch geometry, and records them through its [`KernelEncoder`];
//! the engine therefore drives Metal and CUDA through one code path.
//!
//! Each method validates its arguments, binds the views, and records one or more kernel launches;
//! launches inside one method are ordered by the backend, launches across methods are ordered by
//! the caller's [`crate::CommandList::barrier`] calls.

mod dflash2_ops;
mod marlin;
mod mxfp_ops;
mod quant;
mod vision;

use dflash2_ops::DFlash2Kernels;
use marlin::MarlinKernels;
pub use marlin::{MarlinView, MarlinWeight};
use mxfp_ops::MxfpKernels;
use quant::QuantKernels;
use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary, Placement,
    QuantView, QuantWeight, Result,
};
use tensa_ops::{GgufMoeView, SharedGgufMoeOps};
use vision::VisionKernels;

use crate::{
    params::{
        BatchedMtpSampleParams, DFlashAttnParams, DFlashCaptureParams, DFlashConvParams,
        DFlashGemmParams, DFlashNormParams, DFlashRopeParams, DFlashSelectorParams,
        DFlashTopKParams, EmbedParams, ExpertPagedLayout, GdnParams, HcMixParams, HcNormParams,
        IndexerMropeParams, IndexerParams, IndexerRopeOffsetParams, LoraParams, MoeParams,
        PleGateParams, PleHashParams, QsaKvQ8Params, QsaMropeParams, QsaParams, QsaRemapParams,
        QsaRopeOffsetParams, QsaSplitKvParams, RequantParams, SampleParams, SpecTreeMetaW8,
        SpecTreeSampleW8, TreeDeltaPenaltyParams, VisionAttnParams, VisionGemmParams,
        VisionNormParams, VisionPosInterpParams, VisionRope2dParams, VisionScatterParams,
    },
    qwen4_backend::{LaunchTuning, Qwen4Backend},
};

/// Maximum sequence length supported by the atomic-counter fused kernels (`moe_router_topk_fused`
/// and `argmax_bf16_multiblock`), covering decode (`S=1`), MTP verification, and `B=64 K=2`
/// (`S = 192`).
const FUSED_ATOMIC_MAX_S: u32 = 192;
/// Number of blocks per token launched by `argmax_bf16_multiblock`.
const ARGMAX_MULTIBLOCK_BLOCKS: u32 = 128;
/// Number of threadgroups launched by fused `lm_head + Stage-1 Tile-Argmax` (`<= 256` so Stage 2
/// reduces all tiles in one 256-thread pass; 256 TGs x 4 SGs = 1,024 SGs saturating M5 Pro/Max).
const LM_HEAD_ARGMAX_TILES: u32 = 256;

/// Optional Metal 4.1+ & P4 advanced kernels (`clade:DES-476` P4):
/// - 16-row WY block-matrix GDN prefill (`simdgroup_float8x8`, portable M1-M5+)
/// - Two-stage chunked exact 8-bit radix QSA Top-K (`> 32K` / `> 131K` / `1M` ctx)
/// - Opt-in (`TENSA_CHAINED_MOE=1`) deadlock-free Metal 4.1 chained NAX MoE
#[derive(Debug)]
struct P4AdvancedKernels<B: Backend> {
    gdn_wy_solve: Option<B::Kernel>,
    gdn_wy_scan: Option<B::Kernel>,
    gdn_wy_sol_buf: Option<B::Buffer>,
    use_gdn_wy: bool,
    qsa_topk_chunk_s1: Option<B::Kernel>,
    qsa_topk_chunk_s2: Option<B::Kernel>,
    qsa_chunk_scores: Option<B::Buffer>,
    qsa_chunk_ids: Option<B::Buffer>,
    moe_chained_zero: Option<B::Kernel>,
    moe_chained_nax: Option<B::Kernel>,
    moe_chained_sync: Option<B::Buffer>,
    use_chained_moe: bool,
    qsa_dense_prefill_nax: Option<B::Kernel>,
    qsa_indexed_prefill_nax: Option<B::Kernel>,
    use_qsa_nax: bool,
    tree_verify_sample_w8: Option<B::Kernel>,
    logits_tree_delta_penalties: Option<B::Kernel>,
    qsa_kv_quantize_q8: Option<B::Kernel>,
    qsa_kv_dequantize_q8: Option<B::Kernel>,
    moe_gate_up_swiglu_3b: Option<B::Kernel>,
    moe_down_combine_3b: Option<B::Kernel>,
    lora_project_a_bf16: Option<B::Kernel>,
    lora_add_b_bf16: Option<B::Kernel>,
    qsa_dense_splitkv_s1: Option<B::Kernel>,
    qsa_indexed_splitkv_s1: Option<B::Kernel>,
    qsa_splitkv_reduce: Option<B::Kernel>,
    qsa_splitkv_buf: Option<B::Buffer>,
    qsa_splitkv_min_len: u32,
}

impl<B: Backend> P4AdvancedKernels<B> {
    const GDN_WY_MAX_HV: usize = 32;
    const GDN_WY_MAX_BLKS: usize = 64; // covers up to S = 1024 prefill chunks!
    const GDN_WY_SOL_FLOATS: usize = 544;
    const QSA_CHUNK_MAX_S: usize = 64;
    const QSA_CHUNK_MAX_CHUNKS: usize = 64;
    const QSA_CHUNK_TOPK: usize = 512;
    const QSA_SPLITKV_MAX_S: usize = 8;
    const QSA_SPLITKV_MAX_HQ: usize = 16;
    const QSA_SPLITKV_MAX_SPLITS: usize = 8;
    const QSA_SPLITKV_STRIDE: usize = 258; // D=256 + m + l

    fn load(dev: &B, lib: &B::Library) -> Result<Self> {
        let gdn_wy_solve = lib.kernel("gdn_wy_solve_blk16_native").ok();
        // Opt-in Metal 4.1 NAX 16-row WY block scan (`TENSA_GDN_WY=1`, default off: while 1.26x-
        // 1.76x faster in isolated S=512 microbenchmarks, real 35B M5 Pro A/B showed BF16 WY
        // staging shifts multi-layer prefill hidden states and lowers DFlash2 acceptance on
        // 6420t LongCtx vs exact FP32 P2 `gdn_tree4`).
        let gdn_wy_scan = lib.kernel("gdn_wy_scan_blk16_nax").ok();
        let use_gdn_wy = std::env::var("TENSA_GDN_WY")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let gdn_wy_sol_buf = if gdn_wy_solve.is_some() && gdn_wy_scan.is_some() {
            let elems = Self::GDN_WY_MAX_HV * Self::GDN_WY_MAX_BLKS * Self::GDN_WY_SOL_FLOATS;
            Some(dev.alloc_zeroed_buffer(elems * 4, Placement::Device)?)
        } else {
            None
        };

        let qsa_topk_chunk_s1 = lib.kernel("qsa_indexer_topk_chunk_stage1_native").ok();
        let qsa_topk_chunk_s2 = lib.kernel("qsa_indexer_topk_chunk_stage2_native").ok();
        let (qsa_chunk_scores, qsa_chunk_ids) = if qsa_topk_chunk_s1.is_some()
            && qsa_topk_chunk_s2.is_some()
        {
            let elems = Self::QSA_CHUNK_MAX_S * Self::QSA_CHUNK_MAX_CHUNKS * Self::QSA_CHUNK_TOPK;
            (
                Some(dev.alloc_zeroed_buffer(elems * 4, Placement::Device)?),
                Some(dev.alloc_zeroed_buffer(elems * 4, Placement::Device)?),
            )
        } else {
            (None, None)
        };

        let moe_chained_zero = lib.kernel("moe_chained_zero_sync_native").ok();
        let moe_chained_nax = lib.kernel("moe_chained_grouped_nax_4b").ok();
        let use_chained_moe = std::env::var("TENSA_CHAINED_MOE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let moe_chained_sync = if moe_chained_zero.is_some() && moe_chained_nax.is_some() {
            Some(dev.alloc_zeroed_buffer(3 * 256 * 4, Placement::Device)?)
        } else {
            None
        };

        let qsa_dense_prefill_nax = lib.kernel("qsa_dense_sdpa_prefill_nax").ok();
        let qsa_indexed_prefill_nax = lib.kernel("qsa_indexed_sdpa_prefill_nax").ok();
        let use_qsa_nax = !std::env::var("TENSA_QSA_NAX")
            .ok()
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
        let tree_verify_sample_w8 = lib.kernel("gpu_tree_verify_sample_w8_native").ok();
        let logits_tree_delta_penalties =
            lib.kernel("logits_apply_tree_delta_penalties_native").ok();
        let qsa_kv_quantize_q8 = lib.kernel("qsa_kv_quantize_q8_native").ok();
        let qsa_kv_dequantize_q8 = lib.kernel("qsa_kv_dequantize_q8_native").ok();
        let moe_gate_up_swiglu_3b = lib.kernel("moe_gate_up_swiglu_qmv_3b").ok();
        let moe_down_combine_3b = lib.kernel("moe_down_combine_qmv_3b").ok();
        let lora_project_a_bf16 = lib.kernel("lora_project_a_bf16_native").ok();
        let lora_add_b_bf16 = lib.kernel("lora_add_b_bf16_native").ok();
        let qsa_dense_splitkv_s1 = lib.kernel("qsa_dense_sdpa_splitkv_s1_native").ok();
        let qsa_indexed_splitkv_s1 = lib.kernel("qsa_indexed_sdpa_splitkv_s1_native").ok();
        let qsa_splitkv_reduce = lib.kernel("qsa_sdpa_splitkv_reduce_gated_native").ok();
        let qsa_splitkv_buf = if qsa_dense_splitkv_s1.is_some()
            && qsa_indexed_splitkv_s1.is_some()
            && qsa_splitkv_reduce.is_some()
        {
            let elems = Self::QSA_SPLITKV_MAX_S
                * Self::QSA_SPLITKV_MAX_HQ
                * Self::QSA_SPLITKV_MAX_SPLITS
                * Self::QSA_SPLITKV_STRIDE;
            Some(dev.alloc_zeroed_buffer(elems * 4, Placement::Device)?)
        } else {
            None
        };
        // Configurable minimum KV length for 2-Pass Split-KV FlashDecoding (`0` disables).
        let qsa_splitkv_min_len = std::env::var("TENSA_QSA_SPLITKV_MIN_LEN")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(1024);

        Ok(Self {
            gdn_wy_solve,
            gdn_wy_scan,
            gdn_wy_sol_buf,
            use_gdn_wy,
            qsa_topk_chunk_s1,
            qsa_topk_chunk_s2,
            qsa_chunk_scores,
            qsa_chunk_ids,
            moe_chained_zero,
            moe_chained_nax,
            moe_chained_sync,
            use_chained_moe,
            qsa_dense_prefill_nax,
            qsa_indexed_prefill_nax,
            use_qsa_nax,
            tree_verify_sample_w8,
            logits_tree_delta_penalties,
            qsa_kv_quantize_q8,
            qsa_kv_dequantize_q8,
            moe_gate_up_swiglu_3b,
            moe_down_combine_3b,
            lora_project_a_bf16,
            lora_add_b_bf16,
            qsa_dense_splitkv_s1,
            qsa_indexed_splitkv_s1,
            qsa_splitkv_reduce,
            qsa_splitkv_buf,
            qsa_splitkv_min_len,
        })
    }
}

/// Optional equal-width `W <= 8` speculative tree-verify & indexed-row commit kernels
/// (`clade:DES-476` P3). Loaded via `.ok()?` so Metal 3/4/4.1 enable tree verify automatically
/// while backends without tree shaders gracefully stay on chain verification.
#[derive(Debug)]
struct SpecTreeKernels<B: Backend> {
    gdn_pre_gbeta_tree: B::Kernel,
    gdn_step_tree_f32: B::Kernel,
    gdn_step_tree_i8: B::Kernel,
    gdn_replay_rows_f32: B::Kernel,
    gdn_replay_rows_i8: B::Kernel,
    gdn_conv_rollback_rows: B::Kernel,
    ple_hash_lookup_tree: B::Kernel,
    ple_short_conv_add_tree: B::Kernel,
    ple_rollback_rows: B::Kernel,
    qsa_qk_rope_kv_tree: B::Kernel,
    qsa_dense_sdpa_tree: B::Kernel,
    qsa_compact_kv: B::Kernel,
    qsa_indexer_update_rows: B::Kernel,
}

impl<B: Backend> SpecTreeKernels<B> {
    fn load(lib: &B::Library) -> Option<Self> {
        Some(Self {
            gdn_pre_gbeta_tree: lib
                .kernel("gdn_conv_silu_qknorm_gbeta_tree_w8_native")
                .ok()?,
            gdn_step_tree_f32: lib.kernel("gdn_gated_delta_step_tree_w8_native").ok()?,
            gdn_step_tree_i8: lib
                .kernel("gdn_gated_delta_step_int8_tree_w8_native")
                .ok()?,
            gdn_replay_rows_f32: lib.kernel("gdn_gated_delta_replay_rows_native").ok()?,
            gdn_replay_rows_i8: lib.kernel("gdn_gated_delta_replay_rows_int8_native").ok()?,
            gdn_conv_rollback_rows: lib.kernel("gdn_conv_state_rollback_rows_native").ok()?,
            ple_hash_lookup_tree: lib.kernel("ple_ngram_hash_lookup_tree_w8_native").ok()?,
            ple_short_conv_add_tree: lib.kernel("ple_short_conv_add_tree_w8_native").ok()?,
            ple_rollback_rows: lib.kernel("ple_state_rollback_rows_native").ok()?,
            qsa_qk_rope_kv_tree: lib
                .kernel("qsa_qk_norm_rope_kv_write_tree_w8_native")
                .ok()?,
            qsa_dense_sdpa_tree: lib.kernel("qsa_dense_sdpa_gated_tree_w8_native").ok()?,
            qsa_compact_kv: lib.kernel("qsa_compact_tree_kv_native").ok()?,
            qsa_indexer_update_rows: lib.kernel("qsa_indexer_update_blocks_rows_native").ok()?,
        })
    }
}

/// Indirect pointer-table batched kernels for per-slot stateful GDN/QSA/PLE decode steps.
#[derive(Debug)]
struct BatchedSlotKernels<B: Backend> {
    gdn_pre_gbeta: B::Kernel,
    gdn_step: B::Kernel,
    gdn_step_norm_gated: B::Kernel,
    gdn_step_norm_gated_int8: Option<B::Kernel>,
    gdn_step_norm_gated_verify2: B::Kernel,
    gdn_step_norm_gated_verify2_int8: B::Kernel,
    gdn_fused_step: Option<B::Kernel>,
    gdn_fused_step_fp16: Option<B::Kernel>,
    gdn_fused_step_int8: Option<B::Kernel>,
    gdn_step_norm_gated_verify2_fp16: Option<B::Kernel>,
    gdn_step_norm_gated_verify3: Option<B::Kernel>,
    gdn_step_norm_gated_verify3_fp16: Option<B::Kernel>,
    gdn_step_norm_gated_verify3_int8: Option<B::Kernel>,
    /// Mega-fused 1-Write Optimistic GDN Verify `[steps - 2 (0=v2, 1=v3, 2=v4)][fmt (0=fp32,
    /// 1=fp16, 2=int8)]` (`clade:RFC-132` P1).
    gdn_fused_verify_1write: Option<[[B::Kernel; 3]; 3]>,
    /// Sparse reject replay `[fmt (0=fp32, 1=fp16, 2=int8)]` paired with 1-Write Optimistic GDN
    /// Verify.
    gdn_reject_replay: Option<[B::Kernel; 3]>,
    /// Mega-fused variable-length batched GDN prefill `[fmt (0=fp32, 1=fp16, 2=int8)]`
    /// (`clade:RFC-132`).
    gdn_varlen_prefill: Option<[B::Kernel; 3]>,
    qsa_indexer_update: B::Kernel,
    qsa_qk_rope_kv: B::Kernel,
    qsa_dense_sdpa_gated: B::Kernel,
    ple_hash_lookup: B::Kernel,
    ple_short_conv_add: B::Kernel,
    mtp_gather_rows: B::Kernel,
    mtp_scatter_rows: B::Kernel,
}

/// Owned `tensa-ops` library + native GGUF 3D MoE Top-K pipelines (`clade:RFC-176`).
#[derive(Debug)]
struct GgufMoeKernels<B: Backend> {
    _library: B::Library,
    ops: SharedGgufMoeOps<B>,
}

/// Every kernel of the Qwen4 forward pass, MTP speculative decoding, sampling, and load-time
/// re-quantization, loaded from backend `B` and launched through its [`KernelEncoder`].
#[derive(Debug)]
pub struct Qwen4Kernels<B: Backend> {
    /// Owned Qwen4 shader/kernel library backing these handles.
    library: B::Library,
    /// Optional native GGUF 3D MoE Top-K pipelines backed by `tensa-ops`.
    gguf_moe: Option<GgufMoeKernels<B>>,
    /// Affine quantized linear projections (`3/4/6/8-bit`, `S=1`, `S=2..8`, tiled GEMM `S>=9`).
    pub(crate) quant: QuantKernels<B>,
    /// Optional OCP MXFP4 / MXFP8 / Int4Row (W4A8) hardware multi-plane NAX & SIMT kernels.
    mxfp: Option<MxfpKernels<B>>,
    /// Optional DFlash2 parallel block speculative draft model kernels.
    dflash2: Option<DFlash2Kernels<B>>,
    /// Vision Tower & 3D Interleaved MRoPE kernels (`clade:DES-508`).
    vision: VisionKernels<B>,
    /// Quantized embedding lookup + HC 4-stream tiling.
    pub embed_tile: B::Kernel,
    /// Hyper-Connections grouped RMSNorm.
    pub hc_norm: B::Kernel,
    /// Fused deferred residual inject + next grouped RMSNorm.
    pub hc_inject_norm: B::Kernel,
    /// Hyper-Connections `(1/HC)` scale + SiLU.
    pub hc_scale_silu: B::Kernel,
    /// Hyper-Connections sigmoid post-mix + optional `inject` emission.
    pub hc_post_mix: B::Kernel,
    /// Mega-fused `S=1..4` HC `scale_silu + up_proj + post_mix + inject` (`[s-1][8b/6b/4b]`).
    pub hc_up_post_mix_fused: [[B::Kernel; 3]; 4],
    /// Standalone in-place Hyper-Connections inject add.
    pub hc_inject_add: B::Kernel,
    /// Fused `silu(gate) * up` splitting a concatenated `gate_up` projection.
    pub swiglu_split: B::Kernel,
    /// Mega-fused `S=1..4` MoE shared expert `gate_up + SwiGLU + shared_expert_gate`
    /// (`[s-1][8b/6b/4b]`).
    pub moe_shared_fused: [[B::Kernel; 3]; 4],
    /// Gated DeltaNet mega-fused `conv1d + SiLU + Q/K L2-norm + conv_state + (g, beta)`.
    pub gdn_pre_gbeta: B::Kernel,
    /// Gated DeltaNet packed FP32 recurrent step (supports in-place state update).
    pub gdn_step: B::Kernel,
    /// Gated DeltaNet strided gated RMSNorm.
    pub gdn_norm_gated: B::Kernel,
    /// Full-GPU parallel BF16 router matvec `[S, E]`.
    pub moe_router_mv: B::Kernel,
    /// Tiled BF16 router GEMM `[S, E]` (`S >= 16`; matrix units where the backend has them).
    pub moe_router_gemm: B::Kernel,
    /// Exact Top-K + Softmax over `[S, E]` logits.
    pub moe_topk8: B::Kernel,
    /// Optional single-TG fused Top-K softmax + expert bucket sort for `S <= 8`
    /// (`moe_topk8_bucket_sort_native`, `clade:RES-236` P1-4).
    pub moe_topk8_bucket_sort: Option<B::Kernel>,
    /// Fused 4-bit g64 MoE `gate_proj + up_proj + SwiGLU`.
    pub moe_gate_up_swiglu_4b: B::Kernel,
    /// Fused 4-bit g64 MoE 8-expert `down_proj + weighted_sum + shared_gate * shared_out`.
    pub moe_down_combine_4b: B::Kernel,
    /// Optional indirect GPU-pointer paged 4-bit g64 MoE `gate_proj + up_proj + SwiGLU`
    /// (`clade:RES-236` P0-2 bounded SLRU expert slab cache).
    pub moe_gate_up_swiglu_4b_paged: Option<B::Kernel>,
    /// Optional indirect GPU-pointer paged 4-bit g64 MoE `down_proj + combine`.
    pub moe_down_combine_4b_paged: Option<B::Kernel>,
    /// Expert-grouped MoE prefill 256-bucket counting sort (`S >= 8`).
    pub moe_bucket_sort: B::Kernel,
    /// Expert-grouped MoE prefill fused `gate + up + SwiGLU` (`TM=16` SRAM tiling).
    pub moe_grouped_gate_up_4b: B::Kernel,
    /// Expert-grouped MoE prefill `down_proj` (`TM=16` SRAM tiling, `NR=2`).
    pub moe_grouped_down_4b: B::Kernel,
    /// Expert-grouped MoE prefill vectorized `top_k` + `shared_out` reduction.
    pub moe_combine_shared: B::Kernel,
    /// Zero-copy QSA Q/K RMSNorm + partial NeoX RoPE + direct KV-cache write.
    pub qsa_qk_rope_kv: B::Kernel,
    /// Paged QSA Q/K RMSNorm + partial NeoX RoPE + indirect hot-pool KV write.
    pub qsa_qk_rope_kv_paged: B::Kernel,
    /// In-place virtual -> physical QSA token index remapper using page table.
    pub qsa_remap_tok_indices: B::Kernel,
    /// Causal dense paged QSA token index builder on GPU.
    pub qsa_fill_dense_paged_indices: B::Kernel,
    /// Causal GQA dense SDPA + fused output `mul_sigmoid` gate.
    pub qsa_dense_sdpa_gated: B::Kernel,
    /// Prefill GQA-8 shared-KV dense SDPA + fused output `mul_sigmoid` gate (`S >= 8`).
    pub qsa_dense_sdpa_prefill_gqa8: B::Kernel,
    /// Zero-copy sparse indexed GQA SDPA + fused output `mul_sigmoid` gate.
    pub qsa_indexed_sdpa_gated: B::Kernel,
    /// Prefill GQA-8 shared-KV sparse indexed SDPA + fused output `mul_sigmoid` gate (`S >= 8`).
    pub qsa_indexed_sdpa_prefill_gqa8: B::Kernel,
    /// Group-32 Q4 paged QSA Q/K RMSNorm + partial NeoX RoPE + indirect 40 KiB page write.
    pub qsa_qk_rope_kv_q4_paged: B::Kernel,
    /// Group-32 Q4 sparse indexed GQA SDPA + fused output `mul_sigmoid` gate (`S < 8`).
    pub qsa_indexed_sdpa_gated_q4: B::Kernel,
    /// Group-32 Q4 prefill GQA-8 shared-KV sparse indexed SDPA + output gate (`S >= 8`).
    pub qsa_indexed_sdpa_prefill_gqa8_q4: B::Kernel,
    /// Multi-pass online-softmax Group-32 Q4 indexed SDPA accumulator for arbitrary spill ratios.
    pub qsa_indexed_sdpa_q4_accum: B::Kernel,
    /// GQA-8 multi-pass online-softmax Group-32 Q4 indexed SDPA accumulator (`S >= 8`, `HQ =
    /// 8*HK`).
    pub qsa_indexed_sdpa_q4_accum_gqa8: Option<B::Kernel>,
    /// Fused PLE 64-bit n-gram hash + 16-head 4-bit lookup + rolling tail update.
    pub ple_hash_lookup: B::Kernel,
    /// Fused PLE key/query RMSNorm + signed-sqrt gate + conv RMSNorm.
    pub ple_gate_norm: B::Kernel,
    /// Fused PLE dilated short-conv1d + SiLU + residual add into hidden state.
    pub ple_short_conv_add: B::Kernel,
    /// Single-pass vectorized BF16 argmax over `[S, V]`.
    pub argmax_bf16: B::Kernel,
    /// Full-vector vectorized BF16 RMSNorm (MTP `pre_fc_norm_embedding` / `pre_fc_norm_hidden`).
    pub rms_norm_full: B::Kernel,
    /// MTP broadcast residual fusion `proj_emb + proj_hid`.
    pub mtp_add_broadcast: B::Kernel,
    /// GPU-side token ID pack `dst[dst_idx] = src[src_idx]`.
    pub mtp_pack_token: B::Kernel,
    /// Fast vectorized BF16 slice copy.
    pub mtp_copy_bf16_slice: B::Kernel,
    /// Gated DeltaNet Conv1d state rollback after partial speculative accept.
    pub gdn_conv_rollback: B::Kernel,
    /// Layer-2 PLE Conv1d + n-gram tail rollback after partial speculative accept.
    pub ple_rollback: B::Kernel,
    /// BF16 -> F32 logits conversion + `llguidance` grammar bitmask.
    pub logits_bf16_to_f32_mask: B::Kernel,
    /// Repetition / presence / frequency penalty application on F32 logits.
    pub logits_apply_penalties: B::Kernel,
    /// GPU Top-P / Top-K / Min-P / Temperature categorical sampler.
    pub sample_top_p: B::Kernel,
    /// GPU exact target probability extractor for Leviathan speculative verification.
    pub target_prob_of_token: B::Kernel,
    /// Batched speculative draft sampler emitting sparse Q_s
    /// (`gpu_mtp_draft_sample_batched_native`, `clade:RFC-129` M2).
    pub mtp_draft_sample_batched: B::Kernel,
    /// Batched speculative verify + exact residual rejection / bonus sampler
    /// (`gpu_mtp_verify_sample_batched_native`, `clade:RFC-129` M2).
    pub mtp_verify_sample_batched: B::Kernel,
    /// QSA sparse indexer block-key update (`r=4` mean-pool + RMSNorm + RoPE).
    pub qsa_indexer_update: B::Kernel,
    /// QSA sparse indexer query preparation (`q_norm` + NeoX RoPE + scale).
    pub qsa_indexer_prep_q: B::Kernel,
    /// QSA sparse indexer block scoring (`sum_h relu(dot(q, block_keys))`).
    pub qsa_indexer_score: B::Kernel,
    /// QSA sparse indexer INT8 split block-key update (`int8_t` keys + `bf16` scales).
    pub qsa_indexer_update_q8: B::Kernel,
    /// QSA sparse indexer INT8 split block-key scoring.
    pub qsa_indexer_score_q8: B::Kernel,
    /// Tiled `simdgroup_bfloat8x8` prefill INT8 indexer scoring (`S >= 8`, `n_heads=4,
    /// head_dim=128`).
    pub qsa_indexer_score_q8_gemm: Option<B::Kernel>,
    /// QSA sparse indexer 256-bin Top-512 block selection + token index expansion.
    pub qsa_indexer_topk: B::Kernel,
    /// Affine re-quantization `(bits, g) -> (3|4|6, 64)` for load-time dense compression.
    pub requantize: B::Kernel,
    /// Optional fused HC `inject + norm + down_proj + pre-SiLU` (`[8b/6b/4b]`), loaded when
    /// `LaunchTuning::fuse_hc_inject_norm_down` is set.
    pub hc_inject_norm_down: Option<[B::Kernel; 3]>,
    /// Optional fused HC FP32-inject `inject_f32 + norm + down_proj + pre-SiLU` (`[8b/6b/4b]`,
    /// `clade:RFC-129` M1 Fusion A).
    pub hc_inject_norm_f32_down: Option<[B::Kernel; 3]>,
    /// Optional pre-SiLU HC `up_proj + post_mix` (`[s-1][8b/6b/4b]`), paired with
    /// [`Self::hc_inject_norm_down`].
    pub hc_up_post_mix_presilu: Option<[[B::Kernel; 3]; 4]>,
    /// Optional SM80+ BF16 Tensor Core fused `hc_scale_silu + hc.up + hc_post_mix + inject`
    /// (`[8b/6b/4b]`) for `S >= 5`, loaded when `LaunchTuning::tc_cb_qmm` is set.
    pub hc_up_post_mix_tc: Option<[B::Kernel; 3]>,
    /// Optional fused MoE `router + top-k softmax` (`S <= 32`), loaded when
    /// `LaunchTuning::fuse_moe_router_topk` is set.
    pub moe_router_topk_fused: Option<B::Kernel>,
    /// Optional SM80+ BF16 Tensor Core fused MoE `router + top-k softmax` (`S >= 5`), loaded when
    /// `LaunchTuning::marlin_sm80` and `LaunchTuning::fuse_moe_router_topk` are set.
    pub moe_router_topk_tc: Option<B::Kernel>,
    /// Optional SM80+ Marlin Zero-SMEM register-direct kernels and Split-K / MoE task buffers.
    marlin: Option<MarlinKernels<B>>,
    /// Optional SM80+ fused HC inject + norm reading an L2-hot FP32 `[S, D]` MoE accumulator.
    hc_inject_norm_f32: Option<B::Kernel>,
    /// Optional SM80+ standalone HC inject add reading an L2-hot FP32 `[S, D]` MoE accumulator.
    hc_inject_add_f32: Option<B::Kernel>,
    /// Optional SM80+ FP16-storage / FP32-compute DeltaNet recurrent step (prefill & solo decode).
    gdn_step_fp16: Option<B::Kernel>,
    /// Per-Row INT8-storage / FP32-compute DeltaNet recurrent step (prefill & solo decode, RFC-129
    /// M0).
    gdn_step_int8: B::Kernel,
    /// Optional fused solo/MTP (`S = 1..=4`, `D == 128`) FP32 DeltaNet step + gated RMSNorm.
    gdn_step_norm_gated_solo: Option<B::Kernel>,
    /// Optional fused solo/MTP (`S = 1..=4`, `D == 128`) Per-Row INT8 DeltaNet step + gated
    /// RMSNorm.
    gdn_step_norm_gated_solo_int8: Option<B::Kernel>,
    /// Optional fused MoE `down_combine + shared_down` (`[8b/6b/4b]`), loaded when
    /// `LaunchTuning::fuse_moe_shared_down` is set.
    pub moe_down_shared_combine: Option<[B::Kernel; 3]>,
    /// Optional single-launch atomic multi-block BF16 argmax (CUDA, `S <= 192`).
    pub argmax_bf16_multiblock: Option<B::Kernel>,
    /// Optional 2-Launch Apple Silicon Split-K=4 fused HC (`down`, `f32_down`, `up_mix m1..4`),
    /// loaded on Metal (`S = 1..=4`, `HC = 4`, `lowrank = 256`, `D <= 2048`).
    pub hc_splitk4_down: Option<[B::Kernel; 3]>,
    /// FP32-prev_x Split-K=4 fused HC down (`[8b/6b/4b]`).
    pub hc_splitk4_f32_down: Option<[B::Kernel; 3]>,
    /// Split-K=4 fused HC up + post-mix (`m1..m4 x [8b/6b/4b]`).
    pub hc_splitk4_up_mix: Option<[[B::Kernel; 3]; 4]>,
    /// Optional 2-stage barrier-synchronized multi-block BF16 argmax (Metal, portable M1–M5+).
    pub argmax_bf16_two_stage: Option<(B::Kernel, B::Kernel)>,
    /// Optional fused `lm_head + Stage-1 Tile-Argmax` kernels (`S == 1` QMV, `[8b/6b/4b]`),
    /// paired with `argmax_bf16_two_stage.1` via explicit `batch.barrier()`.
    pub lm_head_argmax_qmv: Option<[B::Kernel; 3]>,
    /// Optional zero-TG-memory compact active-expert MoE kernels (`gate_up`, `down`) for small-S
    /// grouped batching (`S <= LaunchTuning::compact_moe_qmv_max_s`), loaded on Metal.
    pub moe_compact_qmv_4b: Option<(B::Kernel, B::Kernel)>,
    /// Optional tight-M 4-way Split-K Metal 4 NAX BF16 router GEMM (`5 <= S < 64`).
    pub moe_router_nax: Option<B::Kernel>,
    /// Optional fused small-M (`5 <= S <= small_m_fused_max_s`) MoE shared expert `gate_up +
    /// SwiGLU + shared_gate` (`[8b/6b/4b]`), loaded on Metal.
    pub moe_shared_fused_small_m: Option<[B::Kernel; 3]>,
    /// Optional indirect pointer-table batched kernels for GDN/QSA/PLE continuous batching,
    /// loaded when `LaunchTuning::batched_slot_tables` is set.
    batched_slots: Option<BatchedSlotKernels<B>>,
    /// Optional equal-width `W <= 8` speculative tree-verify & indexed-row commit kernels
    /// (`clade:DES-476` P3).
    spec_tree: Option<SpecTreeKernels<B>>,
    /// P4 advanced kernels: TB=12 GDN prefill, 2-stage chunked QSA Top-K, opt-in chained NAX MoE.
    p4: P4AdvancedKernels<B>,
    /// Zeroed device completion counters `[FUSED_ATOMIC_MAX_S]` (u32) for `moe_router_topk_fused`.
    moe_router_done: Option<B::Buffer>,
    /// Scratch partial max values `[FUSED_ATOMIC_MAX_S, ARGMAX_MULTIBLOCK_BLOCKS]` (f32).
    argmax_partial_vals: Option<B::Buffer>,
    /// Scratch partial argmax indices `[FUSED_ATOMIC_MAX_S, ARGMAX_MULTIBLOCK_BLOCKS]` (u32).
    argmax_partial_idxs: Option<B::Buffer>,
    /// Zeroed device completion counters `[FUSED_ATOMIC_MAX_S]` (u32) for
    /// `argmax_bf16_multiblock`.
    argmax_done: Option<B::Buffer>,
    /// 4-byte dummy buffer bound when `vocab_map` is unused (`use_vocab_map == 0`).
    pub dummy_vocab_map: B::Buffer,
}

impl<B: Qwen4Backend> Qwen4Kernels<B> {
    /// Loads every kernel from `dev`'s Qwen4 kernel library.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if any kernel fails to load.
    pub fn load(dev: &B) -> Result<Self> {
        Self::load_with_gguf_moe(dev, false)
    }

    /// Loads every kernel from `dev`'s Qwen4 kernel library, optionally also loading `tensa-ops`
    /// native GGUF 3D MoE Top-K pipelines when `enable_gguf_moe` is `true`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if any kernel fails to load.
    pub fn load_with_gguf_moe(dev: &B, enable_gguf_moe: bool) -> Result<Self> {
        let lib = dev.load_qwen4_library()?;
        let gguf_moe = if enable_gguf_moe {
            let ops_lib = dev.load_tensa_ops_library()?;
            let ops = SharedGgufMoeOps::from_library(&ops_lib)?;
            Some(GgufMoeKernels {
                _library: ops_lib,
                ops,
            })
        } else {
            None
        };
        let tuning = dev.launch_tuning();
        let quant = QuantKernels::load(dev, &lib, tuning)?;
        let mxfp = MxfpKernels::load(dev, &lib);
        let dflash2 = DFlash2Kernels::load(&lib);
        let vision = VisionKernels::load(&lib)?;
        let spec_tree = SpecTreeKernels::load(&lib);
        let p4 = P4AdvancedKernels::load(dev, &lib)?;
        let (hc_inject_norm_down, hc_inject_norm_f32_down, hc_up_post_mix_presilu) =
            if tuning.fuse_hc_inject_norm_down {
                (
                    Some([
                        lib.kernel("hc_inject_norm_down_8b")?,
                        lib.kernel("hc_inject_norm_down_6b")?,
                        lib.kernel("hc_inject_norm_down_4b")?,
                    ]),
                    Some([
                        lib.kernel("hc_inject_norm_f32_down_8b")?,
                        lib.kernel("hc_inject_norm_f32_down_6b")?,
                        lib.kernel("hc_inject_norm_f32_down_4b")?,
                    ]),
                    Some([
                        [
                            lib.kernel("hc_up_post_mix_presilu_m1_8b")?,
                            lib.kernel("hc_up_post_mix_presilu_m1_6b")?,
                            lib.kernel("hc_up_post_mix_presilu_m1_4b")?,
                        ],
                        [
                            lib.kernel("hc_up_post_mix_presilu_m2_8b")?,
                            lib.kernel("hc_up_post_mix_presilu_m2_6b")?,
                            lib.kernel("hc_up_post_mix_presilu_m2_4b")?,
                        ],
                        [
                            lib.kernel("hc_up_post_mix_presilu_m3_8b")?,
                            lib.kernel("hc_up_post_mix_presilu_m3_6b")?,
                            lib.kernel("hc_up_post_mix_presilu_m3_4b")?,
                        ],
                        [
                            lib.kernel("hc_up_post_mix_presilu_m4_8b")?,
                            lib.kernel("hc_up_post_mix_presilu_m4_6b")?,
                            lib.kernel("hc_up_post_mix_presilu_m4_4b")?,
                        ],
                    ]),
                )
            } else {
                (None, None, None)
            };
        let hc_up_post_mix_tc = if tuning.tc_cb_qmm {
            Some([
                lib.kernel("hc_up_post_mix_tc_8b")?,
                lib.kernel("hc_up_post_mix_tc_6b")?,
                lib.kernel("hc_up_post_mix_tc_4b")?,
            ])
        } else {
            None
        };
        let (moe_router_topk_fused, moe_router_topk_tc, moe_router_done) =
            if tuning.fuse_moe_router_topk {
                let tc = if tuning.marlin_sm80 {
                    Some(lib.kernel("moe_router_topk_tc_native")?)
                } else {
                    None
                };
                // On Metal, `moe_router_topk_fused_native` uses Metal 3.2+ `coherent(device)`
                // fences and is gracefully absent on older `metal3` / `metal2` fallback slices.
                if let Ok(fused) = lib.kernel("moe_router_topk_fused_native") {
                    (
                        Some(fused),
                        tc,
                        Some(dev.alloc_zeroed_buffer(
                            (FUSED_ATOMIC_MAX_S as usize) * 4,
                            Placement::Device,
                        )?),
                    )
                } else {
                    (None, tc, None)
                }
            } else {
                (None, None, None)
            };
        let marlin = MarlinKernels::load(dev, &lib, tuning)?;
        let (hc_inject_norm_f32, hc_inject_add_f32, gdn_step_fp16) = if tuning.marlin_sm80 {
            (
                Some(lib.kernel("hc_inject_and_norm_f32_native")?),
                Some(lib.kernel("hc_inject_add_f32_native")?),
                Some(lib.kernel("gdn_gated_delta_step_fp16_native")?),
            )
        } else {
            (None, None, None)
        };
        let moe_down_shared_combine = if tuning.fuse_moe_shared_down {
            Some([
                lib.kernel("moe_down_shared_combine_8b")?,
                lib.kernel("moe_down_shared_combine_6b")?,
                lib.kernel("moe_down_shared_combine_4b")?,
            ])
        } else {
            None
        };
        let (
            argmax_bf16_multiblock,
            argmax_bf16_two_stage,
            argmax_partial_vals,
            argmax_partial_idxs,
            argmax_done,
        ) = if tuning.multiblock_argmax {
            let max_blocks = ARGMAX_MULTIBLOCK_BLOCKS.max(LM_HEAD_ARGMAX_TILES) as usize;
            let slots = (FUSED_ATOMIC_MAX_S as usize) * max_blocks * 4;
            if let (Ok(s1), Ok(s2)) = (
                lib.kernel("gpu_argmax_bf16_stage1_native"),
                lib.kernel("gpu_argmax_bf16_stage2_native"),
            ) {
                (
                    None,
                    Some((s1, s2)),
                    Some(dev.alloc_zeroed_buffer(slots, Placement::Device)?),
                    Some(dev.alloc_zeroed_buffer(slots, Placement::Device)?),
                    None,
                )
            } else if let Ok(mb_k) = lib.kernel("gpu_argmax_bf16_multiblock_native") {
                (
                    Some(mb_k),
                    None,
                    Some(dev.alloc_zeroed_buffer(slots, Placement::Device)?),
                    Some(dev.alloc_zeroed_buffer(slots, Placement::Device)?),
                    Some(dev.alloc_zeroed_buffer(
                        (FUSED_ATOMIC_MAX_S as usize) * 4,
                        Placement::Device,
                    )?),
                )
            } else {
                (None, None, None, None, None)
            }
        } else {
            (None, None, None, None, None)
        };
        let lm_head_argmax_qmv = match (
            lib.kernel("qmv_lm_head_argmax_8b"),
            lib.kernel("qmv_lm_head_argmax_6b"),
            lib.kernel("qmv_lm_head_argmax_4b"),
        ) {
            (Ok(k8), Ok(k6), Ok(k4)) => Some([k8, k6, k4]),
            _ => None,
        };
        let hc_splitk4_down = match (
            lib.kernel("hc_norm_down_splitk4_8b"),
            lib.kernel("hc_norm_down_splitk4_6b"),
            lib.kernel("hc_norm_down_splitk4_4b"),
        ) {
            (Ok(k8), Ok(k6), Ok(k4)) => Some([k8, k6, k4]),
            _ => None,
        };
        let hc_splitk4_f32_down = match (
            lib.kernel("hc_norm_down_f32_splitk4_8b"),
            lib.kernel("hc_norm_down_f32_splitk4_6b"),
            lib.kernel("hc_norm_down_f32_splitk4_4b"),
        ) {
            (Ok(k8), Ok(k6), Ok(k4)) => Some([k8, k6, k4]),
            _ => None,
        };
        let hc_splitk4_up_mix = (|| -> Option<[[B::Kernel; 3]; 4]> {
            Some([
                [
                    lib.kernel("hc_up_mix_splitk4_m1_8b").ok()?,
                    lib.kernel("hc_up_mix_splitk4_m1_6b").ok()?,
                    lib.kernel("hc_up_mix_splitk4_m1_4b").ok()?,
                ],
                [
                    lib.kernel("hc_up_mix_splitk4_m2_8b").ok()?,
                    lib.kernel("hc_up_mix_splitk4_m2_6b").ok()?,
                    lib.kernel("hc_up_mix_splitk4_m2_4b").ok()?,
                ],
                [
                    lib.kernel("hc_up_mix_splitk4_m3_8b").ok()?,
                    lib.kernel("hc_up_mix_splitk4_m3_6b").ok()?,
                    lib.kernel("hc_up_mix_splitk4_m3_4b").ok()?,
                ],
                [
                    lib.kernel("hc_up_mix_splitk4_m4_8b").ok()?,
                    lib.kernel("hc_up_mix_splitk4_m4_6b").ok()?,
                    lib.kernel("hc_up_mix_splitk4_m4_4b").ok()?,
                ],
            ])
        })();
        let moe_compact_qmv_4b = if tuning.compact_moe_qmv_max_s > 0 {
            Some((
                lib.kernel("moe_compact_qmv_gate_up_4b")?,
                lib.kernel("moe_compact_qmv_down_4b")?,
            ))
        } else {
            None
        };
        let moe_router_nax = if tuning.nax_cb_qmm {
            Some(lib.kernel("moe_router_nax_bf16")?)
        } else {
            None
        };
        let moe_shared_fused_small_m = if tuning.small_m_fused_max_s >= 5 {
            Some([
                lib.kernel("moe_shared_gate_up_swiglu_small_m_8b")?,
                lib.kernel("moe_shared_gate_up_swiglu_small_m_6b")?,
                lib.kernel("moe_shared_gate_up_swiglu_small_m_4b")?,
            ])
        } else {
            None
        };
        let batched_slots = if tuning.batched_slot_tables {
            let (
                gdn_fused_step,
                gdn_fused_step_fp16,
                gdn_fused_step_int8,
                gdn_step_norm_gated_int8,
                gdn_step_norm_gated_verify2_fp16,
                gdn_step_norm_gated_verify3,
                gdn_step_norm_gated_verify3_fp16,
                gdn_step_norm_gated_verify3_int8,
            ) = if tuning.marlin_sm80 {
                (
                    Some(lib.kernel("gdn_fused_step_batched_native")?),
                    Some(lib.kernel("gdn_fused_step_batched_fp16_native")?),
                    Some(lib.kernel("gdn_fused_step_batched_int8_native")?),
                    None,
                    Some(lib.kernel("gdn_step_norm_gated_verify2_batched_fp16_native")?),
                    Some(lib.kernel("gdn_step_norm_gated_verify3_batched_native")?),
                    Some(lib.kernel("gdn_step_norm_gated_verify3_batched_fp16_native")?),
                    Some(lib.kernel("gdn_step_norm_gated_verify3_batched_int8_native")?),
                )
            } else {
                (
                    None,
                    None,
                    None,
                    Some(lib.kernel("gdn_step_norm_gated_batched_int8_native")?),
                    None,
                    None,
                    None,
                    None,
                )
            };
            let (gdn_fused_verify_1write, gdn_reject_replay, gdn_varlen_prefill) =
                if tuning.marlin_sm80 {
                    (
                        Some([
                            [
                                lib.kernel("gdn_fused_verify2_1write_batched_native")?,
                                lib.kernel("gdn_fused_verify2_1write_batched_fp16_native")?,
                                lib.kernel("gdn_fused_verify2_1write_batched_int8_native")?,
                            ],
                            [
                                lib.kernel("gdn_fused_verify3_1write_batched_native")?,
                                lib.kernel("gdn_fused_verify3_1write_batched_fp16_native")?,
                                lib.kernel("gdn_fused_verify3_1write_batched_int8_native")?,
                            ],
                            [
                                lib.kernel("gdn_fused_verify4_1write_batched_native")?,
                                lib.kernel("gdn_fused_verify4_1write_batched_fp16_native")?,
                                lib.kernel("gdn_fused_verify4_1write_batched_int8_native")?,
                            ],
                        ]),
                        Some([
                            lib.kernel("gdn_reject_replay_batched_native")?,
                            lib.kernel("gdn_reject_replay_batched_fp16_native")?,
                            lib.kernel("gdn_reject_replay_batched_int8_native")?,
                        ]),
                        Some([
                            lib.kernel("gdn_varlen_prefill_batched_native")?,
                            lib.kernel("gdn_varlen_prefill_batched_fp16_native")?,
                            lib.kernel("gdn_varlen_prefill_batched_int8_native")?,
                        ]),
                    )
                } else {
                    (None, None, None)
                };
            Some(BatchedSlotKernels {
                gdn_pre_gbeta: lib.kernel("gdn_pre_gbeta_batched_native")?,
                gdn_step: lib.kernel("gdn_step_batched_native")?,
                gdn_step_norm_gated: lib.kernel("gdn_step_norm_gated_batched_native")?,
                gdn_step_norm_gated_int8,
                gdn_step_norm_gated_verify2: lib
                    .kernel("gdn_step_norm_gated_verify2_batched_native")?,
                gdn_step_norm_gated_verify2_int8: lib
                    .kernel("gdn_step_norm_gated_verify2_batched_int8_native")?,
                gdn_fused_step,
                gdn_fused_step_fp16,
                gdn_fused_step_int8,
                gdn_step_norm_gated_verify2_fp16,
                gdn_step_norm_gated_verify3,
                gdn_step_norm_gated_verify3_fp16,
                gdn_step_norm_gated_verify3_int8,
                gdn_fused_verify_1write,
                gdn_reject_replay,
                gdn_varlen_prefill,
                qsa_indexer_update: lib.kernel("qsa_indexer_update_blocks_batched_native")?,
                qsa_qk_rope_kv: lib.kernel("qsa_qk_norm_rope_kv_write_batched_native")?,
                qsa_dense_sdpa_gated: lib.kernel("qsa_dense_sdpa_gated_batched_native")?,
                ple_hash_lookup: lib.kernel("ple_ngram_hash_lookup_batched_native")?,
                ple_short_conv_add: lib.kernel("ple_short_conv_add_batched_native")?,
                mtp_gather_rows: lib.kernel("mtp_gather_bf16_rows_batched_native")?,
                mtp_scatter_rows: lib.kernel("mtp_scatter_bf16_rows_batched_native")?,
            })
        } else {
            None
        };
        let kernels = Self {
            quant,
            mxfp,
            dflash2,
            vision,
            embed_tile: lib.kernel("embedding_affine_tile")?,
            hc_norm: lib.kernel("hc_grouped_rms_norm_native")?,
            hc_inject_norm: lib.kernel("hc_inject_and_norm_native")?,
            hc_scale_silu: lib.kernel("hc_scale_silu_native")?,
            hc_post_mix: lib.kernel("hc_post_mix_native")?,
            hc_up_post_mix_fused: [
                [
                    lib.kernel("hc_up_post_mix_qmv_8b")?,
                    lib.kernel("hc_up_post_mix_qmv_6b")?,
                    lib.kernel("hc_up_post_mix_qmv_4b")?,
                ],
                [
                    lib.kernel("hc_up_post_mix_m2_8b")?,
                    lib.kernel("hc_up_post_mix_m2_6b")?,
                    lib.kernel("hc_up_post_mix_m2_4b")?,
                ],
                [
                    lib.kernel("hc_up_post_mix_m3_8b")?,
                    lib.kernel("hc_up_post_mix_m3_6b")?,
                    lib.kernel("hc_up_post_mix_m3_4b")?,
                ],
                [
                    lib.kernel("hc_up_post_mix_m4_8b")?,
                    lib.kernel("hc_up_post_mix_m4_6b")?,
                    lib.kernel("hc_up_post_mix_m4_4b")?,
                ],
            ],
            hc_inject_add: lib.kernel("hc_inject_add_native")?,
            swiglu_split: lib.kernel("swiglu_split_last_native")?,
            moe_shared_fused: [
                [
                    lib.kernel("moe_shared_gate_up_swiglu_qmv_8b")?,
                    lib.kernel("moe_shared_gate_up_swiglu_qmv_6b")?,
                    lib.kernel("moe_shared_gate_up_swiglu_qmv_4b")?,
                ],
                [
                    lib.kernel("moe_shared_gate_up_swiglu_m2_8b")?,
                    lib.kernel("moe_shared_gate_up_swiglu_m2_6b")?,
                    lib.kernel("moe_shared_gate_up_swiglu_m2_4b")?,
                ],
                [
                    lib.kernel("moe_shared_gate_up_swiglu_m3_8b")?,
                    lib.kernel("moe_shared_gate_up_swiglu_m3_6b")?,
                    lib.kernel("moe_shared_gate_up_swiglu_m3_4b")?,
                ],
                [
                    lib.kernel("moe_shared_gate_up_swiglu_m4_8b")?,
                    lib.kernel("moe_shared_gate_up_swiglu_m4_6b")?,
                    lib.kernel("moe_shared_gate_up_swiglu_m4_4b")?,
                ],
            ],
            gdn_pre_gbeta: lib.kernel("gdn_conv_silu_qknorm_gbeta_native")?,
            gdn_step: lib.kernel("gdn_gated_delta_step_native")?,
            gdn_norm_gated: lib.kernel("gdn_rms_norm_gated_native")?,
            moe_router_mv: if tuning.rows.moe_router == 1 {
                lib.kernel("moe_router_matvec_bf16_wide_native")
                    .or_else(|_| lib.kernel("moe_router_matvec_bf16_native"))?
            } else {
                lib.kernel("moe_router_matvec_bf16_native")?
            },
            moe_router_gemm: lib.kernel("moe_router_gemm_bf16_tiled")?,
            moe_topk8: lib.kernel("moe_topk8_softmax_native")?,
            moe_topk8_bucket_sort: lib.kernel("moe_topk8_bucket_sort_native").ok(),
            moe_gate_up_swiglu_4b: lib.kernel("moe_gate_up_swiglu_qmv_4b")?,
            moe_down_combine_4b: lib.kernel("moe_down_combine_qmv_4b")?,
            moe_gate_up_swiglu_4b_paged: lib.kernel("moe_gate_up_swiglu_qmv_4b_paged").ok(),
            moe_down_combine_4b_paged: lib.kernel("moe_down_combine_qmv_4b_paged").ok(),
            moe_bucket_sort: lib.kernel("moe_bucket_sort_native")?,
            moe_grouped_gate_up_4b: lib.kernel("moe_grouped_gate_up_swiglu_4b")?,
            moe_grouped_down_4b: lib.kernel("moe_grouped_down_4b")?,
            moe_combine_shared: lib.kernel("moe_combine_shared_native")?,
            qsa_qk_rope_kv: lib.kernel("qsa_qk_norm_rope_kv_write_native")?,
            qsa_qk_rope_kv_paged: lib.kernel("qsa_qk_norm_rope_kv_write_paged_native")?,
            qsa_remap_tok_indices: lib.kernel("qsa_remap_tok_indices_native")?,
            qsa_fill_dense_paged_indices: lib.kernel("qsa_fill_dense_paged_indices_native")?,
            qsa_dense_sdpa_gated: lib.kernel("qsa_dense_sdpa_gated_native")?,
            qsa_dense_sdpa_prefill_gqa8: lib.kernel("qsa_dense_sdpa_prefill_gqa8_native")?,
            qsa_indexed_sdpa_gated: lib.kernel("qsa_indexed_sdpa_gated_native")?,
            qsa_indexed_sdpa_prefill_gqa8: lib.kernel("qsa_indexed_sdpa_prefill_gqa8_native")?,
            qsa_qk_rope_kv_q4_paged: lib.kernel("qsa_qk_norm_rope_kv_write_q4_paged_native")?,
            qsa_indexed_sdpa_gated_q4: lib.kernel("qsa_indexed_sdpa_gated_q4_native")?,
            qsa_indexed_sdpa_prefill_gqa8_q4: lib
                .kernel("qsa_indexed_sdpa_prefill_gqa8_q4_native")?,
            qsa_indexed_sdpa_q4_accum: lib.kernel("qsa_indexed_sdpa_q4_accum_native")?,
            qsa_indexed_sdpa_q4_accum_gqa8: lib
                .kernel("qsa_indexed_sdpa_q4_accum_gqa8_native")
                .ok(),
            ple_hash_lookup: lib.kernel("ple_ngram_hash_lookup_native")?,
            ple_gate_norm: lib.kernel("ple_gate_norm_native")?,
            ple_short_conv_add: lib.kernel("ple_short_conv_add_native")?,
            argmax_bf16: lib.kernel("gpu_argmax_bf16_native")?,
            rms_norm_full: lib.kernel("rms_norm_full_native")?,
            mtp_add_broadcast: lib.kernel("mtp_add_broadcast_native")?,
            mtp_pack_token: lib.kernel("mtp_pack_token_native")?,
            mtp_copy_bf16_slice: lib.kernel("mtp_copy_bf16_slice_native")?,
            gdn_conv_rollback: lib.kernel("gdn_conv_state_rollback_native")?,
            ple_rollback: lib.kernel("ple_state_rollback_native")?,
            logits_bf16_to_f32_mask: lib.kernel("logits_bf16_to_f32_mask_native")?,
            logits_apply_penalties: lib.kernel("logits_apply_penalties_native")?,
            sample_top_p: lib.kernel("gpu_sample_top_p_native")?,
            target_prob_of_token: lib.kernel("gpu_target_prob_of_token_native")?,
            mtp_draft_sample_batched: lib.kernel("gpu_mtp_draft_sample_batched_native")?,
            mtp_verify_sample_batched: lib.kernel("gpu_mtp_verify_sample_batched_native")?,
            qsa_indexer_update: lib.kernel("qsa_indexer_update_blocks_native")?,
            qsa_indexer_prep_q: lib.kernel("qsa_indexer_prep_q_native")?,
            qsa_indexer_score: lib.kernel("qsa_indexer_score_blocks_native")?,
            qsa_indexer_update_q8: lib.kernel("qsa_indexer_update_blocks_q8_native")?,
            qsa_indexer_score_q8: lib.kernel("qsa_indexer_score_blocks_q8_native")?,
            qsa_indexer_score_q8_gemm: lib.kernel("qsa_indexer_score_blocks_q8_gemm_native").ok(),
            qsa_indexer_topk: lib.kernel("qsa_indexer_select_topk_native")?,
            requantize: lib.kernel("requantize_affine_g64")?,
            hc_inject_norm_down,
            hc_inject_norm_f32_down,
            hc_up_post_mix_presilu,
            hc_up_post_mix_tc,
            moe_router_topk_fused,
            moe_router_topk_tc,
            marlin,
            hc_inject_norm_f32,
            hc_inject_add_f32,
            gdn_step_fp16,
            gdn_step_int8: lib.kernel("gdn_gated_delta_step_int8_native")?,
            gdn_step_norm_gated_solo: lib.kernel("gdn_step_norm_gated_solo_native").ok(),
            gdn_step_norm_gated_solo_int8: lib.kernel("gdn_step_norm_gated_solo_int8_native").ok(),
            moe_down_shared_combine,
            argmax_bf16_multiblock,
            argmax_bf16_two_stage,
            hc_splitk4_down,
            hc_splitk4_f32_down,
            hc_splitk4_up_mix,
            lm_head_argmax_qmv,
            moe_compact_qmv_4b,
            moe_router_nax,
            moe_shared_fused_small_m,
            batched_slots,
            spec_tree,
            p4,
            moe_router_done,
            argmax_partial_vals,
            argmax_partial_idxs,
            argmax_done,
            dummy_vocab_map: dev.buffer_from_slice(&[0_u32])?,
            gguf_moe,
            library: lib,
        };
        // Persist newly compiled pipelines to on-disk `MTLBinaryArchive` (`clade:DES-478` V5-P3)
        // immediately so cold restarts across processes reuse precompiled machine code.
        kernels.library.flush_pipeline_cache();
        Ok(kernels)
    }
}

// Kernel launchers mirror their kernels' argument lists one-to-one, so long parameter lists are
// inherent to the contract.
#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Size in bytes of the loaded Qwen4 kernel library.
    #[must_use]
    pub fn library_bytes(&self) -> usize {
        self.library.library_bytes()
    }

    /// Launch heuristics of the device these kernels were loaded for.
    #[must_use]
    pub const fn tuning(&self) -> LaunchTuning {
        self.quant.tuning()
    }
    /// Returns `true` when DFlash2 speculative draft kernels are available on this backend.
    #[must_use]
    pub const fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    /// Returns `true` when native GGUF 3D MoE Top-K kernels (`tensa-ops`) are loaded.
    #[must_use]
    pub const fn has_gguf_moe(&self) -> bool {
        self.gguf_moe.is_some()
    }

    /// Encodes fused native GGUF 3D MoE Top-K `gate_proj + up_proj + SwiGLU` directly from packed
    /// GGUF expert stacks (`Q8_0`, `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if GGUF MoE pipelines were not loaded, or propagates
    /// argument/encoding errors.
    pub fn gguf_moe_gate_up_swiglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        w_gate: GgufMoeView<'_, B>,
        w_up: GgufMoeView<'_, B>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let gguf = self
            .gguf_moe
            .as_ref()
            .ok_or_else(|| BackendError::Pipeline {
                name: "gguf_moe".to_owned(),
                reason: "GGUF MoE pipelines not loaded (use Qwen4Kernels::load_with_gguf_moe)"
                    .to_owned(),
            })?;
        gguf.ops.moe_gate_up_swiglu_bf16(
            batch,
            x,
            top_idx,
            w_gate,
            w_up,
            inter_out,
            params.s as usize,
            params.top_k as usize,
        )
    }

    /// Encodes fused native GGUF 3D MoE Top-K `down_proj + weighted_sum` into `routed_out_buf`
    /// (`[S, D]` BF16), followed by `moe_combine_shared` (`out = routed + sigmoid(sh_gate) *
    /// shared_out`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if GGUF MoE pipelines were not loaded, or propagates
    /// argument/encoding errors.
    pub fn gguf_moe_down_combine_shared(
        &self,
        batch: &mut B::Batch,
        inter_in: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        w_down: GgufMoeView<'_, B>,
        routed_out_buf: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let gguf = self
            .gguf_moe
            .as_ref()
            .ok_or_else(|| BackendError::Pipeline {
                name: "gguf_moe".to_owned(),
                reason: "GGUF MoE pipelines not loaded (use Qwen4Kernels::load_with_gguf_moe)"
                    .to_owned(),
            })?;
        gguf.ops.moe_down_weighted_sum_bf16(
            batch,
            inter_in,
            top_idx,
            top_weights,
            w_down,
            routed_out_buf,
            params.s as usize,
            params.top_k as usize,
        )?;
        batch.barrier()?;

        let combine_p = MoeParams { top_k: 1, ..params };
        batch.set_kernel(&self.moe_combine_shared)?;
        batch.set_buffer(0, routed_out_buf)?;
        batch.set_buffer(1, shared_out)?;
        batch.set_buffer(2, shared_gate_logit)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &combine_p)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (d4.min(256), 1, 1))
    }

    /// Tiled BF16 GEMM + bias + fused epilogue (`none | gelu_tanh | gelu_erf | residual_add`)
    /// for Qwen4's Vision Tower (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors or invalid zero dimensions.
    pub fn vision_bf16_gemm_bias(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        residual: B::View<'_>,
        y: B::View<'_>,
        params: VisionGemmParams,
    ) -> Result<()> {
        self.vision
            .bf16_gemm_bias(batch, x, w, bias, residual, y, params)
    }

    /// 4-tap bilinear `pos_embed` gather + in-place add for Qwen4's Vision Tower
    /// (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn vision_pos_interp_add(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        pos_table: B::View<'_>,
        interp_indices: B::View<'_>,
        interp_weights: B::View<'_>,
        params: VisionPosInterpParams,
    ) -> Result<()> {
        self.vision.pos_interp_add(
            batch,
            hidden,
            pos_table,
            interp_indices,
            interp_weights,
            params,
        )
    }

    /// Standard FP32-reduced LayerNorm (`eps = 1e-6`) for Qwen4's Vision Tower (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn vision_layernorm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        params: VisionNormParams,
    ) -> Result<()> {
        self.vision.layernorm(batch, x, w, b, y, params)
    }

    /// Fused QKV unpack + 2D Axial Vision RoPE (`head_dim = 72`) -> BSHD Q/K/V (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn vision_qkv_rope2d_split(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        pos_hw: B::View<'_>,
        inv_freq: B::View<'_>,
        q_out: B::View<'_>,
        k_out: B::View<'_>,
        v_out: B::View<'_>,
        params: VisionRope2dParams,
    ) -> Result<()> {
        self.vision
            .qkv_rope2d_split(batch, qkv, pos_hw, inv_freq, q_out, k_out, v_out, params)
    }

    /// Packed `cu_seqlens` Bidirectional FlashAttention-2 for Qwen4's Vision Tower
    /// (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn vision_bidir_flash_attn(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        cu_seqlens: B::View<'_>,
        out: B::View<'_>,
        params: VisionAttnParams,
    ) -> Result<()> {
        self.vision
            .bidir_flash_attn(batch, q, k, v, cu_seqlens, out, params)
    }

    /// Scatters merged visual embeddings into 4-stream HC residual `h_stream[S, HC*D]`
    /// (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn vision_scatter_hc_tile(
        &self,
        batch: &mut B::Batch,
        vis_embeds: B::View<'_>,
        vis_slots: B::View<'_>,
        h_stream: B::View<'_>,
        params: VisionScatterParams,
    ) -> Result<()> {
        self.vision
            .scatter_hc_tile(batch, vis_embeds, vis_slots, h_stream, params)
    }

    /// QSA Q/K RMSNorm + 3D Interleaved MRoPE + direct contiguous KV-cache write (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_qk_mrope_kv(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        pos_ids_3d: B::View<'_>,
        q_out: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: QsaMropeParams,
    ) -> Result<()> {
        self.vision.qsa_qk_mrope_kv(
            batch, proj_all, q_w, k_w, pos_ids_3d, q_out, k_cache, v_cache, params,
        )
    }

    /// QSA Q/K RMSNorm + decoupled 1D RoPE offset + direct contiguous KV-cache write
    /// (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_qk_rope_offset_kv(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_out: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: QsaRopeOffsetParams,
    ) -> Result<()> {
        self.vision
            .qsa_qk_rope_offset_kv(batch, proj_all, q_w, k_w, q_out, k_cache, v_cache, params)
    }

    /// QSA sparse indexer block update using exact group-start 3D Interleaved MRoPE
    /// (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_indexer_update_blocks_mrope(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        k_norm_w: B::View<'_>,
        block_pos0: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys: B::View<'_>,
        params: IndexerMropeParams,
    ) -> Result<()> {
        self.vision.indexer_update_blocks_mrope(
            batch, proj_all, k_norm_w, block_pos0, pending_k, block_keys, params,
        )
    }

    /// QSA sparse indexer query prep using 3D Interleaved MRoPE (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_indexer_prep_q_mrope(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        pos_ids_3d: B::View<'_>,
        q_idx_out: B::View<'_>,
        params: IndexerMropeParams,
    ) -> Result<()> {
        self.vision
            .indexer_prep_q_mrope(batch, proj_all, q_norm_w, pos_ids_3d, q_idx_out, params)
    }

    /// QSA sparse indexer block-key update for post-image 1D decode/continuation with
    /// `rope_delta != 0` and exact straddling 3D block anchor (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_indexer_update_blocks_rope_offset(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        k_norm_w: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys: B::View<'_>,
        params: IndexerRopeOffsetParams,
    ) -> Result<()> {
        self.vision.indexer_update_blocks_rope_offset(
            batch, proj_all, k_norm_w, pending_k, block_keys, params,
        )
    }

    /// QSA sparse indexer query prep for post-image 1D decode/continuation using logical
    /// position `prev_offset + s + rope_delta` (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates backend encoding errors.
    pub fn qsa_indexer_prep_q_rope_offset(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        q_idx_out: B::View<'_>,
        params: IndexerRopeOffsetParams,
    ) -> Result<()> {
        self.vision
            .indexer_prep_q_rope_offset(batch, proj_all, q_norm_w, q_idx_out, params)
    }

    /// Captures a target layer's BF16 hidden slice `[S, D]` into strided FP32 `[S, C * D]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_capture_slice_f32(
        &self,
        batch: &mut B::Batch,
        src_bf16: B::View<'_>,
        dst_f32: B::View<'_>,
        params: DFlashCaptureParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_capture_slice_f32",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.capture_slice_f32(batch, src_bf16, dst_f32, params)
    }

    /// Captures a target layer's BF16 hidden slice `[S, D]` into strided BF16 `[S, C * D]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_capture_slice_bf16(
        &self,
        batch: &mut B::Batch,
        src_bf16: B::View<'_>,
        dst_bf16: B::View<'_>,
        params: DFlashCaptureParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_capture_slice_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.capture_slice_bf16(batch, src_bf16, dst_bf16, params)
    }

    /// Zero-conversion BF16 RMSNorm (FP32 internal accumulation) for DFlash2.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_rms_norm_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        y_bf16: B::View<'_>,
        params: DFlashNormParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_rms_norm_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.rms_norm_bf16(batch, x, w, y_bf16, params)
    }

    /// Zero-conversion BF16 grouped dynamic convolution prepare stage (`set = 0`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_conv_prepare_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dyn_w: B::View<'_>,
        base_k: B::View<'_>,
        dst_bf16: B::View<'_>,
        params: DFlashConvParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_conv_prepare_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.conv_prepare_bf16(batch, x, dyn_w, base_k, dst_bf16, params)
    }

    /// Fused BF16 `conv.finish (set = 1)` + FP32 residual add + BF16 RMSNorm.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_conv_res_norm_bf16(
        &self,
        batch: &mut B::Batch,
        branch: B::View<'_>,
        dyn_w: B::View<'_>,
        base_k: B::View<'_>,
        h_inout: B::View<'_>,
        norm_w: B::View<'_>,
        norm_bf16: B::View<'_>,
        params: DFlashConvParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_conv_res_norm_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.conv_res_norm_bf16(
            batch, branch, dyn_w, base_k, h_inout, norm_w, norm_bf16, params,
        )
    }

    /// Writes normalized + NeoX-RoPE context `(K, V)` into a BF16 DFlash2 sliding-window ring.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_ctx_kv_write_bf16(
        &self,
        batch: &mut B::Batch,
        ck: B::View<'_>,
        cv: B::View<'_>,
        k_norm: B::View<'_>,
        kv_cache: B::View<'_>,
        params: DFlashRopeParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_ctx_kv_write_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.ctx_kv_write_bf16(batch, ck, cv, k_norm, kv_cache, params)
    }

    /// Fused BF16 Q/K RMSNorm + NeoX RoPE + striped GQA over BF16 sliding-window ring KV.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_attn_gqa_bf16(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        kv_cache: B::View<'_>,
        pk: B::View<'_>,
        pv: B::View<'_>,
        out_bf16: B::View<'_>,
        q_norm: B::View<'_>,
        k_norm: B::View<'_>,
        params: DFlashAttnParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_attn_gqa_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.attn_gqa_bf16(batch, q, kv_cache, pk, pv, out_bf16, q_norm, k_norm, params)
    }

    /// Elementwise SwiGLU on BF16 gate & up (`y = silu(gate) * up`, FP32 internal math).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_swiglu_elem_bf16(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out_bf16: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_swiglu_elem_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.swiglu_elem_bf16(batch, gate, up, out_bf16, count)
    }

    /// Converts `count` FP32 elements to BF16 for DFlash2 quantized projection inputs.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_f32_to_bf16(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_f32_to_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.f32_to_bf16(batch, src, dst, count)
    }

    /// Converts `count` BF16 elements to FP32 for DFlash2 residual/attention staging.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_bf16_to_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_bf16_to_f32",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.bf16_to_f32(batch, src, dst, count)
    }

    /// Standard RMSNorm (no `+1` offset) for DFlash2 draft layers.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_rms_norm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        y_f32: B::View<'_>,
        y_bf16: B::View<'_>,
        params: DFlashNormParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_rms_norm",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.rms_norm(batch, x, w, y_f32, y_bf16, params)
    }

    /// Exact DFlash2 grouped dynamic convolution prepare stage (`set = 0`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_conv_prepare(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dyn_w: B::View<'_>,
        base_k: B::View<'_>,
        dst_f32: B::View<'_>,
        dst_bf16: B::View<'_>,
        params: DFlashConvParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_conv_prepare",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.conv_prepare(batch, x, dyn_w, base_k, dst_f32, dst_bf16, params)
    }

    /// Fused DFlash2 `conv.finish (set = 1)` + residual add + RMSNorm.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_conv_res_norm(
        &self,
        batch: &mut B::Batch,
        branch: B::View<'_>,
        dyn_w: B::View<'_>,
        base_k: B::View<'_>,
        h_inout: B::View<'_>,
        norm_w: B::View<'_>,
        norm_f32: B::View<'_>,
        norm_bf16: B::View<'_>,
        params: DFlashConvParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_conv_res_norm",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.conv_res_norm(
            batch, branch, dyn_w, base_k, h_inout, norm_w, norm_f32, norm_bf16, params,
        )
    }

    /// Writes normalized + NeoX-RoPE context `(K, V)` into a DFlash2 sliding-window ring buffer.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_ctx_kv_write(
        &self,
        batch: &mut B::Batch,
        ck: B::View<'_>,
        cv: B::View<'_>,
        k_norm: B::View<'_>,
        kv_cache: B::View<'_>,
        params: DFlashRopeParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_ctx_kv_write",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.ctx_kv_write(batch, ck, cv, k_norm, kv_cache, params)
    }

    /// Fused Q/K RMSNorm + NeoX RoPE + striped GQA over ring context KV + block KV.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_attn_gqa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        kv_cache: B::View<'_>,
        pk: B::View<'_>,
        pv: B::View<'_>,
        out_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        q_norm: B::View<'_>,
        k_norm: B::View<'_>,
        params: DFlashAttnParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_attn_gqa",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.attn_gqa(
            batch, q, kv_cache, pk, pv, out_f32, out_bf16, q_norm, k_norm, params,
        )
    }

    /// Portable multi-row BF16 GEMM (`M <= 8`) for DFlash2 BF16 draft projections.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable or shape invalid.
    pub fn dflash_bf16_gemm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        y_f32: B::View<'_>,
        y_bf16: B::View<'_>,
        params: DFlashGemmParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_bf16_gemm",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.bf16_gemm(batch, x, w, y_f32, y_bf16, params)
    }

    /// Elementwise SwiGLU (`silu(gate) * up`) for DFlash2 draft MLP.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_swiglu_elem(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_swiglu_elem",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.swiglu_elem(batch, gate, up, out_f32, out_bf16, count)
    }

    /// Exact GPU Top-K (`K <= 16`) over BF16 draft logits (`[drafts, vocab]` or prefix + tail).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable or params invalid.
    pub fn dflash_topk_bf16(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        tail_logits_bf16: B::View<'_>,
        tiles_scratch: B::View<'_>,
        out_entries: B::View<'_>,
        drafts: u32,
        params: DFlashTopKParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_topk_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.topk_bf16(
            batch,
            logits_bf16,
            tail_logits_bf16,
            tiles_scratch,
            out_entries,
            drafts,
            params,
        )
    }

    /// Writes DFlash2 context K/V into a RING8 symmetric INT8 sliding-window ring + per-head FP32
    /// scale buffer (`clade:DES-476` P1).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_ctx_kv_write_i8(
        &self,
        batch: &mut B::Batch,
        ck: B::View<'_>,
        cv: B::View<'_>,
        k_norm: B::View<'_>,
        kv_cache_i8: B::View<'_>,
        kv_scales: B::View<'_>,
        params: DFlashRopeParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_ctx_kv_write_i8",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.ctx_kv_write_i8(batch, ck, cv, k_norm, kv_cache_i8, kv_scales, params)
    }

    /// Vectorized 8-stripe GQA over RING8 INT8 DFlash2 sliding-window KV ring (`clade:DES-476`
    /// P1).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_attn_gqa_i8(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        kv_cache_i8: B::View<'_>,
        kv_scales: B::View<'_>,
        pk: B::View<'_>,
        pv: B::View<'_>,
        out_bf16: B::View<'_>,
        q_norm: B::View<'_>,
        k_norm: B::View<'_>,
        params: DFlashAttnParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_attn_gqa_i8",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.attn_gqa_i8(
            batch,
            q,
            kv_cache_i8,
            kv_scales,
            pk,
            pv,
            out_bf16,
            q_norm,
            k_norm,
            params,
        )
    }

    /// Single-sync GPU DFlash2 `CandidateSelector` (`walk_greedy` + `walk_sampled`,
    /// `clade:DES-476` P1).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_selector_walk_i8(
        &self,
        batch: &mut B::Batch,
        proj_bf16: B::View<'_>,
        topk_in: B::View<'_>,
        pred_cb_i8: B::View<'_>,
        pred_cb_sc: B::View<'_>,
        succ_cb_i8: B::View<'_>,
        succ_cb_sc: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        out_verify_ids: B::View<'_>,
        out_draft_ids: B::View<'_>,
        out_draft_dist: B::View<'_>,
        out_probs: B::View<'_>,
        mut params: DFlashSelectorParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_selector_walk_i8",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        params.use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        df.selector_walk_i8(
            batch,
            proj_bf16,
            topk_in,
            pred_cb_i8,
            pred_cb_sc,
            succ_cb_i8,
            succ_cb_sc,
            map_view,
            out_verify_ids,
            out_draft_ids,
            out_draft_dist,
            out_probs,
            params,
        )
    }

    /// Computes exact log-softmax edge log-probabilities `[drafts, 16, 16]` and mapped candidate
    /// IDs `[drafts, 16]` over DFlash2's selector lattice for best-first `W <= 8` draft trees
    /// (`clade:DES-476` P3).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_selector_lattice_i8(
        &self,
        batch: &mut B::Batch,
        proj_bf16: B::View<'_>,
        topk_in: B::View<'_>,
        pred_cb_i8: B::View<'_>,
        pred_cb_sc: B::View<'_>,
        succ_cb_i8: B::View<'_>,
        succ_cb_sc: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        out_cand_ids: B::View<'_>,
        out_logprobs: B::View<'_>,
        mut params: DFlashSelectorParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_selector_lattice_i8",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        params.use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        df.selector_lattice_i8(
            batch,
            proj_bf16,
            topk_in,
            pred_cb_i8,
            pred_cb_sc,
            succ_cb_i8,
            succ_cb_sc,
            map_view,
            out_cand_ids,
            out_logprobs,
            params,
        )
    }

    /// Returns `true` when equal-width `W <= 8` speculative tree-verify kernels are loaded.
    #[must_use]
    pub const fn has_spec_tree_w8(&self) -> bool {
        self.spec_tree.is_some()
    }

    /// Encodes tree-aware GDN Stage 1 (`Conv1d + SiLU + Q/K norm + (g, beta)` along ancestor
    /// paths, leaving `prev_conv_state` untouched).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_pre_gbeta_tree_w8(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        prev_conv: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        params: GdnParams,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_pre_gbeta_tree_w8",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let total_heads = 2 * params.hk + params.hv;
        let conv_head_grid = (total_heads + 1).div_ceil(4) * 4;
        batch.set_kernel(&st.gdn_pre_gbeta_tree)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, prev_conv)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, q_buf)?;
        batch.set_buffer(6, k_buf)?;
        batch.set_buffer(7, v_buf)?;
        batch.set_buffer(8, g_buf)?;
        batch.set_buffer(9, beta_buf)?;
        batch.set_bytes(10, &params)?;
        batch.set_bytes(11, &tree)?;
        batch.dispatch_threads(
            (32, conv_head_grid as usize, tree.width as usize),
            (32, 4, 1),
        )
    }

    /// Encodes topological `W <= 8` GDN recurrence (read-only state, FP32 or INT8).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_tree_w8(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        params: GdnParams,
        tree: SpecTreeMetaW8,
        state_mode: u8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_tree_w8",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let kern = match state_mode {
            2 => &st.gdn_step_tree_i8,
            _ => &st.gdn_step_tree_f32,
        };
        batch.set_kernel(kern)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_bytes(7, &params)?;
        batch.set_bytes(8, &tree)?;
        batch.dispatch_threads((32, params.d as usize, params.hv as usize), (32, 4, 1))
    }

    /// Encodes indexed-row GDN recurrent state replay (in-place state-only update along
    /// `tree.accepted_rows[0..tree.accepted_len]`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_replay_rows_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_inout: B::View<'_>,
        params: GdnParams,
        tree: SpecTreeMetaW8,
        state_mode: u8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_replay_rows_typed",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let kern = match state_mode {
            2 => &st.gdn_replay_rows_i8,
            _ => &st.gdn_replay_rows_f32,
        };
        let dv_groups = (params.d as usize) / 4;
        batch.set_kernel(kern)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_inout)?;
        batch.set_bytes(6, &params)?;
        batch.set_bytes(7, &tree)?;
        batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))
    }

    /// Encodes indexed-row GDN Conv1d state commit/rollback along `tree.accepted_rows`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_conv_rollback_rows(
        &self,
        batch: &mut B::Batch,
        prev_conv: B::View<'_>,
        saved_proj: B::View<'_>,
        out_conv: B::View<'_>,
        conv_dim: u32,
        in_stride: u32,
        keep: u32,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_conv_rollback_rows",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ConvRollbackParams {
            conv_dim: u32,
            in_stride: u32,
            keep: u32,
            accepted: u32,
        }
        batch.set_kernel(&st.gdn_conv_rollback_rows)?;
        batch.set_buffer(0, prev_conv)?;
        batch.set_buffer(1, saved_proj)?;
        batch.set_buffer(2, out_conv)?;
        batch.set_bytes(
            3,
            &ConvRollbackParams {
                conv_dim,
                in_stride,
                keep,
                accepted: tree.accepted_len,
            },
        )?;
        batch.set_bytes(4, &tree)?;
        batch.dispatch_threads(
            (conv_dim as usize, 1, 1),
            ((conv_dim as usize).min(256), 1, 1),
        )
    }

    /// Encodes tree-aware PLE n-gram hash + 16-head lookup (leaves `prev_tail` untouched).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_hash_lookup_tree_w8(
        &self,
        batch: &mut B::Batch,
        prev_tail: B::View<'_>,
        token_ids: B::View<'_>,
        mults: B::View<'_>,
        head_sizes: B::View<'_>,
        head_row_offs: B::View<'_>,
        table_w: B::View<'_>,
        table_s: B::View<'_>,
        table_b: B::View<'_>,
        emb_out: B::View<'_>,
        params: PleHashParams,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "ple_hash_lookup_tree_w8",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&st.ple_hash_lookup_tree)?;
        batch.set_buffer(0, prev_tail)?;
        batch.set_buffer(1, token_ids)?;
        batch.set_buffer(2, mults)?;
        batch.set_buffer(3, head_sizes)?;
        batch.set_buffer(4, head_row_offs)?;
        batch.set_buffer(5, table_w)?;
        batch.set_buffer(6, table_s)?;
        batch.set_buffer(7, table_b)?;
        batch.set_buffer(8, emb_out)?;
        batch.set_bytes(9, &params)?;
        batch.set_bytes(10, &tree)?;
        let tg_x = (params.head_dim as usize).min(128);
        batch.dispatch_threads(
            (
                params.head_dim as usize,
                params.num_heads as usize,
                tree.width as usize,
            ),
            (tg_x, 1, 1),
        )
    }

    /// Encodes tree-aware PLE gate/norm + dilated causal short-conv1d (leaves `prev_conv_state`
    /// untouched).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_gate_and_conv_tree_w8(
        &self,
        batch: &mut B::Batch,
        key_raw: B::View<'_>,
        val_raw: B::View<'_>,
        hidden_inout: B::View<'_>,
        w_key: B::View<'_>,
        w_query: B::View<'_>,
        w_conv: B::View<'_>,
        conv_w: B::View<'_>,
        prev_conv_state: B::View<'_>,
        gated_buf: B::View<'_>,
        conv_in_buf: B::View<'_>,
        params: PleGateParams,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "ple_gate_and_conv_tree_w8",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let dim = params
            .hc
            .checked_mul(params.d)
            .map(|v| v as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "ple_gate_and_conv_tree_w8",
                reason: format!("dim overflow: hc={}, d={}", params.hc, params.d),
            })?;
        self.ple_gate_norm(
            batch,
            key_raw,
            val_raw,
            hidden_inout,
            w_key,
            w_query,
            w_conv,
            gated_buf,
            conv_in_buf,
            params,
        )?;
        batch.barrier()?;
        batch.set_kernel(&st.ple_short_conv_add_tree)?;
        batch.set_buffer(0, conv_in_buf)?;
        batch.set_buffer(1, gated_buf)?;
        batch.set_buffer(2, prev_conv_state)?;
        batch.set_buffer(3, conv_w)?;
        batch.set_buffer(4, hidden_inout)?;
        batch.set_bytes(5, &params)?;
        batch.set_bytes(6, &tree)?;
        batch.dispatch_threads((dim, tree.width as usize, 1), (dim.min(256), 1, 1))
    }

    /// Encodes indexed-row PLE Conv1d + n-gram tail commit/rollback along `tree.accepted_rows`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_rollback_rows(
        &self,
        batch: &mut B::Batch,
        prev_conv: B::View<'_>,
        saved_conv_in: B::View<'_>,
        out_conv: B::View<'_>,
        prev_tail: B::View<'_>,
        verify_ids: B::View<'_>,
        out_tail: B::View<'_>,
        dim: u32,
        conv_keep: u32,
        tail_len: u32,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "ple_rollback_rows",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PleRollbackParams {
            dim: u32,
            conv_keep: u32,
            tail_len: u32,
            accepted: u32,
        }
        batch.set_kernel(&st.ple_rollback_rows)?;
        batch.set_buffer(0, prev_conv)?;
        batch.set_buffer(1, saved_conv_in)?;
        batch.set_buffer(2, out_conv)?;
        batch.set_buffer(3, prev_tail)?;
        batch.set_buffer(4, verify_ids)?;
        batch.set_buffer(5, out_tail)?;
        batch.set_bytes(
            6,
            &PleRollbackParams {
                dim,
                conv_keep,
                tail_len,
                accepted: tree.accepted_len,
            },
        )?;
        batch.set_bytes(7, &tree)?;
        batch.dispatch_threads((dim as usize, 1, 1), ((dim as usize).min(256), 1, 1))
    }

    /// Encodes tree-aware QSA Q/K RMSNorm + depth-indexed NeoX RoPE + KV write (+ optional raw
    /// indexer key capture) followed by tree-masked dense GQA SDPA + fused output gate.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_dense_gated_tree_w8(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        saved_idx_k: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
        tree: SpecTreeMetaW8,
        idx_k_off: u32,
        idx_hd: u32,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_dense_gated_tree_w8",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let total_slots = (params.hq + 2 * params.hk + u32::from(idx_hd > 0)) as usize;
        let idx_meta = [idx_k_off, idx_hd];
        batch.set_kernel(&st.qsa_qk_rope_kv_tree)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, q_buf)?;
        batch.set_buffer(4, k_cache)?;
        batch.set_buffer(5, v_cache)?;
        batch.set_buffer(6, saved_idx_k)?;
        batch.set_bytes(7, &params)?;
        batch.set_bytes(8, &tree)?;
        batch.set_bytes(9, &idx_meta)?;
        batch.dispatch_threads((32, total_slots, tree.width as usize), (32, 1, 1))?;
        batch.barrier()?;

        batch.set_kernel(&st.qsa_dense_sdpa_tree)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, gated_out)?;
        batch.set_bytes(5, &params)?;
        batch.set_bytes(6, &tree)?;
        batch.dispatch_threadgroups((1, params.hq as usize, tree.width as usize), (256, 1, 1))
    }

    /// Encodes race-free sequential in-place QSA KV compaction for accepted side branches.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_compact_tree_kv(
        &self,
        batch: &mut B::Batch,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: QsaParams,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_compact_tree_kv",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&st.qsa_compact_kv)?;
        batch.set_buffer(0, k_cache)?;
        batch.set_buffer(1, v_cache)?;
        batch.set_bytes(2, &params)?;
        batch.set_bytes(3, &tree)?;
        batch.dispatch_threads(
            (params.d as usize, params.hk as usize, 1),
            ((params.d as usize).min(256), 1, 1),
        )
    }

    /// Encodes indexed-row QSA indexer `pending_k` + `block_keys` update along
    /// `tree.accepted_rows`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_indexer_update_rows(
        &self,
        batch: &mut B::Batch,
        saved_idx_k: B::View<'_>,
        k_norm_w: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys: B::View<'_>,
        params: IndexerParams,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_update_rows",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let prev_blocks = params.prev_offset / params.r;
        let new_blocks = params.n_blocks.saturating_sub(prev_blocks).max(1);
        batch.set_kernel(&st.qsa_indexer_update_rows)?;
        batch.set_buffer(0, saved_idx_k)?;
        batch.set_buffer(1, k_norm_w)?;
        batch.set_buffer(2, pending_k)?;
        batch.set_buffer(3, block_keys)?;
        batch.set_bytes(4, &params)?;
        batch.set_bytes(5, &tree)?;
        batch.dispatch_threads((32, new_blocks as usize, 1), (32, 1, 1))
    }

    /// Returns `true` when portable 3-bit g64 routed MoE decode kernels (`TENSA_MOE_BITS=3`,
    /// `clade:DES-477` V4-P5) are loaded.
    #[must_use]
    pub const fn has_moe_3b(&self) -> bool {
        self.p4.moe_gate_up_swiglu_3b.is_some() && self.p4.moe_down_combine_3b.is_some()
    }

    /// Encodes fused 3-bit g64 routed MoE `gate_proj + up_proj + SwiGLU` (`clade:DES-477` V4-P5).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if 3-bit MoE kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_swiglu_3b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(k) = &self.p4.moe_gate_up_swiglu_3b else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_gate_up_swiglu_3b",
                reason: "3-bit MoE kernels unavailable on this backend".to_owned(),
            });
        };
        let num_sgs = (params.i as usize).div_ceil(2);
        let grid_y = num_sgs.div_ceil(4) * 4;
        let grid_z = (params.s as usize) * (params.top_k as usize);
        batch.set_kernel(k)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, gate_w)?;
        batch.set_buffer(3, gate_s)?;
        batch.set_buffer(4, gate_b)?;
        batch.set_buffer(5, up_w)?;
        batch.set_buffer(6, up_s)?;
        batch.set_buffer(7, up_b)?;
        batch.set_buffer(8, inter_out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threads((32, grid_y, grid_z), (32, 4, 1))
    }

    /// Encodes fused 3-bit g64 routed MoE `down_proj + weighted combine + sigmoid(shared_gate) *
    /// shared_out` (`clade:DES-477` V4-P5).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if 3-bit MoE kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_combine_3b(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(k) = &self.p4.moe_down_combine_3b else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_down_combine_3b",
                reason: "3-bit MoE kernels unavailable on this backend".to_owned(),
            });
        };
        let num_sgs = (params.d as usize).div_ceil(4);
        let grid_y = num_sgs.div_ceil(4) * 4;
        batch.set_kernel(k)?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, down_w)?;
        batch.set_buffer(4, down_s)?;
        batch.set_buffer(5, down_b)?;
        batch.set_buffer(6, shared_out)?;
        batch.set_buffer(7, shared_gate_logit)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
    }

    /// Returns `true` when portable `PrefixCache` Q8 QSA KV compression kernels are loaded.
    #[must_use]
    pub const fn has_qsa_kv_q8(&self) -> bool {
        self.p4.qsa_kv_quantize_q8.is_some() && self.p4.qsa_kv_dequantize_q8.is_some()
    }

    /// Quantizes dense QSA BF16 `[HK, src_max_ctx, D]` K/V caches into compact symmetric INT8
    /// `[HK, dst_max_ctx, D]` + per-(head, token) FP32 scales (`clade:DES-477` V4-P3).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if Q8 KV kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_kv_quantize_q8(
        &self,
        batch: &mut B::Batch,
        k_bf16: B::View<'_>,
        v_bf16: B::View<'_>,
        k_i8: B::View<'_>,
        v_i8: B::View<'_>,
        k_scales: B::View<'_>,
        v_scales: B::View<'_>,
        params: QsaKvQ8Params,
    ) -> Result<()> {
        let Some(k) = &self.p4.qsa_kv_quantize_q8 else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_kv_quantize_q8",
                reason: "Q8 KV quantize kernel unavailable on this backend".to_owned(),
            });
        };
        if params.len == 0 || params.hk == 0 {
            return Ok(());
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, k_bf16)?;
        batch.set_buffer(1, v_bf16)?;
        batch.set_buffer(2, k_i8)?;
        batch.set_buffer(3, v_i8)?;
        batch.set_buffer(4, k_scales)?;
        batch.set_buffer(5, v_scales)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threadgroups((params.len as usize, params.hk as usize, 1), (256, 1, 1))
    }

    /// Dequantizes compact symmetric INT8 `[HK, src_max_ctx, D]` QSA K/V snapshots directly into
    /// live BF16 `[HK, dst_max_ctx, D]` KV buffers (`clade:DES-477` V4-P3).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if Q8 KV kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_kv_dequantize_q8(
        &self,
        batch: &mut B::Batch,
        k_i8: B::View<'_>,
        v_i8: B::View<'_>,
        k_scales: B::View<'_>,
        v_scales: B::View<'_>,
        k_bf16: B::View<'_>,
        v_bf16: B::View<'_>,
        params: QsaKvQ8Params,
    ) -> Result<()> {
        let Some(k) = &self.p4.qsa_kv_dequantize_q8 else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_kv_dequantize_q8",
                reason: "Q8 KV dequantize kernel unavailable on this backend".to_owned(),
            });
        };
        if params.len == 0 || params.hk == 0 {
            return Ok(());
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, k_i8)?;
        batch.set_buffer(1, v_i8)?;
        batch.set_buffer(2, k_scales)?;
        batch.set_buffer(3, v_scales)?;
        batch.set_buffer(4, k_bf16)?;
        batch.set_buffer(5, v_bf16)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threadgroups((params.len as usize, params.hk as usize, 1), (256, 1, 1))
    }

    /// Returns `true` when lossless stochastic multi-branch tree verification (`W <= 8`) is loaded.
    #[must_use]
    pub const fn has_tree_verify_sample(&self) -> bool {
        self.p4.tree_verify_sample_w8.is_some()
    }

    /// Encodes 3-pass exact multi-branch deterministic-set stochastic tree verification (`W <= 8`,
    /// `clade:DES-477` V4-P2), preserving exact target sampling distribution `p(v)` at every node.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the kernel is unavailable or `params.width == 0`.
    pub fn tree_verify_sample_w8(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        slot_descs: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        params: SpecTreeSampleW8,
    ) -> Result<()> {
        let Some(k) = &self.p4.tree_verify_sample_w8 else {
            return Err(BackendError::InvalidArgs {
                kernel: "tree_verify_sample_w8",
                reason: "stochastic tree verify kernel unavailable on this backend".to_owned(),
            });
        };
        if params.width == 0 || params.width > 8 {
            return Err(BackendError::InvalidArgs {
                kernel: "tree_verify_sample_w8",
                reason: format!("width {} out of 1..=8", params.width),
            });
        }
        let vm = match vocab_map {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, logits_bf16)?;
        batch.set_buffer(1, slot_descs)?;
        batch.set_buffer(2, vm)?;
        batch.set_buffer(3, out_tok_ids)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((params.width as usize, 1, 1), (256, 1, 1))
    }

    /// Returns `true` when indirect GPU-pointer paged MoE expert slab kernels are available.
    #[must_use]
    pub const fn has_paged_moe(&self) -> bool {
        self.moe_gate_up_swiglu_4b_paged.is_some() && self.moe_down_combine_4b_paged.is_some()
    }

    /// Encodes indirect GPU-pointer paged 4-bit g64 MoE `gate + up + SwiGLU` over SLRU slab slots.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if paged MoE kernels are unavailable.
    pub fn moe_gate_up_swiglu_4b_paged(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        expert_addrs: B::View<'_>,
        miss_flag: B::View<'_>,
        inter_out: B::View<'_>,
        params: MoeParams,
        layout: ExpertPagedLayout,
    ) -> Result<()> {
        let Some(k) = &self.moe_gate_up_swiglu_4b_paged else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_gate_up_swiglu_4b_paged",
                reason: "paged MoE kernels unavailable on this backend".to_owned(),
            });
        };
        let nr = self.quant.tuning().rows.moe_gate_up as usize;
        let rows_grid = (params.i as usize).div_ceil(nr);
        let slots = (params.s as usize) * (params.top_k as usize);
        batch.set_kernel(k)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, expert_addrs)?;
        batch.set_buffer(3, miss_flag)?;
        batch.set_buffer(4, inter_out)?;
        batch.set_bytes(5, &params)?;
        batch.set_bytes(6, &layout)?;
        batch.dispatch_threads((32, rows_grid, slots), (32, 4.min(rows_grid.max(1)), 1))
    }

    /// Encodes indirect GPU-pointer paged 4-bit g64 MoE `down_proj + weighted_sum + shared`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if paged MoE kernels are unavailable.
    pub fn moe_down_combine_4b_paged(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        expert_addrs: B::View<'_>,
        miss_flag: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
        layout: ExpertPagedLayout,
    ) -> Result<()> {
        let Some(k) = &self.moe_down_combine_4b_paged else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_down_combine_4b_paged",
                reason: "paged MoE kernels unavailable on this backend".to_owned(),
            });
        };
        let nr = self.quant.tuning().rows.moe_down as usize;
        let rows_grid = (params.d as usize).div_ceil(nr);
        batch.set_kernel(k)?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, expert_addrs)?;
        batch.set_buffer(4, miss_flag)?;
        batch.set_buffer(5, shared_out)?;
        batch.set_buffer(6, shared_gate_logit)?;
        batch.set_buffer(7, out)?;
        batch.set_bytes(8, &params)?;
        batch.set_bytes(9, &layout)?;
        batch.dispatch_threads(
            (32, rows_grid, params.s as usize),
            (32, 4.min(rows_grid.max(1)), 1),
        )
    }

    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` for an MLX-packed affine weight, picking the
    /// fastest kernel for `m` (matrix-vector at `m == 1`, small-M tiles, matrix-unit GEMM).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] on mismatched buffer sizes or an unsupported
    /// `bits`/`group_size`.
    pub fn qmv_or_qmm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        self.quant.qmv_or_qmm(batch, x, w, y, m)
    }

    /// Returns `true` when portable MXFP / Int4Row kernels are available on this backend.
    #[must_use]
    pub const fn has_mxfp(&self) -> bool {
        self.mxfp.is_some()
    }

    /// Returns `true` when Metal 4.1 hardware multi-plane MXFP4/MXFP8/W4A8 NAX kernels are loaded.
    #[must_use]
    pub fn has_metal41_mxfp_nax(&self) -> bool {
        self.mxfp.as_ref().is_some_and(MxfpKernels::has_metal41_nax)
    }

    /// Requantizes an affine [`QuantWeight`] on GPU into an [`crate::MxfpWeight`] (`Mxfp4`,
    /// `Mxfp8`, or `Int4Row`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable or shape is invalid.
    pub fn requantize_to_mxfp(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        src: &QuantWeight<B>,
        format: crate::MxfpFormat,
    ) -> Result<crate::MxfpWeight<B>> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "requantize_to_mxfp",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        mxfp.requantize_from_affine(dev, batch, src, format)
    }

    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` for an [`crate::MxfpWeightView`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable or shape is invalid.
    pub fn mxfp_matmul(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: crate::MxfpWeightView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "mxfp_matmul",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        mxfp.matmul(batch, x, w, y, m)
    }

    /// Encodes fused `y [M, N] = silu(x @ W_gate^T) * (x @ W_up^T)` for dual MXFP4 weights.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable or weights mismatch.
    pub fn mxfp4_swiglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w_gate: crate::MxfpWeightView<'_, B>,
        w_up: crate::MxfpWeightView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "mxfp4_swiglu",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        mxfp.mxfp4_swiglu(batch, x, w_gate, w_up, y, m)
    }

    /// Requantizes a 3D stacked affine MoE expert weight tensor `[E * rows, K]` directly to
    /// OCP MXFP4 `(w_q [E * rows, K/2], scales [E * rows, K/32])` on GPU.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable or shape is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn requantize_moe_raw_to_mxfp4(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        src_w: B::View<'_>,
        src_s: B::View<'_>,
        src_b: B::View<'_>,
        total_rows: u32,
        k: u32,
        bits: u32,
        group_size: u32,
    ) -> Result<(B::Buffer, B::Buffer)> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "requantize_moe_raw_to_mxfp4",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        mxfp.requantize_moe_raw_to_mxfp4(
            dev, batch, src_w, src_s, src_b, total_rows, k, bits, group_size,
        )
    }

    /// Encodes `S=1` decode MXFP4 MoE `gate+up+SwiGLU` -> barrier -> `down+shared_combine`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_decode_and_combine_mxfp4(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        inter_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_decode_and_combine_mxfp4",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        mxfp.moe_decode_and_combine_mxfp4(
            batch,
            x,
            top_idx,
            top_weights,
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
            shared_out,
            shared_gate_logit,
            inter_buf,
            out,
            params,
        )
    }

    /// Encodes `S >= 2` grouped MXFP4 MoE (`compact_qmv_mxfp4` for `S <= 16` or M1–M4; Metal 4.1
    /// hardware multi-plane FP4 NAX for `S >= 17`) followed by `moe_combine_shared`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_mxfp4_and_combine(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
        presorted: bool,
    ) -> Result<()> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_grouped_mxfp4_and_combine",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        if !presorted {
            batch.set_kernel(&self.moe_bucket_sort)?;
            batch.set_buffer(0, top_idx)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_bytes(3, &params)?;
            batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
            batch.barrier()?;
        }
        mxfp.moe_grouped_mxfp4(
            batch,
            x,
            expert_offsets,
            sorted_slots,
            top_weights,
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
            inter_buf,
            expert_out_buf,
            params,
        )?;
        batch.barrier()?;

        batch.set_kernel(&self.moe_combine_shared)?;
        batch.set_buffer(0, expert_out_buf)?;
        batch.set_buffer(1, shared_out)?;
        batch.set_buffer(2, shared_gate_logit)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (d4.min(256), 1, 1))
    }

    /// Encodes affine re-quantization of `params.n` rows from `(src_bits, src_g)` into
    /// `(dst_bits, 64)`, reading `src_*` and writing `dst_*`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn requantize_affine_g64(
        &self,
        batch: &mut B::Batch,
        src_w: B::View<'_>,
        src_s: B::View<'_>,
        src_b: B::View<'_>,
        dst_w: B::View<'_>,
        dst_s: B::View<'_>,
        dst_b: B::View<'_>,
        params: RequantParams,
    ) -> Result<()> {
        batch.set_kernel(&self.requantize)?;
        batch.set_buffer(0, src_w)?;
        batch.set_buffer(1, src_s)?;
        batch.set_buffer(2, src_b)?;
        batch.set_buffer(3, dst_w)?;
        batch.set_buffer(4, dst_s)?;
        batch.set_buffer(5, dst_b)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threads(
            (32, (params.k / 64) as usize, params.n as usize),
            (32, 1, 1),
        )
    }

    /// Encodes quantized embedding lookup + 4-stream HC tiling `[S] -> [S, HC * D]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn embedding_tile(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        h_out: B::View<'_>,
        params: EmbedParams,
    ) -> Result<()> {
        batch.set_kernel(&self.embed_tile)?;
        batch.set_buffer(0, token_ids)?;
        batch.set_buffer(1, w_q)?;
        batch.set_buffer(2, scales)?;
        batch.set_buffer(3, biases)?;
        batch.set_buffer(4, h_out)?;
        batch.set_bytes(5, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads((params.d as usize, params.s as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes grouped RMSNorm `[S, HC*D] -> [S, HC*D]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn hc_norm(
        &self,
        batch: &mut B::Batch,
        h: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        params: HcNormParams,
    ) -> Result<()> {
        batch.set_kernel(&self.hc_norm)?;
        batch.set_buffer(0, h)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, params.hc as usize, params.s as usize), (256, 1, 1))
    }

    /// Encodes fused in-place residual inject + next grouped RMSNorm.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn hc_inject_and_norm(
        &self,
        batch: &mut B::Batch,
        h_inout: B::View<'_>,
        prev_x: B::View<'_>,
        inject: B::View<'_>,
        w: B::View<'_>,
        normed_out: B::View<'_>,
        params: HcNormParams,
    ) -> Result<()> {
        batch.set_kernel(&self.hc_inject_norm)?;
        batch.set_buffer(0, h_inout)?;
        batch.set_buffer(1, prev_x)?;
        batch.set_buffer(2, inject)?;
        batch.set_buffer(3, w)?;
        batch.set_buffer(4, normed_out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, params.hc as usize, params.s as usize), (256, 1, 1))
    }

    /// Encodes fused deferred residual inject (reading an L2-hot FP32 `[S, D]` MoE accumulator)
    /// + next grouped RMSNorm.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn hc_inject_and_norm_f32(
        &self,
        batch: &mut B::Batch,
        h_inout: B::View<'_>,
        prev_x_f32: B::View<'_>,
        inject: B::View<'_>,
        w: B::View<'_>,
        normed_out: B::View<'_>,
        params: HcNormParams,
    ) -> Result<()> {
        let Some(k) = &self.hc_inject_norm_f32 else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_and_norm_f32",
                reason: "FP32 MoE accumulator inject kernel unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, h_inout)?;
        batch.set_buffer(1, prev_x_f32)?;
        batch.set_buffer(2, inject)?;
        batch.set_buffer(3, w)?;
        batch.set_buffer(4, normed_out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, params.hc as usize, params.s as usize), (256, 1, 1))
    }

    /// Returns `true` when Apple Silicon Split-K=4 2-launch fused HC is loaded and supports the
    /// shape (`S = 1..=4`, `HC = 4`, `lowrank == 256`, `D <= 2048`, `D % 256 == 0`, `bits in
    /// {4, 6, 8}`, `G >= 32`).
    #[must_use]
    pub const fn can_fuse_hc_splitk4(
        &self,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_bits: u32,
        up_bits: u32,
        down_g: u32,
        up_g: u32,
    ) -> bool {
        self.hc_splitk4_down.is_some()
            && self.hc_splitk4_f32_down.is_some()
            && self.hc_splitk4_up_mix.is_some()
            && matches!(s, 1..=4)
            && hc == 4
            && lowrank == 256
            && d > 0
            && d <= 2048
            && d.is_multiple_of(256)
            && matches!(down_bits, 8 | 6 | 4)
            && matches!(up_bits, 8 | 6 | 4)
            && down_g >= 32
            && up_g >= 32
            && down_g.is_power_of_two()
            && up_g.is_power_of_two()
            && d.is_multiple_of(down_g)
            && lowrank.is_multiple_of(up_g)
    }

    /// Launch 1 of Apple Silicon Split-K=4 2-launch fused HC (`hc_norm_down_splitk4[_f32]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if unsupported or unavailable.
    pub fn hc_norm_down_splitk4<'h>(
        &self,
        batch: &mut B::Batch,
        h_in: B::View<'h>,
        h_out: B::View<'h>,
        prev_x: B::View<'_>,
        inject: B::View<'_>,
        w_norm: B::View<'_>,
        normed_out: B::View<'_>,
        down: QuantView<'_, B>,
        hc_parts: B::View<'_>,
        params: HcNormParams,
        lowrank: u32,
        has_inject: bool,
        prev_is_f32: bool,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcSplitK4Params {
            s: u32,
            hc: u32,
            d: u32,
            n: u32,
            lowrank: u32,
            g: u32,
            has_inject: u32,
            emit_inject: u32,
            eps: f32,
        }
        let ks = if prev_is_f32 {
            self.hc_splitk4_f32_down.as_ref()
        } else {
            self.hc_splitk4_down.as_ref()
        };
        let Some(kernels) = ks else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_norm_down_splitk4",
                reason: "Split-K=4 fused HC kernel not loaded".to_owned(),
            });
        };
        let slot = match down.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_norm_down_splitk4",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        let ndg = lowrank.div_ceil(32).max(params.d / 256);
        let groups_y = (ndg + u32::from(emit_inject)) * params.hc;
        batch.set_kernel(&kernels[slot])?;
        batch.set_buffer(0, h_in)?;
        batch.set_buffer(1, h_out)?;
        batch.set_buffer(2, prev_x)?;
        batch.set_buffer(3, inject)?;
        batch.set_buffer(4, w_norm)?;
        batch.set_buffer(5, normed_out)?;
        batch.set_buffer(6, down.w_q)?;
        batch.set_buffer(7, down.scales)?;
        batch.set_buffer(8, down.biases)?;
        batch.set_buffer(9, hc_parts)?;
        batch.set_bytes(
            10,
            &HcSplitK4Params {
                s: params.s,
                hc: params.hc,
                d: params.d,
                n: down.out_dim,
                lowrank,
                g: down.group_size,
                has_inject: u32::from(has_inject),
                emit_inject: u32::from(emit_inject),
                eps: params.eps,
            },
        )?;
        batch.dispatch_threadgroups((1, groups_y as usize, params.s as usize), (256, 1, 1))
    }

    /// Launch 2 of Apple Silicon Split-K=4 2-launch fused HC (`hc_up_mix_splitk4_m{1..4}`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if unsupported or unavailable.
    pub fn hc_up_mix_splitk4(
        &self,
        batch: &mut B::Batch,
        hc_parts: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        params: HcNormParams,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcSplitK4Params {
            s: u32,
            hc: u32,
            d: u32,
            n: u32,
            lowrank: u32,
            g: u32,
            has_inject: u32,
            emit_inject: u32,
            eps: f32,
        }
        let Some(kernels) = &self.hc_splitk4_up_mix else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_mix_splitk4",
                reason: "Split-K=4 fused HC up_mix kernel not loaded".to_owned(),
            });
        };
        if !(1..=4).contains(&params.s) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_mix_splitk4",
                reason: format!("unsupported s={}", params.s),
            });
        }
        let slot = match up.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_up_mix_splitk4",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[(params.s - 1) as usize][slot])?;
        batch.set_buffer(0, hc_parts)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, up.w_q)?;
        batch.set_buffer(3, up.scales)?;
        batch.set_buffer(4, up.biases)?;
        batch.set_buffer(5, mixed_out)?;
        batch.set_buffer(6, inject_out)?;
        batch.set_bytes(
            7,
            &HcSplitK4Params {
                s: params.s,
                hc: params.hc,
                d: params.d,
                n: down_dim,
                lowrank,
                g: up.group_size,
                has_inject: 0,
                emit_inject: u32::from(emit_inject),
                eps: params.eps,
            },
        )?;
        batch.dispatch_threadgroups(((params.d as usize).div_ceil(8), 1, 1), (64, 1, 1))
    }

    /// Encodes standalone in-place Hyper-Connections inject add reading an L2-hot FP32 `[S, D]`
    /// MoE accumulator (`h[s, c, d] += bf16(x_f32[s, d]) * inject[s, c]`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn hc_inject_add_f32(
        &self,
        batch: &mut B::Batch,
        h_inout: B::View<'_>,
        x_f32: B::View<'_>,
        inject: B::View<'_>,
        params: HcMixParams,
    ) -> Result<()> {
        let Some(k) = &self.hc_inject_add_f32 else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_add_f32",
                reason: "FP32 MoE accumulator inject_add kernel unavailable on this backend"
                    .to_owned(),
            });
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, h_inout)?;
        batch.set_buffer(1, x_f32)?;
        batch.set_buffer(2, inject)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads(
            (params.d as usize, params.hc as usize, params.s as usize),
            (tg_x, 1, 1),
        )
    }

    /// Whether the fused HC `inject + norm + down_proj + pre-SiLU` kernel supports this shape and
    /// bit-width.
    #[must_use]
    pub const fn can_fuse_hc_inject_norm_down(
        &self,
        s: u32,
        hc: u32,
        d: u32,
        bits: u32,
        group_size: u32,
    ) -> bool {
        self.hc_inject_norm_down.is_some()
            && self.hc_up_post_mix_presilu.is_some()
            && matches!(s, 1..=4)
            && hc == 4
            && d > 0
            && d <= 2048
            && d.is_multiple_of(256)
            && matches!(bits, 8 | 6 | 4)
            && group_size > 0
            && (hc * d).is_multiple_of(8 * group_size)
    }

    /// Encodes fused HC `[optional inject into h_out] + grouped RMSNorm -> normed_out + down_proj`,
    /// pre-SiLU `w_silu_out` (f32 `[S, lowrank]`), and optional `inject_out` (`[S, HC]`) in ONE
    /// dispatch (`S = 1..=4`, 8 warps/block, NR=3 rows/block, ping-pong `h_in -> h_out`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the backend did not enable the fused kernel or
    /// the shape/bit-width is unsupported.
    pub fn hc_inject_norm_down<'h, 'i>(
        &self,
        batch: &mut B::Batch,
        h_in: B::View<'h>,
        h_out: B::View<'h>,
        prev_x: B::View<'_>,
        inject: B::View<'i>,
        w_norm: B::View<'_>,
        normed_out: B::View<'_>,
        down: QuantView<'_, B>,
        w_silu_out: B::View<'_>,
        inject_out: B::View<'i>,
        params: HcNormParams,
        lowrank: u32,
        has_inject: bool,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcInjectNormDownParams {
            s: u32,
            hc: u32,
            d: u32,
            n: u32,
            lowrank: u32,
            g: u32,
            has_inject: u32,
            emit_inject: u32,
            eps: f32,
        }
        let Some(kernels) = &self.hc_inject_norm_down else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down",
                reason: "fused HC inject+norm+down kernel not loaded on this backend".to_owned(),
            });
        };
        if !self.can_fuse_hc_inject_norm_down(
            params.s,
            params.hc,
            params.d,
            down.bits,
            down.group_size,
        ) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down",
                reason: format!(
                    "unsupported shape s={} hc={} d={} bits={} g={}",
                    params.s, params.hc, params.d, down.bits, down.group_size
                ),
            });
        }
        if has_inject && h_in == h_out {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down",
                reason: "h_in and h_out must not alias when has_inject is true".to_owned(),
            });
        }
        if has_inject && emit_inject && inject == inject_out {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down",
                reason: "inject and inject_out must not alias when both are active".to_owned(),
            });
        }
        let slot = match down.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_inject_norm_down",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[slot])?;
        batch.set_buffer(0, h_in)?;
        batch.set_buffer(1, h_out)?;
        batch.set_buffer(2, prev_x)?;
        batch.set_buffer(3, inject)?;
        batch.set_buffer(4, w_norm)?;
        batch.set_buffer(5, normed_out)?;
        batch.set_buffer(6, down.w_q)?;
        batch.set_buffer(7, down.scales)?;
        batch.set_buffer(8, down.biases)?;
        batch.set_buffer(9, w_silu_out)?;
        batch.set_buffer(10, inject_out)?;
        batch.set_bytes(
            11,
            &HcInjectNormDownParams {
                s: params.s,
                hc: params.hc,
                d: params.d,
                n: down.out_dim,
                lowrank,
                g: down.group_size,
                has_inject: u32::from(has_inject),
                emit_inject: u32::from(emit_inject),
                eps: params.eps,
            },
        )?;
        batch.dispatch_threadgroups(
            ((down.out_dim as usize).div_ceil(3), params.s as usize, 1),
            (32, 8, 1),
        )
    }

    /// Encodes fused HC FP32-inject (`prev_x` is `[S, D]` FP32 from MoE accumulator) + grouped
    /// RMSNorm -> `normed_out` + `down_proj` + pre-SiLU (`clade:RFC-129` M1 Fusion A).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the backend did not enable the fused kernel or
    /// the shape/bit-width is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_inject_norm_f32_down<'h, 'i>(
        &self,
        batch: &mut B::Batch,
        h_in: B::View<'h>,
        h_out: B::View<'h>,
        prev_x_f32: B::View<'_>,
        inject: B::View<'i>,
        w_norm: B::View<'_>,
        normed_out: B::View<'_>,
        down: QuantView<'_, B>,
        w_silu_out: B::View<'_>,
        inject_out: B::View<'i>,
        params: HcNormParams,
        lowrank: u32,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcInjectNormDownParams {
            s: u32,
            hc: u32,
            d: u32,
            n: u32,
            lowrank: u32,
            g: u32,
            has_inject: u32,
            emit_inject: u32,
            eps: f32,
        }
        let Some(kernels) = &self.hc_inject_norm_f32_down else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_f32_down",
                reason: "fused HC FP32 inject+norm+down kernel not loaded on this backend"
                    .to_owned(),
            });
        };
        if !self.can_fuse_hc_inject_norm_down(
            params.s,
            params.hc,
            params.d,
            down.bits,
            down.group_size,
        ) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_f32_down",
                reason: format!(
                    "unsupported shape s={} hc={} d={} bits={} g={}",
                    params.s, params.hc, params.d, down.bits, down.group_size
                ),
            });
        }
        if h_in == h_out {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_f32_down",
                reason: "h_in and h_out must not alias".to_owned(),
            });
        }
        if emit_inject && inject == inject_out {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_f32_down",
                reason: "inject and inject_out must not alias when both are active".to_owned(),
            });
        }
        let slot = match down.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_inject_norm_f32_down",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[slot])?;
        batch.set_buffer(0, h_in)?;
        batch.set_buffer(1, h_out)?;
        batch.set_buffer(2, prev_x_f32)?;
        batch.set_buffer(3, inject)?;
        batch.set_buffer(4, w_norm)?;
        batch.set_buffer(5, normed_out)?;
        batch.set_buffer(6, down.w_q)?;
        batch.set_buffer(7, down.scales)?;
        batch.set_buffer(8, down.biases)?;
        batch.set_buffer(9, w_silu_out)?;
        batch.set_buffer(10, inject_out)?;
        batch.set_bytes(
            11,
            &HcInjectNormDownParams {
                s: params.s,
                hc: params.hc,
                d: params.d,
                n: down.out_dim,
                lowrank,
                g: down.group_size,
                has_inject: 1,
                emit_inject: u32::from(emit_inject),
                eps: params.eps,
            },
        )?;
        batch.dispatch_threadgroups(
            ((down.out_dim as usize).div_ceil(3), params.s as usize, 1),
            (32, 8, 1),
        )
    }

    /// Whether the fused SM80+ Marlin HC `[none | bf16 | f32 inject] + norm + down_proj` kernel
    /// supports this shape and bit-width (`clade:RFC-129` M1 Fusion A).
    #[must_use]
    pub const fn can_fuse_hc_inject_norm_down_marlin(
        &self,
        s: u32,
        hc: u32,
        d: u32,
        bits: u32,
    ) -> bool {
        self.marlin.is_some()
            && matches!(s, 1..=4)
            && hc == 4
            && d > 0
            && d <= 2048
            && d.is_multiple_of(128)
            && matches!(bits, 4 | 8)
    }

    /// Encodes fused SM80+ Marlin HC `[none | bf16 | f32 inject] + grouped RMSNorm -> normed_out
    /// + Marlin down_proj` (`inject_mode`: `0=none`, `1=bf16`, `2=f32`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if Marlin is unavailable or buffers alias illegally.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_inject_norm_down_marlin<'h>(
        &self,
        batch: &mut B::Batch,
        h_in: B::View<'h>,
        h_out: B::View<'h>,
        prev_x: B::View<'_>,
        inject: B::View<'_>,
        w_norm: B::View<'_>,
        normed_out: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        down_out: B::View<'_>,
        params: HcNormParams,
        inject_mode: u32,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down_marlin",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        if !self.can_fuse_hc_inject_norm_down_marlin(
            params.s,
            params.hc,
            params.d,
            down_marlin.bits,
        ) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down_marlin",
                reason: format!(
                    "unsupported shape s={} hc={} d={} bits={}",
                    params.s, params.hc, params.d, down_marlin.bits
                ),
            });
        }
        if inject_mode != 0 && h_in == h_out {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down_marlin",
                reason: "h_in and h_out must not alias when inject_mode != 0".to_owned(),
            });
        }
        mk.hc_inject_norm_down_marlin(
            batch,
            h_in,
            h_out,
            prev_x,
            inject,
            w_norm,
            normed_out,
            down_marlin,
            down_out,
            params.s,
            params.hc,
            params.d,
            inject_mode,
            params.eps,
        )
    }

    /// Encodes `w_out[S, lowrank] = silu(down[..lowrank] / HC)`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn hc_scale_silu(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        w_out: B::View<'_>,
        params: HcMixParams,
    ) -> Result<()> {
        batch.set_kernel(&self.hc_scale_silu)?;
        batch.set_buffer(0, down)?;
        batch.set_buffer(1, w_out)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (params.lowrank as usize).min(256);
        batch.dispatch_threads(
            (params.lowrank as usize, params.s as usize, 1),
            (tg_x, 1, 1),
        )
    }

    /// Encodes Hyper-Connections post-mix (`mixed[S, D]` + optional `inject[S, HC]`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn hc_post_mix(
        &self,
        batch: &mut B::Batch,
        up: B::View<'_>,
        normed: B::View<'_>,
        down: B::View<'_>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        params: HcMixParams,
    ) -> Result<()> {
        batch.set_kernel(&self.hc_post_mix)?;
        batch.set_buffer(0, up)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, down)?;
        batch.set_buffer(3, mixed_out)?;
        batch.set_buffer(4, inject_out)?;
        batch.set_bytes(5, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads((params.d as usize, params.s as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes standalone in-place `h += inject * x`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn hc_inject_add(
        &self,
        batch: &mut B::Batch,
        h_inout: B::View<'_>,
        x: B::View<'_>,
        inject: B::View<'_>,
        params: HcMixParams,
    ) -> Result<()> {
        batch.set_kernel(&self.hc_inject_add)?;
        batch.set_buffer(0, h_inout)?;
        batch.set_buffer(1, x)?;
        batch.set_buffer(2, inject)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads(
            (params.d as usize, params.hc as usize, params.s as usize),
            (tg_x, 1, 1),
        )
    }

    /// Encodes fused SwiGLU over concatenated `gate_up[S, 2*I] -> out[S, I]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn swiglu_split_last(
        &self,
        batch: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        inter_dim: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SwigluParams {
            s: u32,
            i: u32,
        }
        batch.set_kernel(&self.swiglu_split)?;
        batch.set_buffer(0, gate_up)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &SwigluParams { s, i: inter_dim })?;
        let tg_x = (inter_dim as usize).min(256);
        batch.dispatch_threads((inter_dim as usize, s as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes mega-fused `S = 1` Hyper-Connections `scale_silu + up_proj + post_mix + inject`
    /// in ONE single dispatch (eliminating 162 dispatches/token + `[S, 8192]` DRAM traffic!).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `up.bits` is not in `{8, 6, 4}`.
    pub fn hc_up_post_mix_fused(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()> {
        self.hc_up_post_mix_fused_m(
            batch,
            down,
            normed,
            up,
            mixed_out,
            inject_out,
            1,
            hc,
            d,
            lowrank,
            down_dim,
            emit_inject,
        )
    }

    /// Whether [`Self::hc_up_post_mix_fused_m`] supports this sequence length and bit-width.
    #[must_use]
    pub const fn can_fuse_hc_up_post_mix_m(&self, s: u32, bits: u32) -> bool {
        matches!(bits, 8 | 6 | 4) && matches!(s, 1..=4)
    }

    /// Encodes mega-fused `S = 1..4` Hyper-Connections `scale_silu + up_proj + post_mix + inject`
    /// in ONE single dispatch (`clade:RFC-69`), eliminating 162 dispatches/cycle and `[S, 8192]`
    /// DRAM writes.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `s` is not in `1..=4` or `up.bits` is not in
    /// `{8, 6, 4}`.
    pub fn hc_up_post_mix_fused_m(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcUpFusedParams {
            hc: u32,
            d: u32,
            lowrank: u32,
            down_dim: u32,
            g: u32,
            emit_inject: u32,
        }
        let slot = match up.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_up_post_mix_fused",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        if !(1..=4).contains(&s) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_post_mix_fused",
                reason: format!("unsupported s={s} (expected 1..=4)"),
            });
        }
        batch.set_kernel(&self.hc_up_post_mix_fused[(s - 1) as usize][slot])?;
        batch.set_buffer(0, down)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, up.w_q)?;
        batch.set_buffer(3, up.scales)?;
        batch.set_buffer(4, up.biases)?;
        batch.set_buffer(5, mixed_out)?;
        batch.set_buffer(6, inject_out)?;
        batch.set_bytes(
            7,
            &HcUpFusedParams {
                hc,
                d,
                lowrank,
                down_dim,
                g: up.group_size,
                emit_inject: u32::from(emit_inject),
            },
        )?;
        let nr = self.quant.tuning().rows.hc_up[(s - 1) as usize].max(1) as usize;
        let num_sgs = (d as usize).div_ceil(nr);
        let grid_y = num_sgs.div_ceil(4) * 4;
        batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))
    }

    /// Encodes pre-SiLU `S = 1..4` HC `up_proj + post_mix`, reading `w_silu` (`f32 [S, lowrank]`)
    /// emitted by [`Self::hc_inject_norm_down`] with zero shared memory and zero prologue barriers.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the backend did not enable the fused kernel or
    /// `s`/`up.bits` is unsupported.
    pub fn hc_up_post_mix_presilu_m(
        &self,
        batch: &mut B::Batch,
        w_silu: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcUpFusedParams {
            hc: u32,
            d: u32,
            lowrank: u32,
            down_dim: u32,
            g: u32,
            emit_inject: u32,
        }
        let Some(kernels) = &self.hc_up_post_mix_presilu else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_post_mix_presilu",
                reason: "pre-SiLU HC up+post_mix kernel not loaded on this backend".to_owned(),
            });
        };
        if !(1..=4).contains(&s) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_post_mix_presilu",
                reason: format!("unsupported s={s} (expected 1..=4)"),
            });
        }
        let slot = match up.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_up_post_mix_presilu",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[(s - 1) as usize][slot])?;
        batch.set_buffer(0, w_silu)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, up.w_q)?;
        batch.set_buffer(3, up.scales)?;
        batch.set_buffer(4, up.biases)?;
        batch.set_buffer(5, mixed_out)?;
        batch.set_bytes(
            6,
            &HcUpFusedParams {
                hc,
                d,
                lowrank,
                down_dim,
                g: up.group_size,
                emit_inject: 0,
            },
        )?;
        let nr = self.quant.tuning().rows.hc_up[(s - 1) as usize].max(1) as usize;
        let num_sgs = (d as usize).div_ceil(nr);
        let grid_y = num_sgs.div_ceil(4) * 4;
        batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))
    }

    /// Returns `true` when the SM80+ Tensor Core fused `scale_silu + hc.up + post_mix + inject`
    /// kernel is loaded and supports the given shape (`s >= 5`, `hc == 4`, `lowrank <= 256`,
    /// `lowrank % 32 == 0`, `d % 16 == 0`, `bits in {8, 6, 4}`, `group_size >= 16`).
    #[must_use]
    pub const fn can_fuse_hc_up_post_mix_tc(
        &self,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        bits: u32,
        group_size: u32,
    ) -> bool {
        self.hc_up_post_mix_tc.is_some()
            && s >= 5
            && hc == 4
            && lowrank > 0
            && lowrank <= 256
            && lowrank.is_multiple_of(32)
            && d > 0
            && d.is_multiple_of(16)
            && matches!(bits, 8 | 6 | 4)
            && group_size >= 16
    }

    /// Encodes SM80+ BF16 Tensor Core fused `hc_scale_silu + hc.up + hc_post_mix + inject` for
    /// `s >= 5`, eliminating 2 kernel launches, 2 barriers, and the `hc_up[S, HC*D]` DRAM
    /// round-trip on every HC block.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the kernel is unavailable or `up.bits` is invalid.
    pub fn hc_up_post_mix_tc(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcUpTcParams {
            s: u32,
            hc: u32,
            d: u32,
            lowrank: u32,
            down_dim: u32,
            g: u32,
            emit_inject: u32,
        }
        let Some(kernels) = &self.hc_up_post_mix_tc else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_post_mix_tc",
                reason: "Tensor Core HC up+post_mix kernel not loaded on this backend".to_owned(),
            });
        };
        let slot = match up.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_up_post_mix_tc",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[slot])?;
        batch.set_buffer(0, down)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, up.w_q)?;
        batch.set_buffer(3, up.scales)?;
        batch.set_buffer(4, up.biases)?;
        batch.set_buffer(5, mixed_out)?;
        batch.set_buffer(6, inject_out)?;
        batch.set_bytes(
            7,
            &HcUpTcParams {
                s,
                hc,
                d,
                lowrank,
                down_dim,
                g: up.group_size,
                emit_inject: u32::from(emit_inject),
            },
        )?;
        let tg_x = (d as usize).div_ceil(16);
        let tg_y = (s as usize).div_ceil(16);
        batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1))
    }

    /// Encodes mega-fused `S = 1` MoE shared expert `gate_proj + up_proj + SwiGLU +
    /// shared_expert_gate` in ONE single dispatch (eliminating 80 dispatches/token!).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `gate_up.bits != shared_gate.bits` or
    /// unsupported bits.
    pub fn moe_shared_fused(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_up: QuantView<'_, B>,
        shared_gate: QuantView<'_, B>,
        act_out: B::View<'_>,
        gate_out: B::View<'_>,
        d: u32,
        inter_dim: u32,
    ) -> Result<()> {
        self.moe_shared_fused_m(
            batch,
            x,
            gate_up,
            shared_gate,
            act_out,
            gate_out,
            1,
            d,
            inter_dim,
        )
    }

    /// Whether [`Self::moe_shared_fused_m`] supports this sequence length and bit-width pair.
    #[must_use]
    pub const fn can_fuse_moe_shared_m(&self, s: u32, gu_bits: u32, sg_bits: u32) -> bool {
        if gu_bits != sg_bits || !matches!(gu_bits, 8 | 6 | 4) {
            return false;
        }
        matches!(s, 1..=4)
            || (self.moe_shared_fused_small_m.is_some()
                && s >= 5
                && s <= self.quant.tuning().small_m_fused_max_s)
    }

    /// Encodes mega-fused `S = 1..4` (or `5..=small_m_fused_max_s` on Metal) MoE shared expert
    /// `gate_proj + up_proj + SwiGLU + shared_expert_gate` in one dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `s` or bit-widths are unsupported.
    pub fn moe_shared_fused_m(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_up: QuantView<'_, B>,
        shared_gate: QuantView<'_, B>,
        act_out: B::View<'_>,
        gate_out: B::View<'_>,
        s: u32,
        d: u32,
        inter_dim: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SharedFusedParams {
            d: u32,
            i: u32,
            g_gu: u32,
            g_sg: u32,
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SharedSmallMParams {
            s: u32,
            d: u32,
            i: u32,
            g_gu: u32,
            g_sg: u32,
        }
        if gate_up.bits != shared_gate.bits {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_shared_fused",
                reason: format!(
                    "mismatched bits: gate_up={} vs shared_gate={}",
                    gate_up.bits, shared_gate.bits
                ),
            });
        }
        let slot = match gate_up.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "moe_shared_fused",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        if s >= 5
            && s <= self.quant.tuning().small_m_fused_max_s
            && let Some(kernels) = &self.moe_shared_fused_small_m
        {
            batch.set_kernel(&kernels[slot])?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_up.w_q)?;
            batch.set_buffer(2, gate_up.scales)?;
            batch.set_buffer(3, gate_up.biases)?;
            batch.set_buffer(4, shared_gate.w_q)?;
            batch.set_buffer(5, shared_gate.scales)?;
            batch.set_buffer(6, shared_gate.biases)?;
            batch.set_buffer(7, act_out)?;
            batch.set_buffer(8, gate_out)?;
            batch.set_bytes(
                9,
                &SharedSmallMParams {
                    s,
                    d,
                    i: inter_dim,
                    g_gu: gate_up.group_size,
                    g_sg: shared_gate.group_size,
                },
            )?;
            let num_sgs = (inter_dim as usize).div_ceil(2) + 1;
            let grid_y = num_sgs.div_ceil(4) * 4;
            return batch.dispatch_threads((32, grid_y, 1), (32, 4, 1));
        }
        if !(1..=4).contains(&s) {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_shared_fused",
                reason: format!("unsupported s={s} (expected 1..=4)"),
            });
        }
        batch.set_kernel(&self.moe_shared_fused[(s - 1) as usize][slot])?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, gate_up.w_q)?;
        batch.set_buffer(2, gate_up.scales)?;
        batch.set_buffer(3, gate_up.biases)?;
        batch.set_buffer(4, shared_gate.w_q)?;
        batch.set_buffer(5, shared_gate.scales)?;
        batch.set_buffer(6, shared_gate.biases)?;
        batch.set_buffer(7, act_out)?;
        batch.set_buffer(8, gate_out)?;
        batch.set_bytes(
            9,
            &SharedFusedParams {
                d,
                i: inter_dim,
                g_gu: gate_up.group_size,
                g_sg: shared_gate.group_size,
            },
        )?;
        // One SIMD group per `rows.moe_shared` activation rows, plus the shared-gate group.
        let rows = self.quant.tuning().rows.moe_shared.max(1) as usize;
        let num_sgs = (inter_dim as usize).div_ceil(rows) + 1;
        let grid_y = num_sgs.div_ceil(4) * 4;
        batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))
    }

    /// Encodes Stage 1 of Gated DeltaNet (`conv1d + SiLU + Q/K L2-norm + conv_state + (g, beta)`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_pre_gbeta(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        prev_conv_state: B::View<'_>,
        new_conv_state: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        let total_heads = (params.hk as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(params.hv as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_gdn_core",
                reason: format!("head count overflow: hk={}, hv={}", params.hk, params.hv),
            })?;
        // Extra simdgroup `head == total_heads` computes `(g_out, beta_out)` in parallel!
        let grid_y_pre = total_heads
            .checked_add(1)
            .and_then(|v| v.div_ceil(4).checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_gdn_core",
                reason: format!("grid_y overflow for total_heads={total_heads}"),
            })?;
        batch.set_kernel(&self.gdn_pre_gbeta)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, prev_conv_state)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, q_buf)?;
        batch.set_buffer(6, k_buf)?;
        batch.set_buffer(7, v_buf)?;
        batch.set_buffer(8, new_conv_state)?;
        batch.set_buffer(9, g_buf)?;
        batch.set_buffer(10, beta_buf)?;
        batch.set_bytes(11, &params)?;
        batch.dispatch_threads((32, grid_y_pre, params.s as usize), (32, 4, 1))
    }

    /// Encodes Stage 3 of Gated DeltaNet (strided gated RMSNorm reading gate `z` from `proj_all`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn gdn_norm_gated(
        &self,
        batch: &mut B::Batch,
        y_buf: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        gated_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        batch.set_kernel(&self.gdn_norm_gated)?;
        batch.set_buffer(0, y_buf)?;
        batch.set_buffer(1, proj_all)?;
        batch.set_buffer(2, norm_w)?;
        batch.set_buffer(3, gated_out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((32, params.hv as usize, params.s as usize), (32, 4, 1))
    }

    /// Encodes all 3 fused Gated DeltaNet kernels (post `in_proj`, pre `out_proj`), fusing
    /// `gdn_compute_g_beta` into `gdn_conv_silu_qknorm_gbeta` and inserting explicit buffer
    /// barriers for concurrent command encoders (`clade:RFC-69`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn gdn_core(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        prev_conv_state: B::View<'_>,
        new_conv_state: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        norm_w: B::View<'_>,
        state_in: B::View<'_>,
        state_out: B::View<'_>,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        y_buf: B::View<'_>,
        gated_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        self.gdn_pre_gbeta(
            batch,
            proj_all,
            prev_conv_state,
            new_conv_state,
            conv_w,
            a_log,
            dt_bias,
            q_buf,
            k_buf,
            v_buf,
            g_buf,
            beta_buf,
            params,
        )?;
        batch.barrier()?;
        self.gdn_step_and_norm_gated_typed(
            batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, proj_all,
            norm_w, gated_out, params, 0,
        )
    }

    /// Encodes ONLY the parallel BF16 MoE router matvec (`logits[S, E] = x @ gate_w^T`), so callers
    /// inside a concurrent encoder can overlap it with `moe_shared_fused`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_router_mv(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_w_bf16: B::View<'_>,
        logits_scratch: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        if params.e == 0 || !params.e.is_multiple_of(32) || params.e > 512 || params.top_k > 16 {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_router_matvec_bf16_native",
                reason: format!("unsupported E={} top_k={}", params.e, params.top_k),
            });
        }
        if params.s >= 64 && params.d.is_multiple_of(64) {
            batch.set_kernel(&self.moe_router_gemm)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_w_bf16)?;
            batch.set_buffer(2, logits_scratch)?;
            batch.set_bytes(3, &params)?;
            batch.dispatch_threadgroups(
                (
                    (params.e as usize).div_ceil(64),
                    (params.s as usize).div_ceil(64),
                    1,
                ),
                (32, 4, 1),
            )
        } else if params.s >= 5
            && params.d.is_multiple_of(256)
            && let Some(router_nax) = &self.moe_router_nax
        {
            batch.set_kernel(router_nax)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_w_bf16)?;
            batch.set_buffer(2, logits_scratch)?;
            batch.set_bytes(3, &params)?;
            batch.dispatch_threadgroups(
                (
                    (params.e as usize).div_ceil(16),
                    (params.s as usize).div_ceil(16),
                    1,
                ),
                (32, 4, 1),
            )
        } else {
            batch.set_kernel(&self.moe_router_mv)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_w_bf16)?;
            batch.set_buffer(2, logits_scratch)?;
            batch.set_bytes(3, &params)?;
            let rows = self.quant.tuning().rows.moe_router.max(1) as usize;
            let num_sgs = (params.e as usize).div_ceil(rows);
            let grid_y = num_sgs.div_ceil(4) * 4;
            batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
        }
    }

    /// Encodes ONLY Top-K + Softmax over `logits[S, E]` so callers inside a concurrent encoder can
    /// overlap it with `shared_down`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_topk8(
        &self,
        batch: &mut B::Batch,
        logits_scratch: B::View<'_>,
        top_idx_out: B::View<'_>,
        top_weights_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        batch.set_kernel(&self.moe_topk8)?;
        batch.set_buffer(0, logits_scratch)?;
        batch.set_buffer(1, top_idx_out)?;
        batch.set_buffer(2, top_weights_out)?;
        batch.set_bytes(3, &params)?;
        let tg_y = (params.s as usize).min(8);
        batch.dispatch_threads((32, params.s as usize, 1), (32, tg_y, 1))
    }

    /// Whether the single-TG fused `moe_topk8_bucket_sort_native` kernel is available and supports
    /// `params` (`S <= 8`, `E <= 256`, `top_k <= 16`).
    #[must_use]
    pub const fn can_fuse_moe_topk_bucket_sort(&self, params: MoeParams) -> bool {
        self.moe_topk8_bucket_sort.is_some()
            && params.s > 0
            && params.s <= 8
            && params.e > 0
            && params.e <= 256
            && params.e.is_multiple_of(32)
            && params.top_k > 0
            && params.top_k <= 16
    }

    /// Encodes single-TG fused Top-K softmax + expert bucket sort for `S <= 8`
    /// (`clade:RES-236` P1-4), eliminating one kernel dispatch and one full-GPU barrier per layer.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_topk8_bucket_sort(
        &self,
        batch: &mut B::Batch,
        logits_scratch: B::View<'_>,
        top_idx_out: B::View<'_>,
        top_weights_out: B::View<'_>,
        expert_offsets_out: B::View<'_>,
        sorted_slots_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        if let Some(kernel) = &self.moe_topk8_bucket_sort
            && self.can_fuse_moe_topk_bucket_sort(params)
        {
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, logits_scratch)?;
            batch.set_buffer(1, top_idx_out)?;
            batch.set_buffer(2, top_weights_out)?;
            batch.set_buffer(3, expert_offsets_out)?;
            batch.set_buffer(4, sorted_slots_out)?;
            batch.set_bytes(5, &params)?;
            return batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        }
        self.moe_topk8(batch, logits_scratch, top_idx_out, top_weights_out, params)?;
        batch.barrier()?;
        batch.set_kernel(&self.moe_bucket_sort)?;
        batch.set_buffer(0, top_idx_out)?;
        batch.set_buffer(1, expert_offsets_out)?;
        batch.set_buffer(2, sorted_slots_out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Whether `encode_moe_block` should dispatch expert-grouped sorted prefill MoE for sequence
    /// length `s` on this backend.
    #[must_use]
    pub const fn prefer_grouped_moe(&self, s: u32) -> bool {
        s >= self.quant.tuning().grouped_moe_min_s
    }

    /// Whether the fused MoE `router + top-k softmax` kernel supports this shape.
    #[must_use]
    pub const fn can_fuse_moe_router_topk(&self, params: MoeParams) -> bool {
        let tc_ok = self.moe_router_topk_tc.is_some()
            && params.s >= 5
            && params.d.is_multiple_of(64)
            && params.s.div_ceil(16) <= FUSED_ATOMIC_MAX_S;
        // On Metal, keep `S >= grouped_moe_min_s` on the Metal 4 NAX router GEMM + fused
        // `moe_topk8_bucket_sort` path so speculative verify (`S = 4..8`) and prefill keep full
        // NAX/bucket-sort fusion while `S = 1..3` eliminate Stage 2 completely.
        let mv_max_s = if !self.quant.tuning().marlin_sm80 && self.moe_router_nax.is_some() {
            let min_g = self.quant.tuning().grouped_moe_min_s;
            if min_g > 1 { min_g - 1 } else { 1 }
        } else {
            FUSED_ATOMIC_MAX_S
        };
        let mv_ok = self.moe_router_topk_fused.is_some() && params.s <= mv_max_s;
        (tc_ok || mv_ok)
            && params.s > 0
            && params.e > 0
            && params.e.is_multiple_of(32)
            && params.e <= 512
            && params.top_k > 0
            && params.top_k <= 16
    }

    /// Encodes full-GPU parallel BF16 MoE router matvec + Top-K selection + Softmax. Uses the
    /// SM80+ Tensor Core fused kernel for `S >= 5` or single-launch atomic matvec kernel for
    /// `S <= 4` when enabled by the backend, otherwise falls back to `moe_router_mv` + `moe_topk8`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_router_topk(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_w_bf16: B::View<'_>,
        logits_scratch: B::View<'_>,
        top_idx_out: B::View<'_>,
        top_weights_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        if self.can_fuse_moe_router_topk(params)
            && params.s >= 5
            && params.d.is_multiple_of(64)
            && params.s.div_ceil(16) <= FUSED_ATOMIC_MAX_S
            && let (Some(tc_kernel), Some(done)) = (&self.moe_router_topk_tc, &self.moe_router_done)
        {
            let blocks_x = (params.e as usize).div_ceil(16);
            let blocks_y = (params.s as usize).div_ceil(16);
            batch.set_kernel(tc_kernel)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_w_bf16)?;
            batch.set_buffer(2, logits_scratch)?;
            batch.set_buffer(3, top_idx_out)?;
            batch.set_buffer(4, top_weights_out)?;
            batch.set_buffer(5, done.view())?;
            batch.set_bytes(6, &params)?;
            batch.dispatch_threadgroups((blocks_x, blocks_y, 1), (32, 2, 1))?;
            batch.barrier()?;
            return self.moe_topk8(batch, logits_scratch, top_idx_out, top_weights_out, params);
        }
        if let (Some(kernel), Some(done)) = (&self.moe_router_topk_fused, &self.moe_router_done)
            && self.can_fuse_moe_router_topk(params)
            && params.s <= FUSED_ATOMIC_MAX_S
        {
            let rows = self.quant.tuning().rows.moe_router.max(1) as usize;
            let blocks_x = (params.e as usize).div_ceil(rows * 4);
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gate_w_bf16)?;
            batch.set_buffer(2, logits_scratch)?;
            batch.set_buffer(3, top_idx_out)?;
            batch.set_buffer(4, top_weights_out)?;
            batch.set_buffer(5, done.view())?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups((blocks_x, params.s as usize, 1), (32, 4, 1));
        }
        self.moe_router_mv(batch, x, gate_w_bf16, logits_scratch, params)?;
        batch.barrier()?;
        self.moe_topk8(batch, logits_scratch, top_idx_out, top_weights_out, params)
    }

    /// Encodes fused 4-bit g64 MoE `gate_proj + up_proj + SwiGLU` reading `x` once.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_gate_up_swiglu_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let rows = self.quant.tuning().rows.moe_gate_up.max(1) as usize;
        let num_sgs = (params.i as usize).div_ceil(rows);
        let grid_y =
            num_sgs
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "encode_moe_gate_up_swiglu_4b",
                    reason: format!("grid_y overflow for i={}", params.i),
                })?;
        let grid_z = params
            .s
            .checked_mul(params.top_k)
            .map(|v| v as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_moe_gate_up_swiglu_4b",
                reason: format!("grid_z overflow: s={}, top_k={}", params.s, params.top_k),
            })?;
        batch.set_kernel(&self.moe_gate_up_swiglu_4b)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, gate_w)?;
        batch.set_buffer(3, gate_s)?;
        batch.set_buffer(4, gate_b)?;
        batch.set_buffer(5, up_w)?;
        batch.set_buffer(6, up_s)?;
        batch.set_buffer(7, up_b)?;
        batch.set_buffer(8, inter_out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threads((32, grid_y, grid_z), (32, 4, 1))
    }

    /// Encodes fused 4-bit g64 MoE 8-expert `down_proj + weighted_sum + sigmoid(shared_gate) *
    /// shared_out` in one dispatch (zero `[S, 8, D]` intermediate DRAM buffer!).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_down_combine_4b(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        batch.set_kernel(&self.moe_down_combine_4b)?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, down_w)?;
        batch.set_buffer(4, down_s)?;
        batch.set_buffer(5, down_b)?;
        batch.set_buffer(6, shared_out)?;
        batch.set_buffer(7, shared_gate_logit)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        let rows = self.quant.tuning().rows.moe_down.max(1) as usize;
        let num_sgs = (params.d as usize).div_ceil(rows);
        let grid_y =
            num_sgs
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "encode_moe_down_combine_4b",
                    reason: format!("grid_y overflow for d={}", params.d),
                })?;
        batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
    }

    /// Whether the fused MoE `down_combine + shared_down` kernel supports this shape and weight.
    #[must_use]
    pub const fn can_fuse_moe_shared_down(
        &self,
        params: MoeParams,
        shared_inter: u32,
        shared_bits: u32,
        shared_g: u32,
    ) -> bool {
        self.moe_down_shared_combine.is_some()
            && params.s > 0
            && params.s <= 4
            && shared_inter > 0
            && shared_inter.is_multiple_of(shared_g)
            && matches!(shared_bits, 8 | 6 | 4)
            && matches!(shared_g, 64 | 128)
    }

    /// Encodes fused 4-bit g64 MoE 8-expert `down_proj + weighted_sum + sigmoid(shared_gate) *
    /// (shared_act @ shared_down^T)` in ONE dispatch, eliminating the standalone `shared_down`
    /// launch and `[S, D]` `shared_out` DRAM round-trip.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the backend did not enable the fused kernel or
    /// the shape/bit-width is unsupported.
    pub fn moe_down_shared_combine(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_act: B::View<'_>,
        shared_down: QuantView<'_, B>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeDownSharedParams {
            base: MoeParams,
            shared_i: u32,
            shared_g: u32,
        }
        let Some(kernels) = &self.moe_down_shared_combine else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_down_shared_combine",
                reason: "fused MoE down+shared_down kernel not loaded on this backend".to_owned(),
            });
        };
        if !self.can_fuse_moe_shared_down(
            params,
            shared_down.in_dim,
            shared_down.bits,
            shared_down.group_size,
        ) {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_down_shared_combine",
                reason: format!(
                    "unsupported shape s={} shared_i={} bits={} g={}",
                    params.s, shared_down.in_dim, shared_down.bits, shared_down.group_size
                ),
            });
        }
        let slot = match shared_down.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "moe_down_shared_combine",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[slot])?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, down_w)?;
        batch.set_buffer(4, down_s)?;
        batch.set_buffer(5, down_b)?;
        batch.set_buffer(6, shared_act)?;
        batch.set_buffer(7, shared_down.w_q)?;
        batch.set_buffer(8, shared_down.scales)?;
        batch.set_buffer(9, shared_down.biases)?;
        batch.set_buffer(10, shared_gate_logit)?;
        batch.set_buffer(11, out)?;
        batch.set_bytes(
            12,
            &MoeDownSharedParams {
                base: params,
                shared_i: shared_down.in_dim,
                shared_g: shared_down.group_size,
            },
        )?;
        let rows = self.quant.tuning().rows.moe_down.max(1) as usize;
        let num_sgs = (params.d as usize).div_ceil(rows);
        let grid_y =
            num_sgs
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "moe_down_shared_combine",
                    reason: format!("grid_y overflow for d={}", params.d),
                })?;
        batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes Expert-Grouped Sorted 4-bit MoE Prefill (`S >= 8`, up to `S = 512`):
    /// 1. `moe_bucket_sort_native` -> groups all `S * top_k` token-expert pairs by expert (`< 5
    ///    us`)
    /// 2. `moe_grouped_gate_up_swiglu_4b` -> reads each expert's 4-bit `gate/up` ONCE per 16 tokens
    /// 3. `moe_grouped_down_4b` -> reads each expert's 4-bit `down` ONCE per 16 tokens
    /// 4. `moe_combine_shared_native` -> reduces `top_k` weighted outputs + `sigmoid(shared_gate) *
    ///    shared_out`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_grouped_prefill_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        self.moe_grouped_prefill_4b_inner(
            batch,
            x,
            top_idx,
            top_weights,
            gate_w,
            gate_s,
            gate_b,
            up_w,
            up_s,
            up_b,
            down_w,
            down_s,
            down_b,
            shared_out,
            shared_gate_logit,
            expert_offsets,
            sorted_slots,
            inter_buf,
            expert_out_buf,
            out,
            params,
            false,
        )
    }

    /// Like [`Self::moe_grouped_prefill_4b`], skipping `moe_bucket_sort` when `expert_offsets` and
    /// `sorted_slots` were already populated by [`Self::moe_topk8_bucket_sort`].
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_prefill_4b_presorted(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        self.moe_grouped_prefill_4b_inner(
            batch,
            x,
            top_idx,
            top_weights,
            gate_w,
            gate_s,
            gate_b,
            up_w,
            up_s,
            up_b,
            down_w,
            down_s,
            down_b,
            shared_out,
            shared_gate_logit,
            expert_offsets,
            sorted_slots,
            inter_buf,
            expert_out_buf,
            out,
            params,
            true,
        )
    }

    /// Encodes routed MoE experts only, leaving the shared expert branch independent so callers
    /// (such as external heterogeneous prefill accelerators, `clade:DES-566`) can overlap the
    /// shared branch on another compute unit before calling [`Self::moe_finish_shared`].
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_routed_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        self.moe_grouped_routed_4b_inner(
            batch,
            x,
            top_idx,
            top_weights,
            gate_w,
            gate_s,
            gate_b,
            up_w,
            up_s,
            up_b,
            down_w,
            down_s,
            down_b,
            expert_offsets,
            sorted_slots,
            inter_buf,
            expert_out_buf,
            params,
            false,
        )
    }

    /// Joins routed expert outputs with a completed shared expert branch (`clade:DES-566`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_finish_shared(
        &self,
        batch: &mut B::Batch,
        expert_out_buf: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        // 4. Vectorized `bfloat4` reduction across `top_k` slots + `sigmoid(shared_gate) *
        //    shared_out`.
        batch.set_kernel(&self.moe_combine_shared)?;
        batch.set_buffer(0, expert_out_buf)?;
        batch.set_buffer(1, shared_out)?;
        batch.set_buffer(2, shared_gate_logit)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (d4.min(256), 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_prefill_4b_inner(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
        presorted: bool,
    ) -> Result<()> {
        self.moe_grouped_routed_4b_inner(
            batch,
            x,
            top_idx,
            top_weights,
            gate_w,
            gate_s,
            gate_b,
            up_w,
            up_s,
            up_b,
            down_w,
            down_s,
            down_b,
            expert_offsets,
            sorted_slots,
            inter_buf,
            expert_out_buf,
            params,
            presorted,
        )?;
        self.moe_finish_shared(
            batch,
            expert_out_buf,
            shared_out,
            shared_gate_logit,
            out,
            params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_routed_4b_inner(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        params: MoeParams,
        presorted: bool,
    ) -> Result<()> {
        if !presorted {
            // 1. Counting sort `S * top_k` slots into 256 expert buckets on GPU.
            batch.set_kernel(&self.moe_bucket_sort)?;
            batch.set_buffer(0, top_idx)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_bytes(3, &params)?;
            batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
            batch.barrier()?;
        }

        let grid_z = if self.quant.tuning().grouped_moe_compact_experts {
            (params.e as usize).min((params.s as usize).saturating_mul(params.top_k as usize))
        } else {
            params.e as usize
        };

        if params.s <= self.quant.tuning().compact_moe_qmv_max_s
            && let Some((compact_gu, compact_dn)) = &self.moe_compact_qmv_4b
        {
            // 2. Zero-TG-memory compact active-expert fused `gate_proj + up_proj + SwiGLU` (NR=2).
            let gu_grid_y = (params.i as usize)
                .div_ceil(2)
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "moe_compact_qmv_gate_up_4b",
                    reason: format!("grid_y overflow for i={}", params.i),
                })?;
            batch.set_kernel(compact_gu)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_buffer(3, gate_w)?;
            batch.set_buffer(4, gate_s)?;
            batch.set_buffer(5, gate_b)?;
            batch.set_buffer(6, up_w)?;
            batch.set_buffer(7, up_s)?;
            batch.set_buffer(8, up_b)?;
            batch.set_buffer(9, inter_buf)?;
            batch.set_bytes(10, &params)?;
            batch.dispatch_threads((32, gu_grid_y, grid_z), (32, 4, 1))?;
            batch.barrier()?;

            // 3. Zero-TG-memory compact active-expert `down_proj` (NR=4, single weight load for
            //    K=512).
            let dn_grid_y = (params.d as usize)
                .div_ceil(4)
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "moe_compact_qmv_down_4b",
                    reason: format!("grid_y overflow for d={}", params.d),
                })?;
            batch.set_kernel(compact_dn)?;
            batch.set_buffer(0, inter_buf)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_buffer(3, top_weights)?;
            batch.set_buffer(4, down_w)?;
            batch.set_buffer(5, down_s)?;
            batch.set_buffer(6, down_b)?;
            batch.set_buffer(7, expert_out_buf)?;
            batch.set_bytes(8, &params)?;
            batch.dispatch_threads((32, dn_grid_y, grid_z), (32, 4, 1))?;
            batch.barrier()?;
        } else if self.p4.use_chained_moe
            && params.e <= 256
            && let (Some(zero_k), Some(chain_k), Some(sync_buf)) = (
                &self.p4.moe_chained_zero,
                &self.p4.moe_chained_nax,
                &self.p4.moe_chained_sync,
            )
        {
            // Opt-in Metal 4.1 deadlock-free chained NAX MoE (`TENSA_CHAINED_MOE=1`,
            // `clade:DES-476` P4): eliminates the chip-wide barrier between `gate_up` and `down`!
            batch.set_kernel(zero_k)?;
            batch.set_buffer(0, sync_buf.view())?;
            batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
            batch.barrier()?;

            let gu_tiles = (params.i as usize).div_ceil(64);
            let dn_tiles = (params.d as usize).div_ceil(64);
            batch.set_kernel(chain_k)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_buffer(3, top_weights)?;
            batch.set_buffer(4, gate_w)?;
            batch.set_buffer(5, gate_s)?;
            batch.set_buffer(6, gate_b)?;
            batch.set_buffer(7, up_w)?;
            batch.set_buffer(8, up_s)?;
            batch.set_buffer(9, up_b)?;
            batch.set_buffer(10, down_w)?;
            batch.set_buffer(11, down_s)?;
            batch.set_buffer(12, down_b)?;
            batch.set_buffer(13, inter_buf)?;
            batch.set_buffer(14, expert_out_buf)?;
            batch.set_buffer(15, sync_buf.view())?;
            batch.set_bytes(16, &params)?;
            batch.dispatch_threadgroups((gu_tiles.max(dn_tiles), 1, grid_z), (32, 4, 1))?;
            batch.barrier()?;
        } else {
            // Split hot experts across `grid.y` M-tiles for large prefill batches (`S >= 256`) on
            // backends whose grouped MoE kernels stride `tgid.y`/`num_tgs.y` (`clade:DES-566`).
            let m_splits = if self.quant.tuning().grouped_moe_m_tile_splits && params.s >= 256 {
                ((params.s as usize) / 128).clamp(1, 8)
            } else {
                1
            };

            // 2. Expert-grouped tiled fused `gate_proj + up_proj + SwiGLU` (`TM=32, BN=64, BK=64`).
            batch.set_kernel(&self.moe_grouped_gate_up_4b)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_buffer(3, gate_w)?;
            batch.set_buffer(4, gate_s)?;
            batch.set_buffer(5, gate_b)?;
            batch.set_buffer(6, up_w)?;
            batch.set_buffer(7, up_s)?;
            batch.set_buffer(8, up_b)?;
            batch.set_buffer(9, inter_buf)?;
            batch.set_bytes(10, &params)?;
            let gu_bn = self.quant.tuning().grouped_moe_gate_up_bn.max(1) as usize;
            batch.dispatch_threadgroups(
                ((params.i as usize).div_ceil(gu_bn), m_splits, grid_z),
                (32, 4, 1),
            )?;
            batch.barrier()?;

            // 3. Expert-grouped tiled `down_proj` (`TM=32, BN=64, BK=64`).
            batch.set_kernel(&self.moe_grouped_down_4b)?;
            batch.set_buffer(0, inter_buf)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_buffer(3, top_weights)?;
            batch.set_buffer(4, down_w)?;
            batch.set_buffer(5, down_s)?;
            batch.set_buffer(6, down_b)?;
            batch.set_buffer(7, expert_out_buf)?;
            batch.set_bytes(8, &params)?;
            let dn_bn = self.quant.tuning().grouped_moe_down_bn.max(1) as usize;
            batch.dispatch_threadgroups(
                ((params.d as usize).div_ceil(dn_bn), m_splits, grid_z),
                (32, 4, 1),
            )?;
            batch.barrier()?;
        }

        Ok(())
    }

    /// Encodes Stage 1 of QSA: Q/K RMSNorm + partial NeoX RoPE + direct KV-cache append.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_qk_rope_kv(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        let qk_grid_y = (params.hk as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(params.hq as usize))
            .and_then(|v| v.div_ceil(4).checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_qk_rope_kv",
                reason: format!("qk grid_y overflow: hq={}, hk={}", params.hq, params.hk),
            })?;
        batch.set_kernel(&self.qsa_qk_rope_kv)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, q_buf)?;
        batch.set_buffer(4, k_cache)?;
        batch.set_buffer(5, v_cache)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threads((32, qk_grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes paged QSA Q/K RMSNorm + partial NeoX RoPE + indirect hot-pool KV write.
    ///
    /// Decouples logical RoPE position (`params.offset + s`) from physical destination slot
    /// (`dst_slots[s]`, stride `params.max_ctx = hot_tokens`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_qk_rope_kv_paged(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        dst_slots: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        let qk_grid_y = (params.hk as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(params.hq as usize))
            .and_then(|v| v.div_ceil(4).checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_qk_rope_kv_paged",
                reason: format!("qk grid_y overflow: hq={}, hk={}", params.hq, params.hk),
            })?;
        batch.set_kernel(&self.qsa_qk_rope_kv_paged)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, q_buf)?;
        batch.set_buffer(4, k_cache)?;
        batch.set_buffer(5, v_cache)?;
        batch.set_buffer(6, dst_slots)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threads((32, qk_grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes Group-32 affine Q4 paged Q/K RMSNorm + partial NeoX RoPE + indirect 40 KiB
    /// physical page write (`clade:DES-458`, Phase 2).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_qk_rope_kv_q4_paged(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        kv_pool_q4: B::View<'_>,
        dst_slots: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        if params.d != 256 {
            return Err(BackendError::InvalidArgs {
                kernel: "encode_qsa_qk_rope_kv_q4_paged",
                reason: format!("Q4 paged QSA requires head_dim=256, got {}", params.d),
            });
        }
        let qk_grid_y = (params.hk as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(params.hq as usize))
            .and_then(|v| v.div_ceil(4).checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_qk_rope_kv_q4_paged",
                reason: format!("qk grid_y overflow: hq={}, hk={}", params.hq, params.hk),
            })?;
        batch.set_kernel(&self.qsa_qk_rope_kv_q4_paged)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, q_buf)?;
        batch.set_buffer(4, kv_pool_q4)?;
        batch.set_buffer(5, dst_slots)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threads((32, qk_grid_y, params.s as usize), (32, 4, 1))
    }

    /// Remaps `tok_indices[0..params.n_elems]` in-place from logical token IDs to physical
    /// hot-pool slots using `logical_to_phys_page`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_remap_tok_indices(
        &self,
        batch: &mut B::Batch,
        tok_indices: B::View<'_>,
        logical_to_phys_page: B::View<'_>,
        params: QsaRemapParams,
    ) -> Result<()> {
        if params.n_elems == 0 {
            return Ok(());
        }
        batch.set_kernel(&self.qsa_remap_tok_indices)?;
        batch.set_buffer(0, tok_indices)?;
        batch.set_buffer(1, logical_to_phys_page)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threadgroups(((params.n_elems as usize).div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Fills `tok_indices[0..params.s * params.sel_k]` on GPU with causal physical hot-pool slot
    /// indices using `logical_to_phys_page` (used by paged QSA in dense mode `new_offset <= 2048`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_fill_dense_paged_indices(
        &self,
        batch: &mut B::Batch,
        tok_indices: B::View<'_>,
        logical_to_phys_page: B::View<'_>,
        params: crate::params::QsaDenseIdxParams,
    ) -> Result<()> {
        let total = (params.s as usize)
            .checked_mul(params.sel_k as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_fill_dense_paged_indices",
                reason: format!("total overflow: s={}, sel_k={}", params.s, params.sel_k),
            })?;
        if total == 0 {
            return Ok(());
        }
        batch.set_kernel(&self.qsa_fill_dense_paged_indices)?;
        batch.set_buffer(0, tok_indices)?;
        batch.set_buffer(1, logical_to_phys_page)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes Stage 2 of dense QSA: causal GQA dense SDPA + fused output `mul_sigmoid` gate.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_dense_sdpa_gated_only(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        let is_gqa8 =
            params.s >= 8 && params.hk.checked_mul(8) == Some(params.hq) && params.d == 256;
        if self.p4.use_qsa_nax
            && is_gqa8
            && params.offset.saturating_add(params.s) >= 64
            && let Some(nax_k) = &self.p4.qsa_dense_prefill_nax
        {
            batch.set_kernel(nax_k)?;
            batch.set_buffer(0, q_buf)?;
            batch.set_buffer(1, k_cache)?;
            batch.set_buffer(2, v_cache)?;
            batch.set_buffer(3, proj_all)?;
            batch.set_buffer(4, gated_out)?;
            batch.set_bytes(5, &params)?;
            return batch.dispatch_threadgroups(
                (1, params.hk as usize, (params.s as usize).div_ceil(4)),
                (256, 1, 1),
            );
        }
        if !is_gqa8 {
            let eff_len = params.offset.saturating_add(params.s);
            let min_len = self.p4.qsa_splitkv_min_len;
            if min_len > 0
                && params.s <= 4
                && params.hq <= P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_HQ as u32
                && params.d <= 256
                && eff_len >= min_len
                && self.has_qsa_splitkv()
            {
                let splits = if eff_len >= 4096 { 8 } else { 4 };
                return self.qsa_dense_sdpa_splitkv_explicit(
                    batch, q_buf, k_cache, v_cache, proj_all, gated_out, params, splits,
                );
            }
        }
        if is_gqa8 {
            batch.set_kernel(&self.qsa_dense_sdpa_prefill_gqa8)?;
        } else {
            batch.set_kernel(&self.qsa_dense_sdpa_gated)?;
        }
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, gated_out)?;
        batch.set_bytes(5, &params)?;
        let grid_y = if is_gqa8 {
            params.hk as usize
        } else {
            params.hq as usize
        };
        batch.dispatch_threadgroups((1, grid_y, params.s as usize), (256, 1, 1))
    }

    /// Returns `true` when V5-P5 2-Pass Split-KV FlashDecoding QSA decode kernels are available.
    #[must_use]
    pub const fn has_qsa_splitkv(&self) -> bool {
        self.p4.qsa_dense_splitkv_s1.is_some()
            && self.p4.qsa_indexed_splitkv_s1.is_some()
            && self.p4.qsa_splitkv_reduce.is_some()
            && self.p4.qsa_splitkv_buf.is_some()
    }

    /// Directly invokes single-pass dense QSA decode (`qsa_dense_sdpa_gated_native`) for A/B
    /// parity and microbenchmark comparison against 2-Pass Split-KV FlashDecoding.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_dense_sdpa_decode_baseline(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        batch.set_kernel(&self.qsa_dense_sdpa_gated)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, gated_out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, params.hq as usize, params.s as usize), (256, 1, 1))
    }

    /// Explicitly invokes V5-P5 2-Pass Split-KV FlashDecoding dense QSA decode with `num_splits`
    /// (`2..=8`, `clade:DES-478` V5-P5).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if Split-KV kernels are unavailable or shape exceeds
    /// the pre-allocated partial buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_dense_sdpa_splitkv_explicit(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
        num_splits: u32,
    ) -> Result<()> {
        let (Some(k_s1), Some(k_red), Some(buf)) = (
            &self.p4.qsa_dense_splitkv_s1,
            &self.p4.qsa_splitkv_reduce,
            &self.p4.qsa_splitkv_buf,
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_dense_sdpa_splitkv",
                reason: "Split-KV QSA kernels unavailable on this backend".to_owned(),
            });
        };
        let nsp = num_splits.clamp(2, P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_SPLITS as u32);
        if (params.s as usize) > P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_S
            || (params.hq as usize) > P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_HQ
            || params.d > 256
        {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_dense_sdpa_splitkv",
                reason: format!(
                    "shape s={} hq={} d={} exceeds Split-KV scratch bounds",
                    params.s, params.hq, params.d
                ),
            });
        }
        let sp = QsaSplitKvParams {
            base: params,
            sel_k: 0,
            num_splits: nsp,
            split_stride: P4AdvancedKernels::<B>::QSA_SPLITKV_STRIDE as u32,
        };
        batch.set_kernel(k_s1)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, buf.view())?;
        batch.set_bytes(4, &sp)?;
        batch.dispatch_threadgroups(
            (nsp as usize, params.hq as usize, params.s as usize),
            (256, 1, 1),
        )?;
        batch.barrier()?;
        batch.set_kernel(k_red)?;
        batch.set_buffer(0, buf.view())?;
        batch.set_buffer(1, proj_all)?;
        batch.set_buffer(2, gated_out)?;
        batch.set_bytes(3, &sp)?;
        batch.dispatch_threadgroups((1, params.hq as usize, params.s as usize), (256, 1, 1))
    }

    /// Directly invokes baseline (non-NAX) dense QSA prefill for A/B parity tests.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_dense_sdpa_prefill_baseline(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        batch.set_kernel(&self.qsa_dense_sdpa_prefill_gqa8)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, gated_out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, params.hk as usize, params.s as usize), (256, 1, 1))
    }

    /// Returns `true` when Metal 4.1 NAX FlashAttention QSA prefill kernels are loaded.
    #[must_use]
    pub const fn has_qsa_prefill_nax(&self) -> bool {
        self.p4.qsa_dense_prefill_nax.is_some() && self.p4.qsa_indexed_prefill_nax.is_some()
    }

    /// Encodes zero-copy QSA Q/K RMSNorm + partial NeoX RoPE + direct KV-cache append, followed by
    /// causal GQA dense SDPA + fused output `mul_sigmoid` gate (only 2 launches total!).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_dense_gated(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        self.qsa_qk_rope_kv(batch, proj_all, q_w, k_w, q_buf, k_cache, v_cache, params)?;
        batch.barrier()?;
        self.qsa_dense_sdpa_gated_only(batch, q_buf, k_cache, v_cache, proj_all, gated_out, params)
    }

    /// Encodes fused PLE n-gram hash + 16-head quantized embedding lookup + rolling tail update.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn ple_hash_lookup(
        &self,
        batch: &mut B::Batch,
        prev_tail: B::View<'_>,
        token_ids: B::View<'_>,
        mults: B::View<'_>,
        head_sizes: B::View<'_>,
        head_row_offs: B::View<'_>,
        table_w: B::View<'_>,
        table_s: B::View<'_>,
        table_b: B::View<'_>,
        emb_out: B::View<'_>,
        new_tail: B::View<'_>,
        params: PleHashParams,
    ) -> Result<()> {
        batch.set_kernel(&self.ple_hash_lookup)?;
        batch.set_buffer(0, prev_tail)?;
        batch.set_buffer(1, token_ids)?;
        batch.set_buffer(2, mults)?;
        batch.set_buffer(3, head_sizes)?;
        batch.set_buffer(4, head_row_offs)?;
        batch.set_buffer(5, table_w)?;
        batch.set_buffer(6, table_s)?;
        batch.set_buffer(7, table_b)?;
        batch.set_buffer(8, emb_out)?;
        batch.set_buffer(9, new_tail)?;
        batch.set_bytes(10, &params)?;
        let tg_x = (params.head_dim as usize).min(128);
        batch.dispatch_threads(
            (
                params.head_dim as usize,
                params.num_heads as usize,
                params.s as usize,
            ),
            (tg_x, 1, 1),
        )
    }

    /// Encodes Stage 1 of PLE: token-independent gate + RMSNorm producing `gated_buf` and
    /// `conv_in_buf` across all `params.s` rows in one batched dispatch.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn ple_gate_norm(
        &self,
        batch: &mut B::Batch,
        key_raw: B::View<'_>,
        val_raw: B::View<'_>,
        hidden_inout: B::View<'_>,
        w_key: B::View<'_>,
        w_query: B::View<'_>,
        w_conv: B::View<'_>,
        gated_buf: B::View<'_>,
        conv_in_buf: B::View<'_>,
        params: PleGateParams,
    ) -> Result<()> {
        params
            .hc
            .checked_mul(params.d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_ple_gate_norm",
                reason: format!("dim overflow: hc={}, d={}", params.hc, params.d),
            })?;
        batch.set_kernel(&self.ple_gate_norm)?;
        batch.set_buffer(0, key_raw)?;
        batch.set_buffer(1, val_raw)?;
        batch.set_buffer(2, hidden_inout)?;
        batch.set_buffer(3, w_key)?;
        batch.set_buffer(4, w_query)?;
        batch.set_buffer(5, w_conv)?;
        batch.set_buffer(6, gated_buf)?;
        batch.set_buffer(7, conv_in_buf)?;
        batch.set_bytes(8, &params)?;
        batch.dispatch_threads(
            (32, params.hc as usize, params.s as usize),
            (32, params.hc as usize, 1),
        )
    }

    /// Encodes Stage 2 of PLE: dilated causal short-conv1d + residual add straight into
    /// `hidden_inout`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_short_conv_add(
        &self,
        batch: &mut B::Batch,
        conv_in_buf: B::View<'_>,
        gated_buf: B::View<'_>,
        prev_conv_state: B::View<'_>,
        conv_w: B::View<'_>,
        new_conv_state: B::View<'_>,
        hidden_inout: B::View<'_>,
        params: PleGateParams,
    ) -> Result<()> {
        let dim = params
            .hc
            .checked_mul(params.d)
            .map(|v| v as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_ple_short_conv_add",
                reason: format!("dim overflow: hc={}, d={}", params.hc, params.d),
            })?;
        batch.set_kernel(&self.ple_short_conv_add)?;
        batch.set_buffer(0, conv_in_buf)?;
        batch.set_buffer(1, gated_buf)?;
        batch.set_buffer(2, prev_conv_state)?;
        batch.set_buffer(3, conv_w)?;
        batch.set_buffer(4, new_conv_state)?;
        batch.set_buffer(5, hidden_inout)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threads((dim, params.s as usize, 1), (dim.min(256), 1, 1))
    }

    /// Encodes PLE gate/norm + dilated short-conv1d + residual add straight into `hidden_inout`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn ple_gate_and_conv(
        &self,
        batch: &mut B::Batch,
        key_raw: B::View<'_>,
        val_raw: B::View<'_>,
        hidden_inout: B::View<'_>,
        w_key: B::View<'_>,
        w_query: B::View<'_>,
        w_conv: B::View<'_>,
        conv_w: B::View<'_>,
        prev_conv_state: B::View<'_>,
        new_conv_state: B::View<'_>,
        gated_buf: B::View<'_>,
        conv_in_buf: B::View<'_>,
        params: PleGateParams,
    ) -> Result<()> {
        params
            .hc
            .checked_mul(params.d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_ple_gate_and_conv",
                reason: format!("dim overflow: hc={}, d={}", params.hc, params.d),
            })?;
        self.ple_gate_norm(
            batch,
            key_raw,
            val_raw,
            hidden_inout,
            w_key,
            w_query,
            w_conv,
            gated_buf,
            conv_in_buf,
            params,
        )?;
        batch.barrier()?;
        self.ple_short_conv_add(
            batch,
            conv_in_buf,
            gated_buf,
            prev_conv_state,
            conv_w,
            new_conv_state,
            hidden_inout,
            params,
        )
    }

    /// Encodes vectorized single-pass GPU argmax over BF16 `logits[S, V] -> out_ids[S]` (`u32`),
    /// optionally remapping compact vocabulary indices to original token IDs via `vocab_map`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn argmax_bf16(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        out_ids: B::View<'_>,
        s: u32,
        vocab: u32,
    ) -> Result<()> {
        self.argmax_bf16_mapped(batch, logits, out_ids, None, s, vocab)
    }

    /// Returns `true` when fused `lm_head + Stage-1 Tile-Argmax` is available for affine `w`
    /// (`S == 1`, `bits in {4, 6, 8}`, `vocab >= 4096`; `S >= 2` keeps hardware NAX / specialized
    /// small-M `qmm`).
    #[must_use]
    pub const fn can_fuse_lm_head_argmax(&self, s: u32, bits: u32, vocab: u32) -> bool {
        s == 1
            && self.lm_head_argmax_qmv.is_some()
            && self.argmax_bf16_two_stage.is_some()
            && self.argmax_partial_vals.is_some()
            && self.argmax_partial_idxs.is_some()
            && matches!(bits, 8 | 6 | 4)
            && vocab >= 4096
    }

    /// Returns `true` when fused `lm_head + Stage-1 Tile-Argmax` is both supported and preferred
    /// by this device's [`LaunchTuning::fuse_lm_head_argmax`] heuristic.
    #[must_use]
    pub const fn prefer_fused_lm_head_argmax(&self, s: u32, bits: u32, vocab: u32) -> bool {
        self.quant.tuning().fuse_lm_head_argmax && self.can_fuse_lm_head_argmax(s, bits, vocab)
    }

    /// Encodes fused affine `lm_head + Stage-1 Tile-Argmax` -> explicit `batch.barrier()` ->
    /// `gpu_argmax_bf16_stage2_native`, eliminating the `[S, V]` BF16 logits DRAM round-trip
    /// (`clade:DES-476` P2, portable M1–M5+, zero cross-TG atomics).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the fused kernel is unavailable or unsupported.
    pub fn lm_head_argmax_affine(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        out_ids: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantParams {
            m: u32,
            n: u32,
            k: u32,
            g: u32,
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ArgmaxParams {
            s: u32,
            v: u32,
            use_vocab_map: u32,
        }
        let Some((_, stage2)) = &self.argmax_bf16_two_stage else {
            return Err(BackendError::InvalidArgs {
                kernel: "lm_head_argmax_affine",
                reason: "2-stage argmax stage2 kernel unavailable".to_owned(),
            });
        };
        let (Some(pvals), Some(pidxs)) = (&self.argmax_partial_vals, &self.argmax_partial_idxs)
        else {
            return Err(BackendError::InvalidArgs {
                kernel: "lm_head_argmax_affine",
                reason: "argmax partial scratch buffers unavailable".to_owned(),
            });
        };
        let slot = match w.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "lm_head_argmax_affine",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        let stage1 = if s == 1 {
            self.lm_head_argmax_qmv.as_ref().map(|ks| &ks[slot])
        } else {
            None
        };
        let Some(stage1) = stage1 else {
            return Err(BackendError::InvalidArgs {
                kernel: "lm_head_argmax_affine",
                reason: format!("fused lm_head argmax unavailable for s={s}"),
            });
        };
        let qp = QuantParams {
            m: s,
            n: w.out_dim,
            k: w.in_dim,
            g: w.group_size,
        };
        batch.set_kernel(stage1)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, pvals.view())?;
        batch.set_buffer(5, pidxs.view())?;
        batch.set_bytes(6, &qp)?;
        batch.dispatch_threadgroups((LM_HEAD_ARGMAX_TILES as usize, 1, 1), (32, 4, 1))?;
        batch.barrier()?;

        let use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        let ap = ArgmaxParams {
            s,
            v: w.out_dim,
            use_vocab_map,
        };
        batch.set_kernel(stage2)?;
        batch.set_buffer(0, pvals.view())?;
        batch.set_buffer(1, pidxs.view())?;
        batch.set_buffer(2, out_ids)?;
        batch.set_buffer(3, map_view)?;
        batch.set_bytes(4, &ap)?;
        batch.set_bytes(5, &LM_HEAD_ARGMAX_TILES)?;
        batch.dispatch_threadgroups((s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes GPU argmax with optional compact-to-original vocabulary index remapping
    /// (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn argmax_bf16_mapped(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        out_ids: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
        vocab: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ArgmaxParams {
            s: u32,
            v: u32,
            use_vocab_map: u32,
        }
        let use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        if let (Some((stage1, stage2)), Some(pvals), Some(pidxs)) = (
            &self.argmax_bf16_two_stage,
            &self.argmax_partial_vals,
            &self.argmax_partial_idxs,
        ) && s > 0
            && s <= FUSED_ATOMIC_MAX_S
            && vocab >= 4096
        {
            let params = ArgmaxParams {
                s,
                v: vocab,
                use_vocab_map,
            };
            batch.set_kernel(stage1)?;
            batch.set_buffer(0, logits)?;
            batch.set_buffer(1, pvals.view())?;
            batch.set_buffer(2, pidxs.view())?;
            batch.set_bytes(3, &params)?;
            batch.dispatch_threadgroups(
                (ARGMAX_MULTIBLOCK_BLOCKS as usize, s as usize, 1),
                (256, 1, 1),
            )?;
            batch.barrier()?;

            batch.set_kernel(stage2)?;
            batch.set_buffer(0, pvals.view())?;
            batch.set_buffer(1, pidxs.view())?;
            batch.set_buffer(2, out_ids)?;
            batch.set_buffer(3, map_view)?;
            batch.set_bytes(4, &params)?;
            batch.set_bytes(5, &ARGMAX_MULTIBLOCK_BLOCKS)?;
            return batch.dispatch_threadgroups((s as usize, 1, 1), (256, 1, 1));
        }
        if let (Some(kernel), Some(pvals), Some(pidxs), Some(done)) = (
            &self.argmax_bf16_multiblock,
            &self.argmax_partial_vals,
            &self.argmax_partial_idxs,
            &self.argmax_done,
        ) && s > 0
            && s <= FUSED_ATOMIC_MAX_S
            && vocab >= 4096
        {
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, logits)?;
            batch.set_buffer(1, out_ids)?;
            batch.set_buffer(2, map_view)?;
            batch.set_buffer(3, pvals.view())?;
            batch.set_buffer(4, pidxs.view())?;
            batch.set_buffer(5, done.view())?;
            batch.set_bytes(
                6,
                &ArgmaxParams {
                    s,
                    v: vocab,
                    use_vocab_map,
                },
            )?;
            return batch.dispatch_threadgroups(
                (ARGMAX_MULTIBLOCK_BLOCKS as usize, s as usize, 1),
                (256, 1, 1),
            );
        }
        batch.set_kernel(&self.argmax_bf16)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, out_ids)?;
        batch.set_buffer(2, map_view)?;
        batch.set_bytes(
            3,
            &ArgmaxParams {
                s,
                v: vocab,
                use_vocab_map,
            },
        )?;
        batch.dispatch_threadgroups((s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes stateless single-threadgroup-per-row GPU argmax (no shared atomic scratch), safe to
    /// dispatch concurrently across multiple disjoint rows in the same command list during
    /// heterogeneous batched sampling.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn argmax_bf16_single_block_mapped(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        out_ids: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
        vocab: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ArgmaxParams {
            s: u32,
            v: u32,
            use_vocab_map: u32,
        }
        let use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.argmax_bf16)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, out_ids)?;
        batch.set_buffer(2, map_view)?;
        batch.set_bytes(
            3,
            &ArgmaxParams {
                s,
                v: vocab,
                use_vocab_map,
            },
        )?;
        batch.dispatch_threadgroups((s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes full-vector BF16 RMSNorm `[S, D]` (used by MTP `pre_fc_norm_embedding` &
    /// `pre_fc_norm_hidden`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn rms_norm_full(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FullRmsParams {
            s: u32,
            d: u32,
            eps: f32,
        }
        batch.set_kernel(&self.rms_norm_full)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &FullRmsParams { s, d, eps })?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes MTP broadcast fusion `out[s, c, d] = proj_emb[s, d] + proj_hid[s, c, d]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn mtp_add_broadcast(
        &self,
        batch: &mut B::Batch,
        proj_emb: B::View<'_>,
        proj_hid: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MtpAddParams {
            s: u32,
            hc: u32,
            d: u32,
        }
        batch.set_kernel(&self.mtp_add_broadcast)?;
        batch.set_buffer(0, proj_emb)?;
        batch.set_buffer(1, proj_hid)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &MtpAddParams { s, hc, d })?;
        let d4 = (d / 4) as usize;
        batch.dispatch_threads((d4, hc as usize, s as usize), (d4.min(256), 1, 1))
    }

    /// Encodes GPU-side token ID slot copy `dst[dst_idx] = src[src_idx]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn mtp_pack_token(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        src_idx: u32,
        dst_idx: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PackTokParams {
            src_idx: u32,
            dst_idx: u32,
        }
        batch.set_kernel(&self.mtp_pack_token)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &PackTokParams { src_idx, dst_idx })?;
        batch.dispatch_threads((1, 1, 1), (1, 1, 1))
    }

    /// Encodes fast vectorized BF16 slice copy (`count_elems` must be a multiple of 4).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn copy_bf16_slice(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        src_elem_off: u32,
        dst_elem_off: u32,
        count_elems: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct CopySliceParams {
            src_b4_off: u32,
            dst_b4_off: u32,
            count_b4: u32,
        }
        let count_b4 = count_elems / 4;
        batch.set_kernel(&self.mtp_copy_bf16_slice)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(
            2,
            &CopySliceParams {
                src_b4_off: src_elem_off / 4,
                dst_b4_off: dst_elem_off / 4,
                count_b4,
            },
        )?;
        let n = count_b4 as usize;
        batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Gathers `num_slots` per-slot BF16 rows of `row_elems` (multiple of 4) from indirect
    /// `slots[s].ptr` pointers into contiguous `dst[num_slots, row_elems]` in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors or missing batched-slot kernels.
    pub fn mtp_gather_bf16_rows_batched(
        &self,
        batch: &mut B::Batch,
        slots: B::View<'_>,
        dst: B::View<'_>,
        num_slots: u32,
        row_elems: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct BatchedRowCopyParams {
            num_slots: u32,
            row_b4: u32,
        }
        let Some(ref bs) = self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "mtp_gather_bf16_rows_batched_native",
                reason: "batched slot kernels unavailable on this backend".to_owned(),
            });
        };
        let row_b4 = row_elems / 4;
        batch.set_kernel(&bs.mtp_gather_rows)?;
        batch.set_buffer(0, slots)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &BatchedRowCopyParams { num_slots, row_b4 })?;
        let rx = row_b4 as usize;
        batch.dispatch_threads((rx, num_slots as usize, 1), (rx.min(256), 1, 1))
    }

    /// Scatters `num_slots` selected rows `src[slots[s].row_idx, row_elems]` into each slot's
    /// `slots[s].ptr` buffer in ONE launch with zero variable scalar arguments (100% graph-stable).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors or missing batched-slot kernels.
    pub fn mtp_scatter_bf16_rows_batched(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        slots: B::View<'_>,
        num_slots: u32,
        row_elems: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct BatchedRowCopyParams {
            num_slots: u32,
            row_b4: u32,
        }
        let Some(ref bs) = self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "mtp_scatter_bf16_rows_batched_native",
                reason: "batched slot kernels unavailable on this backend".to_owned(),
            });
        };
        let row_b4 = row_elems / 4;
        batch.set_kernel(&bs.mtp_scatter_rows)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, slots)?;
        batch.set_bytes(2, &BatchedRowCopyParams { num_slots, row_b4 })?;
        let rx = row_b4 as usize;
        batch.dispatch_threads((rx, num_slots as usize, 1), (rx.min(256), 1, 1))
    }

    /// Encodes standalone Gated DeltaNet recurrence replay (`state_in -> state_out`) over
    /// `params.s` accepted tokens during partial speculative rollback.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn gdn_step_only(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        if self.p4.use_gdn_wy
            && self.gdn_step_wy_blk16(
                batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, params,
            )?
        {
            return Ok(());
        }
        batch.set_kernel(&self.gdn_step)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_buffer(7, state_out)?;
        batch.set_bytes(8, &params)?;
        let dv_groups = (params.d as usize).div_ceil(4);
        batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))
    }

    /// Directly invokes the opt-in Metal 4.1 NAX 16-row WY block-matrix GDN prefill kernel
    /// (`clade:DES-476` P4), returning `Ok(true)` if dispatched or `Ok(false)` when unsupported for
    /// the shape/tier.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_wy_blk16(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<bool> {
        let n_blks = (params.s as usize).div_ceil(16);
        if params.s >= 32
            && params.d == 128
            && (params.hv as usize) <= P4AdvancedKernels::<B>::GDN_WY_MAX_HV
            && n_blks <= P4AdvancedKernels::<B>::GDN_WY_MAX_BLKS
            && let (Some(solve_k), Some(scan_k), Some(sol_buf)) = (
                &self.p4.gdn_wy_solve,
                &self.p4.gdn_wy_scan,
                &self.p4.gdn_wy_sol_buf,
            )
        {
            batch.set_kernel(solve_k)?;
            batch.set_buffer(0, q_buf)?;
            batch.set_buffer(1, k_buf)?;
            batch.set_buffer(2, g_buf)?;
            batch.set_buffer(3, beta_buf)?;
            batch.set_buffer(4, sol_buf.view())?;
            batch.set_bytes(5, &params)?;
            batch.dispatch_threadgroups((params.hk as usize, n_blks, 1), (128, 1, 1))?;
            batch.barrier()?;

            batch.set_kernel(scan_k)?;
            batch.set_buffer(0, q_buf)?;
            batch.set_buffer(1, k_buf)?;
            batch.set_buffer(2, v_buf)?;
            batch.set_buffer(3, sol_buf.view())?;
            batch.set_buffer(4, state_in)?;
            batch.set_buffer(5, y_buf)?;
            batch.set_buffer(6, state_out)?;
            batch.set_bytes(7, &params)?;
            batch.dispatch_threadgroups((4, params.hv as usize, 1), (128, 1, 1))?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Directly invokes baseline (non-pipelined) FP32/INT8 GDN step for A/B parity tests.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_baseline_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let kern = if state_mode == 2 {
            &self.gdn_step_int8
        } else {
            &self.gdn_step
        };
        batch.set_kernel(kern)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_buffer(7, state_out)?;
        batch.set_bytes(8, &params)?;
        let dv_groups = (params.d as usize).div_ceil(4);
        batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))
    }

    /// Returns `true` when 16-row WY block-matrix GDN prefill kernels are loaded.
    #[must_use]
    pub const fn has_gdn_wy_blk16(&self) -> bool {
        self.p4.gdn_wy_solve.is_some() && self.p4.gdn_wy_scan.is_some()
    }

    /// Returns `true` when opt-in Metal 4.1 deadlock-free chained NAX MoE is loaded.
    #[must_use]
    pub const fn has_chained_moe_nax(&self) -> bool {
        self.p4.moe_chained_nax.is_some()
    }

    /// Returns `true` when 2-stage chunked exact radix QSA Top-K is loaded.
    #[must_use]
    pub const fn has_qsa_topk_chunked(&self) -> bool {
        self.p4.qsa_topk_chunk_s1.is_some() && self.p4.qsa_topk_chunk_s2.is_some()
    }

    /// Directly invokes Metal 4.1 deadlock-free chained NAX grouped MoE (`gate+up+SwiGLU` ->
    /// coherent handoff -> `down_proj * top_weights`) for parity/stress tests (`clade:DES-476` P4).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if chained NAX MoE is unavailable (e.g. Metal 3).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_chained_grouped_nax_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let (Some(zero_k), Some(chain_k), Some(sync_buf)) = (
            &self.p4.moe_chained_zero,
            &self.p4.moe_chained_nax,
            &self.p4.moe_chained_sync,
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_chained_grouped_nax_4b",
                reason: "Metal 4.1 chained NAX MoE unavailable on this backend/tier".to_owned(),
            });
        };
        let grid_z =
            (params.e as usize).min((params.s as usize).saturating_mul(params.top_k as usize));
        batch.set_kernel(zero_k)?;
        batch.set_buffer(0, sync_buf.view())?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
        batch.barrier()?;

        let gu_tiles = (params.i as usize).div_ceil(64);
        let dn_tiles = (params.d as usize).div_ceil(64);
        batch.set_kernel(chain_k)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, expert_offsets)?;
        batch.set_buffer(2, sorted_slots)?;
        batch.set_buffer(3, top_weights)?;
        batch.set_buffer(4, gate_w)?;
        batch.set_buffer(5, gate_s)?;
        batch.set_buffer(6, gate_b)?;
        batch.set_buffer(7, up_w)?;
        batch.set_buffer(8, up_s)?;
        batch.set_buffer(9, up_b)?;
        batch.set_buffer(10, down_w)?;
        batch.set_buffer(11, down_s)?;
        batch.set_buffer(12, down_b)?;
        batch.set_buffer(13, inter_buf)?;
        batch.set_buffer(14, expert_out_buf)?;
        batch.set_buffer(15, sync_buf.view())?;
        batch.set_bytes(16, &params)?;
        batch.dispatch_threadgroups((gu_tiles.max(dn_tiles), 1, grid_z), (32, 4, 1))
    }

    /// Whether the FP16-storage / FP32-compute DeltaNet kernels are available on this backend.
    #[must_use]
    pub const fn has_gdn_fp16_state(&self) -> bool {
        self.gdn_step_fp16.is_some()
    }

    /// Whether the Per-Row INT8-storage / FP32-compute DeltaNet kernels are available (`RFC-129`
    /// M0).
    #[must_use]
    pub const fn has_gdn_int8_state(&self) -> bool {
        true
    }

    /// Whether the single-launch mega-fused batched GDN kernel (`conv1d + SiLU + Q/K norm +
    /// conv_state + g/beta + DeltaNet recurrence + gated RMSNorm`) is available on this backend.
    #[must_use]
    pub fn has_gdn_fused_step_batched(&self) -> bool {
        self.batched_slots
            .as_ref()
            .is_some_and(|bs| bs.gdn_fused_step.is_some())
    }

    /// Whether the K=2 batched MTP verify3 DeltaNet kernel is available on this backend.
    #[must_use]
    pub fn has_gdn_verify3_batched(&self) -> bool {
        self.batched_slots
            .as_ref()
            .is_some_and(|bs| bs.gdn_step_norm_gated_verify3.is_some())
    }

    /// Encodes FP16-storage / FP32-compute packed DeltaNet recurrence (prefill & solo decode).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_only_fp16(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        let Some(k) = &self.gdn_step_fp16 else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_only_fp16",
                reason: "FP16 GDN state kernel unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_buffer(7, state_out)?;
        batch.set_bytes(8, &params)?;
        let dv_groups = (params.d as usize).div_ceil(4);
        batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))
    }

    /// Encodes Per-Row INT8-storage / FP32-compute packed DeltaNet recurrence (prefill & solo
    /// decode, `clade:RFC-129` M0).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_only_int8(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        batch.set_kernel(&self.gdn_step_int8)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_buffer(7, state_out)?;
        batch.set_bytes(8, &params)?;
        let dv_groups = (params.d as usize).div_ceil(4);
        batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))
    }

    /// Encodes packed DeltaNet recurrence dispatched by storage mode (`0=FP32`, `1=FP16`,
    /// `2=INT8`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_only_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        match state_mode {
            1 => self.gdn_step_only_fp16(
                batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, params,
            ),
            2 => self.gdn_step_only_int8(
                batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, params,
            ),
            _ => self.gdn_step_only(
                batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, params,
            ),
        }
    }

    /// Encodes fused solo/MTP (`S = 1..=4`, `D == 128`) DeltaNet recurrence + gated RMSNorm in
    /// one dispatch (`state_mode`: `0=FP32`, `2=INT8`), eliminating 30 full-chip barriers and
    /// `gdn_y` DRAM round-trips per decode step. Returns `Ok(false)` when unsupported for the
    /// shape, storage mode, or backend so callers fall back to `gdn_step_only_typed + barrier +
    /// gdn_norm_gated`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_norm_gated_solo_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        state_out: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        gated_out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<bool> {
        if params.s == 0
            || params.s > 4
            || params.d != 128
            || params.hv == 0
            || params.hk == 0
            || !params.hv.is_multiple_of(params.hk)
        {
            return Ok(false);
        }
        let kern = match state_mode {
            0 => self.gdn_step_norm_gated_solo.as_ref(),
            2 => self.gdn_step_norm_gated_solo_int8.as_ref(),
            _ => None,
        };
        let Some(k) = kern else {
            return Ok(false);
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, state_out)?;
        batch.set_buffer(7, proj_all)?;
        batch.set_buffer(8, norm_w)?;
        batch.set_buffer(9, gated_out)?;
        batch.set_bytes(10, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, 1), (32, 16, 1))?;
        Ok(true)
    }

    /// Encodes DeltaNet recurrence + gated RMSNorm for any `state_mode` (`0=FP32`, `1=FP16`,
    /// `2=INT8`), dispatching the single-kernel fused solo/MTP path when supported and falling
    /// back to `gdn_step_only_typed + barrier + gdn_norm_gated` otherwise.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_and_norm_gated_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        gated_out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        if self.gdn_step_norm_gated_solo_typed(
            batch,
            B::reborrow(q_buf),
            B::reborrow(k_buf),
            B::reborrow(v_buf),
            B::reborrow(g_buf),
            B::reborrow(beta_buf),
            B::reborrow(state_in),
            B::reborrow(state_out),
            B::reborrow(proj_all),
            B::reborrow(norm_w),
            B::reborrow(gated_out),
            params,
            state_mode,
        )? {
            return Ok(());
        }
        self.gdn_step_only_typed(
            batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, params,
            state_mode,
        )?;
        batch.barrier()?;
        self.gdn_norm_gated(batch, y_buf, proj_all, norm_w, gated_out, params)
    }

    /// Encodes Gated DeltaNet Conv1d state rollback after partial speculative accept.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn gdn_conv_rollback(
        &self,
        batch: &mut B::Batch,
        prev_conv: B::View<'_>,
        saved_proj: B::View<'_>,
        out_conv: B::View<'_>,
        conv_dim: u32,
        in_stride: u32,
        keep: u32,
        accepted: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ConvRollbackParams {
            conv_dim: u32,
            in_stride: u32,
            keep: u32,
            accepted: u32,
        }
        batch.set_kernel(&self.gdn_conv_rollback)?;
        batch.set_buffer(0, prev_conv)?;
        batch.set_buffer(1, saved_proj)?;
        batch.set_buffer(2, out_conv)?;
        batch.set_bytes(
            3,
            &ConvRollbackParams {
                conv_dim,
                in_stride,
                keep,
                accepted,
            },
        )?;
        batch.dispatch_threads(
            (conv_dim as usize, 1, 1),
            ((conv_dim as usize).min(256), 1, 1),
        )
    }

    /// Encodes Layer-2 PLE Conv1d + n-gram tail rollback after partial speculative accept.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn ple_rollback(
        &self,
        batch: &mut B::Batch,
        prev_conv: B::View<'_>,
        saved_conv_in: B::View<'_>,
        out_conv: B::View<'_>,
        prev_tail: B::View<'_>,
        verify_ids: B::View<'_>,
        out_tail: B::View<'_>,
        dim: u32,
        conv_keep: u32,
        tail_len: u32,
        accepted: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PleRollbackParams {
            dim: u32,
            conv_keep: u32,
            tail_len: u32,
            accepted: u32,
        }
        batch.set_kernel(&self.ple_rollback)?;
        batch.set_buffer(0, prev_conv)?;
        batch.set_buffer(1, saved_conv_in)?;
        batch.set_buffer(2, out_conv)?;
        batch.set_buffer(3, prev_tail)?;
        batch.set_buffer(4, verify_ids)?;
        batch.set_buffer(5, out_tail)?;
        batch.set_bytes(
            6,
            &PleRollbackParams {
                dim,
                conv_keep,
                tail_len,
                accepted,
            },
        )?;
        batch.dispatch_threads((dim as usize, 1, 1), ((dim as usize).min(256), 1, 1))
    }

    /// Encodes BF16 -> F32 logits conversion with optional `llguidance` u32 grammar bitmask.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn logits_bf16_to_f32_mask(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        grammar_mask: B::View<'_>,
        logits_f32: B::View<'_>,
        s: u32,
        vocab: u32,
        has_mask: bool,
        mask_words: u32,
    ) -> Result<()> {
        self.logits_bf16_to_f32_mask_mapped(
            batch,
            logits_bf16,
            grammar_mask,
            logits_f32,
            None,
            s,
            vocab,
            has_mask,
            mask_words,
        )
    }

    /// Encodes BF16 -> F32 logits conversion + `llguidance` u32 bitmask with optional
    /// compact-to-orig vocabulary remapping (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn logits_bf16_to_f32_mask_mapped(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        grammar_mask: B::View<'_>,
        logits_f32: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
        vocab: u32,
        has_mask: bool,
        mask_words: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PenaltyMaskParams {
            s: u32,
            v: u32,
            has_mask: u32,
            mask_words: u32,
            use_vocab_map: u32,
        }
        let use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.logits_bf16_to_f32_mask)?;
        batch.set_buffer(0, logits_bf16)?;
        batch.set_buffer(1, grammar_mask)?;
        batch.set_buffer(2, logits_f32)?;
        batch.set_buffer(3, map_view)?;
        batch.set_bytes(
            4,
            &PenaltyMaskParams {
                s,
                v: vocab,
                has_mask: u32::from(has_mask),
                mask_words,
                use_vocab_map,
            },
        )?;
        batch.dispatch_threads((vocab as usize, s as usize, 1), (256, 1, 1))
    }

    /// Encodes BF16 -> F32 logits conversion with per-row `llguidance` u32 bitmasks for `W <= 8`
    /// tree verification (`clade:DES-478` V5-P1). `row_mask_bits` bit `s` enables reading
    /// `grammar_masks[s * mask_words ..]` for tree node `s`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn logits_bf16_to_f32_tree_masks_mapped(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        grammar_masks: B::View<'_>,
        logits_f32: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
        vocab: u32,
        row_mask_bits: u8,
        mask_words: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PenaltyMaskParams {
            s: u32,
            v: u32,
            has_mask: u32,
            mask_words: u32,
            use_vocab_map: u32,
        }
        let use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        let has_mask = if row_mask_bits == 0 {
            0u32
        } else {
            2u32 | (u32::from(row_mask_bits) << 8)
        };
        batch.set_kernel(&self.logits_bf16_to_f32_mask)?;
        batch.set_buffer(0, logits_bf16)?;
        batch.set_buffer(1, grammar_masks)?;
        batch.set_buffer(2, logits_f32)?;
        batch.set_buffer(3, map_view)?;
        batch.set_bytes(
            4,
            &PenaltyMaskParams {
                s,
                v: vocab,
                has_mask,
                mask_words,
                use_vocab_map,
            },
        )?;
        batch.dispatch_threads((vocab as usize, s as usize, 1), (256, 1, 1))
    }

    /// Encodes exact ancestor-incremental tree penalty adjustment on F32 logits (`W <= 8`,
    /// `clade:DES-478` V5-P1).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the kernel is unavailable.
    pub fn logits_apply_tree_delta_penalties(
        &self,
        batch: &mut B::Batch,
        logits_f32: B::View<'_>,
        params: TreeDeltaPenaltyParams,
    ) -> Result<()> {
        let Some(k) = &self.p4.logits_tree_delta_penalties else {
            return Err(BackendError::InvalidArgs {
                kernel: "logits_apply_tree_delta_penalties",
                reason: "tree delta penalty kernel unavailable on this backend".to_owned(),
            });
        };
        if params.width <= 1 || params.width > 8 {
            return Ok(());
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, logits_f32)?;
        batch.set_bytes(1, &params)?;
        batch.dispatch_threads((params.width as usize, 1, 1), (params.width as usize, 1, 1))
    }

    /// Encodes in-place repetition, presence, and frequency penalties on F32 logits.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn logits_apply_penalties(
        &self,
        batch: &mut B::Batch,
        logits_f32: B::View<'_>,
        tok_ids: B::View<'_>,
        tok_counts: B::View<'_>,
        s: u32,
        vocab: u32,
        unique_count: u32,
        rep_penalty: f32,
        presence_penalty: f32,
        frequency_penalty: f32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PenaltyApplyParams {
            s: u32,
            v: u32,
            unique_count: u32,
            rep_penalty: f32,
            presence_penalty: f32,
            frequency_penalty: f32,
        }
        if unique_count == 0 {
            return Ok(());
        }
        batch.set_kernel(&self.logits_apply_penalties)?;
        batch.set_buffer(0, logits_f32)?;
        batch.set_buffer(1, tok_ids)?;
        batch.set_buffer(2, tok_counts)?;
        batch.set_bytes(
            3,
            &PenaltyApplyParams {
                s,
                v: vocab,
                unique_count,
                rep_penalty,
                presence_penalty,
                frequency_penalty,
            },
        )?;
        let n = unique_count as usize;
        batch.dispatch_threads((n, s as usize, 1), (n.min(256), 1, 1))
    }

    /// Encodes single-kernel GPU Top-P / Top-K / Min-P / Temperature categorical sampling.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn sample_top_p(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        out_ids: B::View<'_>,
        out_probs: B::View<'_>,
        params: SampleParams,
    ) -> Result<()> {
        self.sample_top_p_mapped(batch, logits_raw, out_ids, out_probs, None, params)
    }

    /// Encodes GPU Top-P sampling with optional compact-to-original vocabulary remapping
    /// (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn sample_top_p_mapped(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        out_ids: B::View<'_>,
        out_probs: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        mut params: SampleParams,
    ) -> Result<()> {
        params.use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.sample_top_p)?;
        batch.set_buffer(0, logits_raw)?;
        batch.set_buffer(1, out_ids)?;
        batch.set_buffer(2, out_probs)?;
        batch.set_buffer(3, map_view)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((params.s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes exact target-distribution probability lookup for drafted tokens (Leviathan
    /// verification).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn target_prob_of_token(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        draft_ids: B::View<'_>,
        out_target_probs: B::View<'_>,
        params: SampleParams,
    ) -> Result<()> {
        self.target_prob_of_token_mapped(
            batch,
            logits_raw,
            draft_ids,
            out_target_probs,
            None,
            params,
        )
    }

    /// Encodes exact target-distribution probability lookup with optional `orig_to_compact` mapping
    /// (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn target_prob_of_token_mapped(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        draft_ids: B::View<'_>,
        out_target_probs: B::View<'_>,
        orig_to_compact: Option<B::View<'_>>,
        mut params: SampleParams,
    ) -> Result<()> {
        params.use_vocab_map = u32::from(orig_to_compact.is_some());
        let map_view = match orig_to_compact {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.target_prob_of_token)?;
        batch.set_buffer(0, logits_raw)?;
        batch.set_buffer(1, draft_ids)?;
        batch.set_buffer(2, out_target_probs)?;
        batch.set_buffer(3, map_view)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((params.s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes batched speculative draft sampling (`clade:RFC-129` M2): draws per-slot draft
    /// tokens from sparse truncated distributions `Q_s` (`M = params.sparse_m <= 64`) using
    /// per-slot `BatchedSampleSlotDesc` parameters (greedy when `inv_temp <= 0.0`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_draft_sample_batched(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        slot_descs: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        out_draft_ids: B::View<'_>,
        out_draft_dist: B::View<'_>,
        mut params: BatchedMtpSampleParams,
    ) -> Result<()> {
        params.use_vocab_map = u32::from(vocab_map.is_some());
        params.mode = 0;
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.mtp_draft_sample_batched)?;
        batch.set_buffer(0, logits_bf16)?;
        batch.set_buffer(1, slot_descs)?;
        batch.set_buffer(2, map_view)?;
        batch.set_buffer(3, out_draft_ids)?;
        batch.set_buffer(4, out_draft_dist)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((params.b as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes batched speculative verify + exact residual Gumbel-Max rejection sampling
    /// (`params.mode = 1`) or bonus sampling (`params.mode = 2`, `clade:RFC-129` M2).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_verify_sample_batched(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        slot_descs: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        draft_ids: B::View<'_>,
        draft_dist: B::View<'_>,
        out_tok_ids: B::View<'_>,
        out_accepted: B::View<'_>,
        mut params: BatchedMtpSampleParams,
    ) -> Result<()> {
        params.use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.mtp_verify_sample_batched)?;
        batch.set_buffer(0, logits_bf16)?;
        batch.set_buffer(1, slot_descs)?;
        batch.set_buffer(2, map_view)?;
        batch.set_buffer(3, draft_ids)?;
        batch.set_buffer(4, draft_dist)?;
        batch.set_buffer(5, out_tok_ids)?;
        batch.set_buffer(6, out_accepted)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threadgroups((params.b as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes QSA sparse indexer block-key update (`r=4` mean-pool + RMSNorm + RoPE).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_indexer_update(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        k_norm_w: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys: B::View<'_>,
        params: IndexerParams,
    ) -> Result<()> {
        if params.r == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "encode_qsa_indexer_update",
                reason: "compress ratio r must be positive".to_owned(),
            });
        }
        let prev_blocks = params.prev_offset / params.r;
        let new_blocks = params.n_blocks.saturating_sub(prev_blocks).max(1) as usize;
        batch.set_kernel(&self.qsa_indexer_update)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, k_norm_w)?;
        batch.set_buffer(2, pending_k)?;
        batch.set_buffer(3, block_keys)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((32, new_blocks, 1), (32, 1, 1))
    }

    /// Encodes QSA sparse indexer INT8 split block-key update (`int8_t` keys + `bf16` scales).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexer_update_q8(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        k_norm_w: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys_i8: B::View<'_>,
        block_scales: B::View<'_>,
        params: IndexerParams,
    ) -> Result<()> {
        if params.r == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "encode_qsa_indexer_update_q8",
                reason: "compress ratio r must be positive".to_owned(),
            });
        }
        let prev_blocks = params.prev_offset / params.r;
        let new_blocks = params.n_blocks.saturating_sub(prev_blocks).max(1) as usize;
        batch.set_kernel(&self.qsa_indexer_update_q8)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, k_norm_w)?;
        batch.set_buffer(2, pending_k)?;
        batch.set_buffer(3, block_keys_i8)?;
        batch.set_buffer(4, block_scales)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threads((32, new_blocks, 1), (32, 1, 1))
    }

    /// Encodes Stage 1b of indexed QSA: prepare normalized + NeoX-RoPE'd indexer queries.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_indexer_prep_q(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        idx_q_norm_w: B::View<'_>,
        q_idx_buf: B::View<'_>,
        idx_params: IndexerParams,
    ) -> Result<()> {
        batch.set_kernel(&self.qsa_indexer_prep_q)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, idx_q_norm_w)?;
        batch.set_buffer(2, q_idx_buf)?;
        batch.set_bytes(3, &idx_params)?;
        batch.dispatch_threads(
            (32, idx_params.n_heads as usize, idx_params.s as usize),
            (32, idx_params.n_heads as usize, 1),
        )
    }

    /// Encodes Stage 2 of indexed QSA: score visible blocks using `q_idx_buf`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_indexer_score(
        &self,
        batch: &mut B::Batch,
        q_idx_buf: B::View<'_>,
        block_keys: B::View<'_>,
        block_scores: B::View<'_>,
        idx_params: IndexerParams,
    ) -> Result<()> {
        let block_groups = (idx_params.n_blocks as usize).div_ceil(16);
        let score_grid_y =
            block_groups
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "encode_qsa_indexer_score",
                    reason: format!("score grid_y overflow: n_blocks={}", idx_params.n_blocks),
                })?;
        batch.set_kernel(&self.qsa_indexer_score)?;
        batch.set_buffer(0, q_idx_buf)?;
        batch.set_buffer(1, block_keys)?;
        batch.set_buffer(2, block_scores)?;
        batch.set_bytes(3, &idx_params)?;
        batch.dispatch_threads((32, score_grid_y, idx_params.s as usize), (32, 4, 1))
    }

    /// Encodes Stage 2 of indexed QSA with INT8 split `block_keys_i8` + `block_scales`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_indexer_score_q8(
        &self,
        batch: &mut B::Batch,
        q_idx_buf: B::View<'_>,
        block_keys_i8: B::View<'_>,
        block_scales: B::View<'_>,
        block_scores: B::View<'_>,
        idx_params: IndexerParams,
    ) -> Result<()> {
        if idx_params.s >= 8
            && idx_params.n_heads == 4
            && idx_params.head_dim == 128
            && let Some(gemm) = &self.qsa_indexer_score_q8_gemm
        {
            let tg_x = (idx_params.n_blocks as usize).div_ceil(64);
            let tg_y = (idx_params.s as usize).div_ceil(32);
            batch.set_kernel(gemm)?;
            batch.set_buffer(0, q_idx_buf)?;
            batch.set_buffer(1, block_keys_i8)?;
            batch.set_buffer(2, block_scales)?;
            batch.set_buffer(3, block_scores)?;
            batch.set_bytes(4, &idx_params)?;
            return batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1));
        }
        let block_groups = (idx_params.n_blocks as usize).div_ceil(16);
        let score_grid_y =
            block_groups
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "encode_qsa_indexer_score_q8",
                    reason: format!("score grid_y overflow: n_blocks={}", idx_params.n_blocks),
                })?;
        batch.set_kernel(&self.qsa_indexer_score_q8)?;
        batch.set_buffer(0, q_idx_buf)?;
        batch.set_buffer(1, block_keys_i8)?;
        batch.set_buffer(2, block_scales)?;
        batch.set_buffer(3, block_scores)?;
        batch.set_bytes(4, &idx_params)?;
        batch.dispatch_threads((32, score_grid_y, idx_params.s as usize), (32, 4, 1))
    }

    /// Encodes Stage 3 of indexed QSA: Top-512 block selection + token index expansion.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_indexer_topk(
        &self,
        batch: &mut B::Batch,
        block_scores: B::View<'_>,
        tok_indices: B::View<'_>,
        idx_params: IndexerParams,
    ) -> Result<()> {
        if idx_params.n_blocks > 8192
            && (idx_params.s as usize) <= P4AdvancedKernels::<B>::QSA_CHUNK_MAX_S
            && (idx_params.block_topk as usize) <= P4AdvancedKernels::<B>::QSA_CHUNK_TOPK
            && self.has_qsa_topk_chunked()
        {
            return self.qsa_indexer_topk_chunked(batch, block_scores, tok_indices, idx_params);
        }
        batch.set_kernel(&self.qsa_indexer_topk)?;
        batch.set_buffer(0, block_scores)?;
        batch.set_buffer(1, tok_indices)?;
        batch.set_bytes(2, &idx_params)?;
        batch.dispatch_threadgroups((idx_params.s as usize, 1, 1), (256, 1, 1))
    }

    /// Directly invokes 2-stage chunked exact 8-bit radix QSA Top-K (`clade:DES-476` P4) for
    /// long-context (`> 32K` / `> 131K` / `1M` ctx) selection and unit parity verification.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if chunked Top-K kernels are unavailable or
    /// parameters exceed scratch capacity.
    pub fn qsa_indexer_topk_chunked(
        &self,
        batch: &mut B::Batch,
        block_scores: B::View<'_>,
        tok_indices: B::View<'_>,
        idx_params: IndexerParams,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaChunkTopkParams {
            s: u32,
            n_blocks: u32,
            prev_offset: u32,
            r: u32,
            block_topk: u32,
            chunk_blocks: u32,
            n_chunks: u32,
            pad0: u32,
        }
        let (Some(s1), Some(s2), Some(ch_sc), Some(ch_id)) = (
            &self.p4.qsa_topk_chunk_s1,
            &self.p4.qsa_topk_chunk_s2,
            &self.p4.qsa_chunk_scores,
            &self.p4.qsa_chunk_ids,
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_topk_chunked",
                reason: "chunked QSA Top-K kernels unavailable on this backend".to_owned(),
            });
        };
        let chunk_blocks = 4096_u32;
        let n_chunks = idx_params.n_blocks.div_ceil(chunk_blocks).max(1);
        if (idx_params.s as usize) > P4AdvancedKernels::<B>::QSA_CHUNK_MAX_S
            || (n_chunks as usize) > P4AdvancedKernels::<B>::QSA_CHUNK_MAX_CHUNKS
            || (idx_params.block_topk as usize) > P4AdvancedKernels::<B>::QSA_CHUNK_TOPK
        {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_topk_chunked",
                reason: format!(
                    "chunked Top-K exceeds scratch: s={} n_chunks={} topk={}",
                    idx_params.s, n_chunks, idx_params.block_topk
                ),
            });
        }
        let cp = QsaChunkTopkParams {
            s: idx_params.s,
            n_blocks: idx_params.n_blocks,
            prev_offset: idx_params.prev_offset,
            r: idx_params.r,
            block_topk: idx_params.block_topk,
            chunk_blocks,
            n_chunks,
            pad0: 0,
        };
        batch.set_kernel(s1)?;
        batch.set_buffer(0, block_scores)?;
        batch.set_buffer(1, ch_sc.view())?;
        batch.set_buffer(2, ch_id.view())?;
        batch.set_bytes(3, &cp)?;
        batch.dispatch_threadgroups((n_chunks as usize, idx_params.s as usize, 1), (256, 1, 1))?;
        batch.barrier()?;
        batch.set_kernel(s2)?;
        batch.set_buffer(0, ch_sc.view())?;
        batch.set_buffer(1, ch_id.view())?;
        batch.set_buffer(2, tok_indices)?;
        batch.set_bytes(3, &cp)?;
        batch.dispatch_threadgroups((idx_params.s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes Stage 4 of indexed QSA with an explicit `sel_k` column count per query row:
    /// gathers K/V from physical/logical slots listed in `tok_indices[S, sel_k]` (ignoring `< 0`)
    /// and computes GQA SDPA + fused `mul_sigmoid` gate.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_with_sel_k(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaSparseParams {
            base: QsaParams,
            sel_k: u32,
        }
        let use_gqa8 = qsa_params.s >= 8
            && qsa_params.hk.checked_mul(8) == Some(qsa_params.hq)
            && qsa_params.d == 256;
        if !use_gqa8 {
            let min_len = self.p4.qsa_splitkv_min_len;
            if min_len > 0
                && qsa_params.s <= 4
                && qsa_params.hq <= P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_HQ as u32
                && qsa_params.d <= 256
                && sel_k >= min_len
                && self.has_qsa_splitkv()
            {
                let splits = if sel_k >= 2048 { 8 } else { 4 };
                return self.qsa_indexed_sdpa_splitkv_explicit(
                    batch,
                    q_buf,
                    k_cache,
                    v_cache,
                    proj_all,
                    tok_indices,
                    gated_out,
                    qsa_params,
                    sel_k,
                    splits,
                );
            }
        }
        if self.p4.use_qsa_nax
            && use_gqa8
            && sel_k >= 64
            && let Some(nax_k) = &self.p4.qsa_indexed_prefill_nax
        {
            batch.set_kernel(nax_k)?;
        } else if use_gqa8 {
            batch.set_kernel(&self.qsa_indexed_sdpa_prefill_gqa8)?;
        } else {
            batch.set_kernel(&self.qsa_indexed_sdpa_gated)?;
        }
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, tok_indices)?;
        batch.set_buffer(5, gated_out)?;
        batch.set_bytes(
            6,
            &QsaSparseParams {
                base: qsa_params,
                sel_k,
            },
        )?;
        let grid_y = if use_gqa8 {
            qsa_params.hk as usize
        } else {
            qsa_params.hq as usize
        };
        batch.dispatch_threadgroups((1, grid_y, qsa_params.s as usize), (256, 1, 1))
    }

    /// Directly invokes single-pass sparse indexed QSA decode (`qsa_indexed_sdpa_gated_native`)
    /// for A/B parity and microbenchmark comparison against 2-Pass Split-KV FlashDecoding.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_decode_baseline(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaSparseParams {
            base: QsaParams,
            sel_k: u32,
        }
        batch.set_kernel(&self.qsa_indexed_sdpa_gated)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, tok_indices)?;
        batch.set_buffer(5, gated_out)?;
        batch.set_bytes(
            6,
            &QsaSparseParams {
                base: qsa_params,
                sel_k,
            },
        )?;
        batch.dispatch_threadgroups(
            (1, qsa_params.hq as usize, qsa_params.s as usize),
            (256, 1, 1),
        )
    }

    /// Explicitly invokes V5-P5 2-Pass Split-KV FlashDecoding sparse indexed QSA decode with
    /// `num_splits` (`2..=8`, `clade:DES-478` V5-P5).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if Split-KV kernels are unavailable or shape exceeds
    /// the pre-allocated partial buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_splitkv_explicit(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
        num_splits: u32,
    ) -> Result<()> {
        let (Some(k_s1), Some(k_red), Some(buf)) = (
            &self.p4.qsa_indexed_splitkv_s1,
            &self.p4.qsa_splitkv_reduce,
            &self.p4.qsa_splitkv_buf,
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexed_sdpa_splitkv",
                reason: "Split-KV QSA kernels unavailable on this backend".to_owned(),
            });
        };
        let nsp = num_splits.clamp(2, P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_SPLITS as u32);
        if (qsa_params.s as usize) > P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_S
            || (qsa_params.hq as usize) > P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_HQ
            || qsa_params.d > 256
        {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexed_sdpa_splitkv",
                reason: format!(
                    "shape s={} hq={} d={} exceeds Split-KV scratch bounds",
                    qsa_params.s, qsa_params.hq, qsa_params.d
                ),
            });
        }
        let sp = QsaSplitKvParams {
            base: qsa_params,
            sel_k,
            num_splits: nsp,
            split_stride: P4AdvancedKernels::<B>::QSA_SPLITKV_STRIDE as u32,
        };
        batch.set_kernel(k_s1)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, tok_indices)?;
        batch.set_buffer(4, buf.view())?;
        batch.set_bytes(5, &sp)?;
        batch.dispatch_threadgroups(
            (nsp as usize, qsa_params.hq as usize, qsa_params.s as usize),
            (256, 1, 1),
        )?;
        batch.barrier()?;
        batch.set_kernel(k_red)?;
        batch.set_buffer(0, buf.view())?;
        batch.set_buffer(1, proj_all)?;
        batch.set_buffer(2, gated_out)?;
        batch.set_bytes(3, &sp)?;
        batch.dispatch_threadgroups(
            (1, qsa_params.hq as usize, qsa_params.s as usize),
            (256, 1, 1),
        )
    }

    /// Directly invokes baseline (non-NAX) indexed QSA prefill for A/B parity tests.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_prefill_baseline(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaSparseParams {
            base: QsaParams,
            sel_k: u32,
        }
        batch.set_kernel(&self.qsa_indexed_sdpa_prefill_gqa8)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, tok_indices)?;
        batch.set_buffer(5, gated_out)?;
        batch.set_bytes(
            6,
            &QsaSparseParams {
                base: qsa_params,
                sel_k,
            },
        )?;
        batch.dispatch_threadgroups(
            (1, qsa_params.hk as usize, qsa_params.s as usize),
            (256, 1, 1),
        )
    }

    /// Encodes Stage 4 of indexed QSA: sparse GQA SDPA + fused `mul_sigmoid` gate.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_indexed_sdpa_only(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        idx_params: IndexerParams,
    ) -> Result<()> {
        let sel_k = idx_params
            .block_topk
            .checked_add(1)
            .and_then(|v| v.checked_mul(idx_params.r))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_indexed_sdpa_only",
                reason: format!(
                    "sel_k overflow: block_topk={}, r={}",
                    idx_params.block_topk, idx_params.r
                ),
            })?;
        self.qsa_indexed_sdpa_with_sel_k(
            batch,
            q_buf,
            k_cache,
            v_cache,
            proj_all,
            tok_indices,
            gated_out,
            qsa_params,
            sel_k,
        )
    }

    /// Encodes Group-32 affine Q4 indexed GQA SDPA + fused output `mul_sigmoid` gate with an
    /// explicit `sel_k` column count per query row (`clade:DES-458`,
    /// Phase 2).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_q4_with_sel_k(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        kv_pool_q4: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
    ) -> Result<()> {
        if qsa_params.d != 256 {
            return Err(BackendError::InvalidArgs {
                kernel: "encode_qsa_indexed_sdpa_q4",
                reason: format!("Q4 paged QSA requires head_dim=256, got {}", qsa_params.d),
            });
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaSparseParams {
            base: QsaParams,
            sel_k: u32,
        }
        let use_gqa8 = qsa_params.s >= 8 && qsa_params.hk.checked_mul(8) == Some(qsa_params.hq);
        if use_gqa8 {
            batch.set_kernel(&self.qsa_indexed_sdpa_prefill_gqa8_q4)?;
        } else {
            batch.set_kernel(&self.qsa_indexed_sdpa_gated_q4)?;
        }
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, kv_pool_q4)?;
        batch.set_buffer(2, proj_all)?;
        batch.set_buffer(3, tok_indices)?;
        batch.set_buffer(4, gated_out)?;
        batch.set_bytes(
            5,
            &QsaSparseParams {
                base: qsa_params,
                sel_k,
            },
        )?;
        let grid_y = if use_gqa8 {
            qsa_params.hk as usize
        } else {
            qsa_params.hq as usize
        };
        batch.dispatch_threadgroups((1, grid_y, qsa_params.s as usize), (256, 1, 1))
    }

    /// Encodes Group-32 affine Q4 sparse indexed GQA SDPA (`sel_k = (block_topk + 1) * r`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_q4_only(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        kv_pool_q4: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        idx_params: IndexerParams,
    ) -> Result<()> {
        let sel_k = idx_params
            .block_topk
            .checked_add(1)
            .and_then(|v| v.checked_mul(idx_params.r))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_indexed_sdpa_q4_only",
                reason: format!(
                    "sel_k overflow: block_topk={}, r={}",
                    idx_params.block_topk, idx_params.r
                ),
            })?;
        self.qsa_indexed_sdpa_q4_with_sel_k(
            batch,
            q_buf,
            kv_pool_q4,
            proj_all,
            tok_indices,
            gated_out,
            qsa_params,
            sel_k,
        )
    }

    /// Encodes one pass of multi-pass online-softmax Group-32 Q4 indexed SDPA (`pass_flags`:
    /// bit 0 = `IS_FIRST`, bit 1 = `IS_LAST`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_q4_accum(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        kv_pool_q4: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        accum_buf: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
        pass_flags: u32,
    ) -> Result<()> {
        if qsa_params.d != 256 {
            return Err(BackendError::InvalidArgs {
                kernel: "encode_qsa_indexed_sdpa_q4_accum",
                reason: format!("Q4 paged QSA requires head_dim=256, got {}", qsa_params.d),
            });
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaQ4AccumParams {
            base: QsaParams,
            sel_k: u32,
            pass_flags: u32,
        }
        let use_gqa8 = qsa_params.s >= 8
            && qsa_params.hk.checked_mul(8) == Some(qsa_params.hq)
            && self.qsa_indexed_sdpa_q4_accum_gqa8.is_some();
        if let Some(gqa8) = self
            .qsa_indexed_sdpa_q4_accum_gqa8
            .as_ref()
            .filter(|_| use_gqa8)
        {
            batch.set_kernel(gqa8)?;
        } else {
            batch.set_kernel(&self.qsa_indexed_sdpa_q4_accum)?;
        }
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, kv_pool_q4)?;
        batch.set_buffer(2, proj_all)?;
        batch.set_buffer(3, tok_indices)?;
        batch.set_buffer(4, accum_buf)?;
        batch.set_buffer(5, gated_out)?;
        batch.set_bytes(
            6,
            &QsaQ4AccumParams {
                base: qsa_params,
                sel_k,
                pass_flags,
            },
        )?;
        let grid_y = if use_gqa8 {
            qsa_params.hk as usize
        } else {
            qsa_params.hq as usize
        };
        batch.dispatch_threadgroups((1, grid_y, qsa_params.s as usize), (256, 1, 1))
    }

    /// Encodes QSA sparse indexer block scoring + Top-512 selection + zero-copy Flash-Decoding
    /// sparse attention + fused `mul_sigmoid` gate (for long contexts `kv_len > 2048`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_indexed_gated(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        idx_q_norm_w: B::View<'_>,
        q_buf: B::View<'_>,
        q_idx_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        block_keys: B::View<'_>,
        block_scores: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        idx_params: IndexerParams,
    ) -> Result<()> {
        let sel_k = idx_params
            .block_topk
            .checked_add(1)
            .and_then(|v| v.checked_mul(idx_params.r))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_indexed_gated",
                reason: format!(
                    "sel_k overflow: block_topk={}, r={}",
                    idx_params.block_topk, idx_params.r
                ),
            })?;
        self.qsa_qk_rope_kv(
            batch, proj_all, q_norm_w, k_norm_w, q_buf, k_cache, v_cache, qsa_params,
        )?;
        self.qsa_indexer_prep_q(batch, proj_all, idx_q_norm_w, q_idx_buf, idx_params)?;
        batch.barrier()?;
        self.qsa_indexer_score(batch, q_idx_buf, block_keys, block_scores, idx_params)?;
        batch.barrier()?;
        self.qsa_indexer_topk(batch, block_scores, tok_indices, idx_params)?;
        batch.barrier()?;
        self.qsa_indexed_sdpa_with_sel_k(
            batch,
            q_buf,
            k_cache,
            v_cache,
            proj_all,
            tok_indices,
            gated_out,
            qsa_params,
            sel_k,
        )
    }

    /// Whether indirect GPU pointer-table batched kernels are available for continuous batching
    /// (collapses per-slot GDN/QSA/PLE launches to ONE launch per layer with zero per-step CUDA
    /// graph parameter updates).
    #[must_use]
    pub const fn has_batched_slot_tables(&self) -> bool {
        self.batched_slots.is_some()
    }

    /// Encodes batched pointer-table Gated DeltaNet Stage 1 across `params.s` independent slots
    /// in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_pre_gbeta_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        slots: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_pre_gbeta_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let total_heads = (params.hk as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(params.hv as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "gdn_pre_gbeta_batched",
                reason: "total_heads overflow".to_owned(),
            })?;
        let grid_y = (total_heads + 1).div_ceil(4) * 4;
        batch.set_kernel(&bs.gdn_pre_gbeta)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, slots)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, q_buf)?;
        batch.set_buffer(6, k_buf)?;
        batch.set_buffer(7, v_buf)?;
        batch.set_buffer(8, g_buf)?;
        batch.set_buffer(9, beta_buf)?;
        batch.set_bytes(10, &params)?;
        batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes batched pointer-table Gated DeltaNet Stage 2 (in-place recurrence across `params.s`
    /// independent slots) in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_batched(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        y_buf: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let grid_y = (params.d as usize).div_ceil(4);
        let grid_z = (params.s as usize).saturating_mul(params.hv as usize);
        batch.set_kernel(&bs.gdn_step)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, slots)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threads((32, grid_y, grid_z), (32, 4, 1))
    }

    /// Encodes fused batched DeltaNet recurrence + gated RMSNorm in ONE launch (`D == 128`),
    /// eliminating `gdn_y` DRAM writes/reads and 30 barriers per decode step.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    /// Encodes fused batched DeltaNet recurrence + gated RMSNorm (`D == 128`) dispatched by
    /// recurrent state precision (`0=FP32`, `2=INT8`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_norm_gated_batched_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_batched_typed",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_batched_typed",
                reason: format!(
                    "fused batched GDN step+norm requires D==128, got {}",
                    params.d
                ),
            });
        }
        let kernel = match state_mode {
            2 => bs
                .gdn_step_norm_gated_int8
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "gdn_step_norm_gated_batched_int8",
                    reason: "INT8 batched GDN step+norm kernel unavailable on this backend"
                        .to_owned(),
                })?,
            _ => &bs.gdn_step_norm_gated,
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, slots)?;
        batch.set_buffer(6, proj_all)?;
        batch.set_buffer(7, norm_w)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes fused batched DeltaNet recurrence + gated RMSNorm (`D == 128`, FP32 state).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_norm_gated_batched(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        self.gdn_step_norm_gated_batched_typed(
            batch, q_buf, k_buf, v_buf, g_buf, beta_buf, slots, proj_all, norm_w, out, params, 0,
        )
    }

    /// Encodes fused batched K=1 MTP verify DeltaNet recurrence + gated RMSNorm (`D == 128`,
    /// `[B accepted | B draft]` token layout) reading `rec_state` once, updating accepted state
    /// in-place, and writing speculative state into `slots[b].spec_state` for O(1) pointer swap.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_norm_gated_verify2_batched(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify2_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify2_batched",
                reason: format!(
                    "fused batched verify2 GDN requires D==128, got {}",
                    params.d
                ),
            });
        }
        batch.set_kernel(&bs.gdn_step_norm_gated_verify2)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, slots)?;
        batch.set_buffer(6, proj_all)?;
        batch.set_buffer(7, norm_w)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes single-launch mega-fused batched GDN (`conv1d + SiLU + Q/K L2-norm + conv_state +
    /// (g, beta) + streaming DeltaNet recurrence + gated RMSNorm`, `D == 128`, `conv_k == 4`).
    /// Eliminates `gdn_pre_gbeta_batched`, 30 barriers/step, and all `q/k/v/g/beta` HBM traffic.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_fused_step_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        slots: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_step_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let kernel = match state_mode {
            1 => bs.gdn_fused_step_fp16.as_ref(),
            2 => bs.gdn_fused_step_int8.as_ref(),
            _ => bs.gdn_fused_step.as_ref(),
        };
        let Some(k) = kernel else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_step_batched",
                reason: "mega-fused batched GDN kernel unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 || params.conv_k != 4 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_step_batched",
                reason: format!(
                    "mega-fused batched GDN requires D==128 && conv_k==4, got D={} conv_k={}",
                    params.d, params.conv_k
                ),
            });
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, slots)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, norm_w)?;
        batch.set_buffer(6, out)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes fused batched K=1 MTP verify DeltaNet recurrence + gated RMSNorm with configurable
    /// recurrent state precision (`0=FP32`, `1=FP16`, `2=INT8`, `D == 128`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_norm_gated_verify2_batched_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        if state_mode == 0 {
            return self.gdn_step_norm_gated_verify2_batched(
                batch, q_buf, k_buf, v_buf, g_buf, beta_buf, slots, proj_all, norm_w, out, params,
            );
        }
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify2_batched_typed",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let k = match state_mode {
            1 => bs
                .gdn_step_norm_gated_verify2_fp16
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "gdn_step_norm_gated_verify2_batched_fp16",
                    reason: "FP16 verify2 GDN kernel unavailable on this backend".to_owned(),
                })?,
            2 => &bs.gdn_step_norm_gated_verify2_int8,
            _ => &bs.gdn_step_norm_gated_verify2,
        };
        if params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify2_batched_typed",
                reason: format!("verify2 GDN requires D==128, got {}", params.d),
            });
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, slots)?;
        batch.set_buffer(6, proj_all)?;
        batch.set_buffer(7, norm_w)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Returns `true` when Mega-Fused Variable-Length Batched GDN Prefill is available on this
    /// backend (`clade:RFC-132`).
    #[must_use]
    pub fn has_gdn_varlen_prefill(&self) -> bool {
        self.batched_slots
            .as_ref()
            .is_some_and(|bs| bs.gdn_varlen_prefill.is_some())
    }

    /// Encodes Mega-Fused Variable-Length Batched GDN Prefill (`clade:RFC-132`): replaces `2 * B`
    /// per-prompt launches (`gdn_pre_gbeta` + `gdn_step_only_typed`) + `gdn_norm_gated` with ONE
    /// launch (`grid = (1, HV, B)`, `block = (32, 16, 1)`), keeping the `128x128` head state in
    /// registers across all prompt tokens and skipping initial state reads when `zero_init != 0`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_varlen_prefill_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        slots: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_varlen_prefill_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let Some(table) = &bs.gdn_varlen_prefill else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_varlen_prefill_batched",
                reason: "varlen batched GDN prefill kernels unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 || params.conv_k != 4 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_varlen_prefill_batched",
                reason: format!(
                    "varlen batched GDN prefill requires D==128 and conv_k==4, got d={}, conv_k={}",
                    params.d, params.conv_k
                ),
            });
        }
        let f_idx = usize::from(state_mode.min(2));
        batch.set_kernel(&table[f_idx])?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, slots)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, norm_w)?;
        batch.set_buffer(6, out)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 16, 1))
    }

    /// Returns `true` when Mega-Fused 1-Write Optimistic GDN Verify (`STEPS in {2, 3, 4}`) and
    /// Sparse Reject Replay are available on this backend (`clade:RFC-132` P1).
    #[must_use]
    pub fn has_gdn_verify_1write(&self) -> bool {
        self.batched_slots.as_ref().is_some_and(|bs| {
            bs.gdn_fused_verify_1write.is_some() && bs.gdn_reject_replay.is_some()
        })
    }

    /// Encodes Mega-Fused 1-Write Optimistic Batched GDN Verify (`steps in {2, 3, 4}`): fuses
    /// `Conv1d + SiLU + QK-Norm + (g, beta)` for all `steps`, reads `rec_state` once read-only,
    /// writes ONLY `spec_state` ($S_{t+\text{steps}}$), and emits compact `replay_out` for steps
    /// `0..steps-1` (`clade:RFC-132` P1).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_fused_verify_1write_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        slots: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        replay_out: B::View<'_>,
        params: GdnParams,
        steps: u32,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_verify_1write_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let Some(table) = &bs.gdn_fused_verify_1write else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_verify_1write_batched",
                reason: "1-write GDN verify kernels unavailable on this backend".to_owned(),
            });
        };
        if !(2..=4).contains(&steps) || params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_verify_1write_batched",
                reason: format!(
                    "1-write GDN verify requires steps in 2..=4 and D==128, got steps={steps}, \
                     d={}",
                    params.d
                ),
            });
        }
        let s_idx = (steps - 2) as usize;
        let f_idx = usize::from(state_mode.min(2));
        batch.set_kernel(&table[s_idx][f_idx])?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, slots)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, norm_w)?;
        batch.set_buffer(6, out)?;
        batch.set_buffer(7, replay_out)?;
        batch.set_bytes(8, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes Sparse Reject Replay for 1-Write Optimistic GDN Verify (`clade:RFC-132` P1):
    /// immediately exits on accepted slots (`replay_steps[b] == 0`) and replays exact `steps`
    /// (`1..=3`) from untouched `slots[b].rec_state` into `slots[b].spec_state` for rejected slots.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_reject_replay_batched(
        &self,
        batch: &mut B::Batch,
        replay_in: B::View<'_>,
        slots: B::View<'_>,
        replay_steps: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_reject_replay_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let Some(table) = &bs.gdn_reject_replay else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_reject_replay_batched",
                reason: "1-write GDN replay kernels unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_reject_replay_batched",
                reason: format!("GDN reject replay requires D==128, got {}", params.d),
            });
        }
        let f_idx = usize::from(state_mode.min(2));
        batch.set_kernel(&table[f_idx])?;
        batch.set_buffer(0, replay_in)?;
        batch.set_buffer(1, slots)?;
        batch.set_buffer(2, replay_steps)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes fused batched K=2 MTP verify3 DeltaNet recurrence + gated RMSNorm (`D == 128`,
    /// `[B tok0 | B draft1 | B draft2]` layout) with single state read and 3-way O(1) swap outputs.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_norm_gated_verify3_batched(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify3_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let kernel = match state_mode {
            1 => bs.gdn_step_norm_gated_verify3_fp16.as_ref(),
            2 => bs.gdn_step_norm_gated_verify3_int8.as_ref(),
            _ => bs.gdn_step_norm_gated_verify3.as_ref(),
        };
        let Some(k) = kernel else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify3_batched",
                reason: "verify3 GDN kernel unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify3_batched",
                reason: format!("verify3 GDN requires D==128, got {}", params.d),
            });
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, slots)?;
        batch.set_buffer(6, proj_all)?;
        batch.set_buffer(7, norm_w)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Whether SM80+ Marlin Zero-SMEM register-direct kernels are available on this backend.
    #[must_use]
    pub const fn has_marlin(&self) -> bool {
        self.marlin.is_some()
    }

    /// Repacks a standard 2-D affine quantized weight `[N, K]` (`bits in {4, 8}`, `K % 64 == 0`)
    /// on GPU into [`MarlinWeight`].
    ///
    /// # Errors
    ///
    /// Propagates validation, allocation, or encoder errors.
    pub fn marlin_repack_linear(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        w: &QuantWeight<B>,
    ) -> Result<MarlinWeight<B>> {
        let Some(m) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "marlin_repack_linear",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        m.repack_linear(dev, batch, w)
    }

    /// Repacks a 3-D affine quantized stack `[E, N, K]` (`bits in {4, 8}`, `K % 64 == 0`) on GPU
    /// into [`MarlinWeight`].
    ///
    /// # Errors
    ///
    /// Propagates validation, allocation, or encoder errors.
    pub fn marlin_repack_3d(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        e: u32,
        n: u32,
        k: u32,
        bits: u32,
        g: u32,
    ) -> Result<MarlinWeight<B>> {
        let Some(m) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "marlin_repack_3d",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        m.repack_3d(dev, batch, w_q, scales, biases, e, n, k, bits, g)
    }

    /// Repacks paired `(gate[E, I, K], up[E, I, K])` weights into one fused Marlin gate+up weight.
    ///
    /// # Errors
    ///
    /// Propagates validation, allocation, or encoder errors.
    pub fn marlin_repack_gate_up(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        e: u32,
        i: u32,
        k: u32,
        bits: u32,
        g: u32,
    ) -> Result<MarlinWeight<B>> {
        let Some(m) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "marlin_repack_gate_up",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        m.repack_gate_up(
            dev, batch, gate_w, gate_s, gate_b, up_w, up_s, up_b, e, i, k, bits, g,
        )
    }

    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` via SM80+ Zero-SMEM Marlin GEMM.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qmm_marlin(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: MarlinView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "qmm_marlin",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.qmm_marlin(batch, x, w, y, m)
    }

    /// Encodes fused `y [M, I] = silu(x @ W_gate^T) * (x @ W_up^T)` via SM80+ Marlin GEMM.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qmm_marlin_swiglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: MarlinView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "qmm_marlin_swiglu",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.qmm_marlin_swiglu(batch, x, w, y, m)
    }

    /// Encodes fused HC `scale_silu + hc.up (Marlin) + post_mix + inject` for any `S >= 1`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn hc_up_post_mix_marlin(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        normed: B::View<'_>,
        up: MarlinView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_post_mix_marlin",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.hc_up_post_mix_marlin(
            batch,
            down,
            normed,
            up,
            mixed_out,
            inject_out,
            s,
            hc,
            d,
            lowrank,
            down_dim,
            emit_inject,
        )
    }

    /// Encodes Stage 1 of Dynamic Marlin MoE (`moe_build_marlin_tasks_native`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_build_marlin_tasks(
        &self,
        batch: &mut B::Batch,
        top_idx: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_build_marlin_tasks",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_build_tasks(batch, top_idx, expert_offsets, sorted_slots, params)
    }

    /// Encodes Stages 2–4 of Dynamic Marlin MoE (`gate_up_swiglu` -> `down` -> `combine_shared`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_marlin_exec_and_combine_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_exec_and_combine_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_gate_up_swiglu_4b(batch, x, sorted_slots, gu_marlin, inter_buf, params)?;
        batch.barrier()?;
        mk.moe_down_4b(
            batch,
            inter_buf,
            sorted_slots,
            top_weights,
            down_marlin,
            expert_out_buf,
            params,
        )?;
        batch.barrier()?;
        batch.set_kernel(&self.moe_combine_shared)?;
        batch.set_buffer(0, expert_out_buf)?;
        batch.set_buffer(1, shared_out)?;
        batch.set_buffer(2, shared_gate_logit)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (d4.min(256), 1, 1))
    }

    /// Split-queue hybrid persistent Marlin MoE with L2-hot FP32 `atomicAdd` accumulation into
    /// `accum_f32 [S, D]` (eliminates `expert_out` HBM traffic and `moe_combine_shared`!).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_marlin_exec_f32_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        inter_buf: B::View<'_>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_exec_f32_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_exec_f32_4b(
            batch,
            x,
            sorted_slots,
            top_weights,
            gu_marlin,
            down_marlin,
            shared_out,
            shared_gate_logit,
            inter_buf,
            accum_f32,
            params,
        )
    }

    /// Seeds the L2-hot FP32 MoE accumulator `accum_f32 [S, D]` with
    /// `sigmoid(shared_gate_logit) * shared_out` (used in dual-branch DAG overlap, `clade:RFC-129`
    /// M1).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_seed_accum_f32(
        &self,
        batch: &mut B::Batch,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_seed_accum_f32",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_seed_accum_f32(batch, shared_out, shared_gate_logit, accum_f32, params)
    }

    /// Split-queue hybrid persistent Marlin MoE Gate+Up+SwiGLU stage (`clade:RFC-129` M1 Branch 0).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_marlin_gate_up_f32_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        inter_buf: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_gate_up_f32_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_gate_up_f32_4b(batch, x, sorted_slots, gu_marlin, inter_buf, params)
    }

    /// Unified single-kernel persistent Marlin MoE Down (`BN=128`, 3-stage `cp.async`, zero
    /// `atomicAdd`) writing L2-hot BF16 `expert_out [S * top_k, D]` followed by fused
    /// `moe_combine_shared` (`clade:RFC-132` P0).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_marlin_down_and_combine_4b(
        &self,
        batch: &mut B::Batch,
        inter_buf: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_down_and_combine_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_down_4b(
            batch,
            inter_buf,
            sorted_slots,
            top_weights,
            down_marlin,
            expert_out_buf,
            params,
        )?;
        batch.barrier()?;
        batch.set_kernel(&self.moe_combine_shared)?;
        batch.set_buffer(0, expert_out_buf)?;
        batch.set_buffer(1, shared_out)?;
        batch.set_buffer(2, shared_gate_logit)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (d4.min(256), 1, 1))
    }

    /// Split-queue hybrid persistent Marlin MoE Down + L2-hot FP32 `atomicAdd` into pre-seeded
    /// `accum_f32` (`clade:RFC-129` M1 post-join).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_marlin_down_f32_4b(
        &self,
        batch: &mut B::Batch,
        inter_buf: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_down_f32_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_down_f32_4b(
            batch,
            inter_buf,
            sorted_slots,
            top_weights,
            down_marlin,
            accum_f32,
            params,
        )
    }

    /// Small-S (`S <= 2`) direct Marlin MoE Gate+Up+SwiGLU GEMV stage (`clade:RFC-129` M1 Branch
    /// 0).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_marlin_gemv_gate_up_swiglu_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        inter_buf: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_gemv_gate_up_swiglu_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_gemv_gate_up_swiglu_4b(batch, x, top_idx, gu_marlin, inter_buf, params)
    }

    /// Small-S (`S <= 2`) direct Marlin MoE Down + shared combine GEMV stage (`clade:RFC-129` M1
    /// post-join).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_marlin_gemv_down_combine_4b(
        &self,
        batch: &mut B::Batch,
        inter_buf: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_gemv_down_combine_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_gemv_down_combine_4b(
            batch,
            inter_buf,
            top_idx,
            top_weights,
            down_marlin,
            shared_out,
            shared_gate_logit,
            out,
            params,
        )
    }

    /// Small-S (`S <= 2`) direct Marlin MoE GEMV path: `moe_marlin_gemv_gate_up_swiglu_4b` ->
    /// `moe_marlin_gemv_down_combine_4b` (skips task queue, `expert_out`, and
    /// `moe_combine_shared`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn moe_marlin_gemv_exec_and_combine_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        inter_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_marlin_gemv_exec_and_combine_4b",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        mk.moe_gemv_gate_up_swiglu_4b(batch, x, top_idx, gu_marlin, inter_buf, params)?;
        batch.barrier()?;
        mk.moe_gemv_down_combine_4b(
            batch,
            inter_buf,
            top_idx,
            top_weights,
            down_marlin,
            shared_out,
            shared_gate_logit,
            out,
            params,
        )
    }

    /// Encodes batched pointer-table QSA sparse indexer block-key update across `params.s` slots
    /// in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_indexer_update_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        idx_k_norm_w: B::View<'_>,
        slots: B::View<'_>,
        params: IndexerParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_update_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&bs.qsa_indexer_update)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, idx_k_norm_w)?;
        batch.set_buffer(2, slots)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((32, params.s as usize, 1), (32, 1, 1))
    }

    /// Encodes batched pointer-table QSA Q/K RMSNorm + partial NeoX RoPE + direct KV-cache append
    /// across `params.s` slots in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_qk_rope_kv_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        slots: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_qk_rope_kv_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let grid_y = ((params.hk as usize) * 2 + (params.hq as usize)).div_ceil(4) * 4;
        batch.set_kernel(&bs.qsa_qk_rope_kv)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, q_buf)?;
        batch.set_buffer(4, slots)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes batched pointer-table QSA dense flash-decoding GQA SDPA + fused output sigmoid gate
    /// across `params.s` slots in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_dense_sdpa_gated_batched(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        proj_all: B::View<'_>,
        slots: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_dense_sdpa_gated_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&bs.qsa_dense_sdpa_gated)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, proj_all)?;
        batch.set_buffer(2, slots)?;
        batch.set_buffer(3, gated_out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((1, params.hq as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes batched pointer-table Layer-1 PLE n-gram hash lookup across `params.s` slots in
    /// ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_hash_lookup_batched(
        &self,
        batch: &mut B::Batch,
        slots: B::View<'_>,
        token_ids: B::View<'_>,
        mults: B::View<'_>,
        head_sizes: B::View<'_>,
        head_row_offs: B::View<'_>,
        table_w: B::View<'_>,
        table_s: B::View<'_>,
        table_b: B::View<'_>,
        emb_out: B::View<'_>,
        params: PleHashParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "ple_hash_lookup_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&bs.ple_hash_lookup)?;
        batch.set_buffer(0, slots)?;
        batch.set_buffer(1, token_ids)?;
        batch.set_buffer(2, mults)?;
        batch.set_buffer(3, head_sizes)?;
        batch.set_buffer(4, head_row_offs)?;
        batch.set_buffer(5, table_w)?;
        batch.set_buffer(6, table_s)?;
        batch.set_buffer(7, table_b)?;
        batch.set_buffer(8, emb_out)?;
        batch.set_bytes(9, &params)?;
        let hd = params.head_dim as usize;
        batch.dispatch_threads(
            (hd, params.num_heads as usize, params.s as usize),
            (hd.min(128), 1, 1),
        )
    }

    /// Encodes batched pointer-table Layer-1 PLE dilated short-conv1d + SiLU + residual add across
    /// `params.s` slots in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_short_conv_add_batched(
        &self,
        batch: &mut B::Batch,
        conv_in: B::View<'_>,
        gated: B::View<'_>,
        slots: B::View<'_>,
        conv_w: B::View<'_>,
        hidden_inout: B::View<'_>,
        params: PleGateParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "ple_short_conv_add_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&bs.ple_short_conv_add)?;
        batch.set_buffer(0, conv_in)?;
        batch.set_buffer(1, gated)?;
        batch.set_buffer(2, slots)?;
        batch.set_buffer(3, conv_w)?;
        batch.set_buffer(4, hidden_inout)?;
        batch.set_bytes(5, &params)?;
        let width = (params.hc as usize).saturating_mul(params.d as usize);
        batch.dispatch_threads((width, params.s as usize, 1), (width.min(256), 1, 1))
    }

    /// Returns `true` when dynamic LoRA hot-mount kernels (`lora_project_a_bf16_native` +
    /// `lora_add_b_bf16_native`, `clade:DES-478` V5-P4) are compiled on this backend.
    #[must_use]
    pub const fn has_lora(&self) -> bool {
        self.p4.lora_project_a_bf16.is_some() && self.p4.lora_add_b_bf16.is_some()
    }

    /// Encodes Stage 1 of dynamic LoRA hot-mount projection (`mid[S, R] = x[S, K] @ A[R, K]^T`,
    /// FP32 accumulation, `clade:DES-478` V5-P4).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if LoRA kernels are unavailable or dimensions are
    /// zero.
    pub fn lora_project_a_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        a: B::View<'_>,
        mid: B::View<'_>,
        params: LoraParams,
    ) -> Result<()> {
        let Some(k) = &self.p4.lora_project_a_bf16 else {
            return Err(BackendError::InvalidArgs {
                kernel: "lora_project_a_bf16_native",
                reason: "LoRA kernels unavailable on this backend".to_owned(),
            });
        };
        if params.s == 0 || params.in_dim == 0 || params.rank == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "lora_project_a_bf16_native",
                reason: format!(
                    "invalid LoRA A shape s={} in_dim={} rank={}",
                    params.s, params.in_dim, params.rank
                ),
            });
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, a)?;
        batch.set_buffer(2, mid)?;
        batch.set_bytes(3, &params)?;
        let grid_y = (params.rank as usize).div_ceil(4);
        batch.dispatch_threadgroups((1, grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes Stage 2 of dynamic LoRA hot-mount projection (`y[s, col_offset..+N] += scale *
    /// mid[s, :] @ B[N, R]^T`, in-place BF16 add, `clade:DES-478` V5-P4).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if LoRA kernels are unavailable or output slice
    /// exceeds `out_stride`.
    pub fn lora_add_b_bf16(
        &self,
        batch: &mut B::Batch,
        mid: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        params: LoraParams,
    ) -> Result<()> {
        let Some(k) = &self.p4.lora_add_b_bf16 else {
            return Err(BackendError::InvalidArgs {
                kernel: "lora_add_b_bf16_native",
                reason: "LoRA kernels unavailable on this backend".to_owned(),
            });
        };
        if params.s == 0
            || params.rank == 0
            || params.out_dim == 0
            || params.col_offset.saturating_add(params.out_dim) > params.out_stride
        {
            return Err(BackendError::InvalidArgs {
                kernel: "lora_add_b_bf16_native",
                reason: format!(
                    "invalid LoRA B shape s={} rank={} out_dim={} col_offset={} out_stride={}",
                    params.s, params.rank, params.out_dim, params.col_offset, params.out_stride
                ),
            });
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, mid)?;
        batch.set_buffer(1, b)?;
        batch.set_buffer(2, y)?;
        batch.set_bytes(3, &params)?;
        let grid_x = (params.out_dim as usize).div_ceil(256);
        batch.dispatch_threadgroups((grid_x, params.s as usize, 1), (256, 1, 1))
    }
}

#[cfg(all(test, target_os = "macos"))]
mod metal3_moe_tests {
    use tensa_core::{Backend as _, CommandList as _, DeviceBuffer as _, Placement};
    use tensa_metal::MetalContext;

    use super::{MoeParams, Qwen4Kernels};

    fn f32_to_bf16_bits(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    fn bf16_bits_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    #[test]
    fn test_should_match_moe_split_and_clamp_extreme_bf16_on_metal3() {
        let Ok(ctx) = MetalContext::new_metal3() else {
            return;
        };
        let pipes = Qwen4Kernels::load(&ctx).expect("load Metal 3 Qwen4Kernels");

        // Exercise `S = 256` so `grouped_moe_m_tile_splits` dispatches `m_splits = 2` across
        // hot expert buckets on Metal 3 `simdgroup_half8x8`.
        const S: usize = 256;
        const D: usize = 64;
        const I: usize = 64;
        const E: usize = 4;
        const TOP_K: usize = 2;
        const G: usize = 64;

        let mut x_bf16 = vec![f32_to_bf16_bits(0.5); S * D];
        // Inject extreme BF16 activations exceeding FP16 max (65504.0) to verify clamping
        // prevents `inf * 0 = NaN` in Metal 3 `simdgroup_half8x8`.
        for (c, slot) in x_bf16.iter_mut().enumerate().take(D) {
            *slot = f32_to_bf16_bits(if c % 2 == 0 { 100_000.0 } else { -100_000.0 });
        }
        let mut top_idx = vec![0_u32; S * TOP_K];
        let mut top_w = vec![0.5_f32; S * TOP_K];
        for t in 0..S {
            // Skew heavily onto expert 0 so expert 0 gets `S = 256` tokens (`8` M-tiles) across
            // both `tgid.y` splits while experts 1..3 remain lighter.
            top_idx[t * TOP_K] = 0;
            top_idx[t * TOP_K + 1] = ((t % (E - 1)) + 1) as u32;
            top_w[t * TOP_K] = 0.6;
            top_w[t * TOP_K + 1] = 0.4;
        }

        let w_bytes_gu = vec![0x21_u8; E * I * (D / 2)];
        let s_bf16_gu = vec![f32_to_bf16_bits(0.0625); E * I * (D / G)];
        let b_bf16_gu = vec![f32_to_bf16_bits(-0.125); E * I * (D / G)];
        let w_bytes_dn = vec![0x12_u8; E * D * (I / 2)];
        let s_bf16_dn = vec![f32_to_bf16_bits(0.0625); E * D * (I / G)];
        let b_bf16_dn = vec![f32_to_bf16_bits(-0.125); E * D * (I / G)];
        let shared_out = vec![f32_to_bf16_bits(0.25); S * D];
        let shared_gate = vec![f32_to_bf16_bits(0.0); S];

        let x_buf = ctx.buffer_from_slice(&x_bf16).expect("x");
        let idx_buf = ctx.buffer_from_slice(&top_idx).expect("idx");
        let w_buf = ctx.buffer_from_slice(&top_w).expect("w");
        let gw = ctx.buffer_from_slice(&w_bytes_gu).expect("gw");
        let gs = ctx.buffer_from_slice(&s_bf16_gu).expect("gs");
        let gb = ctx.buffer_from_slice(&b_bf16_gu).expect("gb");
        let uw = ctx.buffer_from_slice(&w_bytes_gu).expect("uw");
        let us = ctx.buffer_from_slice(&s_bf16_gu).expect("us");
        let ub = ctx.buffer_from_slice(&b_bf16_gu).expect("ub");
        let dw = ctx.buffer_from_slice(&w_bytes_dn).expect("dw");
        let ds = ctx.buffer_from_slice(&s_bf16_dn).expect("ds");
        let db = ctx.buffer_from_slice(&b_bf16_dn).expect("db");
        let sh_out = ctx.buffer_from_slice(&shared_out).expect("sh_out");
        let sh_gate = ctx.buffer_from_slice(&shared_gate).expect("sh_gate");

        let offsets = ctx
            .alloc_buffer((E * 2 + 2) * 4, Placement::Device)
            .expect("offsets");
        let sorted = ctx
            .alloc_buffer(S * TOP_K * 4, Placement::Device)
            .expect("sorted");
        let inter = ctx
            .alloc_buffer(S * TOP_K * I * 2, Placement::Device)
            .expect("inter");
        let expert_out = ctx
            .alloc_buffer(S * TOP_K * D * 2, Placement::Device)
            .expect("expert_out");
        let out_combined = ctx.alloc_buffer(S * D * 2, Placement::Host).expect("out1");
        let out_split = ctx.alloc_buffer(S * D * 2, Placement::Host).expect("out2");

        let params = MoeParams {
            s: S as u32,
            d: D as u32,
            i: I as u32,
            e: E as u32,
            top_k: TOP_K as u32,
            g: G as u32,
        };

        let mut b1 = ctx.begin_concurrent_batch(true).expect("b1");
        pipes
            .moe_grouped_prefill_4b(
                &mut b1,
                x_buf.view(),
                idx_buf.view(),
                w_buf.view(),
                gw.view(),
                gs.view(),
                gb.view(),
                uw.view(),
                us.view(),
                ub.view(),
                dw.view(),
                ds.view(),
                db.view(),
                sh_out.view(),
                sh_gate.view(),
                offsets.view(),
                sorted.view(),
                inter.view(),
                expert_out.view(),
                out_combined.view(),
                params,
            )
            .expect("moe_grouped_prefill_4b");
        b1.commit_and_wait().expect("commit b1");

        let mut b2 = ctx.begin_concurrent_batch(true).expect("b2");
        pipes
            .moe_grouped_routed_4b(
                &mut b2,
                x_buf.view(),
                idx_buf.view(),
                w_buf.view(),
                gw.view(),
                gs.view(),
                gb.view(),
                uw.view(),
                us.view(),
                ub.view(),
                dw.view(),
                ds.view(),
                db.view(),
                offsets.view(),
                sorted.view(),
                inter.view(),
                expert_out.view(),
                params,
            )
            .expect("moe_grouped_routed_4b");
        pipes
            .moe_finish_shared(
                &mut b2,
                expert_out.view(),
                sh_out.view(),
                sh_gate.view(),
                out_split.view(),
                params,
            )
            .expect("moe_finish_shared");
        b2.commit_and_wait().expect("commit b2");

        let got1: Vec<u16> = out_combined.to_vec().expect("read out1");
        let got2: Vec<u16> = out_split.to_vec().expect("read out2");
        assert_eq!(
            got1, got2,
            "split routed + finish_shared must match prefill"
        );
        for (idx, &bits) in got1.iter().enumerate() {
            let v = bf16_bits_to_f32(bits);
            assert!(
                v.is_finite(),
                "non-finite MoE output at index {idx} (bits={bits:#06x})"
            );
        }
    }
}
