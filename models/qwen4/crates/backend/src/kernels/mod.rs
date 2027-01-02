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
mod dflash_dispatch;
mod gdn;
mod gdn_batched;
mod hc;
mod hc_mix;
mod loader;
mod marlin;
mod marlin_dispatch;
mod moe_decode;
mod moe_grouped;
mod mxfp_ops;
mod ple;
mod qmv_mxfp;
mod qsa_dense;
mod qsa_indexed;
mod quant;
mod sampler;
mod spec_tree;
#[cfg(all(test, target_os = "macos"))]
mod tests;
mod vision;
mod vision_dispatch;

use dflash2_ops::DFlash2Kernels;
use marlin::MarlinKernels;
pub use marlin::{MarlinView, MarlinWeight};
use mxfp_ops::MxfpKernels;
use quant::QuantKernels;
use tensa_core::{Backend, KernelLibrary, Placement, Result};
use tensa_ops::{ActivationDType, SharedDenseBf16Ops, SharedGgufMoeOps, SharedInferOps};
use vision::VisionKernels;

use crate::qwen4_backend::LaunchTuning;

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

/// Owned `tensa-ops` library + shared generic inference/dense/GGUF-MoE pipelines.
#[derive(Debug)]
pub(crate) struct SharedOps<B: Backend> {
    _library: B::Library,
    pub(crate) dense_bf16: SharedDenseBf16Ops<B>,
    pub(crate) infer_bf16: SharedInferOps<B>,
    pub(crate) argmax_stage1_bf16: B::Kernel,
    pub(crate) gguf_moe: Option<SharedGgufMoeOps<B>>,
}

impl<B: Backend> SharedOps<B> {
    pub(crate) fn from_library(
        dev: &B,
        library: B::Library,
        enable_gguf_moe: bool,
    ) -> Result<Self> {
        let dense_bf16 = SharedDenseBf16Ops::from_library(dev, &library)?;
        let infer_bf16 = SharedInferOps::from_library(&library, ActivationDType::Bf16)?;
        let argmax_stage1_bf16 = library.kernel("infer_argmax_stage1_bf16")?;
        let gguf_moe = if enable_gguf_moe {
            Some(SharedGgufMoeOps::from_library(&library)?)
        } else {
            None
        };
        Ok(Self {
            _library: library,
            dense_bf16,
            infer_bf16,
            argmax_stage1_bf16,
            gguf_moe,
        })
    }
}

/// Every kernel of the Qwen4 forward pass, MTP speculative decoding, sampling, and load-time
/// re-quantization, loaded from backend `B` and launched through its [`KernelEncoder`].
#[derive(Debug)]
pub struct Qwen4Kernels<B: Backend> {
    /// Owned Qwen4 shader/kernel library backing these handles.
    library: B::Library,
    /// Shared `tensa-ops` pipelines (`dense_bf16`, `infer_bf16`, and optional GGUF 3D MoE).
    pub(crate) ops: Option<SharedOps<B>>,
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
    /// Optional Stage-2 barrier-synchronized multi-block BF16 argmax (Metal, portable M1–M5+;
    /// paired with `tensa-ops` `infer_argmax_stage1_bf16` or fused `lm_head_argmax_qmv`).
    pub argmax_bf16_stage2: Option<B::Kernel>,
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
    pub fn has_gguf_moe(&self) -> bool {
        self.ops.as_ref().is_some_and(|o| o.gguf_moe.is_some())
    }

    /// Returns `true` when equal-width `W <= 8` speculative tree-verify kernels are loaded.
    #[must_use]
    pub const fn has_spec_tree_w8(&self) -> bool {
        self.spec_tree.is_some()
    }

    /// Returns `true` when portable 3-bit g64 routed MoE decode kernels (`TENSA_MOE_BITS=3`,
    /// `clade:DES-477` V4-P5) are loaded.
    #[must_use]
    pub const fn has_moe_3b(&self) -> bool {
        self.p4.moe_gate_up_swiglu_3b.is_some() && self.p4.moe_down_combine_3b.is_some()
    }

    /// Returns `true` when portable `PrefixCache` Q8 QSA KV compression kernels are loaded.
    #[must_use]
    pub const fn has_qsa_kv_q8(&self) -> bool {
        self.p4.qsa_kv_quantize_q8.is_some() && self.p4.qsa_kv_dequantize_q8.is_some()
    }

    /// Returns `true` when lossless stochastic multi-branch tree verification (`W <= 8`) is loaded.
    #[must_use]
    pub const fn has_tree_verify_sample(&self) -> bool {
        self.p4.tree_verify_sample_w8.is_some()
    }

    /// Returns `true` when indirect GPU-pointer paged MoE expert slab kernels are available.
    #[must_use]
    pub const fn has_paged_moe(&self) -> bool {
        self.moe_gate_up_swiglu_4b_paged.is_some() && self.moe_down_combine_4b_paged.is_some()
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

    /// Returns `true` when V5-P5 2-Pass Split-KV FlashDecoding QSA decode kernels are available.
    #[must_use]
    pub const fn has_qsa_splitkv(&self) -> bool {
        self.p4.qsa_dense_splitkv_s1.is_some()
            && self.p4.qsa_indexed_splitkv_s1.is_some()
            && self.p4.qsa_splitkv_reduce.is_some()
            && self.p4.qsa_splitkv_buf.is_some()
    }

    /// Returns `true` when Metal 4.1 NAX FlashAttention QSA prefill kernels are loaded.
    #[must_use]
    pub const fn has_qsa_prefill_nax(&self) -> bool {
        self.p4.qsa_dense_prefill_nax.is_some() && self.p4.qsa_indexed_prefill_nax.is_some()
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

    /// Whether indirect GPU pointer-table batched kernels are available for continuous batching
    /// (collapses per-slot GDN/QSA/PLE launches to ONE launch per layer with zero per-step CUDA
    /// graph parameter updates).
    #[must_use]
    pub const fn has_batched_slot_tables(&self) -> bool {
        self.batched_slots.is_some()
    }

    /// Returns `true` when Mega-Fused Variable-Length Batched GDN Prefill is available on this
    /// backend (`clade:RFC-132`).
    #[must_use]
    pub fn has_gdn_varlen_prefill(&self) -> bool {
        self.batched_slots
            .as_ref()
            .is_some_and(|bs| bs.gdn_varlen_prefill.is_some())
    }

    /// Returns `true` when Mega-Fused 1-Write Optimistic GDN Verify (`STEPS in {2, 3, 4}`) and
    /// Sparse Reject Replay are available on this backend (`clade:RFC-132` P1).
    #[must_use]
    pub fn has_gdn_verify_1write(&self) -> bool {
        self.batched_slots.as_ref().is_some_and(|bs| {
            bs.gdn_fused_verify_1write.is_some() && bs.gdn_reject_replay.is_some()
        })
    }

    /// Whether SM80+ Marlin Zero-SMEM register-direct kernels are available on this backend.
    #[must_use]
    pub const fn has_marlin(&self) -> bool {
        self.marlin.is_some()
    }

    /// Returns `true` when dynamic LoRA hot-mount kernels (`tensa-ops` `SharedInferOps`,
    /// `clade:DES-478` V5-P4) are loaded on this backend.
    #[must_use]
    pub const fn has_lora(&self) -> bool {
        self.ops.is_some()
    }
}
