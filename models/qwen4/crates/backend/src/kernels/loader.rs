//! Kernel library loading and pipeline initialization for [`Qwen4Kernels`].

use tensa_core::{KernelLibrary, Placement, Result};
use tensa_ops::SharedGgufMoeOps;

use super::{
    ARGMAX_MULTIBLOCK_BLOCKS, BatchedSlotKernels, DFlash2Kernels, FUSED_ATOMIC_MAX_S,
    GgufMoeKernels, LM_HEAD_ARGMAX_TILES, MarlinKernels, MxfpKernels, P4AdvancedKernels,
    QuantKernels, Qwen4Kernels, SpecTreeKernels, VisionKernels,
};
use crate::qwen4_backend::Qwen4Backend;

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
