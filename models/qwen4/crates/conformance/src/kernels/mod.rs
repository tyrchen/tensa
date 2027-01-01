//! Kernel-level conformance checks: every fused Qwen4 kernel against the `qwen4-rs-reference`
//! CPU oracle.

mod attention;
mod decode_fused;
mod moe;
mod paged_qsa;

pub use attention::{
    should_compact_quant_rows_and_remap_sampler_and_grammar_mask,
    should_match_4bit_ple_lookup_with_3bit_requantized_ple,
    should_match_flash_decoding_for_gqa8_prefill_qsa,
    should_match_reference_for_hc_gdn_qsa_and_argmax,
};
pub use decode_fused::{
    should_match_unfused_for_decode_fused_hc_moe_and_multiblock_argmax,
    should_reject_zero_compress_ratio_and_grid_overflow_in_ops,
};
pub use moe::{
    should_match_qmv_for_sorted_grouped_moe_prefill_s64,
    should_match_reference_for_fused_256_expert_moe_s1_and_s3,
    should_match_reference_for_small_m_fused_hc_shared_and_dedup_moe,
};
pub use paged_qsa::{
    should_match_bf16_within_tolerance_for_int8_indexer_and_q4_paged_qsa,
    should_match_contiguous_bit_for_bit_for_paged_qsa_with_scrambled_pages,
};
use qwen4_rs_reference as reference;

/// Rounds to bf16 precision (the dtype every intermediate GPU buffer stores).
pub(super) fn rb(v: f32) -> f32 {
    reference::bf16::round(v)
}
