//! Backend conformance suite for `qwen4-rs` (`clade:DES-439` §7).
//!
//! Every check is generic over [`Backend`] and compares the backend's kernels, weight
//! transforms, and scratch arena against the pure-Rust `qwen4-rs-reference` oracle. A backend
//! crate runs the whole suite on its device with one line in an integration test:
//!
//! ```ignore
//! qwen4_rs_conformance::conformance_suite!(tensa_metal::MetalContext);
//! ```
//!
//! Each check returns an error instead of panicking, so a failure names the kernel and the
//! worst mismatch.
#![forbid(unsafe_code)]

pub mod kernels;
pub mod quant;
pub mod support;
pub mod weights;

pub use tensa_qwen4_backend::{Backend, Qwen4Backend};

/// Expands to one `#[test]` per conformance check, each opening `$backend` on the default device.
///
/// Attributes before the backend type apply to every generated test, e.g.
/// `conformance_suite!(#[ignore = "requires an NVIDIA GPU"] tensa_cuda::CudaContext);`
/// for a backend whose device the default test host may lack.
#[macro_export]
macro_rules! conformance_suite {
    ($(#[$meta:meta])* $backend:ty) => {
        $crate::conformance_suite!(@checks [$(#[$meta])*] $backend;
            test_should_match_reference_for_fused_256_expert_moe_s1_and_s3 => kernels::should_match_reference_for_fused_256_expert_moe_s1_and_s3,
            test_should_match_reference_for_hc_gdn_qsa_and_argmax => kernels::should_match_reference_for_hc_gdn_qsa_and_argmax,
            test_should_match_qmv_for_sorted_grouped_moe_prefill_s64 => kernels::should_match_qmv_for_sorted_grouped_moe_prefill_s64,
            test_should_match_flash_decoding_for_gqa8_prefill_qsa => kernels::should_match_flash_decoding_for_gqa8_prefill_qsa,
            test_should_match_contiguous_bit_for_bit_for_paged_qsa_with_scrambled_pages => kernels::should_match_contiguous_bit_for_bit_for_paged_qsa_with_scrambled_pages,
            test_should_match_bf16_within_tolerance_for_int8_indexer_and_q4_paged_qsa => kernels::should_match_bf16_within_tolerance_for_int8_indexer_and_q4_paged_qsa,
            test_should_compact_quant_rows_and_remap_sampler_and_grammar_mask => kernels::should_compact_quant_rows_and_remap_sampler_and_grammar_mask,
            test_should_match_4bit_ple_lookup_with_3bit_requantized_ple => kernels::should_match_4bit_ple_lookup_with_3bit_requantized_ple,
            test_should_match_reference_for_small_m_fused_hc_shared_and_dedup_moe => kernels::should_match_reference_for_small_m_fused_hc_shared_and_dedup_moe,
            test_should_match_unfused_for_decode_fused_hc_moe_and_multiblock_argmax => kernels::should_match_unfused_for_decode_fused_hc_moe_and_multiblock_argmax,
            test_should_reject_zero_compress_ratio_and_grid_overflow_in_ops => kernels::should_reject_zero_compress_ratio_and_grid_overflow_in_ops,
            test_should_match_reference_quantized_matmul_across_all_bits_groups_and_m_regimes => quant::should_match_reference_quantized_matmul_across_all_bits_groups_and_m_regimes,
            test_should_replay_recurring_batch_with_new_inputs_and_bindings => quant::should_replay_recurring_batch_with_new_inputs_and_bindings,
            test_should_reject_zero_group_size_and_overflow_in_slice_rows_view => weights::should_reject_zero_group_size_and_overflow_in_slice_rows_view,
            test_should_requantize_8bit_to_6bit_4bit_3bit_on_gpu_accurately => weights::should_requantize_8bit_to_6bit_4bit_3bit_on_gpu_accurately,
            test_should_return_allocation_error_on_arena_new_and_reserve_overflow => weights::should_return_allocation_error_on_arena_new_and_reserve_overflow,
        );
    };
    (@checks $attrs:tt $backend:ty; $($test:ident => $module:ident::$check:ident,)+) => {
        $($crate::conformance_suite!(@check $attrs $backend; $test => $module::$check);)+
    };
    (@check [$($attr:tt)*] $backend:ty; $test:ident => $module:ident::$check:ident) => {
        #[test]
        $($attr)*
        fn $test() -> ::anyhow::Result<()> {
            $crate::$module::$check(&<$backend as $crate::Backend>::open()?)
        }
    };
}
