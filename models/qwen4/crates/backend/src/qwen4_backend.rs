//! Qwen4-specific backend contract (`Qwen4Backend`), launch heuristics (`LaunchTuning`,
//! `SimdgroupRows`), and Metal / CUDA kernel library bindings (`clade:RFC-109`, `clade:DES-439`).

use tensa_core::{Backend, BackendError, Result};

/// Qwen4-specific launch heuristics consulted by [`crate::Qwen4Kernels`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchTuning {
    /// `m == 1` projections with at most this many output rows use the one-row-per-SIMD-group
    /// matrix-vector kernel, which launches 4x more threadgroups to keep wide GPUs busy.
    pub narrow_qmv_max_n: u32,
    /// Minimum input width for the narrow matrix-vector kernel (`0` disables the floor).
    pub narrow_qmv_min_k: u32,
    /// SIMD groups of one threadgroup splitting the input dimension of an `m == 1` projection in
    /// the narrow range (`qmv_splitk_*`).
    pub qmv_split_k_warps: u32,
    /// Output rows per SIMD group of the warp-per-rows decode kernels.
    pub rows: SimdgroupRows,
    /// Open decode and MTP batches with `concurrent: true` so backends with DAG graphs (CUDA)
    /// overlap independent kernels between explicit barriers.
    pub concurrent_decode: bool,
    /// Fuse HC deferred inject + grouped RMSNorm + `hc.down` into one kernel (`S = 1..=4`).
    pub fuse_hc_inject_norm_down: bool,
    /// Fuse MoE router matvec + top-k softmax into one multi-block kernel (`S <= 16`).
    pub fuse_moe_router_topk: bool,
    /// Fuse `shared_expert.down_proj` into `moe_down_combine_4b` (`S = 1..=4`).
    pub fuse_moe_shared_down: bool,
    /// Use multi-block argmax over large vocabularies (`S <= 16`).
    pub multiblock_argmax: bool,
    /// Fuse `S == 1` affine `lm_head` projection + Stage-1 Tile-Argmax into 256 persistent
    /// threadgroups (`true` on narrow 10–20 core Apple Silicon dies; `false` on wide 30–80 core
    /// Max/Ultra GPUs where full-grid `qmv_affine + 2-stage argmax` reaches higher DRAM bandwidth
    /// without wave-tail imbalance).
    pub fuse_lm_head_argmax: bool,
    /// Minimum batch/sequence length `S` where `encode_moe_block` switches from direct per-slot
    /// MoE kernels to expert-grouped sorted prefill MoE (`8` on Metal NAX, `64` on CUDA where
    /// direct MoE is much faster for `batch = 1..=32` continuous batching).
    pub grouped_moe_min_s: u32,
    /// Minimum row count `M` where `qmv_or_qmm` switches from warp-per-row `qmm_small_m` to
    /// hardware matrix-unit `qmm_tiled` (`9` on Metal, `5` on CUDA SM80+ Tensor Cores).
    pub tiled_qmm_min_m: u32,
    /// Minimum output width `N` where `qmm_tiled` (64-col tiles) saturates the GPU SMs; narrower
    /// shapes with `M >= 5` stay on warp-per-row `qmm_small_m` or `qmm_splitk_small_m` (`0` on
    /// Metal, `4096` on wide CUDA GPUs).
    pub tiled_qmm_min_n: u32,
    /// Rows per SIMD group computed by `qmm_small_m` (`2` on Metal, `1` on wide CUDA GPUs).
    pub small_m_nr: u32,
    /// Maximum output width `N` for `qmm_splitk_small_m` (`0` disables; `512` on wide CUDA GPUs
    /// covers `hc.down` N=260 and `shared_gate` N=1 across all `M >= 5`).
    pub splitk_small_m_max_n: u32,
    /// Output rows per threadgroup for `moe_grouped_gate_up_swiglu_4b` (`64` on Metal NAX, `8` on
    /// CUDA register-resident warp-per-row grouped MoE).
    pub grouped_moe_gate_up_bn: u32,
    /// Output rows per threadgroup for `moe_grouped_down_4b` (`64` on Metal NAX, `32` on CUDA
    /// register-resident half-warp-per-row grouped MoE).
    pub grouped_moe_down_bn: u32,
    /// Use compact active-expert list (`expert_offsets[E+1..]`) and `grid.z = min(E, S*top_k)` in
    /// `moe_grouped_prefill_4b`.
    pub grouped_moe_compact_experts: bool,
    /// Split hot routed MoE experts across `grid.y` M-tiles for large prefill batches (`S >= 256`)
    /// when the backend's grouped MoE kernels support `tgid.y`/`num_tgs.y` striding (`true` on
    /// Metal, `false` on CUDA, `clade:DES-566`).
    pub grouped_moe_m_tile_splits: bool,
    /// Maximum `S` where `moe_grouped_prefill_4b` dispatches zero-TG-memory compact active-expert
    /// QMV kernels (`moe_compact_qmv_gate_up_4b` / `moe_compact_qmv_down_4b`) instead of tiled NAX
    /// `moe_grouped_*` (`15` on Metal so `S = 2..15` avoids NAX 16x32 padding waste, `0` on CUDA).
    pub compact_moe_qmv_max_s: u32,
    /// Maximum `S` where fused small-M HC (`hc_up_post_mix_small_m_*`) and MoE shared expert
    /// (`moe_shared_gate_up_swiglu_small_m_*`) kernels handle `5 <= S <= small_m_fused_max_s`
    /// (`16` on Metal, `0` on CUDA).
    pub small_m_fused_max_s: u32,
    /// Use Metal 4 NAX tight-M `qmm_nax8` (`BM=8`) / `qmm_nax16` (`BM=16`) kernels for
    /// `5 <= M <= 16` wide projections (`N >= tiled_qmm_min_n`) instead of scalar `qmm_small_m`
    /// or padded `64x64` `qmm_tiled` (`true` on Metal 4 NAX, `false` otherwise).
    pub nax_cb_qmm: bool,
    /// Use SM80+ BF16 Tensor Core `qmm_tc16`/`qmm_tc32` (`BN=16, BK=128`, 2-stage SMEM, optional
    /// Split-K) for continuous batching `5 <= M <= 32, N > 32` (`true` on SM80+ CUDA, `false` on
    /// Metal).
    pub tc_cb_qmm: bool,
    /// Use indirect GPU pointer-table batched kernels for per-slot GDN/QSA/PLE decode steps so
    /// continuous batching emits ONE launch per layer with ZERO per-step CUDA Graph node updates
    /// (`true` on CUDA, `false` on Metal).
    pub batched_slot_tables: bool,
    /// Repack eligible 4-bit and 8-bit linear/MoE weights on GPU into SM80+ Marlin Zero-SMEM
    /// register-direct MMA layout and use persistent dynamic non-empty MoE task queues
    /// (`true` on SM80+ CUDA, `false` on Metal).
    pub marlin_sm80: bool,
    /// GPU multiprocessor count (`sm_count` on CUDA, `0` on Metal), used to size Split-K and
    /// persistent MoE grids cleanly without hardcoding A100-only constants.
    pub sm_count: u32,
}

/// Output rows each SIMD group computes in Qwen4's warp-per-rows decode kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimdgroupRows {
    /// `moe_router_matvec_bf16_native` router logits.
    pub moe_router: u32,
    /// `moe_gate_up_swiglu_qmv_4b` intermediate rows (one gate and one up row each).
    pub moe_gate_up: u32,
    /// `moe_down_combine_qmv_4b` output rows.
    pub moe_down: u32,
    /// `moe_shared_gate_up_swiglu_*` activation rows (one gate and one up row each).
    pub moe_shared: u32,
    /// `hc_up_post_mix_*` output columns, indexed by token count `S - 1` for `S = 1..=4`.
    pub hc_up: [u32; 4],
}

impl LaunchTuning {
    /// Whether an `m == 1` projection of shape `[out_dim, in_dim]` should use the narrow kernel.
    #[must_use]
    pub const fn prefer_narrow_qmv(self, out_dim: u32, in_dim: u32) -> bool {
        out_dim <= self.narrow_qmv_max_n && in_dim >= self.narrow_qmv_min_k
    }
}

/// Extension of [`tensa_core::Backend`] supplying Qwen4's kernel library and launch heuristics.
pub trait Qwen4Backend: Backend {
    /// Loads Qwen4's compiled shader/kernel library onto this GPU device context.
    ///
    /// # Errors
    ///
    /// Returns [`tensa_core::BackendError::Pipeline`] if kernel loading or compilation fails.
    fn load_qwen4_library(&self) -> Result<Self::Library>;

    /// Loads the shared `tensa-ops` shader/kernel library (used for native GGUF 3D MoE Top-K
    /// kernels when loading Qwen4 GGUF checkpoints).
    ///
    /// # Errors
    ///
    /// Returns [`tensa_core::BackendError::Pipeline`] if kernel loading or compilation fails, or
    /// if this backend does not bundle `tensa-ops` GGUF MoE shaders.
    fn load_tensa_ops_library(&self) -> Result<Self::Library> {
        Err(BackendError::Pipeline {
            name: "tensa_ops".to_owned(),
            reason: "backend does not provide a tensa-ops kernel library".to_owned(),
        })
    }

    /// Qwen4 launch heuristics tuned for this device.
    fn launch_tuning(&self) -> LaunchTuning;
}

#[cfg(target_os = "macos")]
mod metal_impl {
    use tensa_core::Result;
    use tensa_metal::{GpuProfile, MetalContext, MetalLibrary};

    use super::{LaunchTuning, Qwen4Backend, SimdgroupRows};

    include!(concat!(env!("OUT_DIR"), "/qwen4_metallib.rs"));

    /// Computes Qwen4 Metal launch heuristics from the detected Apple Silicon GPU profile.
    #[must_use]
    pub const fn metal_launch_tuning(profile: GpuProfile) -> LaunchTuning {
        let narrow_qmv_max_n = if profile.is_ultra {
            2048
        } else if profile.is_max {
            1024
        } else {
            512
        };
        LaunchTuning {
            narrow_qmv_max_n,
            narrow_qmv_min_k: if profile.is_wide_gpu { 0 } else { 4096 },
            qmv_split_k_warps: 1,
            rows: SimdgroupRows {
                moe_router: if profile.is_wide_gpu { 1 } else { 4 },
                moe_gate_up: 2,
                moe_down: 4,
                moe_shared: 2,
                hc_up: [4, 4, 4, 2],
            },
            concurrent_decode: true,
            fuse_hc_inject_norm_down: false,
            fuse_moe_router_topk: false,
            fuse_moe_shared_down: !profile.has_nax,
            multiblock_argmax: true,
            fuse_lm_head_argmax: !profile.is_wide_gpu,
            grouped_moe_min_s: if profile.has_nax { 4 } else { 17 },
            tiled_qmm_min_m: 9,
            tiled_qmm_min_n: 1024,
            small_m_nr: 2,
            splitk_small_m_max_n: 0,
            grouped_moe_gate_up_bn: 64,
            grouped_moe_down_bn: 64,
            grouped_moe_compact_experts: true,
            grouped_moe_m_tile_splits: true,
            compact_moe_qmv_max_s: 16,
            small_m_fused_max_s: 16,
            nax_cb_qmm: profile.has_nax
                && (cfg!(has_metal4_metallib) || cfg!(has_metal41_metallib)),
            tc_cb_qmm: false,
            batched_slot_tables: true,
            marlin_sm80: false,
            sm_count: 0,
        }
    }

    impl Qwen4Backend for MetalContext {
        fn load_qwen4_library(&self) -> Result<MetalLibrary> {
            self.load_tiered_library(&QWEN4_METALLIB)
        }

        fn load_tensa_ops_library(&self) -> Result<MetalLibrary> {
            self.load_tiered_library(&tensa_ops::TENSA_OPS_METALLIB)
        }

        fn launch_tuning(&self) -> LaunchTuning {
            metal_launch_tuning(self.gpu_profile())
        }
    }

    #[cfg(test)]
    mod tests {
        use tensa_core::MetalTier;
        use tensa_metal::{GpuProfile, MetalContext};

        use super::{Qwen4Backend, metal_launch_tuning};

        #[test]
        fn test_should_derive_qwen4_metal_launch_tuning_from_gpu_profile() {
            let m1_ultra = GpuProfile::from_device_caps("Apple M1 Ultra", false, false);
            let t1 = metal_launch_tuning(m1_ultra);
            assert_eq!(t1.narrow_qmv_max_n, 2048);
            assert!(t1.prefer_narrow_qmv(2048, 2048));
            assert!(!t1.prefer_narrow_qmv(4096, 2048));
            assert_eq!(t1.rows.moe_router, 1);
            assert!(t1.fuse_moe_shared_down);
            assert!(!t1.fuse_lm_head_argmax);
            assert_eq!(t1.grouped_moe_min_s, 17);

            let m2_max = GpuProfile::from_device_caps("Apple M2 Max", true, false);
            let t2 = metal_launch_tuning(m2_max);
            assert_eq!(t2.narrow_qmv_max_n, 1024);
            assert!(t2.grouped_moe_m_tile_splits);
            assert!(t2.prefer_narrow_qmv(1024, 2048));
            assert!(!t2.prefer_narrow_qmv(2048, 2048));
            assert_eq!(t2.rows.moe_router, 1);
            assert!(t2.fuse_moe_shared_down);
            assert!(!t2.fuse_lm_head_argmax);
            assert_eq!(t2.grouped_moe_min_s, 17);

            let m5_pro = GpuProfile::from_device_caps("Apple M5 Pro", true, true);
            let t5 = metal_launch_tuning(m5_pro);
            assert_eq!(t5.narrow_qmv_max_n, 512);
            assert!(t5.prefer_narrow_qmv(260, 8192));
            assert!(!t5.prefer_narrow_qmv(512, 2048));
            assert_eq!(t5.rows.moe_router, 4);
            assert!(!t5.fuse_moe_shared_down);
            assert!(t5.fuse_lm_head_argmax);
            assert_eq!(t5.grouped_moe_min_s, 4);
        }

        #[test]
        fn test_should_load_qwen4_metal3_library_on_host() {
            let Ok(ctx) = MetalContext::new_metal3() else {
                return;
            };
            let lib = ctx
                .load_qwen4_library()
                .expect("portable Metal 3 Qwen4 library must load on macOS 14+");
            assert_eq!(lib.tier(), MetalTier::Metal3);
            assert!(lib.has_function("qmm_tiled_4b"));
            assert!(lib.has_function("moe_grouped_gate_up_swiglu_4b"));
            assert!(lib.has_function("gdn_step_norm_gated_solo_native"));
            assert!(lib.has_function("gdn_step_norm_gated_solo_int8_native"));
            assert!(lib.has_function("moe_router_matvec_bf16_wide_native"));
        }
    }
}

/// Shared NVRTC prelude for Qwen4 and downstream kernels such as Fish Audio.
#[cfg(feature = "cuda")]
pub const CUDA_PRELUDE: &str = include_str!("../kernels/common.cuh");

#[cfg(feature = "cuda")]
mod cuda_impl {
    use tensa_core::{CudaSourceBundle, Result};
    use tensa_cuda::{CudaContext, CudaLibrary};

    use super::{LaunchTuning, Qwen4Backend, SimdgroupRows};

    const NARROW_QMV_BLOCKS_PER_SM: u32 = 4;
    const QMV_SPLIT_K_WARPS: u32 = 4;

    /// Embedded Qwen4 CUDA C++ kernel bundle compiled via NVRTC on first load.
    pub const QWEN4_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
        name: "qwen4_kernels.cu",
        prelude_name: "common.cuh",
        prelude: super::CUDA_PRELUDE,
        sources: &[
            ("qmv_affine.cu", include_str!("../kernels/qmv_affine.cu")),
            ("marlin_ops.cu", include_str!("../kernels/marlin_ops.cu")),
            ("requantize.cu", include_str!("../kernels/requantize.cu")),
            ("hc_ops.cu", include_str!("../kernels/hc_ops.cu")),
            ("gdn_ops.cu", include_str!("../kernels/gdn_ops.cu")),
            ("mtp_ops.cu", include_str!("../kernels/mtp_ops.cu")),
            ("moe_ops.cu", include_str!("../kernels/moe_ops.cu")),
            ("qsa_ops.cu", include_str!("../kernels/qsa_ops.cu")),
            ("qsa_indexer.cu", include_str!("../kernels/qsa_indexer.cu")),
            ("dflash2_ops.cu", include_str!("../kernels/dflash2_ops.cu")),
            ("vision_ops.cu", include_str!("../kernels/vision_ops.cu")),
            (
                "ple_and_sample.cu",
                include_str!("../kernels/ple_and_sample.cu"),
            ),
            ("sampler.cu", include_str!("../kernels/sampler.cu")),
        ],
    };

    impl Qwen4Backend for CudaContext {
        fn load_qwen4_library(&self) -> Result<CudaLibrary> {
            self.load_source_bundle(&QWEN4_CUDA_BUNDLE)
        }

        fn load_tensa_ops_library(&self) -> Result<CudaLibrary> {
            self.load_source_bundle(&tensa_ops::TENSA_OPS_CUDA_BUNDLE)
        }

        fn launch_tuning(&self) -> LaunchTuning {
            LaunchTuning {
                narrow_qmv_max_n: self
                    .sm_count()
                    .saturating_mul(16 * NARROW_QMV_BLOCKS_PER_SM),
                narrow_qmv_min_k: 0,
                qmv_split_k_warps: QMV_SPLIT_K_WARPS,
                rows: SimdgroupRows {
                    moe_router: 1,
                    moe_gate_up: 1,
                    moe_down: 1,
                    moe_shared: 1,
                    hc_up: [1; 4],
                },
                concurrent_decode: true,
                fuse_hc_inject_norm_down: true,
                fuse_moe_router_topk: true,
                fuse_moe_shared_down: true,
                multiblock_argmax: true,
                fuse_lm_head_argmax: false,
                grouped_moe_min_s: 8,
                tiled_qmm_min_m: 5,
                tiled_qmm_min_n: 4096,
                small_m_nr: 1,
                splitk_small_m_max_n: 32,
                grouped_moe_gate_up_bn: 8,
                grouped_moe_down_bn: 32,
                grouped_moe_compact_experts: true,
                grouped_moe_m_tile_splits: false,
                compact_moe_qmv_max_s: 0,
                small_m_fused_max_s: 0,
                nax_cb_qmm: false,
                tc_cb_qmm: self.compute_capability().0 >= 8,
                batched_slot_tables: true,
                marlin_sm80: self.compute_capability().0 >= 8,
                sm_count: self.sm_count(),
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::QWEN4_CUDA_BUNDLE;

        #[test]
        fn test_should_assemble_qwen4_cuda_translation_unit_cleanly() {
            let unit = QWEN4_CUDA_BUNDLE.translation_unit();
            assert!(!unit.contains("#include \"common.cuh\""));
            assert!(unit.contains("dflash_attn_gqa_bf16"));
            assert!(unit.contains("dflash_bf16_gemm"));
            assert!(unit.contains("moe_gate_up_swiglu_qmv_4b_paged"));
            assert!(unit.contains("moe_down_combine_qmv_4b_paged"));
            // V4-P6 P3/P4/v4 CUDA kernel parity checks:
            for kernel_name in [
                "gpu_tree_verify_sample_w8_native",
                "logits_apply_tree_delta_penalties_native",
                "gdn_conv_state_rollback_rows_native",
                "ple_state_rollback_rows_native",
                "ple_ngram_hash_lookup_tree_w8_native",
                "ple_short_conv_add_tree_w8_native",
                "qsa_indexer_update_blocks_rows_native",
                "qsa_indexer_topk_chunk_stage1_native",
                "qsa_indexer_topk_chunk_stage2_native",
                "gdn_conv_silu_qknorm_gbeta_tree_w8_native",
                "gdn_gated_delta_step_tree_w8_native",
                "gdn_gated_delta_step_int8_tree_w8_native",
                "gdn_gated_delta_replay_rows_native",
                "gdn_gated_delta_replay_rows_int8_native",
                "qsa_qk_norm_rope_kv_write_tree_w8_native",
                "qsa_dense_sdpa_gated_tree_w8_native",
                "qsa_compact_tree_kv_native",
                "qsa_kv_quantize_q8_native",
                "qsa_kv_dequantize_q8_native",
                "moe_gate_up_swiglu_qmv_3b",
                "moe_down_combine_qmv_3b",
                "lora_project_a_bf16_native",
                "lora_add_b_bf16_native",
                "qsa_dense_sdpa_splitkv_s1_native",
                "qsa_indexed_sdpa_splitkv_s1_native",
                "qsa_sdpa_splitkv_reduce_gated_native",
                "vision_bf16_gemm_bias_native",
                "vision_pos_interp_add_bf16_native",
                "vision_layernorm_bf16_native",
                "vision_qkv_rope2d_split_bf16_native",
                "vision_bidir_flash_attn_bf16_native",
                "vision_scatter_hc_tile_bf16_native",
                "qsa_qk_norm_mrope_kv_write_native",
                "qsa_qk_norm_rope_offset_kv_write_native",
                "qsa_indexer_update_blocks_mrope_native",
                "qsa_indexer_prep_q_mrope_native",
            ] {
                assert!(
                    unit.contains(kernel_name),
                    "CUDA translation unit missing ported kernel `{kernel_name}`"
                );
            }
            for &(name, _) in QWEN4_CUDA_BUNDLE.sources {
                assert!(unit.contains(&format!("#line 1 \"{name}\"")));
            }
        }
    }
}
