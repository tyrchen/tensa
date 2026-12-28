//! GPU-first 2-Pass 1 MiB Chunked Online Top-K KL Distillation & Teacher Top-K Extraction
//! (`clade:DES-545` §2.3 #2, D3; `clade:PLAN-125` PR-4.1).
//!
//! Computes exact forward KL divergence loss and exact `d_hidden` / `d_lm_head` gradients over
//! arbitrarily large vocabularies (`V = 151,936+`) using only `~1.05 MiB` of logits scratch
//! memory (reusing [`CceScratch`]) with zero D2H host synchronizations.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, DeviceKind, KernelEncoder, KernelLibrary,
    Placement, Result,
};

use crate::train::{CceScratch, SharedTrainOps};

/// Maximum Top-K sparse teacher entries supported per token by the shared-memory tile kernels.
pub const DISTILL_MAX_TOP_K: usize = 128;

/// Sentinel token ID indicating an unmapped / padded slot in sparse teacher Top-K buffers.
pub const DISTILL_IGNORE_ID: u32 = u32::MAX;

/// `#[repr(C)]` parameters shared 1:1 across Rust, Metal (`distill_kl.metal`), and CUDA
/// (`distill_kl.cu`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistillKlTileParams {
    /// Active sequence chunk rows (`<= chunk_s`).
    pub rows: u32,
    /// Active vocabulary tile columns (`<= chunk_v`).
    pub chunk_v: u32,
    /// Starting vocabulary column index of this tile.
    pub v_offset: u32,
    /// Sparse Top-K entries per token (`1..=128`).
    pub top_k: u32,
    /// Softmax distillation temperature `T > 0`.
    pub temperature: f32,
    /// Optional Gemma-style logit softcapping (`<= 0.0` disables).
    pub softcap: f32,
    /// Non-zero on the first vocabulary tile (`v_offset == 0`).
    pub is_first: u32,
    /// Non-zero when a per-token `subspace_weights[V]` table is active.
    pub has_subspace_weights: u32,
    /// Non-zero to apply Hinton `T^2` loss scaling (and `T` gradient scaling); `0` leaves
    /// unscaled.
    pub scale_by_t2: u32,
    /// Non-zero during teacher Top-K extraction to renormalize extracted Top-K probs to sum to 1.
    pub renormalize_topk: u32,
    /// Non-zero during teacher Top-K finalization to remap teacher token IDs via `vocab_map`.
    pub has_vocab_map: u32,
    /// Length of `vocab_map` when `has_vocab_map != 0`.
    pub vocab_map_len: u32,
}

/// High-level geometry and numerical configuration for
/// [`SharedDistillOps::chunked_topk_kl_bwd_bf16`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkedKlParams {
    /// Total sequence tokens `S`.
    pub seq_len: usize,
    /// Student vocabulary size `V`.
    pub vocab: usize,
    /// Model hidden dimension `D`.
    pub hidden_dim: usize,
    /// Teacher Top-K width `K` (`1..=DISTILL_MAX_TOP_K`).
    pub top_k: usize,
    /// Distillation temperature `T > 0`.
    pub temperature: f32,
    /// Optional logit softcapping (`<= 0.0` disables).
    pub softcap: f32,
    /// Apply standard Hinton `T^2` scaling to loss (and `T` to logit gradients).
    pub scale_by_t2: bool,
    /// If `true`, accumulate into `d_hidden` (`beta = 1.0`); if `false`, overwrite (`beta = 0.0`).
    pub accumulate_d_hidden: bool,
}

/// Tiny per-chunk auxiliary scratchpad (`< 4 KiB`) paired with [`CceScratch`] (`~1.0 MiB`) for
/// zero-materialization chunked Top-K KL distillation.
pub struct DistillScratch<B: Backend> {
    chunk_s: usize,
    stat_rows: usize,
    kl_acc: B::Buffer,
    mass_acc: B::Buffer,
    split_kl: B::Buffer,
    split_mass: B::Buffer,
    dummy_f32: B::Buffer,
    dummy_u32: B::Buffer,
}

impl<B: Backend> fmt::Debug for DistillScratch<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DistillScratch")
            .field("chunk_s", &self.chunk_s)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> DistillScratch<B> {
    /// Allocates auxiliary distillation scratch matching `chunk_s` rows (default `128` -> `< 2
    /// KiB`).
    ///
    /// # Errors
    /// Propagates device allocation errors.
    pub fn allocate(dev: &B, chunk_s: usize) -> Result<Self> {
        if chunk_s == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "DistillScratch::allocate",
                reason: "chunk_s must be positive".to_owned(),
            });
        }
        let is_cuda = dev.caps().kind == DeviceKind::Cuda;
        let stat_rows = if is_cuda && chunk_s >= CceScratch::<B>::DEFAULT_CHUNK_S {
            chunk_s.max(1024)
        } else {
            chunk_s
        };
        let split_bytes = if is_cuda && chunk_s >= CceScratch::<B>::DEFAULT_CHUNK_S {
            (stat_rows * 4 * 4).max(16)
        } else {
            16
        };
        Ok(Self {
            chunk_s,
            stat_rows,
            kl_acc: dev.alloc_buffer((stat_rows * 4).max(16), Placement::Device)?,
            mass_acc: dev.alloc_buffer((stat_rows * 4).max(16), Placement::Device)?,
            split_kl: dev.alloc_buffer(split_bytes, Placement::Device)?,
            split_mass: dev.alloc_buffer(split_bytes, Placement::Device)?,
            dummy_f32: dev.alloc_zeroed_buffer(16, Placement::Device)?,
            dummy_u32: dev.alloc_zeroed_buffer(16, Placement::Device)?,
        })
    }

    /// Allocates auxiliary distillation scratch matching [`CceScratch::DEFAULT_CHUNK_S`].
    ///
    /// # Errors
    /// Propagates device allocation errors.
    pub fn with_defaults(dev: &B) -> Result<Self> {
        Self::allocate(dev, CceScratch::<B>::DEFAULT_CHUNK_S)
    }

    /// Total auxiliary GPU bytes occupied by this scratchpad.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.kl_acc.len_bytes()
            + self.mass_acc.len_bytes()
            + self.split_kl.len_bytes()
            + self.split_mass.len_bytes()
            + self.dummy_f32.len_bytes()
            + self.dummy_u32.len_bytes()
    }
}

/// Pre-compiled GPU/CPU chunked Top-K KL distillation kernels bound to a [`Backend`].
pub struct SharedDistillOps<B: Backend> {
    kl_lse_update_bf16: B::Kernel,
    kl_loss_finalize_f32: B::Kernel,
    kl_dlogits_tile_bf16: B::Kernel,
    teacher_topk_tile_bf16: B::Kernel,
    teacher_topk_finalize_f32: B::Kernel,
    kl_reduce_splits_f32: Option<B::Kernel>,
}

impl<B: Backend> fmt::Debug for SharedDistillOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedDistillOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedDistillOps<B> {
    /// Looks up all distillation kernels from an already-compiled `tensa-ops` library.
    ///
    /// # Errors
    /// Returns [`BackendError`] if any kernel symbol is missing.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Ok(Self {
            kl_lse_update_bf16: library.kernel("distill_kl_lse_update_bf16")?,
            kl_loss_finalize_f32: library.kernel("distill_kl_loss_finalize_f32")?,
            kl_dlogits_tile_bf16: library.kernel("distill_kl_dlogits_tile_bf16")?,
            teacher_topk_tile_bf16: library.kernel("distill_teacher_topk_tile_bf16")?,
            teacher_topk_finalize_f32: library.kernel("distill_teacher_topk_finalize_f32")?,
            kl_reduce_splits_f32: library.kernel("distill_kl_reduce_splits_f32").ok(),
        })
    }

    /// 2-Pass 1 MiB Chunked Top-K KL Divergence forward + backward (`clade:DES-545` §2.3 #2, D3).
    ///
    /// Accumulates into `d_lm_head_f32` (`beta = 1.0`). Use
    /// [`Self::chunked_topk_kl_bwd_bf16_ex`] with `accumulate_d_lm_head = false` on fresh steps
    /// to halve `d_lm_head` HBM traffic.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid temperature/top-K/scratch geometry or
    /// propagates GPU command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_topk_kl_bwd_bf16(
        &self,
        train_ops: &SharedTrainOps<B>,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        teacher_ids: &B::Buffer,
        teacher_probs: &B::Buffer,
        row_weights: &B::Buffer,
        subspace_weights: Option<&B::Buffer>,
        d_hidden: &B::Buffer,
        d_lm_head_f32: Option<&B::Buffer>,
        loss_out: &B::Buffer,
        cce_scratch: &CceScratch<B>,
        distill_scratch: &DistillScratch<B>,
        params: &ChunkedKlParams,
    ) -> Result<()> {
        self.chunked_topk_kl_bwd_bf16_ex(
            train_ops,
            batch,
            hidden,
            lm_head_w,
            teacher_ids,
            teacher_probs,
            row_weights,
            subspace_weights,
            d_hidden,
            d_lm_head_f32,
            loss_out,
            cce_scratch,
            distill_scratch,
            params,
            true,
        )
    }

    /// Extended 2-Pass Chunked Top-K KL Divergence forward + backward supporting write-only
    /// (`accumulate_d_lm_head = false`, `beta = 0.0`) or accumulating (`true`, `beta = 1.0`)
    /// `d_lm_head_f32` projection.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid temperature/top-K/scratch geometry or
    /// propagates GPU command encoding errors.
    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    pub fn chunked_topk_kl_bwd_bf16_ex(
        &self,
        train_ops: &SharedTrainOps<B>,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        teacher_ids: &B::Buffer,
        teacher_probs: &B::Buffer,
        row_weights: &B::Buffer,
        subspace_weights: Option<&B::Buffer>,
        d_hidden: &B::Buffer,
        d_lm_head_f32: Option<&B::Buffer>,
        loss_out: &B::Buffer,
        cce_scratch: &CceScratch<B>,
        distill_scratch: &DistillScratch<B>,
        params: &ChunkedKlParams,
        accumulate_d_lm_head: bool,
    ) -> Result<()> {
        if !params.temperature.is_finite() || params.temperature <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_topk_kl_bwd_bf16",
                reason: "requires finite temperature > 0".to_owned(),
            });
        }
        if !params.softcap.is_finite() {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_topk_kl_bwd_bf16",
                reason: "requires finite softcap".to_owned(),
            });
        }
        if let Some(sw) = subspace_weights
            && sw.len_bytes() < params.vocab * 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_topk_kl_bwd_bf16",
                reason: format!(
                    "subspace_weights buffer too small: {} bytes < {} ({} f32s)",
                    sw.len_bytes(),
                    params.vocab * 4,
                    params.vocab
                ),
            });
        }
        if params.top_k == 0 || params.top_k > DISTILL_MAX_TOP_K {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_topk_kl_bwd_bf16",
                reason: format!(
                    "top_k={} out of supported range 1..={DISTILL_MAX_TOP_K}",
                    params.top_k
                ),
            });
        }
        if params.seq_len == 0 || params.vocab == 0 || params.hidden_dim == 0 {
            return Ok(());
        }

        let s_total = params.seq_len;
        let v_total = params.vocab;
        let d = params.hidden_dim;
        let k = params.top_k;
        let cap_elems = cce_scratch.chunk_s() * cce_scratch.chunk_v();
        let stat_cap = cce_scratch.stat_rows().min(distill_scratch.stat_rows);
        // On CUDA with >= 1 MiB scratch, reshape tile to `512 x eff_cv` (for `S >= 512`) or
        // `256 x eff_cv` (for `S >= 256`) for cuBLASLt Tensor Core saturation and run `v0`-outer /
        // `s0`-inner over `stat_cap` rows so `w_tile`/`dw_tile` stay hot in L2.
        let (eff_cs, eff_cv) = if cce_scratch.is_cuda()
            && stat_cap >= 512
            && cap_elems >= 524_288
            && s_total >= 512
        {
            let cs = 512_usize;
            let cv = ((cap_elems / cs) & !3).max(4);
            (cs, cv)
        } else if cce_scratch.is_cuda() && stat_cap >= 256 && cap_elems >= 524_288 && s_total >= 256
        {
            let cs = 256_usize;
            let cv = ((cap_elems / cs) & !3).max(4);
            (cs, cv)
        } else {
            (
                cce_scratch.chunk_s().min(distill_scratch.chunk_s),
                cce_scratch.chunk_v(),
            )
        };
        let s_group_cap = stat_cap.max(eff_cs);
        let single_v_tile = v_total <= eff_cv;
        let has_subspace = u32::from(subspace_weights.is_some());
        let sub_buf = subspace_weights.unwrap_or(&distill_scratch.dummy_f32);
        let scale_t2 = u32::from(params.scale_by_t2);

        let mut s_grp = 0_usize;
        while s_grp < s_total {
            let grp_len = (s_total - s_grp).min(s_group_cap);
            let multi_s_chunk = grp_len > eff_cs;

            // Pass 1: on CUDA with >= 1 MiB scratch and single `s0` chunk, fan out 4 concurrent
            // cuBLASLt + KL-LSE streams across disjoint vocab slices to saturate all 188 SMs!
            let pass1_n_streams = if cce_scratch.is_cuda()
                && !multi_s_chunk
                && cap_elems >= 524_288
                && cce_scratch.split_max().len_bytes() >= grp_len * 4 * 4
                && distill_scratch.split_kl.len_bytes() >= grp_len * 4 * 4
                && self.kl_reduce_splits_f32.is_some()
            {
                if cap_elems / (4 * grp_len) >= 128 {
                    4_usize
                } else if cap_elems / (3 * grp_len) >= 128 {
                    3_usize
                } else if cap_elems / (2 * grp_len) >= 128 {
                    2_usize
                } else {
                    1_usize
                }
            } else {
                1_usize
            };
            let pass1_slot_cv = if pass1_n_streams >= 2 {
                let raw = cap_elems / (pass1_n_streams * grp_len);
                let aligned = (raw / 128) * 128;
                if aligned >= 128 {
                    aligned
                } else {
                    (raw & !3).max(4)
                }
            } else {
                0
            };
            let pass1_total_tiles = if pass1_slot_cv > 0 {
                v_total.div_ceil(pass1_slot_cv)
            } else {
                0
            };
            let use_parallel_pass1 = pass1_n_streams >= 2 && pass1_total_tiles >= pass1_n_streams;

            if use_parallel_pass1 {
                let slot_bytes = grp_len * pass1_slot_cv * 2;
                let h_grp = hidden.slice(s_grp * d * 2, grp_len * d * 2)?;
                let tid_grp = teacher_ids.slice(s_grp * k * 4, grp_len * k * 4)?;
                let tprob_grp = teacher_probs.slice(s_grp * k * 4, grp_len * k * 4)?;
                let wt_grp = row_weights.slice(s_grp * 4, grp_len * 4)?;

                batch.parallel_branch_begin()?;
                for st in 0..pass1_n_streams {
                    if st > 0 {
                        batch.parallel_branch_next()?;
                    }
                    let t_start = st * pass1_total_tiles / pass1_n_streams;
                    let t_end = (st + 1) * pass1_total_tiles / pass1_n_streams;
                    let rmax_v = cce_scratch
                        .split_max()
                        .slice(st * grp_len * 4, grp_len * 4)?;
                    let rsum_v = cce_scratch
                        .split_sum()
                        .slice(st * grp_len * 4, grp_len * 4)?;
                    let kl_v = distill_scratch
                        .split_kl
                        .slice(st * grp_len * 4, grp_len * 4)?;
                    let mass_v = distill_scratch
                        .split_mass
                        .slice(st * grp_len * 4, grp_len * 4)?;
                    for t in t_start..t_end {
                        let v0 = t * pass1_slot_cv;
                        let cv = (v_total - v0).min(pass1_slot_cv);
                        let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                        let z_view = cce_scratch
                            .z_tile()
                            .slice(st * slot_bytes, grp_len * cv * 2)?;
                        train_ops.bf16_gemm_nt(
                            batch,
                            B::reborrow(h_grp),
                            w_tile,
                            None,
                            cce_scratch.dummy_bias().view(),
                            B::reborrow(z_view),
                            grp_len,
                            cv,
                            d,
                            true,
                        )?;
                        let tp = DistillKlTileParams {
                            rows: grp_len as u32,
                            chunk_v: cv as u32,
                            v_offset: v0 as u32,
                            top_k: k as u32,
                            temperature: params.temperature,
                            softcap: params.softcap,
                            is_first: u32::from(t == t_start),
                            has_subspace_weights: has_subspace,
                            scale_by_t2: scale_t2,
                            renormalize_topk: 0,
                            has_vocab_map: 0,
                            vocab_map_len: 0,
                        };
                        batch.set_kernel(&self.kl_lse_update_bf16)?;
                        batch.set_buffer(0, z_view)?;
                        batch.set_buffer(1, B::reborrow(tid_grp))?;
                        batch.set_buffer(2, B::reborrow(tprob_grp))?;
                        batch.set_buffer(3, sub_buf.view())?;
                        batch.set_buffer(4, B::reborrow(wt_grp))?;
                        batch.set_buffer(5, B::reborrow(rmax_v))?;
                        batch.set_buffer(6, B::reborrow(rsum_v))?;
                        batch.set_buffer(7, B::reborrow(kl_v))?;
                        batch.set_buffer(8, B::reborrow(mass_v))?;
                        batch.set_bytes(9, &tp)?;
                        batch.dispatch_threadgroups((1, grp_len, 1), (256, 1, 1))?;
                    }
                }
                batch.parallel_branch_join()?;

                if let Some(k_reduce) = self.kl_reduce_splits_f32.as_ref() {
                    let rows_u = grp_len as u32;
                    let ns_u = pass1_n_streams as u32;
                    let split_len = pass1_n_streams * grp_len * 4;
                    batch.set_kernel(k_reduce)?;
                    batch.set_buffer(0, cce_scratch.split_max().slice(0, split_len)?)?;
                    batch.set_buffer(1, cce_scratch.split_sum().slice(0, split_len)?)?;
                    batch.set_buffer(2, distill_scratch.split_kl.slice(0, split_len)?)?;
                    batch.set_buffer(3, distill_scratch.split_mass.slice(0, split_len)?)?;
                    batch.set_buffer(4, cce_scratch.row_max().slice(0, grp_len * 4)?)?;
                    batch.set_buffer(5, cce_scratch.row_sum().slice(0, grp_len * 4)?)?;
                    batch.set_buffer(6, distill_scratch.kl_acc.slice(0, grp_len * 4)?)?;
                    batch.set_buffer(7, distill_scratch.mass_acc.slice(0, grp_len * 4)?)?;
                    batch.set_bytes(8, &rows_u)?;
                    batch.set_bytes(9, &ns_u)?;
                    batch.dispatch_threads((grp_len, 1, 1), (grp_len.min(256), 1, 1))?;
                    batch.barrier()?;
                }
            } else {
                let mut v0 = 0_usize;
                while v0 < v_total {
                    let cv = (v_total - v0).min(eff_cv);
                    let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;

                    let mut s_rel = 0_usize;
                    while s_rel < grp_len {
                        let cs = (grp_len - s_rel).min(eff_cs);
                        let s0 = s_grp + s_rel;
                        let h_chunk = hidden.slice(s0 * d * 2, cs * d * 2)?;
                        let tid_chunk = teacher_ids.slice(s0 * k * 4, cs * k * 4)?;
                        let tprob_chunk = teacher_probs.slice(s0 * k * 4, cs * k * 4)?;
                        let wt_chunk = row_weights.slice(s0 * 4, cs * 4)?;
                        let z_view = cce_scratch.z_tile().slice(0, cs * cv * 2)?;

                        train_ops.bf16_gemm_nt(
                            batch,
                            B::reborrow(h_chunk),
                            B::reborrow(w_tile),
                            None,
                            cce_scratch.dummy_bias().view(),
                            B::reborrow(z_view),
                            cs,
                            cv,
                            d,
                            cce_scratch.is_cuda(),
                        )?;
                        batch.barrier()?;

                        let tp = DistillKlTileParams {
                            rows: cs as u32,
                            chunk_v: cv as u32,
                            v_offset: v0 as u32,
                            top_k: k as u32,
                            temperature: params.temperature,
                            softcap: params.softcap,
                            is_first: u32::from(v0 == 0),
                            has_subspace_weights: has_subspace,
                            scale_by_t2: scale_t2,
                            renormalize_topk: 0,
                            has_vocab_map: 0,
                            vocab_map_len: 0,
                        };
                        batch.set_kernel(&self.kl_lse_update_bf16)?;
                        batch.set_buffer(0, z_view)?;
                        batch.set_buffer(1, tid_chunk)?;
                        batch.set_buffer(2, tprob_chunk)?;
                        batch.set_buffer(3, sub_buf.view())?;
                        batch.set_buffer(4, wt_chunk)?;
                        batch.set_buffer(5, cce_scratch.row_max().slice(s_rel * 4, cs * 4)?)?;
                        batch.set_buffer(6, cce_scratch.row_sum().slice(s_rel * 4, cs * 4)?)?;
                        batch.set_buffer(7, distill_scratch.kl_acc.slice(s_rel * 4, cs * 4)?)?;
                        batch.set_buffer(8, distill_scratch.mass_acc.slice(s_rel * 4, cs * 4)?)?;
                        batch.set_bytes(9, &tp)?;
                        batch.dispatch_threadgroups((1, cs, 1), (256, 1, 1))?;
                        batch.barrier()?;

                        s_rel += cs;
                    }
                    v0 += cv;
                }
            }

            // Finalize per-token LSE and KL loss across the full group
            let wt_grp = row_weights.slice(s_grp * 4, grp_len * 4)?;
            let loss_grp = loss_out.slice(s_grp * 4, grp_len * 4)?;
            let fin_p = DistillKlTileParams {
                rows: grp_len as u32,
                chunk_v: 0,
                v_offset: 0,
                top_k: k as u32,
                temperature: params.temperature,
                softcap: params.softcap,
                is_first: 0,
                has_subspace_weights: has_subspace,
                scale_by_t2: scale_t2,
                renormalize_topk: 0,
                has_vocab_map: 0,
                vocab_map_len: 0,
            };
            batch.set_kernel(&self.kl_loss_finalize_f32)?;
            batch.set_buffer(0, cce_scratch.row_max().slice(0, grp_len * 4)?)?;
            batch.set_buffer(1, cce_scratch.row_sum().slice(0, grp_len * 4)?)?;
            batch.set_buffer(2, distill_scratch.kl_acc.slice(0, grp_len * 4)?)?;
            batch.set_buffer(3, distill_scratch.mass_acc.slice(0, grp_len * 4)?)?;
            batch.set_buffer(4, wt_grp)?;
            batch.set_buffer(5, cce_scratch.lse().slice(0, grp_len * 4)?)?;
            batch.set_buffer(6, loss_grp)?;
            batch.set_bytes(7, &fin_p)?;
            batch.dispatch_threads((grp_len, 1, 1), (grp_len.min(256), 1, 1))?;
            batch.barrier()?;

            // Pass 2: 3-stream ping-pong on CUDA (`dH_t || dW_t || (Z_{t+1} + dlogits_{t+1})`)
            // over 2 disjoint halves of `z_tile` to saturate all 188 SMs!
            let pp_cv = if cce_scratch.is_cuda() && !multi_s_chunk && cap_elems >= 524_288 {
                let raw = (cap_elems / 2) / grp_len;
                let aligned = (raw / 128) * 128;
                if aligned >= 128 {
                    aligned
                } else {
                    (raw & !3).max(4)
                }
            } else {
                0
            };
            let use_pingpong_pass2 = pp_cv > 0 && v_total > pp_cv;

            if use_pingpong_pass2 {
                let slot_bytes = grp_len * pp_cv * 2;
                let num_tiles = v_total.div_ceil(pp_cv);
                let h_chunk = hidden.slice(s_grp * d * 2, grp_len * d * 2)?;
                let dh_chunk = d_hidden.slice(s_grp * d * 2, grp_len * d * 2)?;
                let tid_chunk = teacher_ids.slice(s_grp * k * 4, grp_len * k * 4)?;
                let tprob_chunk = teacher_probs.slice(s_grp * k * 4, grp_len * k * 4)?;
                let wt_chunk = row_weights.slice(s_grp * 4, grp_len * 4)?;
                let lse_chunk = cce_scratch.lse().slice(0, grp_len * 4)?;
                let mass_chunk = distill_scratch.mass_acc.slice(0, grp_len * 4)?;

                let encode_z_and_dlogits =
                    |b: &mut B::Batch, tile_idx: usize, slot_idx: usize| -> Result<()> {
                        let v0 = tile_idx * pp_cv;
                        let cv = (v_total - v0).min(pp_cv);
                        let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                        let z_view = cce_scratch
                            .z_tile()
                            .slice(slot_idx * slot_bytes, grp_len * cv * 2)?;
                        train_ops.bf16_gemm_nt(
                            b,
                            B::reborrow(h_chunk),
                            w_tile,
                            None,
                            cce_scratch.dummy_bias().view(),
                            B::reborrow(z_view),
                            grp_len,
                            cv,
                            d,
                            true,
                        )?;
                        let tp = DistillKlTileParams {
                            rows: grp_len as u32,
                            chunk_v: cv as u32,
                            v_offset: v0 as u32,
                            top_k: k as u32,
                            temperature: params.temperature,
                            softcap: params.softcap,
                            is_first: 0,
                            has_subspace_weights: has_subspace,
                            scale_by_t2: scale_t2,
                            renormalize_topk: 0,
                            has_vocab_map: 0,
                            vocab_map_len: 0,
                        };
                        b.set_kernel(&self.kl_dlogits_tile_bf16)?;
                        b.set_buffer(0, z_view)?;
                        b.set_buffer(1, B::reborrow(lse_chunk))?;
                        b.set_buffer(2, B::reborrow(mass_chunk))?;
                        b.set_buffer(3, B::reborrow(tid_chunk))?;
                        b.set_buffer(4, B::reborrow(tprob_chunk))?;
                        b.set_buffer(5, sub_buf.view())?;
                        b.set_buffer(6, B::reborrow(wt_chunk))?;
                        b.set_bytes(7, &tp)?;
                        b.dispatch_threadgroups((1, grp_len, 1), (256, 1, 1))
                    };

                encode_z_and_dlogits(batch, 0, 0)?;
                batch.barrier()?;

                for t in 0..num_tiles {
                    let cur_slot = t & 1;
                    let nxt_slot = (t + 1) & 1;
                    let v0 = t * pp_cv;
                    let cv = (v_total - v0).min(pp_cv);
                    let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                    let z_cur = cce_scratch
                        .z_tile()
                        .slice(cur_slot * slot_bytes, grp_len * cv * 2)?;
                    let dh_beta = if t == 0 && !params.accumulate_d_hidden {
                        0.0
                    } else {
                        1.0
                    };

                    batch.parallel_branch_begin()?;
                    train_ops.bf16_gemm_nn(
                        batch,
                        B::reborrow(z_cur),
                        w_tile,
                        B::reborrow(dh_chunk),
                        grp_len,
                        cv,
                        d,
                        1.0,
                        dh_beta,
                        false,
                    )?;
                    if let Some(dw_buf) = d_lm_head_f32 {
                        batch.parallel_branch_next()?;
                        let dw_tile = dw_buf.slice(v0 * d * 4, cv * d * 4)?;
                        let dw_beta = if !accumulate_d_lm_head && s_grp == 0 {
                            0.0
                        } else {
                            1.0
                        };
                        train_ops.bf16_gemm_tn_f32(
                            batch,
                            z_cur,
                            B::reborrow(h_chunk),
                            dw_tile,
                            cv,
                            grp_len,
                            d,
                            1.0,
                            dw_beta,
                            false,
                        )?;
                    }
                    if t + 1 < num_tiles {
                        batch.parallel_branch_next()?;
                        encode_z_and_dlogits(batch, t + 1, nxt_slot)?;
                    }
                    batch.parallel_branch_join()?;
                }
            } else {
                // Pass 2 (`v0` outer, `s0` inner): overwrite z_tile in-place with d_logits and
                // project.
                let mut v0 = 0_usize;
                while v0 < v_total {
                    let cv = (v_total - v0).min(eff_cv);
                    let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                    let dw_tile_opt = match d_lm_head_f32 {
                        Some(dw_buf) => Some(dw_buf.slice(v0 * d * 4, cv * d * 4)?),
                        None => None,
                    };

                    let mut s_rel = 0_usize;
                    while s_rel < grp_len {
                        let cs = (grp_len - s_rel).min(eff_cs);
                        let s0 = s_grp + s_rel;
                        let h_chunk = hidden.slice(s0 * d * 2, cs * d * 2)?;
                        let dh_chunk = d_hidden.slice(s0 * d * 2, cs * d * 2)?;
                        let tid_chunk = teacher_ids.slice(s0 * k * 4, cs * k * 4)?;
                        let tprob_chunk = teacher_probs.slice(s0 * k * 4, cs * k * 4)?;
                        let wt_chunk = row_weights.slice(s0 * 4, cs * 4)?;
                        let z_view = cce_scratch.z_tile().slice(0, cs * cv * 2)?;

                        if use_parallel_pass1 || !single_v_tile || multi_s_chunk {
                            train_ops.bf16_gemm_nt(
                                batch,
                                B::reborrow(h_chunk),
                                B::reborrow(w_tile),
                                None,
                                cce_scratch.dummy_bias().view(),
                                B::reborrow(z_view),
                                cs,
                                cv,
                                d,
                                cce_scratch.is_cuda(),
                            )?;
                            batch.barrier()?;
                        }

                        let tp = DistillKlTileParams {
                            rows: cs as u32,
                            chunk_v: cv as u32,
                            v_offset: v0 as u32,
                            top_k: k as u32,
                            temperature: params.temperature,
                            softcap: params.softcap,
                            is_first: 0,
                            has_subspace_weights: has_subspace,
                            scale_by_t2: scale_t2,
                            renormalize_topk: 0,
                            has_vocab_map: 0,
                            vocab_map_len: 0,
                        };
                        batch.set_kernel(&self.kl_dlogits_tile_bf16)?;
                        batch.set_buffer(0, B::reborrow(z_view))?;
                        batch.set_buffer(1, cce_scratch.lse().slice(s_rel * 4, cs * 4)?)?;
                        batch.set_buffer(2, distill_scratch.mass_acc.slice(s_rel * 4, cs * 4)?)?;
                        batch.set_buffer(3, tid_chunk)?;
                        batch.set_buffer(4, tprob_chunk)?;
                        batch.set_buffer(5, sub_buf.view())?;
                        batch.set_buffer(6, wt_chunk)?;
                        batch.set_bytes(7, &tp)?;
                        batch.dispatch_threadgroups((1, cs, 1), (256, 1, 1))?;
                        batch.barrier()?;

                        let dh_beta = if v0 == 0 && !params.accumulate_d_hidden {
                            0.0
                        } else {
                            1.0
                        };
                        train_ops.bf16_gemm_nn(
                            batch,
                            B::reborrow(z_view),
                            B::reborrow(w_tile),
                            dh_chunk,
                            cs,
                            cv,
                            d,
                            1.0,
                            dh_beta,
                            false,
                        )?;
                        if let Some(dw_tile) = dw_tile_opt {
                            let dw_beta = if !accumulate_d_lm_head && s_grp == 0 && s_rel == 0 {
                                0.0
                            } else {
                                1.0
                            };
                            train_ops.bf16_gemm_tn_f32(
                                batch,
                                z_view,
                                h_chunk,
                                B::reborrow(dw_tile),
                                cv,
                                cs,
                                d,
                                1.0,
                                dw_beta,
                                false,
                            )?;
                        }
                        batch.barrier()?;

                        s_rel += cs;
                    }
                    v0 += cv;
                }
            }

            s_grp += grp_len;
        }
        Ok(())
    }

    /// 1 MiB Chunked Teacher Top-K Probability Extraction (`clade:DES-545` §2.3 #2, §4.1).
    ///
    /// Sweeps a frozen teacher's `lm_head_w[V_teacher, D]` without ever materializing
    /// `[S, V_teacher]` logits, writing exact sparse Top-K softmax probabilities
    /// `topk_probs_out[S, K]` (FP32) and (optionally remapped) `topk_ids_out[S, K]` (U32) on
    /// device with zero D2H host syncs.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid temperature/top-K or propagates encoding
    /// errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn chunked_teacher_topk_bf16(
        &self,
        train_ops: &SharedTrainOps<B>,
        batch: &mut B::Batch,
        teacher_hidden: &B::Buffer,
        teacher_lm_head_w: &B::Buffer,
        topk_probs_out: &B::Buffer,
        topk_ids_out: &B::Buffer,
        teacher_to_student_map: Option<(&B::Buffer, usize)>,
        cce_scratch: &CceScratch<B>,
        distill_scratch: &DistillScratch<B>,
        seq_len: usize,
        teacher_vocab: usize,
        hidden_dim: usize,
        top_k: usize,
        temperature: f32,
        softcap: f32,
        renormalize_topk: bool,
    ) -> Result<()> {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_teacher_topk_bf16",
                reason: "requires finite temperature > 0".to_owned(),
            });
        }
        if !softcap.is_finite() {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_teacher_topk_bf16",
                reason: "requires finite softcap".to_owned(),
            });
        }
        if let Some((map_buf, map_len)) = teacher_to_student_map
            && map_buf.len_bytes() < map_len * 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_teacher_topk_bf16",
                reason: format!(
                    "vocab_map buffer too small: {} bytes < {} ({map_len} u32s)",
                    map_buf.len_bytes(),
                    map_len * 4
                ),
            });
        }
        if top_k == 0 || top_k > DISTILL_MAX_TOP_K {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_teacher_topk_bf16",
                reason: format!("top_k={top_k} out of supported range 1..={DISTILL_MAX_TOP_K}"),
            });
        }
        if seq_len == 0 || teacher_vocab == 0 || hidden_dim == 0 {
            return Ok(());
        }

        let chunk_s = cce_scratch.chunk_s().min(distill_scratch.chunk_s);
        let chunk_v = cce_scratch.chunk_v();
        let (has_map, map_buf, map_len) = match teacher_to_student_map {
            Some((buf, len)) => (1_u32, buf, len),
            None => (0_u32, &distill_scratch.dummy_u32, 0_usize),
        };

        let mut s0 = 0_usize;
        while s0 < seq_len {
            let cs = (seq_len - s0).min(chunk_s);
            let h_chunk = teacher_hidden.slice(s0 * hidden_dim * 2, cs * hidden_dim * 2)?;
            let tp_chunk = topk_probs_out.slice(s0 * top_k * 4, cs * top_k * 4)?;
            let ti_chunk = topk_ids_out.slice(s0 * top_k * 4, cs * top_k * 4)?;

            let mut v0 = 0_usize;
            while v0 < teacher_vocab {
                let cv = (teacher_vocab - v0).min(chunk_v);
                let w_tile = teacher_lm_head_w.slice(v0 * hidden_dim * 2, cv * hidden_dim * 2)?;
                let z_view = cce_scratch.z_tile().slice(0, cs * cv * 2)?;
                train_ops.bf16_gemm_nt(
                    batch,
                    B::reborrow(h_chunk),
                    w_tile,
                    None,
                    cce_scratch.dummy_bias().view(),
                    B::reborrow(z_view),
                    cs,
                    cv,
                    hidden_dim,
                    cce_scratch.is_cuda(),
                )?;
                batch.barrier()?;

                let tp = DistillKlTileParams {
                    rows: cs as u32,
                    chunk_v: cv as u32,
                    v_offset: v0 as u32,
                    top_k: top_k as u32,
                    temperature,
                    softcap,
                    is_first: u32::from(v0 == 0),
                    has_subspace_weights: 0,
                    scale_by_t2: 0,
                    renormalize_topk: u32::from(renormalize_topk),
                    has_vocab_map: has_map,
                    vocab_map_len: map_len as u32,
                };
                batch.set_kernel(&self.teacher_topk_tile_bf16)?;
                batch.set_buffer(0, z_view)?;
                batch.set_buffer(1, cce_scratch.row_max().view())?;
                batch.set_buffer(2, cce_scratch.row_sum().view())?;
                batch.set_buffer(3, B::reborrow(tp_chunk))?;
                batch.set_buffer(4, B::reborrow(ti_chunk))?;
                batch.set_bytes(5, &tp)?;
                batch.dispatch_threadgroups((1, cs, 1), (256, 1, 1))?;
                batch.barrier()?;

                v0 += cv;
            }

            let fin_p = DistillKlTileParams {
                rows: cs as u32,
                chunk_v: 0,
                v_offset: 0,
                top_k: top_k as u32,
                temperature,
                softcap,
                is_first: 0,
                has_subspace_weights: 0,
                scale_by_t2: 0,
                renormalize_topk: u32::from(renormalize_topk),
                has_vocab_map: has_map,
                vocab_map_len: map_len as u32,
            };
            batch.set_kernel(&self.teacher_topk_finalize_f32)?;
            batch.set_buffer(0, cce_scratch.row_max().view())?;
            batch.set_buffer(1, cce_scratch.row_sum().view())?;
            batch.set_buffer(2, tp_chunk)?;
            batch.set_buffer(3, ti_chunk)?;
            batch.set_buffer(4, map_buf.view())?;
            batch.set_bytes(5, &fin_p)?;
            batch.dispatch_threads((cs, 1, 1), (cs.min(256), 1, 1))?;
            batch.barrier()?;

            s0 += cs;
        }
        Ok(())
    }
}
