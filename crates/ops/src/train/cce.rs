//! Apple Cut Cross-Entropy (CCE) fused chunked LM-Head loss, backward, and log-prob dispatchers.
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, Result};

use super::{CceParams, CceScratch, CceTileParams, ReadoutLossMode, SharedTrainOps};

impl<B: Backend> SharedTrainOps<B> {
    /// Encodes Apple Cut Cross-Entropy (CCE) fused chunked LM-Head forward loss + exact backward
    /// into ONE GPU command batch without materializing `[S, V]` logits (`clade:RES-233`, P1).
    ///
    /// Accumulates into `d_lm_head_f32` (`beta = 1.0`). Use [`Self::chunked_ce_bwd_bf16_ex`] with
    /// `accumulate_d_lm_head = false` on fresh steps to halve `d_lm_head` HBM traffic.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or buffer slicing errors.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ce_bwd_bf16(
        &self,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        targets: &B::Buffer,
        row_weights: &B::Buffer,
        d_hidden: &B::Buffer,
        d_lm_head_f32: Option<&B::Buffer>,
        loss_out: &B::Buffer,
        logprob_out: &B::Buffer,
        scratch: &CceScratch<B>,
        params: &CceParams,
    ) -> Result<()> {
        self.chunked_ce_bwd_bf16_ex(
            batch,
            hidden,
            lm_head_w,
            targets,
            row_weights,
            d_hidden,
            d_lm_head_f32,
            loss_out,
            logprob_out,
            scratch,
            params,
            true,
        )
    }

    /// Extended Apple Cut Cross-Entropy (CCE) forward + backward supporting write-only
    /// (`accumulate_d_lm_head = false`, `beta = 0.0`) or accumulating (`true`, `beta = 1.0`)
    /// `d_lm_head_f32` projection.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or buffer slicing errors.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ce_bwd_bf16_ex(
        &self,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        targets: &B::Buffer,
        row_weights: &B::Buffer,
        d_hidden: &B::Buffer,
        d_lm_head_f32: Option<&B::Buffer>,
        loss_out: &B::Buffer,
        logprob_out: &B::Buffer,
        scratch: &CceScratch<B>,
        params: &CceParams,
        accumulate_d_lm_head: bool,
    ) -> Result<()> {
        self.chunked_ce_bwd_bf16_with_log_z(
            batch,
            hidden,
            lm_head_w,
            targets,
            row_weights,
            d_hidden,
            d_lm_head_f32,
            loss_out,
            logprob_out,
            scratch,
            params,
            accumulate_d_lm_head,
            0.0,
            0.0,
        )
    }

    /// Extended Apple Cut Cross-Entropy (CCE) forward + backward with optional fused
    /// self-normalized partition-function regularizer (`log_z_scale * (lse - log_z_target)^2`
    /// per valid token, Andreas & Klein 2015) computed inside the same 1 MiB chunked loop with
    /// zero extra matmuls and zero extra VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or buffer slicing errors.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ce_bwd_bf16_with_log_z(
        &self,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        targets: &B::Buffer,
        row_weights: &B::Buffer,
        d_hidden: &B::Buffer,
        d_lm_head_f32: Option<&B::Buffer>,
        loss_out: &B::Buffer,
        logprob_out: &B::Buffer,
        scratch: &CceScratch<B>,
        params: &CceParams,
        accumulate_d_lm_head: bool,
        log_z_target: f32,
        log_z_scale: f32,
    ) -> Result<()> {
        self.chunked_ce_bwd_bf16_full(
            batch,
            hidden,
            lm_head_w,
            None,
            targets,
            row_weights,
            d_hidden,
            d_lm_head_f32,
            None,
            loss_out,
            logprob_out,
            scratch,
            params,
            accumulate_d_lm_head,
            log_z_target,
            log_z_scale,
            0.0,
        )
    }

    /// Full-featured Apple Cut Cross-Entropy (CCE) forward + backward supporting optional output
    /// projection `bias: [V]` (with exact `d_bias_f32: [V]` gradient accumulation), optional
    /// `label_smoothing` in `[0.0, 1.0)`, arbitrary per-token `row_weights: [S]`, and optional
    /// quadratic `log Z` regularizer — all inside the same ~1 MiB tiled loop without materializing
    /// `[S, V]` logits.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or buffer slicing errors.
    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    pub fn chunked_ce_bwd_bf16_full(
        &self,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        bias: Option<&B::Buffer>,
        targets: &B::Buffer,
        row_weights: &B::Buffer,
        d_hidden: &B::Buffer,
        d_lm_head_f32: Option<&B::Buffer>,
        d_bias_f32: Option<&B::Buffer>,
        loss_out: &B::Buffer,
        logprob_out: &B::Buffer,
        scratch: &CceScratch<B>,
        params: &CceParams,
        accumulate_d_lm_head: bool,
        log_z_target: f32,
        log_z_scale: f32,
        label_smoothing: f32,
    ) -> Result<()> {
        if !params.temperature.is_finite() || params.temperature <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "requires finite temperature > 0".to_owned(),
            });
        }
        if !log_z_target.is_finite() {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "requires finite log_z_target".to_owned(),
            });
        }
        if !log_z_scale.is_finite() || log_z_scale < 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "requires finite log_z_scale >= 0".to_owned(),
            });
        }
        if !label_smoothing.is_finite() || !(0.0..1.0).contains(&label_smoothing) {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "requires finite label_smoothing in [0.0, 1.0)".to_owned(),
            });
        }
        if label_smoothing > 0.0 && matches!(params.mode, ReadoutLossMode::Linear) {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "label_smoothing is only supported in CrossEntropy mode".to_owned(),
            });
        }
        if matches!(params.mode, ReadoutLossMode::ScoreEmd) {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "ScoreEmd is only supported by readout_ce_bwd_bf16".to_owned(),
            });
        }
        if params.seq_len == 0 || params.vocab == 0 || params.hidden_dim == 0 {
            return Ok(());
        }

        let s_total = params.seq_len;
        let v_total = params.vocab;
        let d = params.hidden_dim;
        let cap_elems = scratch.chunk_s * scratch.chunk_v;
        // On CUDA with >= 1 MiB scratch, maximize `eff_cs` (up to `1024` for single-chunk `s0`)
        // so `dW = dZ^T @ H` gets max `K` arithmetic intensity and touches each `dw_tile` only
        // once per group (halving FP32 `dW` HBM traffic). For large adaptive buffers (`>= 8 MiB`),
        // align `eff_cv` to 256 and cap at `16,384` so `z_tile` stays hot inside GPU L2 cache.
        let shape_cv = |cs: usize| -> usize {
            let raw = cap_elems / cs;
            if raw >= 2048 {
                (raw & !255).min(16_384)
            } else {
                (raw & !7).max(8)
            }
        };
        let (eff_cs, eff_cv) = if scratch.is_cuda
            && scratch.stat_rows >= 1024
            && cap_elems >= 524_288
            && s_total >= 1024
        {
            (1024_usize, shape_cv(1024))
        } else if scratch.is_cuda
            && scratch.stat_rows >= 512
            && cap_elems >= 524_288
            && s_total >= 512
        {
            (512_usize, shape_cv(512))
        } else if scratch.is_cuda
            && scratch.stat_rows >= 256
            && cap_elems >= 524_288
            && s_total >= 256
        {
            (256_usize, shape_cv(256))
        } else {
            (scratch.chunk_s, scratch.chunk_v)
        };
        let s_group_cap = scratch.stat_rows.max(eff_cs);
        let single_v_tile = v_total <= eff_cv;

        let mut s_grp = 0_usize;
        while s_grp < s_total {
            let grp_len = (s_total - s_grp).min(s_group_cap);
            let multi_s_chunk = grp_len > eff_cs;

            // Pass 1: on CUDA with `>= 1 MiB` `z_tile`, running 2 concurrent streams overlaps
            // cuBLASLt GEMM + `cce_lse_update_bf16` across SMs (`clade:DES-567`). Set
            // `TENSA_CCE_PASS1_STREAMS=1` to force 1-stream Pass 1 for A/B comparison.
            static FORCE_1STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let force_1stream = *FORCE_1STREAM.get_or_init(|| {
                std::env::var("TENSA_CCE_PASS1_STREAMS")
                    .ok()
                    .is_some_and(|v| v.trim() == "1")
            });
            let pass1_n_streams = if !force_1stream
                && label_smoothing == 0.0
                && scratch.is_cuda
                && !multi_s_chunk
                && cap_elems >= 524_288
                && scratch.split_max.len_bytes() >= grp_len * 4 * 2
                && self.cce_lse_reduce_splits_f32.is_some()
                && cap_elems / (2 * grp_len) >= 448
            {
                2_usize
            } else {
                1_usize
            };
            let pass1_slot_cv = if pass1_n_streams >= 2 {
                let raw = cap_elems / (pass1_n_streams * grp_len);
                if raw >= 2048 {
                    (raw & !255).min(8_192)
                } else {
                    (raw & !7).max(8)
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
                let tgt_grp = targets.slice(s_grp * 4, grp_len * 4)?;
                let tlog_grp = scratch.target_logit.slice(0, grp_len * 4)?;
                // Pre-zero target_logit so all branches can write matching targets race-free.
                self.zero_u32(batch, B::reborrow(tlog_grp), grp_len)?;
                batch.barrier()?;

                batch.parallel_branch_begin()?;
                for st in 0..pass1_n_streams {
                    if st > 0 {
                        batch.parallel_branch_next()?;
                    }
                    let t_start = st * pass1_total_tiles / pass1_n_streams;
                    let t_end = (st + 1) * pass1_total_tiles / pass1_n_streams;
                    let rmax_v = scratch.split_max.slice(st * grp_len * 4, grp_len * 4)?;
                    let rsum_v = scratch.split_sum.slice(st * grp_len * 4, grp_len * 4)?;
                    for t in t_start..t_end {
                        let v0 = t * pass1_slot_cv;
                        let cv = (v_total - v0).min(pass1_slot_cv);
                        let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                        let b_tile = match bias {
                            Some(b) => Some(b.slice(v0 * 2, cv * 2)?),
                            None => None,
                        };
                        let z_view = scratch.z_tile.slice(st * slot_bytes, grp_len * cv * 2)?;
                        self.bf16_gemm_nt(
                            batch,
                            B::reborrow(h_grp),
                            w_tile,
                            b_tile,
                            scratch.dummy_bias.view(),
                            B::reborrow(z_view),
                            grp_len,
                            cv,
                            d,
                            true,
                        )?;
                        let tp = CceTileParams {
                            rows: grp_len as u32,
                            chunk_v: cv as u32,
                            v_offset: v0 as u32,
                            mode: params.mode as u32,
                            softcap: params.softcap,
                            temperature: params.temperature,
                            is_first: u32::from(t == t_start),
                            _pad: 1, // Split-stream mode: target_logit pre-zeroed
                            log_z_target: 0.0,
                            log_z_scale: 0.0,
                            label_smoothing: 0.0,
                            total_vocab: v_total as u32,
                        };
                        batch.set_kernel(&self.cce_lse_update_bf16)?;
                        batch.set_buffer(0, z_view)?;
                        batch.set_buffer(1, B::reborrow(tgt_grp))?;
                        batch.set_buffer(2, B::reborrow(rmax_v))?;
                        batch.set_buffer(3, B::reborrow(rsum_v))?;
                        batch.set_buffer(4, B::reborrow(tlog_grp))?;
                        batch.set_buffer(5, scratch.row_logit_sum.slice(0, grp_len * 4)?)?;
                        batch.set_bytes(6, &tp)?;
                        batch.dispatch_threadgroups((1, grp_len, 1), (256, 1, 1))?;
                    }
                }
                batch.parallel_branch_join()?;

                if let Some(k_reduce) = self.cce_lse_reduce_splits_f32.as_ref() {
                    let rows_u = grp_len as u32;
                    let sv_u = pass1_n_streams as u32;
                    batch.set_kernel(k_reduce)?;
                    batch.set_buffer(
                        0,
                        scratch.split_max.slice(0, pass1_n_streams * grp_len * 4)?,
                    )?;
                    batch.set_buffer(
                        1,
                        scratch.split_sum.slice(0, pass1_n_streams * grp_len * 4)?,
                    )?;
                    batch.set_buffer(2, scratch.row_max.slice(0, grp_len * 4)?)?;
                    batch.set_buffer(3, scratch.row_sum.slice(0, grp_len * 4)?)?;
                    batch.set_bytes(4, &rows_u)?;
                    batch.set_bytes(5, &sv_u)?;
                    batch.dispatch_threads((grp_len, 1, 1), (grp_len.min(256), 1, 1))?;
                    batch.barrier()?;
                }
            } else {
                let mut v0 = 0_usize;
                while v0 < v_total {
                    let cv = (v_total - v0).min(eff_cv);
                    let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                    let b_tile = match bias {
                        Some(b) => Some(b.slice(v0 * 2, cv * 2)?),
                        None => None,
                    };

                    let mut s_rel = 0_usize;
                    while s_rel < grp_len {
                        let cs = (grp_len - s_rel).min(eff_cs);
                        let s0 = s_grp + s_rel;
                        let h_chunk = hidden.slice(s0 * d * 2, cs * d * 2)?;
                        let tgt_chunk = targets.slice(s0 * 4, cs * 4)?;
                        let z_view = scratch.z_tile.slice(0, cs * cv * 2)?;
                        let rmax_v = scratch.row_max.slice(s_rel * 4, cs * 4)?;
                        let rsum_v = scratch.row_sum.slice(s_rel * 4, cs * 4)?;
                        let tlog_v = scratch.target_logit.slice(s_rel * 4, cs * 4)?;
                        let lsum_v = scratch.row_logit_sum.slice(s_rel * 4, cs * 4)?;

                        self.bf16_gemm_nt(
                            batch,
                            B::reborrow(h_chunk),
                            B::reborrow(w_tile),
                            b_tile.map(B::reborrow),
                            scratch.dummy_bias.view(),
                            B::reborrow(z_view),
                            cs,
                            cv,
                            d,
                            scratch.is_cuda,
                        )?;
                        batch.barrier()?;

                        let tp = CceTileParams {
                            rows: cs as u32,
                            chunk_v: cv as u32,
                            v_offset: v0 as u32,
                            mode: params.mode as u32,
                            softcap: params.softcap,
                            temperature: params.temperature,
                            is_first: u32::from(v0 == 0),
                            _pad: 0,
                            log_z_target: 0.0,
                            log_z_scale: 0.0,
                            label_smoothing,
                            total_vocab: v_total as u32,
                        };
                        batch.set_kernel(&self.cce_lse_update_bf16)?;
                        batch.set_buffer(0, z_view)?;
                        batch.set_buffer(1, tgt_chunk)?;
                        batch.set_buffer(2, rmax_v)?;
                        batch.set_buffer(3, rsum_v)?;
                        batch.set_buffer(4, tlog_v)?;
                        batch.set_buffer(5, lsum_v)?;
                        batch.set_bytes(6, &tp)?;
                        let lse_threads = if scratch.is_cuda && params.softcap <= 0.0 && cv <= 1024
                        {
                            128
                        } else {
                            256
                        };
                        batch.dispatch_threadgroups((1, cs, 1), (lse_threads, 1, 1))?;
                        batch.barrier()?;

                        s_rel += cs;
                    }
                    v0 += cv;
                }
            }

            // Finalize per-token LSE, logprob, and scalar loss for the entire group in one launch
            let tgt_grp = targets.slice(s_grp * 4, grp_len * 4)?;
            let wt_grp = row_weights.slice(s_grp * 4, grp_len * 4)?;
            let loss_grp = loss_out.slice(s_grp * 4, grp_len * 4)?;
            let lp_grp = logprob_out.slice(s_grp * 4, grp_len * 4)?;
            let fin_p = CceTileParams {
                rows: grp_len as u32,
                chunk_v: 0,
                v_offset: 0,
                mode: params.mode as u32,
                softcap: params.softcap,
                temperature: params.temperature,
                is_first: 0,
                _pad: 0,
                log_z_target,
                log_z_scale,
                label_smoothing,
                total_vocab: v_total as u32,
            };
            batch.set_kernel(&self.cce_loss_finalize_f32)?;
            batch.set_buffer(0, scratch.row_max.slice(0, grp_len * 4)?)?;
            batch.set_buffer(1, scratch.row_sum.slice(0, grp_len * 4)?)?;
            batch.set_buffer(2, scratch.target_logit.slice(0, grp_len * 4)?)?;
            batch.set_buffer(3, tgt_grp)?;
            batch.set_buffer(4, wt_grp)?;
            batch.set_buffer(5, scratch.lse.slice(0, grp_len * 4)?)?;
            batch.set_buffer(6, lp_grp)?;
            batch.set_buffer(7, loss_grp)?;
            batch.set_buffer(8, scratch.row_logit_sum.slice(0, grp_len * 4)?)?;
            batch.set_bytes(9, &fin_p)?;
            batch.dispatch_threads((grp_len, 1, 1), (grp_len.min(256), 1, 1))?;
            batch.barrier()?;

            // Pass 2 (`v0` outer, `s0` inner): keep FULL `eff_cv` (`960` for S=1024, `3840` for
            // S=256) so cuBLASLt runs at peak TFLOPS and overlap `dH || dW` concurrently on 2
            // streams (both read `z_tile` without splitting it!).
            let mut v0 = 0_usize;
            while v0 < v_total {
                let cv = (v_total - v0).min(eff_cv);
                let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                let b_tile = match bias {
                    Some(b) => Some(b.slice(v0 * 2, cv * 2)?),
                    None => None,
                };
                let dw_tile_opt = match d_lm_head_f32 {
                    Some(dw_buf) => Some(dw_buf.slice(v0 * d * 4, cv * d * 4)?),
                    None => None,
                };
                let db_tile_opt = match d_bias_f32 {
                    Some(db_buf) => Some(db_buf.slice(v0 * 4, cv * 4)?),
                    None => None,
                };
                let dlogits_vec_mode: u32 = if scratch.is_cuda && cv.is_multiple_of(8) {
                    2
                } else if scratch.is_cuda && cv.is_multiple_of(4) {
                    1
                } else {
                    0
                };

                let mut s_rel = 0_usize;
                while s_rel < grp_len {
                    let cs = (grp_len - s_rel).min(eff_cs);
                    let s0 = s_grp + s_rel;
                    let h_chunk = hidden.slice(s0 * d * 2, cs * d * 2)?;
                    let dh_chunk = d_hidden.slice(s0 * d * 2, cs * d * 2)?;
                    let tgt_chunk = targets.slice(s0 * 4, cs * 4)?;
                    let wt_chunk = row_weights.slice(s0 * 4, cs * 4)?;
                    let lse_chunk = scratch.lse.slice(s_rel * 4, cs * 4)?;
                    let z_view = scratch.z_tile.slice(0, cs * cv * 2)?;

                    if use_parallel_pass1 || !single_v_tile || multi_s_chunk {
                        self.bf16_gemm_nt(
                            batch,
                            B::reborrow(h_chunk),
                            B::reborrow(w_tile),
                            b_tile.map(B::reborrow),
                            scratch.dummy_bias.view(),
                            B::reborrow(z_view),
                            cs,
                            cv,
                            d,
                            scratch.is_cuda,
                        )?;
                        batch.barrier()?;
                    }

                    let tp = CceTileParams {
                        rows: cs as u32,
                        chunk_v: cv as u32,
                        v_offset: v0 as u32,
                        mode: params.mode as u32,
                        softcap: params.softcap,
                        temperature: params.temperature,
                        is_first: 0,
                        _pad: dlogits_vec_mode,
                        log_z_target,
                        log_z_scale,
                        label_smoothing,
                        total_vocab: v_total as u32,
                    };
                    batch.set_kernel(&self.cce_dlogits_tile_bf16)?;
                    batch.set_buffer(0, B::reborrow(z_view))?;
                    batch.set_buffer(1, lse_chunk)?;
                    batch.set_buffer(2, tgt_chunk)?;
                    batch.set_buffer(3, wt_chunk)?;
                    batch.set_bytes(4, &tp)?;
                    let dx_grid = match dlogits_vec_mode {
                        2 => cv / 8,
                        1 => cv / 4,
                        _ => cv,
                    };
                    let dx_block = if scratch.is_cuda {
                        dx_grid.min(256).next_multiple_of(32).min(256)
                    } else {
                        dx_grid.min(256)
                    };
                    batch.dispatch_threads((dx_grid, cs, 1), (dx_block, 1, 1))?;
                    batch.barrier()?;

                    let dh_beta = if v0 == 0 { 0.0 } else { 1.0 };
                    let acc_beta = if !accumulate_d_lm_head && s_grp == 0 && s_rel == 0 {
                        0.0
                    } else {
                        1.0
                    };
                    if scratch.is_cuda
                        && let Some(dw_tile) = dw_tile_opt
                    {
                        batch.parallel_branch_begin()?;
                        self.bf16_gemm_nn(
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
                        batch.parallel_branch_next()?;
                        self.bf16_gemm_tn_f32(
                            batch,
                            B::reborrow(z_view),
                            h_chunk,
                            B::reborrow(dw_tile),
                            cv,
                            cs,
                            d,
                            1.0,
                            acc_beta,
                            false,
                        )?;
                        if let Some(db_tile) = db_tile_opt {
                            self.bias_bwd_f32(
                                batch,
                                B::reborrow(z_view),
                                B::reborrow(db_tile),
                                cs,
                                cv,
                                acc_beta,
                            )?;
                        }
                        batch.parallel_branch_join()?;
                    } else {
                        self.bf16_gemm_nn(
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
                            self.bf16_gemm_tn_f32(
                                batch,
                                B::reborrow(z_view),
                                h_chunk,
                                B::reborrow(dw_tile),
                                cv,
                                cs,
                                d,
                                1.0,
                                acc_beta,
                                false,
                            )?;
                        }
                        if let Some(db_tile) = db_tile_opt {
                            self.bias_bwd_f32(
                                batch,
                                B::reborrow(z_view),
                                B::reborrow(db_tile),
                                cs,
                                cv,
                                acc_beta,
                            )?;
                        }
                        batch.barrier()?;
                    }

                    s_rel += cs;
                }
                v0 += cv;
            }

            s_grp += grp_len;
        }
        Ok(())
    }

    /// Forward-only Apple CCE pass: computes exact per-token `logprobs[S]` over an arbitrary
    /// vocabulary (`151,936+`) using only `scratch.memory_bytes()` (`~1.0 MiB`) without Pass 2
    /// backward recomputation (`clade:RES-233`, Stage A).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid temperature or buffer bounds.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn chunked_logprobs_fwd_bf16(
        &self,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        targets: &B::Buffer,
        row_weights: &B::Buffer,
        loss_out: &B::Buffer,
        logprob_out: &B::Buffer,
        scratch: &CceScratch<B>,
        params: &CceParams,
    ) -> Result<()> {
        if !params.temperature.is_finite() || params.temperature <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_logprobs_fwd_bf16",
                reason: "requires finite temperature > 0".to_owned(),
            });
        }
        if params.seq_len == 0 || params.vocab == 0 || params.hidden_dim == 0 {
            return Ok(());
        }
        let s_total = params.seq_len;
        let v_total = params.vocab;
        let d = params.hidden_dim;
        let chunk_s = scratch.chunk_s;
        let chunk_v = scratch.chunk_v;

        let mut s0 = 0_usize;
        while s0 < s_total {
            let cs = (s_total - s0).min(chunk_s);
            let h_chunk = hidden.slice(s0 * d * 2, cs * d * 2)?;
            let tgt_chunk = targets.slice(s0 * 4, cs * 4)?;
            let wt_chunk = row_weights.slice(s0 * 4, cs * 4)?;
            let loss_chunk = loss_out.slice(s0 * 4, cs * 4)?;
            let lp_chunk = logprob_out.slice(s0 * 4, cs * 4)?;

            let mut v0 = 0_usize;
            while v0 < v_total {
                let cv = (v_total - v0).min(chunk_v);
                let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                let z_view = scratch.z_tile.slice(0, cs * cv * 2)?;
                self.bf16_gemm_nt(
                    batch,
                    B::reborrow(h_chunk),
                    w_tile,
                    None,
                    scratch.dummy_bias.view(),
                    B::reborrow(z_view),
                    cs,
                    cv,
                    d,
                    scratch.is_cuda,
                )?;
                batch.barrier()?;

                let tp = CceTileParams {
                    rows: cs as u32,
                    chunk_v: cv as u32,
                    v_offset: v0 as u32,
                    mode: params.mode as u32,
                    softcap: params.softcap,
                    temperature: params.temperature,
                    is_first: u32::from(v0 == 0),
                    _pad: 0,
                    log_z_target: 0.0,
                    log_z_scale: 0.0,
                    label_smoothing: 0.0,
                    total_vocab: v_total as u32,
                };
                batch.set_kernel(&self.cce_lse_update_bf16)?;
                batch.set_buffer(0, z_view)?;
                batch.set_buffer(1, B::reborrow(tgt_chunk))?;
                batch.set_buffer(2, scratch.row_max.view())?;
                batch.set_buffer(3, scratch.row_sum.view())?;
                batch.set_buffer(4, scratch.target_logit.view())?;
                batch.set_buffer(5, scratch.row_logit_sum.view())?;
                batch.set_bytes(6, &tp)?;
                batch.dispatch_threadgroups((1, cs, 1), (256, 1, 1))?;
                batch.barrier()?;

                v0 += cv;
            }

            let fin_p = CceTileParams {
                rows: cs as u32,
                chunk_v: 0,
                v_offset: 0,
                mode: params.mode as u32,
                softcap: params.softcap,
                temperature: params.temperature,
                is_first: 0,
                _pad: 0,
                log_z_target: 0.0,
                log_z_scale: 0.0,
                label_smoothing: 0.0,
                total_vocab: v_total as u32,
            };
            batch.set_kernel(&self.cce_loss_finalize_f32)?;
            batch.set_buffer(0, scratch.row_max.view())?;
            batch.set_buffer(1, scratch.row_sum.view())?;
            batch.set_buffer(2, scratch.target_logit.view())?;
            batch.set_buffer(3, B::reborrow(tgt_chunk))?;
            batch.set_buffer(4, B::reborrow(wt_chunk))?;
            batch.set_buffer(5, scratch.lse.view())?;
            batch.set_buffer(6, lp_chunk)?;
            batch.set_buffer(7, loss_chunk)?;
            batch.set_buffer(8, scratch.row_logit_sum.view())?;
            batch.set_bytes(9, &fin_p)?;
            batch.dispatch_threads((cs, 1, 1), (cs.min(256), 1, 1))?;
            batch.barrier()?;

            s0 += cs;
        }
        Ok(())
    }
}
