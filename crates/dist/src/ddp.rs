//! Bucketed Distributed Data Parallel (`BucketedDdp`) gradient synchronization
//! (`clade:DES-545` §5.3, `clade:PLAN-125` PR-8.1).
//!
//! Packs contiguous trainable parameter gradients into flat buckets (default `25 MiB` matching
//! PyTorch DDP) to amortize collective launch latency, tracks cross-rank participation so
//! parameters unused on every rank keep `grad = None` (zero spurious weight decay), and
//! synchronizes active gradients via `AllReduce(Avg)`.
#![forbid(unsafe_code)]

use std::{sync::Arc, time::Instant};

use tensa_core::DType;
use tensa_nn::Parameter;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    error::{DistError, Result},
    group::{ProcessGroup, ReduceOp, broadcast_params},
};

/// Default DDP gradient bucket capacity (`25 MiB`, matching PyTorch `bucket_cap_mb = 25`).
pub const DEFAULT_DDP_BUCKET_CAP_BYTES: usize = 25 * 1024 * 1024;

/// Telemetry returned by [`BucketedDdp::sync_gradients`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DdpSyncStats {
    /// Number of gradient buckets synchronized.
    pub buckets_synced: usize,
    /// Total parameter tensors synchronized.
    pub params_synced: usize,
    /// Total gradient payload bytes reduced.
    pub bytes_reduced: usize,
    /// Wall-clock synchronization duration in microseconds.
    pub sync_us: u64,
}

#[derive(Debug, Clone)]
struct GradBucket {
    /// Indices into `BucketedDdp::params`.
    param_indices: Vec<usize>,
    /// Expected element count per parameter (captured at construction for bounds safety).
    param_numels: Vec<usize>,
    /// Total flattened FP32 scalar count in this bucket.
    total_elems: usize,
}

/// Distributed Data Parallel wrapper managing deterministic parameter broadcast and bucketed
/// gradient averaging across ranks.
#[derive(Debug)]
pub struct BucketedDdp<B: PrimBackend> {
    group: Arc<dyn ProcessGroup>,
    params: Vec<Parameter<B>>,
    buckets: Vec<GradBucket>,
    bucket_cap_bytes: usize,
}

impl<B: PrimBackend> BucketedDdp<B> {
    /// Creates a [`BucketedDdp`] coordinator over `params` using `group` and `bucket_cap_bytes`.
    ///
    /// # Errors
    /// Returns [`DistError::InvalidConfig`] if `bucket_cap_bytes < 4`.
    pub fn new(
        group: Arc<dyn ProcessGroup>,
        params: Vec<Parameter<B>>,
        bucket_cap_bytes: usize,
    ) -> Result<Self> {
        if bucket_cap_bytes < 4 {
            return Err(DistError::InvalidConfig(format!(
                "bucket_cap_bytes must be >= 4, got {bucket_cap_bytes}"
            )));
        }
        let max_elems_per_bucket = (bucket_cap_bytes / 4).max(1);
        let mut buckets = Vec::new();
        let mut cur_indices = Vec::new();
        let mut cur_numels = Vec::new();
        let mut cur_elems = 0_usize;

        // Pack trainable parameters in reverse order (matching backward execution order).
        for (idx, p) in params.iter().enumerate().rev() {
            if !p.requires_grad() {
                continue;
            }
            let n = p.numel();
            if !cur_indices.is_empty() && cur_elems.saturating_add(n) > max_elems_per_bucket {
                buckets.push(GradBucket {
                    param_indices: std::mem::take(&mut cur_indices),
                    param_numels: std::mem::take(&mut cur_numels),
                    total_elems: cur_elems,
                });
                cur_elems = 0;
            }
            cur_indices.push(idx);
            cur_numels.push(n);
            cur_elems = cur_elems.saturating_add(n);
        }
        if !cur_indices.is_empty() {
            buckets.push(GradBucket {
                param_indices: cur_indices,
                param_numels: cur_numels,
                total_elems: cur_elems,
            });
        }

        Ok(Self {
            group,
            params,
            buckets,
            bucket_cap_bytes,
        })
    }

    /// Underlying process group.
    #[must_use]
    pub fn group(&self) -> &Arc<dyn ProcessGroup> {
        &self.group
    }

    /// Number of gradient communication buckets formed.
    #[must_use]
    pub fn num_buckets(&self) -> usize {
        self.buckets.len()
    }

    /// Configured bucket cap in bytes.
    #[must_use]
    pub const fn bucket_cap_bytes(&self) -> usize {
        self.bucket_cap_bytes
    }

    /// Broadcasts all parameter tensors from `root` to every rank so all ranks begin training
    /// from identical initial weights.
    ///
    /// # Errors
    /// Propagates invalid `root`, collective, or device upload/download errors.
    pub fn broadcast_parameters(&self, root: usize) -> Result<()> {
        broadcast_params(self.group.as_ref(), &self.params, root)
    }

    /// Packs parameter gradients into flat buckets, averages them across all ranks via
    /// `ProcessGroup::all_reduce_f32(..., ReduceOp::Avg)`, and writes the averaged gradients back
    /// onto each participating [`Parameter`].
    ///
    /// Parameters with `grad == None` on **every** rank remain `None` (matching single-device
    /// `AdamW` behavior on unused branches / MoE experts without spurious weight decay).
    ///
    /// # Errors
    /// Propagates shape/collective/tensor errors.
    pub fn sync_gradients(&self) -> Result<DdpSyncStats> {
        let t0 = Instant::now();
        let mut stats = DdpSyncStats::default();
        if self.group.world_size() <= 1 {
            return Ok(stats);
        }

        for bucket in &self.buckets {
            let mut flat = vec![0.0_f32; bucket.total_elems];
            let mut participation = vec![0.0_f32; bucket.param_indices.len()];
            let mut meta: Vec<(usize, usize, usize, DType)> =
                Vec::with_capacity(bucket.param_indices.len());
            let mut offset = 0_usize;

            for (slot, (&p_idx, &expected_n)) in bucket
                .param_indices
                .iter()
                .zip(&bucket.param_numels)
                .enumerate()
            {
                let p = &self.params[p_idx];
                if p.numel() != expected_n {
                    return Err(DistError::CollectiveMismatch(format!(
                        "DDP param[{p_idx}] resized from {expected_n} to {} elements",
                        p.numel()
                    )));
                }
                let grad_dtype = if let Some(g) = p.grad() {
                    let g_vals = g.to_vec_f32()?;
                    if g_vals.len() != expected_n {
                        return Err(DistError::CollectiveMismatch(format!(
                            "DDP param[{p_idx}] grad len {} != expected {expected_n}",
                            g_vals.len()
                        )));
                    }
                    flat[offset..offset + expected_n].copy_from_slice(&g_vals);
                    participation[slot] = 1.0;
                    g.dtype()
                } else {
                    p.data().dtype()
                };
                meta.push((p_idx, offset, expected_n, grad_dtype));
                offset += expected_n;
            }

            self.group
                .all_reduce_f32(&mut participation, ReduceOp::Sum)?;
            self.group.all_reduce_f32(&mut flat, ReduceOp::Avg)?;

            for (slot, (p_idx, off, n, grad_dtype)) in meta.into_iter().enumerate() {
                let p = &self.params[p_idx];
                if participation[slot] == 0.0 {
                    // Unused across all ranks: keep `grad = None` to match single-device AdamW.
                    p.zero_grad();
                    continue;
                }
                let dev = p.data().device().clone();
                let shape = p.data().shape().clone();
                let mut synced = Tensor::from_slice_f32(&dev, &flat[off..off + n], shape)?;
                if grad_dtype != DType::F32 {
                    synced = synced.to_dtype(grad_dtype)?;
                }
                p.var().set_grad(Some(synced));
                stats.params_synced += 1;
            }

            stats.buckets_synced += 1;
            stats.bytes_reduced = stats
                .bytes_reduced
                .saturating_add(bucket.total_elems.saturating_mul(4));
        }

        stats.sync_us = t0.elapsed().as_micros() as u64;
        Ok(stats)
    }
}
