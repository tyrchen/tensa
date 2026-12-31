//! Bounded whole-step CUDA Graph cache for [`crate::full::CausalFullTrainer`] and
//! [`crate::lora::CausalLoraTrainer`] (`clade:DES-569`, `clade:PLAN-138`).
//!
//! Reduces 2,000+ per-step kernel & cuBLASLt launches across forward + CCE +
//! activation-checkpointed backward to a single `cuGraphLaunch` while preserving strict lifetime
//! invariants:
//! - Warmup on first sighting (eager `commit_and_wait`) so all lazy NVRTC JIT and cuBLASLt
//!   workspace allocations happen outside CUDA stream capture.
//! - Capture on second sighting (`begin_step_graph_capture` -> `commit_async().wait()?` ->
//!   `end_step_graph_capture`) protected by an RAII [`CaptureGuard`] so errors or panics always
//!   call `abort_step_graph_capture` and safely fall back to eager execution.
//! - Explicit invalidation (`invalidate_all`) whenever any scratch, RoPE, or parameter buffer is
//!   reallocated, and deterministic `Drop` cleanup (`destroy_step_graph`) for zero GPU leaks.
#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use tensa_core::{Backend, CommandList, PendingWork};
use tensa_ops::CCE_IGNORE_INDEX;

use crate::{
    data::CausalExample,
    error::{LmTrainError, Result},
    lora::{CausalStepStats, PackedSeq, validate_causal_example},
};

/// Maximum cached whole-step CUDA graphs per trainer (prevents unbounded graph VRAM on highly
/// variable un-packed datasets).
const MAX_STEP_GRAPHS: usize = 8;

/// Rounds an active packed token count up to a fixed token bucket so variable-length packed
/// batches reuse cached whole-step CUDA Graphs with high hit rates.
///
/// Buckets: `<= 64 -> 64`, `<= 128 -> 128`, `<= 256 -> 256`, `<= 512 -> 512`, and multiples of
/// `256` above `512`.
#[must_use]
pub const fn bucket_token_len(active_tokens: usize) -> usize {
    if active_tokens == 0 {
        0
    } else if active_tokens <= 64 {
        64
    } else if active_tokens <= 128 {
        128
    } else if active_tokens <= 256 {
        256
    } else if active_tokens <= 512 {
        512
    } else {
        active_tokens.div_ceil(256) * 256
    }
}

/// Builds a padded cumulative sequence length array `cu_seqlens` of length `bucket_tokens + 1`
/// for single-launch varlen causal SDPA with `num_seqs = 0` (fixed-param CUDA Graph compatible).
///
/// Trailing padding tokens `[active_tokens .. bucket_tokens)` form an isolated dummy segment with
/// `target = CCE_IGNORE_INDEX` and `row_weight = 0.0`, producing zero cross-document leakage and
/// exact zero gradient contribution.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn build_padded_cu_seqlens(segs: &[PackedSeq], bucket_tokens: usize) -> Vec<u32> {
    let mut cu = vec![bucket_tokens as u32; bucket_tokens + 1];
    cu[0] = 0;
    for (i, seg) in segs.iter().enumerate() {
        if i < bucket_tokens {
            cu[i + 1] = (seg.offset + seg.len) as u32;
        }
    }
    cu
}

/// Exact structural key identifying a captured forward+backward command topology.
///
/// Keyed by fixed padded token bucket `bucket_tokens` (NOT exact `seg_lens`), readout loss mode,
/// and `log Z` anchor scale so variable-length packed datasets achieve high graph cache hit rates
/// via single-launch varlen `cu_seqlens` attention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StepGraphKey {
    pub(crate) bucket_tokens: usize,
    pub(crate) mode: u8,
    pub(crate) log_z_bits: u32,
}

#[derive(Debug, Clone, Copy)]
enum StepGraphSlot {
    WarmingUp,
    Captured(u64),
    Disabled,
}

/// Telemetry counters for whole-step CUDA Graph execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepGraphStats {
    /// Whether whole-step CUDA Graph capture is active on this backend.
    pub enabled: bool,
    /// Number of successful whole-step graph captures.
    pub captures: u64,
    /// Number of steps executed via `replay_step_graph`.
    pub hits: u64,
    /// Number of keys that fell back to eager after capture failure.
    pub fallbacks: u64,
    /// Number of live captured graphs currently resident in the cache.
    pub cached_graphs: usize,
}

fn env_cuda_graph_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("TENSA_TRAIN_CUDA_GRAPH").ok().as_deref(),
            Some("0" | "false" | "FALSE" | "off" | "OFF")
        )
    })
}

/// RAII scope guard ensuring `abort_step_graph_capture()` runs on any error or unwind before
/// `end_step_graph_capture()` disarms it.
struct CaptureGuard<'a, B: Backend> {
    dev: &'a B,
    active: bool,
}

impl<'a, B: Backend> CaptureGuard<'a, B> {
    fn new(dev: &'a B) -> Self {
        Self { dev, active: true }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl<B: Backend> Drop for CaptureGuard<'_, B> {
    fn drop(&mut self) {
        if self.active {
            self.dev.abort_step_graph_capture();
        }
    }
}

/// Bounded LRU cache of whole-step executable CUDA Graphs owned by a trainer.
pub(crate) struct StepGraphCache<B: Backend> {
    dev: Arc<B>,
    enabled: bool,
    entries: Vec<(StepGraphKey, StepGraphSlot)>,
    captures: u64,
    hits: u64,
    fallbacks: u64,
}

impl<B: Backend> std::fmt::Debug for StepGraphCache<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepGraphCache")
            .field("enabled", &self.enabled)
            .field("entries", &self.entries.len())
            .field("captures", &self.captures)
            .field("hits", &self.hits)
            .field("fallbacks", &self.fallbacks)
            .finish()
    }
}

impl<B: Backend> StepGraphCache<B> {
    pub(crate) fn new(dev: Arc<B>) -> Self {
        let enabled = dev.supports_whole_step_graph() && env_cuda_graph_enabled();
        Self {
            dev,
            enabled,
            entries: Vec::with_capacity(MAX_STEP_GRAPHS),
            captures: 0,
            hits: 0,
            fallbacks: 0,
        }
    }

    pub(crate) const fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn stats(&self) -> StepGraphStats {
        let cached_graphs = self
            .entries
            .iter()
            .filter(|(_, s)| matches!(s, StepGraphSlot::Captured(_)))
            .count();
        StepGraphStats {
            enabled: self.enabled,
            captures: self.captures,
            hits: self.hits,
            fallbacks: self.fallbacks,
            cached_graphs,
        }
    }

    /// Destroys every cached executable CUDA Graph immediately.
    ///
    /// MUST be called whenever any buffer referenced by captured kernels (scratch, RoPE, or
    /// parameter buffers) is reallocated.
    pub(crate) fn invalidate_all(&mut self) {
        for (_, slot) in self.entries.drain(..) {
            if let StepGraphSlot::Captured(handle) = slot {
                self.dev.destroy_step_graph(handle);
            }
        }
    }

    /// Executes `encode_batch` either via a cached whole-step CUDA Graph replay, a fresh capture
    /// + replay (on the second sighting of `key`), or eager submission.
    ///
    /// Returns `Ok(true)` when executed via `replay_step_graph`, or `Ok(false)` when executed
    /// eagerly. When `wait_for_host` is `true`, guarantees device completion before returning so
    /// host-mapped `Placement::Host` buffers (`loss_host`, `logprob_host`) can be read safely.
    pub(crate) fn execute<F>(
        &mut self,
        key: StepGraphKey,
        allow_capture: bool,
        wait_for_host: bool,
        mut encode_batch: F,
    ) -> Result<bool>
    where
        F: FnMut(&mut B::Batch) -> Result<()>,
    {
        if !self.enabled || !allow_capture {
            let mut batch = self.dev.begin_batch()?;
            encode_batch(&mut batch)?;
            batch.commit_and_wait()?;
            return Ok(false);
        }

        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            // Move hit entry to MRU back.
            let (k, slot) = self.entries.remove(pos);
            match slot {
                StepGraphSlot::Captured(handle) => {
                    self.entries.push((k, slot));
                    self.dev.replay_step_graph(handle)?;
                    if wait_for_host {
                        self.dev.synchronize_device()?;
                    }
                    self.hits += 1;
                    return Ok(true);
                }
                StepGraphSlot::WarmingUp => {
                    let cap_res: Result<u64> = match self.dev.begin_step_graph_capture() {
                        Ok(()) => {
                            let mut guard = CaptureGuard::new(self.dev.as_ref());
                            let res = (|| -> Result<u64> {
                                let mut batch = self.dev.begin_batch()?;
                                encode_batch(&mut batch)?;
                                // `wait()` on CUDA capture checks `submit()` error without syncing
                                // the stream (`event` is `Ok(None)` during stream capture).
                                batch.commit_async().wait()?;
                                guard.disarm();
                                Ok(self.dev.end_step_graph_capture()?)
                            })();
                            if res.is_err() {
                                drop(guard);
                            }
                            res
                        }
                        Err(e) => Err(e.into()),
                    };
                    match cap_res {
                        Ok(handle) => match self.dev.replay_step_graph(handle) {
                            Ok(()) => {
                                if wait_for_host {
                                    self.dev.synchronize_device()?;
                                }
                                self.captures += 1;
                                self.hits += 1;
                                self.entries.push((k, StepGraphSlot::Captured(handle)));
                                return Ok(true);
                            }
                            Err(e) => {
                                tracing::warn!(
                                    error = %e,
                                    bucket_tokens = k.bucket_tokens,
                                    "whole-step CUDA graph first replay failed; disabling graph for key"
                                );
                                self.dev.destroy_step_graph(handle);
                                self.fallbacks += 1;
                                self.entries.push((k, StepGraphSlot::Disabled));
                            }
                        },
                        Err(e) => {
                            tracing::warn!(
                                error = %e,
                                bucket_tokens = k.bucket_tokens,
                                "whole-step CUDA graph capture failed; falling back to eager"
                            );
                            self.fallbacks += 1;
                            self.entries.push((k, StepGraphSlot::Disabled));
                        }
                    }
                }
                StepGraphSlot::Disabled => {
                    self.entries.push((k, slot));
                }
            }
        } else {
            // First sighting: evict LRU if full and record WarmingUp so eager pass warms up JIT.
            if self.entries.len() >= MAX_STEP_GRAPHS {
                let (_, evicted) = self.entries.remove(0);
                if let StepGraphSlot::Captured(handle) = evicted {
                    self.dev.destroy_step_graph(handle);
                }
            }
            self.entries.push((key, StepGraphSlot::WarmingUp));
        }

        let mut batch = self.dev.begin_batch()?;
        encode_batch(&mut batch)?;
        batch.commit_and_wait()?;
        Ok(false)
    }
}

impl<B: Backend> Drop for StepGraphCache<B> {
    fn drop(&mut self) {
        self.invalidate_all();
    }
}

/// Padded & bucketed packed sequence inputs ready for single-launch varlen attention + whole-step
/// CUDA Graph execution.
pub(crate) struct BucketedPackedInputs {
    pub(crate) segs: Vec<PackedSeq>,
    pub(crate) active_s: usize,
    pub(crate) bucket_s: usize,
    pub(crate) max_seq_len: usize,
    pub(crate) ids_i32: Vec<i32>,
    pub(crate) pos_ids: Vec<u32>,
    pub(crate) targets: Vec<u32>,
    pub(crate) row_weights: Vec<f32>,
    pub(crate) cu_seqlens: Vec<u32>,
}

/// Validates `examples`, packs them end-to-end, pads trailing tokens up to `bucket_token_len`,
/// and builds the padded `cu_seqlens` table (`len = bucket_s + 1`).
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn prepare_bucketed_packed_inputs(
    examples: &[&CausalExample],
    active_row_weights: &[f32],
    use_bucketing: bool,
) -> Result<BucketedPackedInputs> {
    let mut active_s = 0_usize;
    let mut max_seq_len = 0_usize;
    let mut segs = Vec::with_capacity(examples.len());
    for &ex in examples {
        validate_causal_example(ex)?;
        let len = ex.seq_len();
        segs.push(PackedSeq {
            offset: active_s,
            len,
        });
        active_s += len;
        max_seq_len = max_seq_len.max(len);
    }
    if active_row_weights.len() != active_s {
        return Err(LmTrainError::InvalidInput(format!(
            "row_weights len ({}) != packed active_s ({active_s})",
            active_row_weights.len()
        )));
    }
    let bucket_s = if use_bucketing {
        bucket_token_len(active_s)
    } else {
        active_s
    };
    let mut ids_i32 = Vec::with_capacity(bucket_s);
    let mut pos_ids = Vec::with_capacity(bucket_s);
    let mut targets = Vec::with_capacity(bucket_s);
    let mut row_weights = Vec::with_capacity(bucket_s);
    for &ex in examples {
        ids_i32.extend(ex.input_ids.iter().map(|&id| id as i32));
        pos_ids.extend(0..ex.seq_len() as u32);
        targets.extend_from_slice(&ex.targets);
    }
    row_weights.extend_from_slice(active_row_weights);

    // Trailing bucket padding tokens form an isolated dummy segment with ignored targets & 0 wt.
    let pad = bucket_s.saturating_sub(active_s);
    if pad > 0 {
        ids_i32.resize(bucket_s, 0);
        pos_ids.resize(bucket_s, 0);
        targets.resize(bucket_s, CCE_IGNORE_INDEX);
        row_weights.resize(bucket_s, 0.0);
    }
    let cu_seqlens = build_padded_cu_seqlens(&segs, bucket_s);
    Ok(BucketedPackedInputs {
        segs,
        active_s,
        bucket_s,
        max_seq_len: max_seq_len.max(1),
        ids_i32,
        pos_ids,
        targets,
        row_weights,
        cu_seqlens,
    })
}

/// Copies packed `(input_ids, pos_ids, targets, row_weights, cu_seqlens)` in-place into
/// pre-allocated device buffers with zero `cuMemAlloc` / `cuMemFree` churn so whole-step CUDA
/// Graph pointers stay constant across steps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_packed_inputs_dev<B: Backend>(
    dev: &B,
    ids_dev: &mut B::Buffer,
    pos_dev: &mut B::Buffer,
    tgt_dev: &mut B::Buffer,
    wt_dev: &mut B::Buffer,
    cu_seqlens_dev: Option<&mut B::Buffer>,
    ids_i32: &[i32],
    pos_ids: &[u32],
    targets: &[u32],
    row_weights: &[f32],
    cu_seqlens: Option<&[u32]>,
) -> Result<()> {
    let n = ids_i32.len();
    if pos_ids.len() != n || targets.len() != n || row_weights.len() != n {
        return Err(LmTrainError::InvalidInput(format!(
            "packed input length mismatch: ids={n}, pos={}, targets={}, weights={}",
            pos_ids.len(),
            targets.len(),
            row_weights.len()
        )));
    }
    dev.write_device_slice(ids_dev, ids_i32)?;
    dev.write_device_slice(pos_dev, pos_ids)?;
    dev.write_device_slice(tgt_dev, targets)?;
    dev.write_device_slice(wt_dev, row_weights)?;
    if let (Some(buf), Some(cu)) = (cu_seqlens_dev, cu_seqlens) {
        dev.write_device_slice(buf, cu)?;
    }
    Ok(())
}

/// Aggregates per-token host `losses` and `logprobs` into per-example [`CausalStepStats`].
#[allow(clippy::cast_precision_loss)]
pub(crate) fn collect_step_stats(
    examples: &[&CausalExample],
    segs: &[PackedSeq],
    losses: &[f32],
    logprobs: &[f32],
) -> Vec<CausalStepStats> {
    let mut out = Vec::with_capacity(examples.len());
    for (&ex, seg) in examples.iter().zip(segs) {
        let ls_slice = &losses[seg.offset..seg.offset + seg.len];
        let lp_slice = &logprobs[seg.offset..seg.offset + seg.len];
        let mut total_loss = 0.0_f64;
        let mut nll_sum = 0.0_f64;
        let mut sup = 0_usize;
        for ((&t, &ls), &lp) in ex.targets.iter().zip(ls_slice).zip(lp_slice) {
            if t != CCE_IGNORE_INDEX {
                total_loss += f64::from(ls);
                nll_sum -= f64::from(lp);
                sup += 1;
            }
        }
        out.push(CausalStepStats {
            total_loss,
            mean_nll: nll_sum / (sup.max(1) as f64),
            supervised_tokens: sup,
            logprobs: lp_slice.to_vec(),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fixed_bucket_step_graph_key_hits_across_varying_seg_lens() {
        assert_eq!(bucket_token_len(0), 0);
        assert_eq!(bucket_token_len(53), 64);
        assert_eq!(bucket_token_len(64), 64);
        assert_eq!(bucket_token_len(65), 128);
        assert_eq!(bucket_token_len(513), 768);

        // Two packed batches with totally different seg_lens ([11, 23, 19] vs [5, 48]),
        // both totaling 53 tokens -> bucket 64 -> identical StepGraphKey!
        let make_ex = |len: usize| CausalExample {
            input_ids: (1..=len as u32).collect(),
            targets: (1..=len as u32).collect(),
        };
        let a1 = make_ex(11);
        let a2 = make_ex(23);
        let a3 = make_ex(19);
        let b1 = make_ex(5);
        let b2 = make_ex(48);

        let p1 = prepare_bucketed_packed_inputs(&[&a1, &a2, &a3], &[1.0; 53], true).expect("p1");
        let p2 = prepare_bucketed_packed_inputs(&[&b1, &b2], &[1.0; 53], true).expect("p2");

        assert_eq!(p1.bucket_s, 64);
        assert_eq!(p2.bucket_s, 64);
        assert_eq!(p1.cu_seqlens.len(), 65);
        assert_eq!(p2.cu_seqlens.len(), 65);
        assert_eq!(&p1.cu_seqlens[..5], &[0, 11, 34, 53, 64]);
        assert_eq!(&p2.cu_seqlens[..4], &[0, 5, 53, 64]);
        // Trailing padded targets must be CCE_IGNORE_INDEX with 0.0 weight.
        assert!(p1.targets[53..].iter().all(|&t| t == CCE_IGNORE_INDEX));
        assert!(p1.row_weights[53..].iter().all(|&w| w == 0.0));

        let k1 = StepGraphKey {
            bucket_tokens: p1.bucket_s,
            mode: 0,
            log_z_bits: 0,
        };
        let k2 = StepGraphKey {
            bucket_tokens: p2.bucket_s,
            mode: 0,
            log_z_bits: 0,
        };
        assert_eq!(
            k1, k2,
            "StepGraphKey must match across different seg_lens in the same bucket"
        );
    }
}
