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
    lora::{CausalStepStats, PackedSeq},
};

/// Maximum cached whole-step CUDA graphs per trainer (prevents unbounded graph VRAM on highly
/// variable un-packed datasets).
const MAX_STEP_GRAPHS: usize = 8;

/// Exact structural key identifying a captured forward+backward command topology.
///
/// Any change in packed segment lengths, readout loss mode, or `log Z` anchor scale produces a
/// distinct key so captured kernel arguments remain bit-exact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StepGraphKey {
    pub(crate) seg_lens: Vec<usize>,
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
                                    seg_lens = ?k.seg_lens,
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
                                seg_lens = ?k.seg_lens,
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

/// Copies packed `(input_ids, pos_ids, targets, row_weights)` in-place into pre-allocated device
/// buffers with zero `cuMemAlloc` / `cuMemFree` churn and zero temporary heap allocations so
/// whole-step CUDA Graph pointers stay constant across steps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_packed_inputs_dev<B: Backend>(
    dev: &B,
    ids_dev: &mut B::Buffer,
    pos_dev: &mut B::Buffer,
    tgt_dev: &mut B::Buffer,
    wt_dev: &mut B::Buffer,
    ids_i32: &[i32],
    pos_ids: &[u32],
    targets: &[u32],
    row_weights: &[f32],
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
