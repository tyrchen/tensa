//! Bounded multi-bucket whole-step CUDA Graph cache with gradient accumulation support for
//! [`crate::full::CausalFullTrainer`] and [`crate::lora::CausalLoraTrainer`] (`clade:DES-569`,
//! `clade:PLAN-138`).
//!
//! Reduces 2,000+ per-step kernel & cuBLASLt launches across forward + CCE +
//! activation-checkpointed backward to a single `cuGraphLaunch` while preserving strict lifetime
//! invariants:
//! - Bounded multi-bucket LRU cache keyed by configurable sequence-length buckets (default `{64,
//!   128, 256, 512, 1024, 2048, 4096}`, capped by `max_cached_buckets`) so alternating packed
//!   varlen batches achieve high cache hit rates with zero re-capture thrashing.
//! - Dedicated bucket-independent control slots (`ACCUM_ZERO_GRAD_GRAPH_MODE`,
//!   `ACCUM_OPTIM_STEP_GRAPH_MODE`) paired with bucketed `ACCUM_MICRO_STEP_GRAPH_MODE` so
//!   multi-micro-step gradient accumulation replays inside CUDA Graphs with zero re-capture.
//! - Warmup on first sighting (eager `commit_and_wait`) so all lazy NVRTC JIT and cuBLASLt
//!   workspace allocations happen outside CUDA stream capture.
//! - Capture on second sighting protected by an RAII [`CaptureGuard`] so errors or panics always
//!   call `abort_step_graph_capture` and safely fall back to eager execution.
//! - Explicit invalidation (`invalidate_all`) whenever any scratch, RoPE, or parameter buffer is
//!   reallocated, and deterministic `Drop` cleanup (`destroy_step_graph`) for zero GPU leaks.
#![forbid(unsafe_code)]

use std::{
    collections::HashSet,
    sync::{Arc, OnceLock},
};

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, PendingWork};
use tensa_ops::CCE_IGNORE_INDEX;

use crate::{
    data::CausalExample,
    error::{LmTrainError, Result},
    lora::{CausalStepStats, PackedSeq, validate_causal_example},
};

/// Default sorted token-bucket table for multi-bucket whole-step CUDA Graph caching.
pub const DEFAULT_STEP_GRAPH_BUCKETS: &[usize] = &[64, 128, 256, 512, 1024, 2048, 4096];

/// Default maximum distinct seqlen buckets cached concurrently per trainer.
pub const DEFAULT_MAX_CACHED_BUCKETS: usize = 8;

/// Graph mode tag identifying a full-step SFT CUDA Graph (ZeroGrad + Forward + 1 MiB CCE +
/// Checkpointed Backward + GradNorm/Clip + Guarded Step Advance + AdamW + BF16 Sync + ZeroGrad).
pub const FULL_STEP_SFT_GRAPH_MODE: u8 = 0x80;

/// Graph mode tag identifying a bucket-independent ZeroGrad control graph executed on micro-step 0
/// of gradient accumulation (`bucket_tokens == 0`).
pub const ACCUM_ZERO_GRAD_GRAPH_MODE: u8 = 0x81;

/// Graph mode tag identifying a bucketed gradient-accumulation micro-step graph (Forward + 1 MiB
/// CCE + Checkpointed Backward accumulating into existing gradient buffers, no optimizer step).
pub const ACCUM_MICRO_STEP_GRAPH_MODE: u8 = 0x82;

/// Graph mode tag identifying a bucket-independent gradient-accumulation optimizer graph
/// (GradNorm/Clip + Guarded Step Advance + AdamW `use_ctrl = 3` + BF16 Sync + ZeroGrad,
/// `bucket_tokens == 0`).
pub const ACCUM_OPTIM_STEP_GRAPH_MODE: u8 = 0x83;

const fn is_accum_graph_mode(mode: u8) -> bool {
    matches!(
        mode,
        ACCUM_ZERO_GRAD_GRAPH_MODE | ACCUM_MICRO_STEP_GRAPH_MODE | ACCUM_OPTIM_STEP_GRAPH_MODE
    )
}

/// Configuration for multi-bucket [`TrainStepGraph`] caching and LRU eviction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainStepGraphConfig {
    /// Whether whole-step CUDA Graph capture/replay is requested.
    pub enabled: bool,
    /// Sorted ascending token-bucket capacities (empty uses [`DEFAULT_STEP_GRAPH_BUCKETS`]).
    pub buckets: Vec<usize>,
    /// Maximum distinct seqlen buckets cached simultaneously (`>= 1`, LRU-evicted on overflow).
    pub max_cached_buckets: usize,
}

impl Default for TrainStepGraphConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            buckets: DEFAULT_STEP_GRAPH_BUCKETS.to_vec(),
            max_cached_buckets: DEFAULT_MAX_CACHED_BUCKETS,
        }
    }
}

fn normalize_buckets(buckets: &[usize]) -> Vec<usize> {
    let mut out: Vec<usize> = buckets.iter().copied().filter(|&b| b > 0).collect();
    if out.is_empty() {
        return DEFAULT_STEP_GRAPH_BUCKETS.to_vec();
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Rounds an active packed token count up to the smallest configured bucket `>= active_tokens`,
/// or to a multiple of `256` when `active_tokens` exceeds the largest configured bucket.
#[must_use]
pub fn select_bucket_len(buckets: &[usize], active_tokens: usize) -> usize {
    if active_tokens == 0 {
        return 0;
    }
    if buckets.is_empty() {
        return bucket_token_len(active_tokens);
    }
    for &b in buckets {
        if b >= active_tokens {
            return b;
        }
    }
    active_tokens.div_ceil(256) * 256
}

/// Rounds an active packed token count up to a fixed default token bucket so variable-length
/// packed batches reuse cached whole-step CUDA Graphs with high hit rates.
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

/// Strongly-typed lifecycle state for [`TrainStepGraph`] (`clade:DES-569`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainStepGraphState {
    /// No graph has been warmed up or captured for the current shape/config yet.
    #[default]
    Uncaptured,
    /// First sighting executed eagerly to warm lazy NVRTC JIT and cuBLASLt workspaces.
    Warmup,
    /// Executable CUDA Graph captured and ready for single-launch replay.
    Captured,
    /// Previously captured graph(s) invalidated after shape/arena reallocation or config change.
    Invalidated,
    /// Graph capture disabled by config/backend or safely fell back to eager execution.
    Fallback,
}

/// Exact structural key identifying a captured forward+backward, full-step, or gradient-accum
/// command topology.
///
/// Keyed by fixed padded token bucket `bucket_tokens` (`0` for bucket-independent control graphs
/// such as `ACCUM_ZERO_GRAD_GRAPH_MODE` / `ACCUM_OPTIM_STEP_GRAPH_MODE`), readout/step mode, and
/// `log Z` anchor scale so variable-length packed datasets achieve high graph cache hit rates via
/// single-launch varlen `cu_seqlens` attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StepGraphKey {
    /// Padded token bucket capacity (`0` for bucket-independent control graphs).
    pub bucket_tokens: usize,
    /// Execution mode tag (`0` = CE fwd+bwd, `1` = Linear fwd+bwd, `0x80` = Full SFT step,
    /// `0x81` = AccumZeroGrad, `0x82` = AccumMicroStep, `0x83` = AccumOptimizerStep).
    pub mode: u8,
    /// Bit-encoded `log Z` anchor weight (`0` when unused).
    pub log_z_bits: u32,
}

#[derive(Debug, Clone, Copy)]
enum StepGraphSlot {
    WarmingUp,
    Captured(u64),
    Disabled,
}

/// Telemetry counters for multi-bucket whole-step & gradient-accumulation CUDA Graph execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StepGraphStats {
    /// Whether whole-step CUDA Graph capture is active on this backend.
    pub enabled: bool,
    /// Aggregate lifecycle state of the step graph cache.
    pub state: TrainStepGraphState,
    /// Number of successful whole-step / micro-step / optimizer graph captures.
    pub captures: u64,
    /// Number of steps executed via `replay_step_graph`.
    pub hits: u64,
    /// Number of keys that fell back to eager after capture failure.
    pub fallbacks: u64,
    /// Number of cache invalidations triggered by arena resize or config changes.
    pub invalidations: u64,
    /// Total number of live captured executable graphs currently resident (bucketed + control).
    pub cached_graphs: usize,
    /// Number of distinct live captured seqlen buckets currently resident in the LRU cache.
    #[serde(default)]
    pub cached_buckets: usize,
    /// Configured maximum distinct seqlen buckets cached before LRU eviction.
    #[serde(default)]
    pub max_cached_buckets: usize,
    /// Number of steady-state cache hits on already-captured seqlen buckets.
    #[serde(default)]
    pub bucket_hits: u64,
    /// Number of cache misses on seqlen buckets (warmup sighting or initial capture).
    #[serde(default)]
    pub bucket_misses: u64,
    /// Number of captured seqlen bucket graphs evicted by LRU when exceeding `max_cached_buckets`.
    #[serde(default)]
    pub evictions: u64,
    /// Number of replays of gradient-accumulation graphs (`AccumZeroGrad` / `AccumMicroStep` /
    /// `AccumOptimizerStep`).
    #[serde(default)]
    pub accum_graph_replays: u64,
}

impl StepGraphStats {
    /// Alias for [`Self::hits`] (total single-launch CUDA Graph replays).
    #[must_use]
    pub const fn replays(&self) -> u64 {
        self.hits
    }
}

/// Aggregate result returned by single-graph full-step or gradient-accumulation training.
#[derive(Debug, Clone)]
pub struct TrainStepOutcome {
    /// Completed optimizer step counter after this step (unchanged after a micro-step).
    pub step: u64,
    /// Per-example loss/logprob statistics (empty when `readback_metrics == false`).
    pub example_stats: Vec<CausalStepStats>,
    /// Real non-padding tokens processed across all packed documents in this step.
    pub active_tokens: usize,
    /// Allocated fixed-bucket token capacity executed on device (`>= active_tokens`).
    pub bucket_tokens: usize,
    /// Supervised (non-ignored) tokens in this step.
    pub supervised_tokens: usize,
    /// `true` when this step executed via single-launch CUDA Graph replay.
    pub graph_replayed: bool,
    /// Updated step-graph telemetry snapshot after this step.
    pub graph_stats: StepGraphStats,
}

impl TrainStepOutcome {
    /// Effective non-padding token ratio (`active_tokens / bucket_tokens`) in `[0.0, 1.0]`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn effective_token_ratio(&self) -> f64 {
        if self.bucket_tokens == 0 {
            0.0
        } else {
            ((self.active_tokens as f64) / (self.bucket_tokens as f64)).clamp(0.0, 1.0)
        }
    }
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

/// Bounded multi-bucket LRU cache of whole-step and gradient-accumulation executable CUDA Graphs
/// with explicit lifecycle state (`Uncaptured -> Warmup -> Captured -> Invalidated / Fallback`)
/// and deterministic `Drop` reclamation.
pub struct TrainStepGraph<B: Backend> {
    dev: Arc<B>,
    enabled: bool,
    state: TrainStepGraphState,
    buckets: Vec<usize>,
    max_cached_buckets: usize,
    /// Bucketed entries (`key.bucket_tokens > 0`), ordered LRU-front to MRU-back.
    entries: Vec<(StepGraphKey, StepGraphSlot)>,
    /// Bucket-independent control graphs (`key.bucket_tokens == 0`, e.g. `AccumZeroGrad` /
    /// `AccumOptimizerStep`) that never compete with or evict seqlen buckets.
    control_entries: Vec<(StepGraphKey, StepGraphSlot)>,
    captures: u64,
    hits: u64,
    fallbacks: u64,
    invalidations: u64,
    bucket_hits: u64,
    bucket_misses: u64,
    evictions: u64,
    accum_graph_replays: u64,
}

/// Internal alias retained for existing trainer fields.
pub(crate) type StepGraphCache<B> = TrainStepGraph<B>;

impl<B: Backend> std::fmt::Debug for TrainStepGraph<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrainStepGraph")
            .field("enabled", &self.enabled)
            .field("state", &self.state)
            .field("buckets", &self.buckets)
            .field("max_cached_buckets", &self.max_cached_buckets)
            .field("entries", &self.entries.len())
            .field("control_entries", &self.control_entries.len())
            .field("captures", &self.captures)
            .field("hits", &self.hits)
            .field("bucket_hits", &self.bucket_hits)
            .field("bucket_misses", &self.bucket_misses)
            .field("evictions", &self.evictions)
            .field("accum_graph_replays", &self.accum_graph_replays)
            .field("fallbacks", &self.fallbacks)
            .field("invalidations", &self.invalidations)
            .finish()
    }
}

impl<B: Backend> TrainStepGraph<B> {
    /// Creates a new [`TrainStepGraph`] with default buckets and automatic backend & environment
    /// detection.
    #[must_use]
    pub fn new(dev: Arc<B>) -> Self {
        Self::with_config(dev, TrainStepGraphConfig::default())
    }

    /// Creates a new [`TrainStepGraph`] honoring an explicit config toggle (`requested`).
    #[must_use]
    pub fn with_enabled(dev: Arc<B>, requested: bool) -> Self {
        Self::with_config(
            dev,
            TrainStepGraphConfig {
                enabled: requested,
                ..TrainStepGraphConfig::default()
            },
        )
    }

    /// Creates a new [`TrainStepGraph`] with explicit bucket table and LRU capacity cap.
    #[must_use]
    pub fn with_config(dev: Arc<B>, cfg: TrainStepGraphConfig) -> Self {
        let enabled = cfg.enabled && dev.supports_whole_step_graph() && env_cuda_graph_enabled();
        let state = if enabled {
            TrainStepGraphState::Uncaptured
        } else {
            TrainStepGraphState::Fallback
        };
        let buckets = normalize_buckets(&cfg.buckets);
        let max_cached_buckets = cfg.max_cached_buckets.max(1);
        Self {
            dev,
            enabled,
            state,
            buckets,
            max_cached_buckets,
            entries: Vec::with_capacity(max_cached_buckets),
            control_entries: Vec::with_capacity(4),
            captures: 0,
            hits: 0,
            fallbacks: 0,
            invalidations: 0,
            bucket_hits: 0,
            bucket_misses: 0,
            evictions: 0,
            accum_graph_replays: 0,
        }
    }

    /// Returns whether CUDA Graph capture/replay is enabled on this cache.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns the configured sorted token-bucket table.
    #[must_use]
    pub fn buckets(&self) -> &[usize] {
        &self.buckets
    }

    /// Returns the configured maximum number of distinct cached seqlen buckets.
    #[must_use]
    pub const fn max_cached_buckets(&self) -> usize {
        self.max_cached_buckets
    }

    /// Selects the smallest configured token bucket `>= active_tokens`.
    #[must_use]
    pub fn select_bucket(&self, active_tokens: usize) -> usize {
        select_bucket_len(&self.buckets, active_tokens)
    }

    /// Updates the configured token-bucket table (invalidates existing bucket graphs only if the
    /// table actually changed and entries were resident).
    pub fn set_buckets(&mut self, buckets: Vec<usize>) {
        let normalized = normalize_buckets(&buckets);
        if self.buckets != normalized {
            self.buckets = normalized;
            if !self.entries.is_empty() {
                self.invalidate_all();
            }
        }
    }

    /// Updates `max_cached_buckets` (`>= 1`), immediately LRU-evicting excess cached buckets and
    /// destroying their CUDA Graph handles cleanly.
    pub fn set_max_cached_buckets(&mut self, max_cached_buckets: usize) {
        self.max_cached_buckets = max_cached_buckets.max(1);
        self.evict_excess_buckets(None);
    }

    /// Returns the current aggregate [`TrainStepGraphState`].
    #[must_use]
    pub const fn state(&self) -> TrainStepGraphState {
        self.state
    }

    /// Returns the lifecycle state of a specific [`StepGraphKey`].
    #[must_use]
    pub fn slot_state(&self, key: &StepGraphKey) -> TrainStepGraphState {
        if !self.enabled {
            return TrainStepGraphState::Fallback;
        }
        let table = if key.bucket_tokens == 0 {
            &self.control_entries
        } else {
            &self.entries
        };
        match table.iter().find(|(k, _)| k == key) {
            Some((_, StepGraphSlot::WarmingUp)) => TrainStepGraphState::Warmup,
            Some((_, StepGraphSlot::Captured(_))) => TrainStepGraphState::Captured,
            Some((_, StepGraphSlot::Disabled)) => TrainStepGraphState::Fallback,
            None => {
                if self.invalidations > 0 {
                    TrainStepGraphState::Invalidated
                } else {
                    TrainStepGraphState::Uncaptured
                }
            }
        }
    }

    /// Enables or disables CUDA Graph capture dynamically, cleanly destroying any resident
    /// executable graphs on disable.
    pub fn set_enabled(&mut self, requested: bool) {
        let next = requested && self.dev.supports_whole_step_graph() && env_cuda_graph_enabled();
        if self.enabled && !next {
            self.invalidate_all();
            self.enabled = false;
            self.state = TrainStepGraphState::Fallback;
        } else if !self.enabled && next {
            self.enabled = true;
            self.state = TrainStepGraphState::Uncaptured;
        }
    }

    /// Current telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> StepGraphStats {
        let mut distinct_captured_buckets = HashSet::new();
        let mut bucket_captured_count = 0_usize;
        for (k, slot) in &self.entries {
            if matches!(slot, StepGraphSlot::Captured(_)) {
                bucket_captured_count += 1;
                distinct_captured_buckets.insert(k.bucket_tokens);
            }
        }
        let ctrl_captured_count = self
            .control_entries
            .iter()
            .filter(|(_, s)| matches!(s, StepGraphSlot::Captured(_)))
            .count();
        StepGraphStats {
            enabled: self.enabled,
            state: self.state,
            captures: self.captures,
            hits: self.hits,
            fallbacks: self.fallbacks,
            invalidations: self.invalidations,
            cached_graphs: bucket_captured_count + ctrl_captured_count,
            cached_buckets: distinct_captured_buckets.len(),
            max_cached_buckets: self.max_cached_buckets,
            bucket_hits: self.bucket_hits,
            bucket_misses: self.bucket_misses,
            evictions: self.evictions,
            accum_graph_replays: self.accum_graph_replays,
        }
    }

    fn distinct_entry_buckets(&self) -> usize {
        let mut seen = HashSet::new();
        for (k, _) in &self.entries {
            seen.insert(k.bucket_tokens);
        }
        seen.len()
    }

    /// Evicts oldest (LRU) seqlen buckets until distinct cached buckets `<= target_cap`
    /// (leaving room for `incoming_bucket` if provided and not yet present).
    fn evict_excess_buckets(&mut self, incoming_bucket: Option<usize>) {
        let reserve = match incoming_bucket {
            Some(b) if !self.entries.iter().any(|(k, _)| k.bucket_tokens == b) => 1,
            _ => 0,
        };
        let target = self.max_cached_buckets.saturating_sub(reserve);
        while self.distinct_entry_buckets() > target {
            let Some(&(first_key, _)) = self.entries.first() else {
                break;
            };
            let victim_bucket = first_key.bucket_tokens;
            let mut evicted_captured = false;
            let mut remaining = Vec::with_capacity(self.entries.len());
            for (k, slot) in self.entries.drain(..) {
                if k.bucket_tokens == victim_bucket {
                    if let StepGraphSlot::Captured(handle) = slot {
                        self.dev.destroy_step_graph(handle);
                        evicted_captured = true;
                    }
                } else {
                    remaining.push((k, slot));
                }
            }
            self.entries = remaining;
            if evicted_captured {
                self.evictions = self.evictions.saturating_add(1);
            }
        }
    }

    /// Destroys every cached executable CUDA Graph immediately (both bucketed and control).
    ///
    /// MUST be called whenever any buffer referenced by captured kernels (scratch, RoPE, or
    /// parameter buffers) is reallocated.
    pub fn invalidate_all(&mut self) {
        let had_entries = !self.entries.is_empty() || !self.control_entries.is_empty();
        for (_, slot) in self.entries.drain(..).chain(self.control_entries.drain(..)) {
            if let StepGraphSlot::Captured(handle) = slot {
                self.dev.destroy_step_graph(handle);
            }
        }
        if had_entries {
            self.invalidations = self.invalidations.saturating_add(1);
            if self.enabled {
                self.state = TrainStepGraphState::Invalidated;
            }
        }
    }

    /// Executes `encode_batch` either via a cached whole-step/accum CUDA Graph replay, a fresh
    /// capture + replay (on the second sighting of `key`), or eager submission.
    ///
    /// Returns `Ok(true)` when executed via `replay_step_graph`, or `Ok(false)` when executed
    /// eagerly. When `wait_for_host` is `true`, guarantees device completion before returning so
    /// host-mapped `Placement::Host` buffers (`loss_host`, `logprob_host`) can be read safely.
    ///
    /// # Errors
    ///
    /// Propagates command encoding, submission, or replay errors.
    #[allow(clippy::too_many_lines)]
    pub fn execute<F>(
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

        let is_bucketed = key.bucket_tokens > 0;
        let is_accum = is_accum_graph_mode(key.mode);

        let pos_opt = if is_bucketed {
            self.entries.iter().position(|(k, _)| *k == key)
        } else {
            self.control_entries.iter().position(|(k, _)| *k == key)
        };

        if let Some(pos) = pos_opt {
            let (k, slot) = if is_bucketed {
                self.entries.remove(pos)
            } else {
                self.control_entries.remove(pos)
            };
            match slot {
                StepGraphSlot::Captured(handle) => {
                    if is_bucketed {
                        self.entries.push((k, slot));
                    } else {
                        self.control_entries.push((k, slot));
                    }
                    self.dev.replay_step_graph(handle)?;
                    if wait_for_host {
                        self.dev.synchronize_device()?;
                    }
                    self.hits += 1;
                    if is_bucketed {
                        self.bucket_hits += 1;
                    }
                    if is_accum {
                        self.accum_graph_replays += 1;
                    }
                    self.state = TrainStepGraphState::Captured;
                    return Ok(true);
                }
                StepGraphSlot::WarmingUp => {
                    if is_bucketed {
                        self.bucket_misses += 1;
                    }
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
                                if is_accum {
                                    self.accum_graph_replays += 1;
                                }
                                self.state = TrainStepGraphState::Captured;
                                let next_slot = StepGraphSlot::Captured(handle);
                                if is_bucketed {
                                    self.entries.push((k, next_slot));
                                } else {
                                    self.control_entries.push((k, next_slot));
                                }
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
                                self.state = TrainStepGraphState::Fallback;
                                if is_bucketed {
                                    self.entries.push((k, StepGraphSlot::Disabled));
                                } else {
                                    self.control_entries.push((k, StepGraphSlot::Disabled));
                                }
                            }
                        },
                        Err(e) => {
                            tracing::warn!(
                                error = %e,
                                bucket_tokens = k.bucket_tokens,
                                "whole-step CUDA graph capture failed; falling back to eager"
                            );
                            self.fallbacks += 1;
                            self.state = TrainStepGraphState::Fallback;
                            if is_bucketed {
                                self.entries.push((k, StepGraphSlot::Disabled));
                            } else {
                                self.control_entries.push((k, StepGraphSlot::Disabled));
                            }
                        }
                    }
                }
                StepGraphSlot::Disabled => {
                    if is_bucketed {
                        self.entries.push((k, slot));
                    } else {
                        self.control_entries.push((k, slot));
                    }
                }
            }
        } else {
            // First sighting: evict LRU bucket if full and record WarmingUp so eager pass warms
            // up lazy NVRTC JIT and cuBLASLt workspaces outside stream capture.
            if is_bucketed {
                self.bucket_misses += 1;
                self.evict_excess_buckets(Some(key.bucket_tokens));
                self.entries.push((key, StepGraphSlot::WarmingUp));
            } else {
                self.control_entries.push((key, StepGraphSlot::WarmingUp));
            }
            if self.state != TrainStepGraphState::Captured {
                self.state = TrainStepGraphState::Warmup;
            }
        }

        let mut batch = self.dev.begin_batch()?;
        encode_batch(&mut batch)?;
        batch.commit_and_wait()?;
        Ok(false)
    }
}

impl<B: Backend> Drop for TrainStepGraph<B> {
    fn drop(&mut self) {
        self.invalidate_all();
    }
}

/// Executes `encode_batch` through `cache` (capturing/replaying a CUDA Graph when enabled) or
/// falls back to a single eager batch when `cache` is `None`.
pub(crate) fn execute_step_or_eager<B, F>(
    dev: &B,
    cache: &mut Option<TrainStepGraph<B>>,
    key: StepGraphKey,
    allow_capture: bool,
    readback_metrics: bool,
    mut encode_batch: F,
) -> Result<bool>
where
    B: Backend,
    F: FnMut(&mut B::Batch) -> Result<()>,
{
    if let Some(sg) = cache.as_mut() {
        sg.execute(key, allow_capture, readback_metrics, encode_batch)
    } else {
        let mut batch = dev.begin_batch()?;
        encode_batch(&mut batch)?;
        batch.commit_and_wait()?;
        Ok(false)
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
pub(crate) fn prepare_bucketed_packed_inputs(
    examples: &[&CausalExample],
    active_row_weights: &[f32],
    use_bucketing: bool,
) -> Result<BucketedPackedInputs> {
    prepare_bucketed_packed_inputs_with_buckets(examples, active_row_weights, use_bucketing, None)
}

/// Same as [`prepare_bucketed_packed_inputs`], using an optional custom sorted bucket table.
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn prepare_bucketed_packed_inputs_with_buckets(
    examples: &[&CausalExample],
    active_row_weights: &[f32],
    use_bucketing: bool,
    buckets: Option<&[usize]>,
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
        match buckets {
            Some(b) if !b.is_empty() => select_bucket_len(b, active_s),
            _ => bucket_token_len(active_s),
        }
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
        assert_eq!(select_bucket_len(&[64, 96, 128], 70), 96);
        assert_eq!(select_bucket_len(&[64, 96, 128], 96), 96);
        assert_eq!(select_bucket_len(&[64, 96, 128], 100), 128);
        assert_eq!(select_bucket_len(&[64, 96, 128], 300), 512);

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
        assert_eq!(&p1.cu_seqlens[..5], &[0, 11, 34, 53, 64]);
        assert_eq!(&p2.cu_seqlens[..4], &[0, 5, 53, 64]);
        assert!(p1.targets[53..].iter().all(|&t| t == CCE_IGNORE_INDEX));
        assert!(p1.row_weights[53..].iter().all(|&w| w == 0.0));
    }
}
