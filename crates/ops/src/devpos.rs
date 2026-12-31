//! Graph-invariant device-resident `(start_pos, kv_len)` tables and shared whole-step CUDA Graph
//! capture/replay cache for zero-node-update autoregressive decoding (`clade:DES-479`).
//!
//! Storing per-step sequence positions and KV lengths in fixed-address device buffers lets
//! `B == 1` and batched (`1 <= B <= max_batch`) decode graphs replay across arbitrary sequence
//! lengths without per-step `cuGraphExecKernelNodeSetParams` updates.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::{Backend, BackendError, DeviceBuffer, PendingWork, Placement, Result};

/// Fixed-address device buffer pair holding `[u32; max_batch]` sequence write positions and
/// post-append KV lengths for zero-update autoregressive decode graphs.
pub struct DevicePosTable<B: Backend> {
    start_pos: B::Buffer,
    kv_lens: B::Buffer,
    max_batch: usize,
}

impl<B: Backend> fmt::Debug for DevicePosTable<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DevicePosTable")
            .field("max_batch", &self.max_batch)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> DevicePosTable<B> {
    /// Allocates a zero-initialized device position table supporting up to `max_batch` concurrent
    /// decode slots (`max_batch >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `max_batch == 0`, or propagates GPU allocation
    /// errors.
    pub fn new(dev: &B, max_batch: usize) -> Result<Self> {
        if max_batch == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "DevicePosTable::new",
                reason: "max_batch must be >= 1".to_owned(),
            });
        }
        let bytes = max_batch.saturating_mul(4).max(64);
        let start_pos = dev.alloc_zeroed_buffer(bytes, Placement::Host)?;
        let kv_lens = dev.alloc_zeroed_buffer(bytes, Placement::Host)?;
        Ok(Self {
            start_pos,
            kv_lens,
            max_batch,
        })
    }

    /// Maximum batch slots supported by this table.
    #[must_use]
    pub const fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Updates slot 0 for a single-token decode step at `pos` (`start_pos[0] = pos`,
    /// `kv_lens[0] = pos + 1`).
    ///
    /// # Errors
    ///
    /// Propagates host-to-device upload errors.
    pub fn set_solo_decode(&mut self, dev: &B, pos: u32) -> Result<()> {
        self.set_solo_pos_and_len(dev, pos, pos.saturating_add(1))
    }

    /// Updates slot 0 with explicit `(pos, kv_len)` scalars.
    ///
    /// # Errors
    ///
    /// Propagates host-to-device upload errors.
    pub fn set_solo_pos_and_len(&mut self, dev: &B, pos: u32, kv_len: u32) -> Result<()> {
        dev.write_device_slice(&mut self.start_pos, &[pos])?;
        dev.write_device_slice(&mut self.kv_lens, &[kv_len])?;
        Ok(())
    }

    /// Updates slots `0..start_positions.len()` for a batched decode step.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if slice lengths mismatch or exceed `max_batch`, or
    /// propagates host-to-device upload errors.
    pub fn set_batch(&mut self, dev: &B, start_positions: &[u32], kv_lens: &[u32]) -> Result<()> {
        if start_positions.len() != kv_lens.len() || start_positions.len() > self.max_batch {
            return Err(BackendError::InvalidArgs {
                kernel: "DevicePosTable::set_batch",
                reason: format!(
                    "batch length mismatch: start_positions={} kv_lens={} max_batch={}",
                    start_positions.len(),
                    kv_lens.len(),
                    self.max_batch
                ),
            });
        }
        if start_positions.is_empty() {
            return Ok(());
        }
        dev.write_device_slice(&mut self.start_pos, start_positions)?;
        dev.write_device_slice(&mut self.kv_lens, kv_lens)?;
        Ok(())
    }

    /// View covering `count` `u32` entries of `start_pos` (`count * 4` bytes).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `count > max_batch`.
    pub fn pos_view(&self, count: usize) -> Result<B::View<'_>> {
        self.start_pos.slice(0, count.saturating_mul(4))
    }

    /// View covering `count` `u32` entries of `kv_lens` (`count * 4` bytes).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `count > max_batch`.
    pub fn kv_len_view(&self, count: usize) -> Result<B::View<'_>> {
        self.kv_lens.slice(0, count.saturating_mul(4))
    }

    /// Total GPU memory bytes occupied by both buffers.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.start_pos.len_bytes() + self.kv_lens.len_bytes()
    }
}

/// Telemetry counters for [`DecodeStepGraph`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeStepGraphStats {
    /// Number of successful CUDA Graph captures instantiated.
    pub captures: u64,
    /// Number of zero-update CUDA Graph replays executed (including the replay immediately
    /// following capture).
    pub replays: u64,
    /// Number of eager (non-graph) executions (warmup steps, non-CUDA backends, or dynamic paths).
    pub eager_runs: u64,
    /// Number of capture attempts that failed and cleanly fell back to eager execution.
    pub capture_fallbacks: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphState {
    Idle,
    /// First eager step observed for `key`; the next step with the same `key` will capture.
    Warmed {
        key: u64,
    },
    /// Executable graph captured for `key`.
    Captured {
        key: u64,
        handle: u64,
    },
    /// Capture failed for `key`; stay eager until `key` changes or [`DecodeStepGraph::invalidate`].
    DisabledForKey {
        key: u64,
    },
}

/// Pending asynchronous decode handle returned by [`DecodeStepGraph::run_or_capture_async`].
///
/// Enforces Full Lifecycle Closure: if dropped without calling [`PendingWork::wait`], any
/// recorded CUDA completion token is still synchronized and destroyed so driver events never leak.
pub enum PendingDecodeStep<B: Backend, P: PendingWork> {
    /// Eager command batch submission.
    Eager(Option<P>),
    /// Asynchronous CUDA Graph replay tracked by a stream completion token.
    GraphReplay {
        /// Owning GPU backend context.
        dev: Arc<B>,
        /// Monotonic completion token (`0` once awaited).
        token: u64,
    },
}

impl<B: Backend, P: PendingWork> fmt::Debug for PendingDecodeStep<B, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Eager(_) => f.debug_tuple("PendingDecodeStep::Eager").finish(),
            Self::GraphReplay { token, .. } => f
                .debug_struct("PendingDecodeStep::GraphReplay")
                .field("token", token)
                .finish_non_exhaustive(),
        }
    }
}

impl<B: Backend, P: PendingWork> Drop for PendingDecodeStep<B, P> {
    fn drop(&mut self) {
        if let Self::GraphReplay { dev, token } = self
            && *token != 0
        {
            let tok = std::mem::replace(token, 0);
            let _ = dev.wait_completion_token(tok);
        }
    }
}

impl<B: Backend, P: PendingWork> PendingWork for PendingDecodeStep<B, P> {
    fn wait(mut self) -> Result<()> {
        match &mut self {
            Self::GraphReplay { dev, token } => {
                let tok = std::mem::replace(token, 0);
                dev.wait_completion_token(tok)
            }
            Self::Eager(slot) => {
                if let Some(inner) = slot.take() {
                    inner.wait()
                } else {
                    Ok(())
                }
            }
        }
    }
}

/// Reusable zero-update whole-step GPU graph cache shared across autoregressive decoders
/// (`ace-music`, `cohere-asr`, `unlimited-svg`, `voxcpm`, etc.).
///
/// Implements a deterministic `Idle -> Warmed(key) -> Captured(key, handle)` lifecycle:
/// - On backends where `Backend::supports_whole_step_graph()` is `false` (Metal, CPU), runs the
///   closure eagerly with zero overhead.
/// - On CUDA, the first step for `key` warms lazy driver/workspace state eagerly; the second step
///   with the same `key` captures via `begin_step_graph_capture` / `end_step_graph_capture` and
///   immediately replays; all subsequent steps with the same `key` replay directly with ZERO
///   kernel-parameter updates (reading `pos`/`kv_len` from [`DevicePosTable`] / fixed devpos
///   buffers).
/// - On any capture error, aborts stream capture cleanly via `abort_step_graph_capture`, marks
///   `key` disabled, and executes eagerly.
/// - `Drop` unconditionally releases any active executable graph handle via
///   `Backend::destroy_step_graph`.
pub struct DecodeStepGraph<B: Backend> {
    dev: Arc<B>,
    state: GraphState,
    stats: DecodeStepGraphStats,
    enabled: bool,
}

impl<B: Backend> fmt::Debug for DecodeStepGraph<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecodeStepGraph")
            .field("state", &self.state)
            .field("stats", &self.stats)
            .field("enabled", &self.enabled)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> Drop for DecodeStepGraph<B> {
    fn drop(&mut self) {
        self.invalidate();
    }
}

impl<B: Backend> DecodeStepGraph<B> {
    /// Creates an empty graph cache bound to `dev`.
    #[must_use]
    pub const fn new(dev: Arc<B>) -> Self {
        Self {
            dev,
            state: GraphState::Idle,
            stats: DecodeStepGraphStats {
                captures: 0,
                replays: 0,
                eager_runs: 0,
                capture_fallbacks: 0,
            },
            enabled: true,
        }
    }

    /// Enables or disables whole-step graph capture/replay (disabling invalidates any currently
    /// captured graph and forces direct eager execution).
    pub fn set_enabled(&mut self, enabled: bool) {
        if !enabled {
            self.invalidate();
        }
        self.enabled = enabled;
    }

    /// Returns `true` when whole-step graph capture/replay is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Destroys any currently captured graph handle and resets the cache to `Idle`.
    pub fn invalidate(&mut self) {
        if let GraphState::Captured { handle, .. } = self.state {
            self.dev.destroy_step_graph(handle);
        }
        self.state = GraphState::Idle;
    }

    /// Returns `true` when an executable graph is currently captured for `key`.
    #[must_use]
    pub const fn is_captured_for(&self, key: u64) -> bool {
        matches!(self.state, GraphState::Captured { key: k, .. } if k == key)
    }

    /// Telemetry counters for capture, replay, and eager execution.
    #[must_use]
    pub const fn stats(&self) -> DecodeStepGraphStats {
        self.stats
    }

    /// Executes one synchronous decode step under `key`: replays a captured whole-step CUDA Graph
    /// when available, captures on the second invocation of `key`, or runs `run_eager` directly
    /// (always eager on Metal/CPU or after a capture fallback).
    ///
    /// # Errors
    ///
    /// Propagates errors returned by `run_eager` or GPU graph replay/synchronization.
    pub fn run_or_capture_sync<F, E>(
        &mut self,
        key: u64,
        mut run_eager: F,
    ) -> std::result::Result<(), E>
    where
        F: FnMut() -> std::result::Result<(), E>,
        E: From<BackendError>,
    {
        if !self.enabled || !self.dev.supports_whole_step_graph() {
            self.stats.eager_runs += 1;
            return run_eager();
        }

        match self.state {
            GraphState::Captured { key: k, handle } if k == key => {
                self.dev.replay_step_graph(handle)?;
                let tok = self.dev.record_completion_token()?;
                self.dev.wait_completion_token(tok)?;
                self.stats.replays += 1;
                return Ok(());
            }
            GraphState::DisabledForKey { key: k } if k == key => {
                self.stats.eager_runs += 1;
                return run_eager();
            }
            GraphState::Warmed { key: k } if k == key => {
                if self.dev.begin_step_graph_capture().is_err() {
                    self.state = GraphState::DisabledForKey { key };
                    self.stats.capture_fallbacks += 1;
                    self.stats.eager_runs += 1;
                    return run_eager();
                }
                let cap_body = run_eager();
                match cap_body {
                    Ok(()) => match self.dev.end_step_graph_capture() {
                        Ok(handle) => {
                            self.state = GraphState::Captured { key, handle };
                            self.stats.captures += 1;
                            self.dev.replay_step_graph(handle)?;
                            let tok = self.dev.record_completion_token()?;
                            self.dev.wait_completion_token(tok)?;
                            self.stats.replays += 1;
                            return Ok(());
                        }
                        Err(_) => {
                            self.dev.abort_step_graph_capture();
                            self.state = GraphState::DisabledForKey { key };
                            self.stats.capture_fallbacks += 1;
                            self.stats.eager_runs += 1;
                            return run_eager();
                        }
                    },
                    Err(_) => {
                        self.dev.abort_step_graph_capture();
                        self.state = GraphState::DisabledForKey { key };
                        self.stats.capture_fallbacks += 1;
                        self.stats.eager_runs += 1;
                        return run_eager();
                    }
                }
            }
            _ => {
                self.invalidate();
            }
        }

        // Warmup step (first time seeing `key`): execute eagerly so one-time kernel/workspace init
        // settles before stream capture on the next step.
        run_eager()?;
        self.state = GraphState::Warmed { key };
        self.stats.eager_runs += 1;
        Ok(())
    }

    /// Executes one asynchronous decode step under `key`, returning a [`PendingDecodeStep`]
    /// backed either by an eager `CommandList::Pending` or an async CUDA Graph replay event token.
    ///
    /// # Errors
    ///
    /// Propagates errors returned by `submit_eager` or GPU graph replay.
    pub fn run_or_capture_async<P, F, E>(
        &mut self,
        key: u64,
        mut submit_eager: F,
    ) -> std::result::Result<PendingDecodeStep<B, P>, E>
    where
        P: PendingWork,
        F: FnMut() -> std::result::Result<P, E>,
        E: From<BackendError>,
    {
        if !self.enabled || !self.dev.supports_whole_step_graph() {
            self.stats.eager_runs += 1;
            return Ok(PendingDecodeStep::Eager(Some(submit_eager()?)));
        }

        match self.state {
            GraphState::Captured { key: k, handle } if k == key => {
                self.dev.replay_step_graph(handle)?;
                let token = self.dev.record_completion_token()?;
                self.stats.replays += 1;
                return Ok(PendingDecodeStep::GraphReplay {
                    dev: Arc::clone(&self.dev),
                    token,
                });
            }
            GraphState::DisabledForKey { key: k } if k == key => {
                self.stats.eager_runs += 1;
                return Ok(PendingDecodeStep::Eager(Some(submit_eager()?)));
            }
            GraphState::Warmed { key: k } if k == key => {
                if self.dev.begin_step_graph_capture().is_err() {
                    self.state = GraphState::DisabledForKey { key };
                    self.stats.capture_fallbacks += 1;
                    self.stats.eager_runs += 1;
                    return Ok(PendingDecodeStep::Eager(Some(submit_eager()?)));
                }
                let cap_body = submit_eager();
                match cap_body {
                    Ok(cap_pending) => {
                        drop(cap_pending);
                        match self.dev.end_step_graph_capture() {
                            Ok(handle) => {
                                self.state = GraphState::Captured { key, handle };
                                self.stats.captures += 1;
                                self.dev.replay_step_graph(handle)?;
                                let token = self.dev.record_completion_token()?;
                                self.stats.replays += 1;
                                return Ok(PendingDecodeStep::GraphReplay {
                                    dev: Arc::clone(&self.dev),
                                    token,
                                });
                            }
                            Err(_) => {
                                self.dev.abort_step_graph_capture();
                                self.state = GraphState::DisabledForKey { key };
                                self.stats.capture_fallbacks += 1;
                                self.stats.eager_runs += 1;
                                return Ok(PendingDecodeStep::Eager(Some(submit_eager()?)));
                            }
                        }
                    }
                    Err(_) => {
                        self.dev.abort_step_graph_capture();
                        self.state = GraphState::DisabledForKey { key };
                        self.stats.capture_fallbacks += 1;
                        self.stats.eager_runs += 1;
                        return Ok(PendingDecodeStep::Eager(Some(submit_eager()?)));
                    }
                }
            }
            _ => {
                self.invalidate();
            }
        }

        let pending = submit_eager()?;
        self.state = GraphState::Warmed { key };
        self.stats.eager_runs += 1;
        Ok(PendingDecodeStep::Eager(Some(pending)))
    }
}

/// Computes a fast FNV-1a 64-bit structural graph key from fixed `u64` words (stage tags,
/// dimensions, buffer identities) for [`DecodeStepGraph`].
#[must_use]
pub fn decode_graph_key(words: &[u64]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for &w in words {
        h ^= w;
        h = h.wrapping_mul(0x0100_0000_01B3_u64);
    }
    h
}
