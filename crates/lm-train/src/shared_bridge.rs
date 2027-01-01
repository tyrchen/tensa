//! Single-process Shared-Weight Rollout + Train Bridge (`SharedBaseModelBridge`) with compile-time
//! phase exclusivity (`TrainPhase` <-> `RolloutPhase`), zero duplicate base-weight VRAM, zero-copy
//! `Arc<B::Buffer>` LoRA overlay sharing, and automatic KV-cache revision invalidation.
#![forbid(unsafe_code)]

use std::{fmt, marker::PhantomData, sync::Arc};

use serde::{Deserialize, Serialize};
use tensa_core::Backend;
use tensa_ops::{PagedInferBackend, TrainBackend};

use crate::{
    continuous_batch::{
        BatchRequest, CompletedRequest, ContinuousBatchConfig, ContinuousBatchEngine,
    },
    decoder::{LayerLoraAdd, LoraProjRef},
    error::{LmTrainError, Result},
    lora::{CausalLoraConfig, CausalLoraTrainer},
    model::CausalLmModel,
};

/// Zero-copy shared reference to one LoRA projection's BF16 device buffers (`A [r, in]`,
/// `B [out, r]`).
pub struct SharedLoraProj<B: Backend> {
    /// Shared BF16 `A` buffer (`Arc::ptr_eq` with `CausalLoraTrainer`'s `LoraParam::a_bf16`).
    pub a_bf16: Arc<B::Buffer>,
    /// Shared BF16 `B` buffer (`Arc::ptr_eq` with `CausalLoraTrainer`'s `LoraParam::b_bf16`).
    pub b_bf16: Arc<B::Buffer>,
    /// Low-rank dimension `r`.
    pub rank: usize,
    /// Input feature dimension.
    pub in_dim: usize,
    /// Output feature dimension.
    pub out_dim: usize,
}

impl<B: Backend> Clone for SharedLoraProj<B> {
    fn clone(&self) -> Self {
        Self {
            a_bf16: Arc::clone(&self.a_bf16),
            b_bf16: Arc::clone(&self.b_bf16),
            rank: self.rank,
            in_dim: self.in_dim,
            out_dim: self.out_dim,
        }
    }
}

impl<B: Backend> fmt::Debug for SharedLoraProj<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedLoraProj")
            .field("rank", &self.rank)
            .field("in_dim", &self.in_dim)
            .field("out_dim", &self.out_dim)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedLoraProj<B> {
    fn as_proj_ref(&self) -> LoraProjRef<'_, B> {
        LoraProjRef {
            a_bf16: self.a_bf16.as_ref(),
            b_bf16: self.b_bf16.as_ref(),
            rank: self.rank,
            in_dim: self.in_dim,
            out_dim: self.out_dim,
        }
    }

    fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.a_bf16, &other.a_bf16) && Arc::ptr_eq(&self.b_bf16, &other.b_bf16)
    }
}

/// Zero-copy shared LoRA projections for one decoder layer.
pub struct SharedLayerLora<B: Backend> {
    /// Optional `q_proj` adapter.
    pub q: Option<SharedLoraProj<B>>,
    /// Optional `k_proj` adapter.
    pub k: Option<SharedLoraProj<B>>,
    /// Optional `v_proj` adapter.
    pub v: Option<SharedLoraProj<B>>,
    /// Optional `o_proj` adapter.
    pub o: Option<SharedLoraProj<B>>,
    /// Optional `gate_proj` adapter.
    pub gate: Option<SharedLoraProj<B>>,
    /// Optional `up_proj` adapter.
    pub up: Option<SharedLoraProj<B>>,
    /// Optional `down_proj` adapter.
    pub down: Option<SharedLoraProj<B>>,
}

impl<B: Backend> Clone for SharedLayerLora<B> {
    fn clone(&self) -> Self {
        Self {
            q: self.q.clone(),
            k: self.k.clone(),
            v: self.v.clone(),
            o: self.o.clone(),
            gate: self.gate.clone(),
            up: self.up.clone(),
            down: self.down.clone(),
        }
    }
}

impl<B: Backend> fmt::Debug for SharedLayerLora<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedLayerLora")
            .field("q", &self.q.is_some())
            .field("k", &self.k.is_some())
            .field("v", &self.v.is_some())
            .field("o", &self.o.is_some())
            .field("gate", &self.gate.is_some())
            .field("up", &self.up.is_some())
            .field("down", &self.down.is_some())
            .finish()
    }
}

impl<B: Backend> SharedLayerLora<B> {
    fn is_empty(&self) -> bool {
        self.q.is_none()
            && self.k.is_none()
            && self.v.is_none()
            && self.o.is_none()
            && self.gate.is_none()
            && self.up.is_none()
            && self.down.is_none()
    }

    fn ptr_eq(&self, other: &Self) -> bool {
        let eq = |a: &Option<SharedLoraProj<B>>, b: &Option<SharedLoraProj<B>>| match (a, b) {
            (Some(x), Some(y)) => x.ptr_eq(y),
            (None, None) => true,
            _ => false,
        };
        eq(&self.q, &other.q)
            && eq(&self.k, &other.k)
            && eq(&self.v, &other.v)
            && eq(&self.o, &other.o)
            && eq(&self.gate, &other.gate)
            && eq(&self.up, &other.up)
            && eq(&self.down, &other.down)
    }
}

/// Zero-copy shared LoRA overlay attached to [`ContinuousBatchEngine`] during [`RolloutPhase`].
pub struct SharedLoraOverlay<B: Backend> {
    /// Adapter revision counter matching [`CausalLoraTrainer::adapter_revision`].
    pub revision: u64,
    /// LoRA scaling factor `alpha / rank`.
    pub scale: f32,
    /// Maximum LoRA rank across all adapted projections.
    pub max_rank: usize,
    /// Per-layer shared LoRA projections (length == `num_hidden_layers`).
    pub layers: Vec<SharedLayerLora<B>>,
}

impl<B: Backend> Clone for SharedLoraOverlay<B> {
    fn clone(&self) -> Self {
        Self {
            revision: self.revision,
            scale: self.scale,
            max_rank: self.max_rank,
            layers: self.layers.clone(),
        }
    }
}

impl<B: Backend> fmt::Debug for SharedLoraOverlay<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedLoraOverlay")
            .field("revision", &self.revision)
            .field("scale", &self.scale)
            .field("max_rank", &self.max_rank)
            .field("layers", &self.layers.len())
            .finish()
    }
}

impl<B: Backend> SharedLoraOverlay<B> {
    /// Borrows one decoder layer's [`LayerLoraAdd`] bound to `lora_u` / `lora_delta` scratch.
    pub(crate) fn layer_lora_add<'a>(
        &'a self,
        layer_idx: usize,
        lora_u: &'a B::Buffer,
        lora_delta: &'a B::Buffer,
    ) -> Option<LayerLoraAdd<'a, B>> {
        let ll = self.layers.get(layer_idx)?;
        if ll.is_empty() {
            return None;
        }
        Some(LayerLoraAdd {
            q: ll.q.as_ref().map(SharedLoraProj::as_proj_ref),
            k: ll.k.as_ref().map(SharedLoraProj::as_proj_ref),
            v: ll.v.as_ref().map(SharedLoraProj::as_proj_ref),
            o: ll.o.as_ref().map(SharedLoraProj::as_proj_ref),
            gate: ll.gate.as_ref().map(SharedLoraProj::as_proj_ref),
            up: ll.up.as_ref().map(SharedLoraProj::as_proj_ref),
            down: ll.down.as_ref().map(SharedLoraProj::as_proj_ref),
            scale: self.scale,
            lora_u,
            lora_delta,
        })
    }

    /// Returns `true` iff every LoRA A/B `Arc<B::Buffer>` in `self` shares exact pointer identity
    /// (`Arc::ptr_eq`) with `other`.
    #[must_use]
    pub fn buffer_ptrs_match(&self, other: &Self) -> bool {
        self.layers.len() == other.layers.len()
            && self
                .layers
                .iter()
                .zip(&other.layers)
                .all(|(a, b)| a.ptr_eq(b))
    }
}

/// Compile-time phase marker: mutable training active; rollout engine is locked out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrainPhase;

/// Compile-time phase marker: continuous-batch rollout active with synced LoRA overlay; trainer
/// weight mutation is locked out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RolloutPhase;

/// Memory & lifecycle accounting report for [`SharedBaseModelBridge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SharedBridgeMemoryReport {
    /// Frozen base model GPU/CPU weight bytes (allocated ONCE and shared via `Arc`).
    pub base_model_bytes: usize,
    /// Additional trainer memory (LoRA weights + AdamW states + activation checkpoints + CCE).
    pub trainer_bytes: usize,
    /// Additional rollout engine memory (paged KV pool + fixed-address workspace).
    pub rollout_bytes: usize,
    /// Total single-process memory with shared base weights (`base + trainer + rollout`).
    pub shared_total_bytes: usize,
    /// Hypothetical memory if trainer and rollout engine loaded separate base model copies
    /// (`2 * base + trainer + rollout`).
    pub standalone_unshared_bytes: usize,
    /// Exact VRAM saved by weight sharing (`== base_model_bytes`).
    pub vram_saved_bytes: usize,
    /// Live `Arc::strong_count` on the shared [`CausalLmModel`].
    pub base_model_arc_strong_count: usize,
    /// Current trainer adapter revision.
    pub adapter_revision: u64,
    /// Revision currently synced into the rollout engine (`None` before first `into_rollout`).
    pub synced_revision: Option<u64>,
    /// Number of automatic KV-cache revision invalidations executed so far.
    pub kv_invalidations: u64,
    /// Number of completed `RolloutPhase -> TrainPhase` cycles executed on this bridge.
    #[serde(default)]
    pub rollout_train_cycles: u64,
}

impl SharedBridgeMemoryReport {
    /// Exact frozen base-model VRAM saved in MiB by sharing weights between trainer & rollout.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn shared_base_vram_saved_mb(&self) -> f64 {
        (self.vram_saved_bytes as f64) / (1024.0 * 1024.0)
    }
}

/// Type-state single-process bridge coupling a [`CausalLoraTrainer`] and a
/// [`ContinuousBatchEngine`] over **one single shared `Arc<CausalLmModel<B>>`** (zero duplicate
/// base-weight VRAM) and zero-copy `Arc<B::Buffer>` LoRA overlays.
///
/// Enforces strict phase exclusivity at compile time:
/// - `SharedBaseModelBridge<B, TrainPhase>`: exposes `trainer()` / `trainer_mut()`; calling
///   [`into_rollout`](SharedBaseModelBridge::into_rollout) syncs the latest LoRA revision into
///   [`ContinuousBatchEngine`] and automatically invalidates & re-seeds its `PagedKvCache` whenever
///   `adapter_revision` advanced.
/// - `SharedBaseModelBridge<B, RolloutPhase>`: exposes `rollout()` / `rollout_mut()`,
///   `run_rollouts(...)`, and `eval_next_token_logits(...)`; calling
///   [`into_train`](SharedBaseModelBridge::into_train) verifies zero pending requests before
///   returning mutable access to the trainer.
pub struct SharedBaseModelBridge<B: Backend, Phase = TrainPhase> {
    trainer: CausalLoraTrainer<B>,
    rollout: ContinuousBatchEngine<B>,
    rollout_train_cycles: u64,
    _phase: PhantomData<Phase>,
}

impl<B: Backend, Phase> fmt::Debug for SharedBaseModelBridge<B, Phase> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedBaseModelBridge")
            .field("phase", &std::any::type_name::<Phase>())
            .field("shares_base", &self.shares_base_model_identity())
            .field("adapter_revision", &self.adapter_revision())
            .field("synced_revision", &self.synced_revision())
            .field("kv_invalidations", &self.kv_invalidations())
            .field("rollout_train_cycles", &self.rollout_train_cycles)
            .finish_non_exhaustive()
    }
}

impl<B: TrainBackend + PagedInferBackend> SharedBaseModelBridge<B, TrainPhase> {
    /// Constructs a new shared-weight bridge starting in [`TrainPhase`], attaching both
    /// [`CausalLoraTrainer`] and [`ContinuousBatchEngine`] to the **same** `Arc<CausalLmModel<B>>`
    /// with zero base-weight duplication.
    ///
    /// # Errors
    ///
    /// Propagates trainer or continuous-batch initialization errors.
    pub fn new(
        model: Arc<CausalLmModel<B>>,
        lora_cfg: CausalLoraConfig,
        batch_cfg: ContinuousBatchConfig,
    ) -> Result<Self> {
        let trainer = CausalLoraTrainer::new(Arc::clone(&model), lora_cfg)?;
        let rollout = ContinuousBatchEngine::new(model, batch_cfg)?;
        Self::from_parts(trainer, rollout)
    }
}

impl<B: Backend> SharedBaseModelBridge<B, TrainPhase> {
    /// Wraps an existing `(trainer, rollout)` pair after strictly verifying they share the exact
    /// same base [`CausalLmModel`] allocation (`Arc::ptr_eq`).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if `trainer` and `rollout` point to distinct base model
    /// instances.
    pub fn from_parts(
        trainer: CausalLoraTrainer<B>,
        rollout: ContinuousBatchEngine<B>,
    ) -> Result<Self> {
        if !Arc::ptr_eq(trainer.model(), rollout.model()) {
            return Err(LmTrainError::Config(
                "SharedBaseModelBridge requires trainer and rollout engine to share the exact \
                 same Arc<CausalLmModel>"
                    .to_owned(),
            ));
        }
        Ok(Self {
            trainer,
            rollout,
            rollout_train_cycles: 0,
            _phase: PhantomData,
        })
    }

    /// Borrows the underlying [`CausalLoraTrainer`] (available only in [`TrainPhase`]).
    #[must_use]
    pub const fn trainer(&self) -> &CausalLoraTrainer<B> {
        &self.trainer
    }

    /// Mutably borrows the underlying [`CausalLoraTrainer`] (available only in [`TrainPhase`]).
    pub const fn trainer_mut(&mut self) -> &mut CausalLoraTrainer<B> {
        &mut self.trainer
    }

    /// Transitions from [`TrainPhase`] to [`RolloutPhase`], publishing the trainer's current
    /// zero-copy [`SharedLoraOverlay`] (`Arc<B::Buffer>` pointers) into [`ContinuousBatchEngine`]
    /// and automatically invalidating & re-seeding `PagedKvCache` if the adapter revision changed.
    ///
    /// # Errors
    ///
    /// Propagates KV-cache invalidation or LoRA scratch allocation errors.
    pub fn into_rollout(mut self) -> Result<SharedBaseModelBridge<B, RolloutPhase>> {
        let overlay = self.trainer.shared_lora_overlay();
        let _ = self.rollout.sync_lora_overlay(Some(overlay))?;
        Ok(SharedBaseModelBridge {
            trainer: self.trainer,
            rollout: self.rollout,
            rollout_train_cycles: self.rollout_train_cycles,
            _phase: PhantomData,
        })
    }

    /// Executes a complete `TrainPhase -> RolloutPhase -> TrainPhase` cycle safely:
    /// 1. Transitions to [`RolloutPhase`] (syncing zero-copy LoRA buffers & invalidating stale KV
    ///    blocks whenever `adapter_revision` advanced).
    /// 2. Runs `f(&mut rollout_bridge)`.
    /// 3. Guarantees cleanup of any lingering requests if `f` errors, transitions deterministically
    ///    back to [`TrainPhase`] (incrementing `rollout_train_cycles` on success), and always
    ///    returns ownership of the [`TrainPhase`] bridge alongside `Result<T>` so callers never
    ///    lose or poison bridge state.
    pub fn run_rollout_cycle<T, F>(self, f: F) -> (Self, Result<T>)
    where
        F: FnOnce(&mut SharedBaseModelBridge<B, RolloutPhase>) -> Result<T>,
    {
        let overlay = self.trainer.shared_lora_overlay();
        let mut rollout = self.rollout;
        if let Err(err) = rollout.sync_lora_overlay(Some(overlay)) {
            let back = Self {
                trainer: self.trainer,
                rollout,
                rollout_train_cycles: self.rollout_train_cycles,
                _phase: PhantomData,
            };
            return (back, Err(err));
        }
        let mut ro_bridge = SharedBaseModelBridge {
            trainer: self.trainer,
            rollout,
            rollout_train_cycles: self.rollout_train_cycles,
            _phase: PhantomData,
        };
        let res = f(&mut ro_bridge);
        if res.is_err() && ro_bridge.rollout.has_pending() {
            ro_bridge.rollout.cancel_all();
        }
        let inv_check = ro_bridge.rollout.kv_cache().assert_invariants();
        let next_cycles = if res.is_ok() && inv_check.is_ok() {
            ro_bridge.rollout_train_cycles.saturating_add(1)
        } else {
            ro_bridge.rollout_train_cycles
        };
        let back = Self {
            trainer: ro_bridge.trainer,
            rollout: ro_bridge.rollout,
            rollout_train_cycles: next_cycles,
            _phase: PhantomData,
        };
        match (res, inv_check) {
            (Ok(val), Ok(())) => (back, Ok(val)),
            (Err(e), _) => (back, Err(e)),
            (Ok(_), Err(e)) => (back, Err(e)),
        }
    }
}

impl<B: Backend> SharedBaseModelBridge<B, RolloutPhase> {
    /// Borrows the underlying [`ContinuousBatchEngine`] (available only in [`RolloutPhase`]).
    #[must_use]
    pub const fn rollout(&self) -> &ContinuousBatchEngine<B> {
        &self.rollout
    }

    /// Mutably borrows the underlying [`ContinuousBatchEngine`] (available only in
    /// [`RolloutPhase`]).
    pub const fn rollout_mut(&mut self) -> &mut ContinuousBatchEngine<B> {
        &mut self.rollout
    }

    /// Evaluates exact next-token FP32 logits for `prompt_ids` under the synced LoRA overlay.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn eval_next_token_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        self.rollout.eval_next_token_logits(prompt_ids)
    }

    /// Transitions from [`RolloutPhase`] back to [`TrainPhase`] after verifying no requests
    /// remain pending or hold active KV leases.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if `rollout` still has pending/in-flight requests.
    pub fn into_train(self) -> Result<SharedBaseModelBridge<B, TrainPhase>> {
        if self.rollout.has_pending() {
            return Err(LmTrainError::Config(
                "cannot transition SharedBaseModelBridge into TrainPhase while rollout requests \
                 are still pending"
                    .to_owned(),
            ));
        }
        self.rollout.kv_cache().assert_invariants()?;
        Ok(SharedBaseModelBridge {
            trainer: self.trainer,
            rollout: self.rollout,
            rollout_train_cycles: self.rollout_train_cycles.saturating_add(1),
            _phase: PhantomData,
        })
    }
}

impl<B: PagedInferBackend> SharedBaseModelBridge<B, RolloutPhase> {
    /// Runs a batch of rollout requests to completion through [`ContinuousBatchEngine`] using the
    /// shared base model and synced zero-copy LoRA overlay.
    ///
    /// # Errors
    ///
    /// Propagates scheduling or GPU execution errors.
    pub fn run_rollouts(&mut self, requests: Vec<BatchRequest>) -> Result<Vec<CompletedRequest>> {
        self.rollout.run_all(requests)
    }
}

impl<B: Backend, Phase> SharedBaseModelBridge<B, Phase> {
    /// Shared frozen base [`CausalLmModel`].
    #[must_use]
    pub fn model(&self) -> &Arc<CausalLmModel<B>> {
        self.trainer.model()
    }

    /// Verifies 1:1 pointer identity (`Arc::ptr_eq`) of the base model between trainer and
    /// rollout engine.
    #[must_use]
    pub fn shares_base_model_identity(&self) -> bool {
        Arc::ptr_eq(self.trainer.model(), self.rollout.model())
    }

    /// Verifies 1:1 pointer identity (`Arc::ptr_eq`) of every BF16 LoRA buffer between trainer
    /// and the rollout engine's attached overlay (`false` before first `into_rollout()`).
    #[must_use]
    pub fn shares_lora_buffer_identity(&self) -> bool {
        let Some(attached) = self.rollout.lora_overlay() else {
            return false;
        };
        let current = self.trainer.shared_lora_overlay();
        attached.buffer_ptrs_match(&current)
    }

    /// Current trainer adapter revision.
    #[must_use]
    pub const fn adapter_revision(&self) -> u64 {
        self.trainer.adapter_revision()
    }

    /// Revision currently synced into the rollout engine (`None` before first sync).
    #[must_use]
    pub fn synced_revision(&self) -> Option<u64> {
        self.rollout.lora_overlay().map(|o| o.revision)
    }

    /// Cumulative automatic KV-cache invalidations triggered across adapter updates.
    #[must_use]
    pub const fn kv_invalidations(&self) -> u64 {
        self.rollout.kv_invalidations()
    }

    /// Completed `RolloutPhase -> TrainPhase` cycles executed on this bridge.
    #[must_use]
    pub const fn rollout_train_cycles(&self) -> u64 {
        self.rollout_train_cycles
    }

    /// Returns exact shared vs standalone VRAM accounting telemetry.
    #[must_use]
    pub fn memory_report(&self) -> SharedBridgeMemoryReport {
        let base_model_bytes = self.trainer.model().memory_bytes();
        let trainer_bytes = self.trainer.trainer_memory_bytes();
        let rollout_bytes = self.rollout.engine_memory_bytes();
        let shared_total_bytes = base_model_bytes
            .saturating_add(trainer_bytes)
            .saturating_add(rollout_bytes);
        let standalone_unshared_bytes = shared_total_bytes.saturating_add(base_model_bytes);
        SharedBridgeMemoryReport {
            base_model_bytes,
            trainer_bytes,
            rollout_bytes,
            shared_total_bytes,
            standalone_unshared_bytes,
            vram_saved_bytes: base_model_bytes,
            base_model_arc_strong_count: Arc::strong_count(self.trainer.model()),
            adapter_revision: self.adapter_revision(),
            synced_revision: self.synced_revision(),
            kv_invalidations: self.kv_invalidations(),
            rollout_train_cycles: self.rollout_train_cycles,
        }
    }

    /// Releases ownership back into the constituent `(CausalLoraTrainer, ContinuousBatchEngine)`.
    #[must_use]
    pub fn into_parts(self) -> (CausalLoraTrainer<B>, ContinuousBatchEngine<B>) {
        (self.trainer, self.rollout)
    }
}
