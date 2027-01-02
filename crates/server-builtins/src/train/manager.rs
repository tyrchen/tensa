//! Concurrent training session/job manager, pause coordinator, and Phase 3 control-plane stores.
#![forbid(unsafe_code)]

use std::sync::{
    Arc, Condvar, Mutex, RwLock,
    atomic::{AtomicBool, Ordering},
};

use dashmap::DashMap;
use tensa_lm_train::TrainJobEvent;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, broadcast, mpsc, oneshot};

use super::{
    artifacts::ArtifactRegistryState,
    flywheel_runs::FlywheelRunStore,
    session_actor::TrainCommand,
    sweep::SweepStore,
    types::{TrainApiError, TrainEvent, TrainJobInfo, TrainManagerConfig},
    workbench::WorkbenchState,
};

/// Live hot-mounted adapter runtime owned by [`TrainSessionManager`] so Studio Step 4 can mount
/// and chat multi-turn with any freshly trained adapter even when `tensa serve --open` was started
/// without `--lm-model`.
#[derive(Debug, Clone)]
pub(crate) struct MountedAdapterSlot {
    pub(crate) name: String,
    pub(crate) model_dir: String,
    pub(crate) adapter_dir: String,
    pub(crate) quant: String,
    pub(crate) service: crate::causal_lm::CausalLmService,
}

/// Concurrent manager owning active per-session GPU training actors and end-to-end training jobs.
#[derive(Debug, Clone)]
pub struct TrainSessionManager {
    pub(super) config: Arc<TrainManagerConfig>,
    pub(super) sessions: Arc<DashMap<String, SessionHandle>>,
    pub(super) jobs: Arc<DashMap<String, JobHandle>>,
    pub(super) mounted: Arc<RwLock<Option<MountedAdapterSlot>>>,
    pub(super) worker_queue: Arc<crate::train_worker::TrainWorkerQueue>,
    pub(super) artifact_registry: Arc<ArtifactRegistryState>,
    pub(super) workbench: Arc<WorkbenchState>,
    pub(super) sweeps: Arc<SweepStore>,
    pub(super) flywheel_runs: Arc<FlywheelRunStore>,
    pub(super) script_slots: Arc<Semaphore>,
    /// Atomic capacity semaphore acquired *before* loading weights onto GPU, preventing concurrent
    /// `POST /v1/train/sessions` or `POST /v1/train/jobs` races from oversubscribing GPU VRAM.
    pub(super) session_slots: Arc<Semaphore>,
}

impl Default for TrainSessionManager {
    fn default() -> Self {
        Self::new(TrainManagerConfig::default())
    }
}

impl TrainSessionManager {
    /// Creates a new training session manager with explicit security and concurrency limits.
    #[must_use]
    pub fn new(config: TrainManagerConfig) -> Self {
        let cap = config.max_sessions.max(1);
        let flywheel_runs = Arc::new(FlywheelRunStore::open(
            config.allowed_output_root.as_deref(),
        ));
        Self {
            config: Arc::new(config),
            sessions: Arc::new(DashMap::new()),
            jobs: Arc::new(DashMap::new()),
            mounted: Arc::new(RwLock::new(None)),
            worker_queue: Arc::new(crate::train_worker::TrainWorkerQueue::default()),
            artifact_registry: Arc::new(ArtifactRegistryState::default()),
            workbench: Arc::new(WorkbenchState::default()),
            sweeps: Arc::new(SweepStore::default()),
            flywheel_runs,
            script_slots: Arc::new(Semaphore::new(2)),
            session_slots: Arc::new(Semaphore::new(cap)),
        }
    }

    /// Returns the number of currently active GPU training sessions.
    #[must_use]
    pub fn active_session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Returns a cloned snapshot of the currently hot-mounted LoRA adapter slot, if any.
    #[must_use]
    pub(crate) fn mounted_slot(&self) -> Option<MountedAdapterSlot> {
        self.mounted.read().ok().and_then(|g| g.clone())
    }

    /// Returns the model path associated with an active training session.
    #[must_use]
    pub fn session_model_path(&self, id: &str) -> Option<String> {
        self.sessions.get(id).map(|e| e.value().model_path.clone())
    }

    /// Returns the shared pull-based single-GPU worker queue.
    #[must_use]
    pub fn worker_queue(&self) -> Arc<crate::train_worker::TrainWorkerQueue> {
        Arc::clone(&self.worker_queue)
    }

    /// Returns the SQLite-backed closed-loop flywheel run orchestrator store.
    #[must_use]
    pub(crate) fn flywheel_runs(&self) -> Arc<FlywheelRunStore> {
        Arc::clone(&self.flywheel_runs)
    }

    /// Returns the active security & concurrency configuration for training endpoints.
    #[must_use]
    pub fn config(&self) -> &TrainManagerConfig {
        &self.config
    }

    /// Attempts to acquire one single-GPU training concurrency permit without blocking.
    pub(crate) fn try_acquire_slot(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        Arc::clone(&self.session_slots).try_acquire_owned().ok()
    }

    /// Closes all active training sessions and cancels any running jobs cleanly.
    pub async fn shutdown_all(&self) {
        self.flywheel_runs.shutdown_all();
        if let Ok(mut g) = self.mounted.write() {
            *g = None;
        }
        for entry in self.jobs.iter() {
            entry.value().cancel.store(true, Ordering::Release);
            entry.value().pause_ctrl.cancel_and_wake();
        }
        let keys: Vec<String> = self.sessions.iter().map(|e| e.key().clone()).collect();
        for id in keys {
            if let Some((_, handle)) = self.sessions.remove(&id) {
                handle.shutdown().await;
            }
        }
    }
}

#[derive(Debug, Default)]
struct PauseState {
    paused: bool,
    cancelled: bool,
}

/// Zero-polling, deadlock-free pause/resume coordinator shared between HTTP handlers and blocking
/// single-GPU training worker threads (`clade:DES-559` §2, `clade:PLAN-130` Phase 2.4).
#[derive(Debug, Default)]
pub(crate) struct PauseControl {
    paused_fast: AtomicBool,
    state: Mutex<PauseState>,
    cv: Condvar,
}

impl PauseControl {
    /// Marks the job paused so the worker blocks at the next step boundary, yielding GPU compute.
    pub(crate) fn pause(&self) {
        if let Ok(mut st) = self.state.lock()
            && !st.cancelled
        {
            st.paused = true;
            self.paused_fast.store(true, Ordering::Release);
        }
    }

    /// Resumes a paused job immediately (<1ms latency via `Condvar::notify_all`).
    pub(crate) fn resume(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.paused = false;
            self.paused_fast.store(false, Ordering::Release);
            self.cv.notify_all();
        }
    }

    /// Atomically cancels and wakes any worker blocked in [`Self::wait_if_paused`], guaranteeing
    /// zero deadlock on cancel or server shutdown.
    pub(crate) fn cancel_and_wake(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.cancelled = true;
            st.paused = false;
            self.paused_fast.store(false, Ordering::Release);
            self.cv.notify_all();
        }
    }

    /// Fast-path step-boundary check: zero mutex overhead when not paused. When paused, blocks
    /// until resumed or cancelled, returning `true` iff cancellation was requested.
    pub(crate) fn wait_if_paused(&self, cancel: &AtomicBool) -> bool {
        if !self.paused_fast.load(Ordering::Acquire) {
            return cancel.load(Ordering::Acquire);
        }
        let Ok(mut st) = self.state.lock() else {
            return true;
        };
        while st.paused && !st.cancelled && !cancel.load(Ordering::Acquire) {
            match self.cv.wait(st) {
                Ok(next) => st = next,
                Err(_) => return true,
            }
        }
        st.cancelled || cancel.load(Ordering::Acquire)
    }
}

#[derive(Debug, Clone)]
pub(super) struct JobHandle {
    pub(super) state: Arc<RwLock<TrainJobInfo>>,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) pause_ctrl: Arc<PauseControl>,
    pub(super) events: broadcast::Sender<TrainJobEvent>,
}

#[derive(Debug, Clone)]
pub(super) struct SessionHandle {
    pub(super) tx: mpsc::Sender<TrainCommand>,
    pub(super) events: broadcast::Sender<TrainEvent>,
    pub(super) model_path: String,
    pub(super) _slot_permit: Arc<OwnedSemaphorePermit>,
}

impl SessionHandle {
    pub(super) async fn call<T>(
        &self,
        build: impl FnOnce(oneshot::Sender<Result<T, TrainApiError>>) -> TrainCommand,
    ) -> Result<T, TrainApiError> {
        let (resp_tx, resp_rx) = oneshot::channel();
        self.tx
            .send(build(resp_tx))
            .await
            .map_err(|_| TrainApiError::gone("training session worker is no longer running"))?;
        resp_rx
            .await
            .map_err(|_| TrainApiError::gone("training session worker terminated unexpectedly"))?
    }

    pub(super) async fn shutdown(&self) {
        let (tx, rx) = oneshot::channel();
        if self
            .tx
            .send(TrainCommand::Shutdown { reply: tx })
            .await
            .is_ok()
        {
            let _ = rx.await;
        }
    }
}
