//! Actor-model music generation coordinator (`MusicActor` + `MusicActorHandle`)
//! (`clade:DES-438`, `AGENTS.md § Async & Concurrency`).
//!
//! Architectural invariants:
//! - Bounded `tokio::sync::mpsc` command queue (no unbounded queues).
//! - Concurrency capped via `tokio::sync::Semaphore` (`max_concurrency`, default `1`).
//! - All Metal / CPU-heavy inference runs inside `tokio::task::spawn_blocking`.
//! - Session state stored lock-free in [`DashMap`]; real-time SSE events broadcast over
//!   `tokio::sync::broadcast`.
//! - Per-session [`AtomicBool`] cancellation + global [`AtomicBool`] graceful shutdown draining
//!   active tasks via [`tokio::task::JoinSet`].

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tokio::{
    sync::{Semaphore, broadcast, mpsc, oneshot},
    task::{JoinHandle, JoinSet},
};

use crate::{
    core::{ExecutionMode, GenerationRequest},
    pipeline::{
        engine::{GenerationBackend, SessionEvent},
        error::{PipelineError, PipelineResult},
    },
};

/// Maximum completed sessions retained in memory before FIFO eviction.
pub const DEFAULT_MAX_RETAINED_SESSIONS: usize = 32;
/// Maximum total WAV bytes retained across completed sessions (512 MiB).
pub const DEFAULT_MAX_RETAINED_WAV_BYTES: usize = 512 * 1024 * 1024;
/// Maximum queued + actively running sessions permitted before returning `CapacityExceeded` (HTTP
/// 429).
pub const MAX_QUEUED_SESSIONS: usize = 64;
/// Bounded broadcast channel capacity per session for SSE subscribers.
const EVENT_CHANNEL_CAPACITY: usize = 256;
/// Bounded actor command channel capacity.
const COMMAND_CHANNEL_CAPACITY: usize = 64;

/// Lifecycle state of a song generation session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SessionStatus {
    /// Queued waiting for GPU semaphore permit.
    Queued,
    /// Actively executing on Metal.
    Running,
    /// Completed and mastered WAV is ready.
    Completed,
    /// Cancelled before completion.
    Cancelled,
    /// Failed with an error.
    Failed,
}

/// Public read-only snapshot of a session returned by HTTP/CLI status queries.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionSnapshot {
    /// Unique session ID.
    pub session_id: String,
    /// Current lifecycle status.
    pub status: SessionStatus,
    /// Original musical caption.
    #[serde(default)]
    pub caption: String,
    /// Normalized or provided lyrics text.
    #[serde(default)]
    pub lyrics: String,
    /// Scheduling mode used.
    #[serde(default)]
    pub mode: ExecutionMode,
    /// RNG seed used (if pinned).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Planned or pinned BPM once completed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bpm: Option<u16>,
    /// Planned key/scale once completed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyscale: Option<String>,
    /// Planned time signature once completed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timesignature: Option<String>,
    /// Planned language code once completed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Optional ABC symbolic score once completed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abc: Option<String>,
    /// Audio duration in seconds once completed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_secs: Option<f32>,
    /// Mastered WAV size in bytes once completed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wav_bytes: Option<usize>,
    /// Time to first committed audio chunk in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttfa_ms: Option<u64>,
    /// Total elapsed milliseconds once completed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    /// Error message if failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

struct SessionRecord {
    snapshot: SessionSnapshot,
    cancel: Arc<AtomicBool>,
    events: broadcast::Sender<SessionEvent>,
    history: Vec<SessionEvent>,
    wav_bytes: Option<Arc<Vec<u8>>>,
}

enum ActorCommand {
    Submit {
        request: GenerationRequest,
        reply: oneshot::Sender<PipelineResult<String>>,
    },
    Cancel {
        session_id: String,
        reply: oneshot::Sender<PipelineResult<()>>,
    },
    Shutdown,
}

/// Cloneable async handle to the running [`MusicActor`].
#[derive(Clone)]
pub struct MusicActorHandle {
    tx: mpsc::Sender<ActorCommand>,
    sessions: Arc<DashMap<String, SessionRecord>>,
    shutdown_flag: Arc<AtomicBool>,
    backend: Arc<dyn GenerationBackend>,
    backend_name: &'static str,
}

impl std::fmt::Debug for MusicActorHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MusicActorHandle")
            .field("backend", &self.backend_name)
            .field("active_sessions", &self.sessions.len())
            .field("shutting_down", &self.shutdown_flag.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl MusicActorHandle {
    /// Backend identifier string (`"metal-native"` or `"synthetic-deterministic"`).
    #[must_use]
    pub const fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    /// Whether the backend's Metal weights are currently resident in unified memory.
    #[must_use]
    pub fn is_model_loaded(&self) -> bool {
        self.backend.is_loaded()
    }

    /// Unloads resident Metal weights when idle to reclaim unified memory.
    #[must_use]
    pub fn unload_models(&self) -> bool {
        self.backend.unload_models()
    }

    /// Submits a validated [`GenerationRequest`] to the actor and immediately returns the new
    /// `session_id`.
    ///
    /// # Errors
    /// Returns [`PipelineError::CapacityExceeded`] or [`PipelineError::ActorClosed`].
    pub async fn submit(&self, request: GenerationRequest) -> PipelineResult<String> {
        if self.shutdown_flag.load(Ordering::Relaxed) {
            return Err(PipelineError::ActorClosed);
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .try_send(ActorCommand::Submit {
                request,
                reply: reply_tx,
            })
            .map_err(|e| match e {
                mpsc::error::TrySendError::Full(_) => {
                    PipelineError::CapacityExceeded("actor command queue is full".to_owned())
                }
                mpsc::error::TrySendError::Closed(_) => PipelineError::ActorClosed,
            })?;
        reply_rx.await.map_err(|_| PipelineError::ActorClosed)?
    }

    /// Cancels an active or queued session immediately via its [`AtomicBool`] cancel token.
    ///
    /// # Errors
    /// Returns [`PipelineError::SessionNotFound`] or [`PipelineError::ActorClosed`].
    pub async fn cancel(&self, session_id: &str) -> PipelineResult<()> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(ActorCommand::Cancel {
                session_id: session_id.to_owned(),
                reply: reply_tx,
            })
            .await
            .map_err(|_| PipelineError::ActorClosed)?;
        reply_rx.await.map_err(|_| PipelineError::ActorClosed)?
    }

    /// Returns the current [`SessionSnapshot`] for `session_id`.
    #[must_use]
    pub fn snapshot(&self, session_id: &str) -> Option<SessionSnapshot> {
        self.sessions.get(session_id).map(|r| r.snapshot.clone())
    }

    /// Subscribes to live [`SessionEvent`] updates for `session_id` together with an atomic
    /// snapshot of all events emitted so far (prevents missed events between `POST /api/songs` and
    /// `GET /api/songs/{id}/events`).
    ///
    /// # Errors
    /// Returns [`PipelineError::SessionNotFound`] if `session_id` does not exist.
    pub fn subscribe(
        &self,
        session_id: &str,
    ) -> PipelineResult<(Vec<SessionEvent>, broadcast::Receiver<SessionEvent>)> {
        self.sessions
            .get(session_id)
            .map(|r| (r.history.clone(), r.events.subscribe()))
            .ok_or_else(|| PipelineError::SessionNotFound(session_id.to_owned()))
    }

    /// Retrieves the mastered 24-bit stereo WAV bytes for a completed session.
    ///
    /// # Errors
    /// Returns [`PipelineError::SessionNotFound`] if unknown or not yet completed.
    pub fn wav_bytes(&self, session_id: &str) -> PipelineResult<Arc<Vec<u8>>> {
        let rec = self
            .sessions
            .get(session_id)
            .ok_or_else(|| PipelineError::SessionNotFound(session_id.to_owned()))?;
        rec.wav_bytes.clone().ok_or_else(|| {
            PipelineError::SessionNotFound(format!("audio not ready for session {session_id}"))
        })
    }

    /// Signals graceful shutdown (cancels active tasks and drains the actor loop).
    pub async fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        let _ = self.tx.send(ActorCommand::Shutdown).await;
    }
}

/// Owns the actor task lifecycle and drains all in-flight generation jobs on shutdown.
#[derive(Debug)]
pub struct MusicActor {
    handle: MusicActorHandle,
    join: JoinHandle<()>,
}

impl MusicActor {
    /// Spawns a new [`MusicActor`] backed by `backend` with concurrency capped at
    /// `max_concurrency`.
    #[must_use]
    pub fn spawn(backend: Arc<dyn GenerationBackend>, max_concurrency: usize) -> Self {
        let cap = max_concurrency.max(1);
        let (tx, rx) = mpsc::channel(COMMAND_CHANNEL_CAPACITY);
        let sessions: Arc<DashMap<String, SessionRecord>> = Arc::new(DashMap::new());
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let backend_name = backend.backend_name();

        let loop_sessions = Arc::clone(&sessions);
        let loop_shutdown = Arc::clone(&shutdown_flag);
        let loop_backend = Arc::clone(&backend);
        let join = tokio::spawn(run_actor_loop(
            rx,
            loop_backend,
            Arc::new(Semaphore::new(cap)),
            loop_sessions,
            loop_shutdown,
        ));

        let handle = MusicActorHandle {
            tx,
            sessions,
            shutdown_flag,
            backend,
            backend_name,
        };
        Self { handle, join }
    }

    /// Returns a cloneable [`MusicActorHandle`].
    #[must_use]
    pub fn handle(&self) -> MusicActorHandle {
        self.handle.clone()
    }

    /// Gracefully stops the actor, cancelling active work and awaiting full task drain.
    pub async fn stop(self) {
        self.handle.shutdown().await;
        let _ = self.join.await;
    }
}

impl SessionSnapshot {
    fn queued(session_id: String, request: &GenerationRequest) -> Self {
        Self {
            session_id,
            status: SessionStatus::Queued,
            caption: request.caption.as_str().to_owned(),
            lyrics: request.lyrics.normalized(),
            mode: request.mode,
            seed: request.seed.map(|s| s.0),
            bpm: request.bpm.map(crate::core::Bpm::get),
            keyscale: None,
            timesignature: None,
            language: None,
            abc: None,
            duration_secs: None,
            wav_bytes: None,
            ttfa_ms: None,
            elapsed_ms: None,
            error: None,
        }
    }
}

async fn run_actor_loop(
    mut rx: mpsc::Receiver<ActorCommand>,
    backend: Arc<dyn GenerationBackend>,
    semaphore: Arc<Semaphore>,
    sessions: Arc<DashMap<String, SessionRecord>>,
    shutdown_flag: Arc<AtomicBool>,
) {
    let next_id = AtomicU64::new(1);
    let mut active_tasks: JoinSet<()> = JoinSet::new();
    let mut retention_order: VecDeque<String> = VecDeque::new();

    loop {
        tokio::select! {
            Some(cmd) = rx.recv() => {
                match cmd {
                    ActorCommand::Submit { request, reply } => {
                        if shutdown_flag.load(Ordering::Relaxed) {
                            let _ = reply.send(Err(PipelineError::ActorClosed));
                            continue;
                        }
                        if active_tasks.len() >= MAX_QUEUED_SESSIONS {
                            let _ = reply.send(Err(PipelineError::CapacityExceeded(format!(
                                "too many queued or active sessions (limit {MAX_QUEUED_SESSIONS})"
                            ))));
                            continue;
                        }
                        let seq = next_id.fetch_add(1, Ordering::Relaxed);
                        let session_id = format!("song-{seq:06}");
                        let cancel = Arc::new(AtomicBool::new(false));
                        let (ev_tx, _) = broadcast::channel(EVENT_CHANNEL_CAPACITY);

                        let record = SessionRecord {
                            snapshot: SessionSnapshot::queued(session_id.clone(), &request),
                            cancel: Arc::clone(&cancel),
                            events: ev_tx.clone(),
                            history: Vec::with_capacity(32),
                            wav_bytes: None,
                        };
                        sessions.insert(session_id.clone(), record);
                        retention_order.push_back(session_id.clone());
                        evict_completed_sessions(&sessions, &mut retention_order);

                        let _ = reply.send(Ok(session_id.clone()));

                        let task_backend = Arc::clone(&backend);
                        let task_sem = Arc::clone(&semaphore);
                        let task_sessions = Arc::clone(&sessions);
                        let task_shutdown = Arc::clone(&shutdown_flag);
                        active_tasks.spawn(async move {
                            execute_session(
                                session_id,
                                request,
                                cancel,
                                ev_tx,
                                task_backend,
                                task_sem,
                                task_sessions,
                                task_shutdown,
                            )
                            .await;
                        });
                    }
                    ActorCommand::Cancel { session_id, reply } => {
                        let res = if let Some(entry) = sessions.get(&session_id) {
                            entry.cancel.store(true, Ordering::SeqCst);
                            Ok(())
                        } else {
                            Err(PipelineError::SessionNotFound(session_id))
                        };
                        let _ = reply.send(res);
                    }
                    ActorCommand::Shutdown => {
                        shutdown_flag.store(true, Ordering::SeqCst);
                        for entry in sessions.iter() {
                            entry.cancel.store(true, Ordering::SeqCst);
                        }
                        break;
                    }
                }
            }
            Some(res) = active_tasks.join_next(), if !active_tasks.is_empty() => {
                if let Err(err) = res {
                    tracing::error!(error = %err, "generation worker task panicked");
                }
                evict_completed_sessions(&sessions, &mut retention_order);
            }
            else => break,
        }
    }

    // Drain all remaining tasks cleanly on shutdown.
    while let Some(res) = active_tasks.join_next().await {
        if let Err(err) = res {
            tracing::error!(error = %err, "generation worker task panicked during shutdown");
        }
    }
}

fn evict_completed_sessions(
    sessions: &DashMap<String, SessionRecord>,
    order: &mut VecDeque<String>,
) {
    let total_wav_bytes = |map: &DashMap<String, SessionRecord>| -> usize {
        map.iter()
            .map(|r| r.wav_bytes.as_ref().map_or(0, |b| b.len()))
            .fold(0usize, usize::saturating_add)
    };

    while order.len() > DEFAULT_MAX_RETAINED_SESSIONS
        || total_wav_bytes(sessions) > DEFAULT_MAX_RETAINED_WAV_BYTES
    {
        // Scan for the oldest terminal session so an in-flight job at the head never stalls
        // eviction of newer completed WAV buffers.
        let pos = order.iter().position(|id| {
            sessions.get(id).is_none_or(|rec| {
                matches!(
                    rec.snapshot.status,
                    SessionStatus::Completed | SessionStatus::Cancelled | SessionStatus::Failed
                )
            })
        });
        let Some(idx) = pos else {
            break;
        };
        if let Some(evicted_id) = order.remove(idx) {
            let _ = sessions.remove(&evicted_id);
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_session(
    session_id: String,
    request: GenerationRequest,
    cancel: Arc<AtomicBool>,
    ev_tx: broadcast::Sender<SessionEvent>,
    backend: Arc<dyn GenerationBackend>,
    semaphore: Arc<Semaphore>,
    sessions: Arc<DashMap<String, SessionRecord>>,
    shutdown_flag: Arc<AtomicBool>,
) {
    let Ok(_permit) = semaphore.acquire_owned().await else {
        return;
    };

    if cancel.load(Ordering::Relaxed) || shutdown_flag.load(Ordering::Relaxed) {
        mark_cancelled(&sessions, &session_id, &ev_tx);
        return;
    }

    if let Some(mut rec) = sessions.get_mut(&session_id) {
        rec.snapshot.status = SessionStatus::Running;
    }

    let sid = session_id.clone();
    let task_cancel = Arc::clone(&cancel);
    let task_tx = ev_tx.clone();
    let task_sessions = Arc::clone(&sessions);
    let result = tokio::task::spawn_blocking(move || {
        let mut emit = |event: SessionEvent| {
            record_and_broadcast(&task_sessions, &sid, &task_tx, event);
        };
        backend.generate(&sid, &request, &task_cancel, &mut emit)
    })
    .await;

    match result {
        Ok(Ok(output)) => {
            let total_samples = output.mastered_pcm.left.len();
            #[allow(clippy::cast_precision_loss)]
            let dur = (total_samples as f32) / 48_000.0;
            let wav_len = output.wav_bytes.len();
            let wav_arc = Arc::new(output.wav_bytes);
            let completed_event = SessionEvent::Completed {
                total_samples,
                duration_secs: dur,
                wav_bytes: wav_len,
                ttfa_ms: output.ttfa_ms,
                elapsed_ms: output.elapsed_ms,
            };
            // Publish snapshot + WAV + Completed event atomically under the same shard lock so
            // any SSE client receiving `Completed` can immediately fetch `/audio.wav` with zero
            // race.
            if let Some(mut rec) = sessions.get_mut(&session_id) {
                rec.snapshot.status = SessionStatus::Completed;
                rec.snapshot.caption.clone_from(&output.plan.caption);
                rec.snapshot.bpm = output.plan.bpm;
                rec.snapshot.keyscale.clone_from(&output.plan.keyscale);
                rec.snapshot
                    .timesignature
                    .clone_from(&output.plan.timesignature);
                rec.snapshot.language.clone_from(&output.plan.language);
                rec.snapshot.abc.clone_from(&output.abc);
                rec.snapshot.duration_secs = Some(dur);
                rec.snapshot.wav_bytes = Some(wav_len);
                rec.snapshot.ttfa_ms = Some(output.ttfa_ms);
                rec.snapshot.elapsed_ms = Some(output.elapsed_ms);
                rec.wav_bytes = Some(wav_arc);
                push_history_bounded(&mut rec.history, completed_event.clone());
                let _ = ev_tx.send(completed_event);
            }
        }
        Ok(Err(PipelineError::Cancelled)) => {
            mark_cancelled(&sessions, &session_id, &ev_tx);
        }
        Ok(Err(err)) => {
            let msg = err.to_string();
            tracing::error!(session_id, error = %msg, "music generation failed");
            if let Some(mut rec) = sessions.get_mut(&session_id) {
                rec.snapshot.status = SessionStatus::Failed;
                rec.snapshot.error = Some(msg.clone());
                let ev = SessionEvent::Failed { message: msg };
                push_history_bounded(&mut rec.history, ev.clone());
                let _ = ev_tx.send(ev);
            }
        }
        Err(join_err) => {
            let msg = format!("blocking worker panicked: {join_err}");
            tracing::error!(session_id, error = %msg, "blocking generation task panicked");
            if let Some(mut rec) = sessions.get_mut(&session_id) {
                rec.snapshot.status = SessionStatus::Failed;
                rec.snapshot.error = Some(msg.clone());
                let ev = SessionEvent::Failed { message: msg };
                push_history_bounded(&mut rec.history, ev.clone());
                let _ = ev_tx.send(ev);
            }
        }
    }
}

fn push_history_bounded(history: &mut Vec<SessionEvent>, event: SessionEvent) {
    if history.len() >= EVENT_CHANNEL_CAPACITY {
        // Evict the oldest intermediate Progress event so lifecycle/terminal events are NEVER lost
        // on 5–10 minute songs.
        if let Some(pos) = history
            .iter()
            .position(|ev| matches!(ev, SessionEvent::Progress { .. }))
        {
            history.remove(pos);
        } else {
            history.remove(0);
        }
    }
    history.push(event);
}

fn record_and_broadcast(
    sessions: &DashMap<String, SessionRecord>,
    session_id: &str,
    ev_tx: &broadcast::Sender<SessionEvent>,
    event: SessionEvent,
) {
    if let Some(mut rec) = sessions.get_mut(session_id) {
        push_history_bounded(&mut rec.history, event.clone());
        let _ = ev_tx.send(event);
    }
}

fn mark_cancelled(
    sessions: &DashMap<String, SessionRecord>,
    session_id: &str,
    ev_tx: &broadcast::Sender<SessionEvent>,
) {
    if let Some(mut rec) = sessions.get_mut(session_id) {
        rec.snapshot.status = SessionStatus::Cancelled;
        push_history_bounded(&mut rec.history, SessionEvent::Cancelled);
        let _ = ev_tx.send(SessionEvent::Cancelled);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::{
        core::{Caption, DurationSecs, ExecutionMode, Lyrics, Seed},
        pipeline::engine::SyntheticMusicBackend,
    };

    fn sample_request(mode: ExecutionMode) -> PipelineResult<GenerationRequest> {
        Ok(GenerationRequest::builder()
            .caption(Caption::new("Warm analog synthwave ballad with lush pads")?)
            .lyrics(Lyrics::new("[Instrumental]")?)
            .duration(Some(DurationSecs::new(30)?))
            .mode(mode)
            .use_abc(true)
            .seed(Some(Seed(42)))
            .build())
    }

    #[tokio::test]
    async fn test_should_stream_events_and_produce_mastered_24bit_wav() -> PipelineResult<()> {
        let backend = Arc::new(SyntheticMusicBackend {
            window_delay_ms: 0,
            max_frames: 24,
        });
        let actor = MusicActor::spawn(backend, 1);
        let handle = actor.handle();

        let sid = handle
            .submit(sample_request(ExecutionMode::Streamed)?)
            .await?;
        let (replayed, mut rx) = handle.subscribe(&sid)?;

        let mut saw_plan = false;
        let mut saw_abc = false;
        let mut pcm_chunks = 0usize;
        let mut done = false;

        let mut inspect = |ev: &SessionEvent| -> PipelineResult<bool> {
            match ev {
                SessionEvent::PlanReady { .. } => saw_plan = true,
                SessionEvent::AbcReady { .. } => saw_abc = true,
                SessionEvent::PcmChunk { sample_count, .. } if *sample_count > 0 => {
                    pcm_chunks += 1;
                }
                SessionEvent::Completed { wav_bytes, .. } => {
                    assert!(*wav_bytes > 44);
                    return Ok(true);
                }
                SessionEvent::Failed { message } => {
                    return Err(PipelineError::Timeline(format!(
                        "unexpected failure: {message}"
                    )));
                }
                _ => {}
            }
            Ok(false)
        };

        for ev in &replayed {
            if inspect(ev)? {
                done = true;
                break;
            }
        }

        if !done {
            let deadline = tokio::time::sleep(Duration::from_secs(15));
            tokio::pin!(deadline);

            loop {
                tokio::select! {
                    ev = rx.recv() => {
                        match ev {
                            Ok(event) => {
                                if inspect(&event)? {
                                    done = true;
                                    break;
                                }
                            }
                            Err(broadcast::error::RecvError::Closed) => break,
                            Err(broadcast::error::RecvError::Lagged(_)) => {}
                        }
                    }
                    () = &mut deadline => {
                        return Err(PipelineError::Timeline("timed out waiting for completion".to_owned()));
                    }
                }
            }
        }

        drop(inspect);

        // WAV and Completed snapshot MUST be immediately visible with zero race after `Completed`.
        assert!(done);
        assert!(saw_plan);
        assert!(saw_abc);
        assert!(pcm_chunks >= 1);
        assert_eq!(
            handle.snapshot(&sid).map(|s| s.status),
            Some(SessionStatus::Completed)
        );

        let wav = handle.wav_bytes(&sid)?;
        assert_eq!(wav.get(..4), Some(b"RIFF".as_slice()));
        assert_eq!(wav.get(8..12), Some(b"WAVE".as_slice()));

        actor.stop().await;
        Ok(())
    }

    #[tokio::test]
    async fn test_should_cancel_active_generation_within_500ms() -> PipelineResult<()> {
        let backend = Arc::new(SyntheticMusicBackend {
            window_delay_ms: 80,
            max_frames: 1_024,
        });
        let actor = MusicActor::spawn(backend, 1);
        let handle = actor.handle();

        let sid = handle
            .submit(sample_request(ExecutionMode::Streamed)?)
            .await?;
        let (replayed, mut rx) = handle.subscribe(&sid)?;
        tokio::time::sleep(Duration::from_millis(20)).await;

        let cancel_started = std::time::Instant::now();
        handle.cancel(&sid).await?;

        let mut saw_cancelled = replayed
            .iter()
            .any(|ev| matches!(ev, SessionEvent::Cancelled));
        while !saw_cancelled {
            if let Ok(Ok(ev)) = tokio::time::timeout(Duration::from_millis(500), rx.recv()).await {
                if matches!(ev, SessionEvent::Cancelled) {
                    saw_cancelled = true;
                }
            } else {
                break;
            }
        }
        assert!(saw_cancelled);
        assert!(cancel_started.elapsed() < Duration::from_millis(500));

        let snap = handle
            .snapshot(&sid)
            .ok_or_else(|| PipelineError::SessionNotFound(sid.clone()))?;
        assert_eq!(snap.status, SessionStatus::Cancelled);

        actor.stop().await;
        Ok(())
    }
}
