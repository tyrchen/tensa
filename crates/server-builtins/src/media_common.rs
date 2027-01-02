//! Shared HTTP, base64, PCM, GPU-lifecycle, and async job helpers across multimodal
//! (`tts`, `f5tts`, `cosyvoice3`, `indextts`, `music`, `video`) server adapters.
#![forbid(unsafe_code)]

#[cfg(any(feature = "tts", feature = "video"))]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
};
use tensa_server::routes::api_error;

/// Implements [`tensa_runtime::LoadedModel`] for a resident multimodal model handle.
macro_rules! impl_loaded_model {
    ($ty:ty, |$self:ident| $meta:expr) => {
        impl tensa_runtime::LoadedModel for $ty {
            fn memory_bytes(&self) -> u64 {
                self.memory_bytes
            }
            fn capabilities(&self) -> &[tensa_runtime::ModelCapability] {
                &self.capabilities
            }
            fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
                let $self = self;
                $meta
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
    };
    ($ty:ty) => {
        $crate::media_common::impl_loaded_model!($ty, |s| s.runtime_metadata.clone());
    };
}
pub(crate) use impl_loaded_model;

/// Generates a standard on-demand [`tensa_runtime::ModelLoader`] struct with `new()` and `load()`.
macro_rules! define_model_loader {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident { $( $field:ident : $fty:ty ),* $(,)? }
        load($self:ident, $desc:ident) => $body:expr
    ) => {
        $(#[$meta])*
        #[derive(Debug)]
        $vis struct $name { $( $field: $fty, )* }
        impl $name {
            /// Creates a new on-demand model loader.
            #[must_use]
            pub const fn new($( $field: $fty ),*) -> Self { Self { $( $field ),* } }
        }
        impl tensa_runtime::ModelLoader for $name {
            fn load(
                &self,
                desc: &tensa_runtime::ModelDescriptor,
            ) -> tensa_runtime::Result<Box<dyn tensa_runtime::LoadedModel>> {
                let ($self, $desc) = (self, desc);
                Ok(Box::new($body?))
            }
        }
    };
}
pub(crate) use define_model_loader;

/// Generates a resident GPU handle (`Loaded*`) backed by `Option<Arc<$inner>>` with
/// autoreleasepool eviction on `Drop` and a [`tensa_runtime::LoadedModel`] implementation.
#[cfg(any(feature = "music", feature = "video"))]
macro_rules! define_loaded_gpu_handle {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident($getter:ident -> $inner:ty, $cap:expr, $label:expr, $on_drop:expr);
    ) => {
        $(#[$meta])*
        #[derive(Debug)]
        $vis struct $name {
            inner: Option<std::sync::Arc<$inner>>,
            backend: std::sync::Arc<tensa::DefaultBackend>,
            model_id: String,
            memory_bytes: u64,
            capabilities: Vec<tensa_runtime::ModelCapability>,
            runtime_metadata: std::collections::BTreeMap<String, String>,
        }
        impl $name {
            fn from_loaded(
                inner: $inner,
                backend: std::sync::Arc<tensa::DefaultBackend>,
                model_id: String,
                memory_bytes: u64,
                runtime_metadata: std::collections::BTreeMap<String, String>,
            ) -> Self {
                Self {
                    inner: Some(std::sync::Arc::new(inner)),
                    backend,
                    model_id,
                    memory_bytes,
                    capabilities: vec![$cap],
                    runtime_metadata,
                }
            }
            /// Clones the thread-safe inner handle.
            #[must_use]
            pub fn $getter(&self) -> Option<std::sync::Arc<$inner>> {
                self.inner.as_ref().map(std::sync::Arc::clone)
            }
        }
        impl Drop for $name {
            fn drop(&mut self) {
                $crate::media_common::drop_gpu_resource(
                    &mut self.inner, &self.backend, &self.model_id, $label, $on_drop,
                );
            }
        }
        $crate::media_common::impl_loaded_model!($name);
    };
}
#[cfg(any(feature = "music", feature = "video"))]
pub(crate) use define_loaded_gpu_handle;

#[cfg(any(feature = "tts", feature = "music"))]
pub(crate) type ApiErrorTuple = (StatusCode, &'static str, String);

pub(crate) fn bad_request(code: &'static str, msg: impl Into<String>) -> Response {
    api_error(StatusCode::BAD_REQUEST, code, msg.into())
}

#[cfg(any(feature = "tts", feature = "music"))]
pub(crate) fn map_api_err<E: std::fmt::Display>(
    status: StatusCode,
    code: &'static str,
) -> impl FnOnce(E) -> ApiErrorTuple {
    move |err| (status, code, err.to_string())
}

#[cfg(any(feature = "tts", feature = "music"))]
pub(crate) async fn run_blocking_api<T, F>(panic_code: &'static str, f: F) -> Result<T, Response>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ApiErrorTuple> + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(Ok(val)) => Ok(val),
        Ok(Err((status, code, msg))) => Err(api_error(status, code, msg)),
        Err(err) => Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            panic_code,
            err.to_string(),
        )),
    }
}

#[cfg(any(feature = "tts", feature = "music"))]
pub(crate) fn wav_response(bytes: Vec<u8>) -> Response {
    ([(axum::http::header::CONTENT_TYPE, "audio/wav")], bytes).into_response()
}

#[cfg(feature = "tts")]
pub(crate) fn decode_base64_capped(
    raw: &str,
    max_bytes: Option<usize>,
    label: &str,
) -> Result<Vec<u8>, Response> {
    use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};

    let trimmed = raw.trim();
    let payload = trimmed
        .split_once(',')
        .map_or(trimmed, |(_, rhs)| rhs.trim());
    let too_large = |limit| {
        api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            format!("{label} exceeds maximum size ({limit} bytes)"),
        )
    };
    if let Some(limit) = max_bytes
        && payload.len() > limit.saturating_mul(4).div_ceil(3).saturating_add(16)
    {
        return Err(too_large(limit));
    }
    let bytes = BASE64
        .decode(payload)
        .map_err(|_| bad_request("invalid_base64", format!("{label} is not valid base64")))?;
    if let Some(limit) = max_bytes
        && bytes.len() > limit
    {
        return Err(too_large(limit));
    }
    Ok(bytes)
}

#[cfg(feature = "tts")]
pub(crate) fn decode_optional_base64_capped(
    raw: Option<&str>,
    max_bytes: Option<usize>,
    label: &str,
) -> Result<Option<Vec<u8>>, Response> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => decode_base64_capped(s, max_bytes, label).map(Some),
        None => Ok(None),
    }
}

#[cfg(feature = "tts")]
pub(crate) fn f32_pcm_to_s16le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len().saturating_mul(2));
    for &s in samples {
        #[allow(clippy::cast_possible_truncation)]
        let v = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(feature = "indextts")]
pub(crate) fn i16_pcm_to_s16le(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len().saturating_mul(2));
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[cfg(feature = "tts")]
pub(crate) fn insert_header(resp: &mut Response, name: &'static str, value: &str) {
    if let Ok(val) = axum::http::HeaderValue::from_str(value) {
        resp.headers_mut().insert(name, val);
    }
}

#[cfg(feature = "tts")]
pub(crate) fn pcm_stream_response<S>(sample_rate: u32, byte_stream: S) -> Response
where
    S: futures_util::Stream<Item = Result<Vec<u8>, std::io::Error>> + Send + 'static,
{
    let mut resp = Response::new(axum::body::Body::from_stream(byte_stream));
    if let Ok(ct) = axum::http::HeaderValue::from_str(&format!(
        "audio/pcm; rate={sample_rate}; channels=1; format=s16le"
    )) {
        resp.headers_mut()
            .insert(axum::http::header::CONTENT_TYPE, ct);
    }
    insert_header(&mut resp, "x-audio-sample-rate", &sample_rate.to_string());
    resp
}

#[cfg(feature = "tts")]
pub(crate) fn pcm_event_stream_response<E, F>(
    sample_rate: u32,
    rx: tokio::sync::mpsc::Receiver<E>,
    lease: tensa_runtime::ModelLease,
    map: F,
) -> Response
where
    E: Send + 'static,
    F: FnMut(E) -> Option<Result<Vec<u8>, String>> + Send + 'static,
{
    use futures_util::StreamExt as _;
    let byte_stream = futures_util::stream::unfold(
        (rx, Some(lease), map),
        |(mut rx, lease_guard, mut map)| async move {
            match rx.recv().await.and_then(&mut map) {
                Some(Ok(bytes)) => Some((Ok(bytes), (rx, lease_guard, map))),
                Some(Err(err)) => {
                    drop(lease_guard);
                    Some((Err(std::io::Error::other(err)), (rx, None, map)))
                }
                None => {
                    drop(lease_guard);
                    None
                }
            }
        },
    )
    .boxed();
    pcm_stream_response(sample_rate, byte_stream)
}

#[cfg(feature = "tts")]
pub(crate) async fn save_tts_artifact(
    state: &tensa_server::TensaServerState,
    model_id: &str,
    text: &str,
    content_type: &'static str,
    ext: &'static str,
    payload: &[u8],
    meta_json: serde_json::Value,
) -> Option<String> {
    let preview: String = text.chars().take(120).collect();
    state
        .artifacts
        .put_bytes_with_metadata(
            tensa_runtime::ModelCapability::Tts,
            model_id,
            content_type,
            ext,
            &preview,
            payload,
            Some(meta_json),
        )
        .await
        .ok()
        .map(|meta| meta.id)
}

#[cfg(feature = "tts")]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn finalize_tts_response(
    state: &tensa_server::TensaServerState,
    model_id: &str,
    text: &str,
    save_artifact: bool,
    content_type: &'static str,
    ext: &'static str,
    payload: Vec<u8>,
    meta_json: serde_json::Value,
    sample_rate: u32,
    duration_ms: u64,
    elapsed_ms: u64,
    extra_headers: &[(&'static str, String)],
) -> Response {
    let artifact_id = if ext == "wav" && save_artifact {
        save_tts_artifact(
            state,
            model_id,
            text,
            content_type,
            ext,
            &payload,
            meta_json,
        )
        .await
    } else {
        None
    };
    let mut resp = ([(axum::http::header::CONTENT_TYPE, content_type)], payload).into_response();
    insert_header(&mut resp, "x-audio-sample-rate", &sample_rate.to_string());
    insert_header(&mut resp, "x-tensa-duration-ms", &duration_ms.to_string());
    insert_header(&mut resp, "x-tensa-elapsed-ms", &elapsed_ms.to_string());
    for (name, value) in extra_headers {
        insert_header(&mut resp, name, value);
    }
    if let Some(id) = artifact_id {
        insert_header(&mut resp, "x-tensa-artifact-id", &id);
    }
    resp
}

#[cfg(feature = "tts")]
pub(crate) async fn actor_rpc<C, T, E>(
    tx: &tokio::sync::mpsc::Sender<C>,
    worker_name: &str,
    build: impl FnOnce(tokio::sync::oneshot::Sender<Result<T, E>>) -> C,
    map_err: impl Fn(String) -> E,
) -> Result<T, E> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    tx.send(build(reply_tx))
        .await
        .map_err(|_| map_err(format!("{worker_name} GPU worker stopped")))?;
    reply_rx
        .await
        .map_err(|_| map_err(format!("{worker_name} GPU worker dropped reply")))?
}

/// Handle returned by [`spawn_gpu_actor`] with command sender, shutdown flag, join handle, and
/// startup readiness payload.
#[cfg(feature = "tts")]
pub(crate) struct SpawnedActor<C, R> {
    pub(crate) tx: tokio::sync::mpsc::Sender<C>,
    pub(crate) shutdown: Arc<AtomicBool>,
    pub(crate) join: std::thread::JoinHandle<()>,
    pub(crate) ready: R,
}

#[cfg(feature = "tts")]
pub(crate) fn spawn_gpu_actor<C, S, R, Init, Handle>(
    backend: Arc<tensa::DefaultBackend>,
    model_id: &str,
    thread_name: &'static str,
    init: Init,
    mut handle: Handle,
) -> tensa_runtime::Result<SpawnedActor<C, R>>
where
    C: Send + 'static,
    R: Send + 'static,
    Init: FnOnce(&Arc<tensa::DefaultBackend>) -> Result<(S, R), String> + Send + 'static,
    Handle: FnMut(&mut S, C, &AtomicBool) -> bool + Send + 'static,
{
    use tensa_core::Backend as _;
    use tensa_runtime::RuntimeError;

    let (tx, mut rx) = tokio::sync::mpsc::channel::<C>(16);
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<R, String>>(1);
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_bg = Arc::clone(&shutdown);
    let load_err = |reason: String| RuntimeError::LoadFailed {
        id: model_id.to_owned(),
        reason,
    };

    let join = std::thread::Builder::new()
        .name(thread_name.to_owned())
        .spawn(move || {
            let mut state = match init(&backend) {
                Ok((s, ready)) => {
                    if ready_tx.send(Ok(ready)).is_err() {
                        backend.with_autoreleasepool(|| drop(s));
                        return;
                    }
                    s
                }
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            while !shutdown_bg.load(Ordering::Acquire) {
                let Some(cmd) = rx.blocking_recv() else { break };
                if !handle(&mut state, cmd, &shutdown_bg) {
                    break;
                }
            }
            backend.with_autoreleasepool(|| drop(state));
            tracing::info!(
                allocated_mib = backend.current_allocated_bytes() / (1024 * 1024),
                "{thread_name} actor shut down cleanly and reclaimed GPU memory"
            );
        })
        .map_err(|err| load_err(format!("failed to spawn {thread_name} thread: {err}")))?;

    let ready = ready_rx
        .recv()
        .map_err(|_| load_err(format!("{thread_name} thread exited before readiness")))?
        .map_err(&load_err)?;
    Ok(SpawnedActor {
        tx,
        shutdown,
        join,
        ready,
    })
}

#[cfg(any(feature = "f5tts", feature = "cosyvoice3"))]
pub(crate) fn send_stream_event_bounded<T>(
    stream_tx: &tokio::sync::mpsc::Sender<T>,
    mut event: T,
    cancel: Option<&AtomicBool>,
    shutdown: &AtomicBool,
    timeout: std::time::Duration,
) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        if shutdown.load(Ordering::Acquire) || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return false;
        }
        match stream_tx.try_send(event) {
            Ok(()) => return true,
            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => return false,
            Err(tokio::sync::mpsc::error::TrySendError::Full(returned)) => {
                if std::time::Instant::now() >= deadline {
                    return false;
                }
                event = returned;
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }
}

#[cfg(any(feature = "music", feature = "video"))]
pub(crate) fn drop_gpu_resource<T>(
    slot: &mut Option<T>,
    backend: &tensa::DefaultBackend,
    model_id: &str,
    label: &str,
    before_drop: impl FnOnce(&T),
) {
    use tensa_core::Backend as _;

    if let Some(res) = slot.take() {
        backend.with_autoreleasepool(|| {
            before_drop(&res);
            drop(res);
        });
        tracing::info!(
            model_id = %model_id,
            allocated_mib = backend.current_allocated_bytes() / (1024 * 1024),
            "{label} evicted and reclaimed GPU memory"
        );
    }
}

#[cfg(any(feature = "music", feature = "video"))]
#[derive(Debug, Clone)]
pub(crate) struct MediaJobCtx {
    pub(crate) state: tensa_server::TensaServerState,
    pub(crate) job_id: String,
    pub(crate) model_id: String,
    pub(crate) capability: tensa_runtime::ModelCapability,
    pub(crate) title: String,
    pub(crate) cancel_token: tensa_runtime::jobs::CancelToken,
}

#[cfg(any(feature = "music", feature = "video"))]
impl MediaJobCtx {
    #[must_use]
    pub(crate) fn is_aborted(&self) -> bool {
        self.cancel_token.is_cancelled() || self.state.shutdown.is_triggered()
    }

    pub(crate) fn fail(&self, reason: impl Into<String>) {
        let _ = self.state.jobs.fail(&self.job_id, reason.into());
    }

    #[cfg(feature = "music")]
    pub(crate) fn cancel(&self) {
        let _ = self.state.jobs.cancel(&self.job_id);
    }

    pub(crate) async fn complete_with_bytes(
        &self,
        mime: &str,
        ext: &str,
        bytes: &[u8],
        result_meta: serde_json::Value,
    ) {
        match self
            .state
            .artifacts
            .put_bytes_with_metadata(
                self.capability,
                &self.model_id,
                mime,
                ext,
                &self.title,
                bytes,
                Some(result_meta.clone()),
            )
            .await
        {
            Ok(meta) => {
                let _ = self.state.jobs.complete_with_meta(
                    &self.job_id,
                    Some(meta.id),
                    Some(serde_json::json!({ "result": result_meta })),
                );
            }
            Err(err) => self.fail(format!(
                "failed to persist {} artifact: {err}",
                ext.to_ascii_uppercase()
            )),
        }
    }

    #[cfg(feature = "video")]
    pub(crate) async fn complete_with_mp4_file(
        &self,
        path: &std::path::Path,
        result_meta: serde_json::Value,
    ) {
        match tokio::fs::read(path).await {
            Ok(bytes) => {
                self.complete_with_bytes("video/mp4", "mp4", &bytes, result_meta)
                    .await
            }
            Err(err) => self.fail(format!("failed reading output MP4: {err}")),
        }
    }

    #[cfg(feature = "video")]
    pub(crate) async fn finish_mp4_job<T, E: std::fmt::Display>(
        &self,
        out_mp4: &std::path::Path,
        worker_label: &str,
        run_res: Result<Result<T, E>, tokio::task::JoinError>,
        build_meta: impl FnOnce(T) -> serde_json::Value,
    ) {
        if self.cancel_token.is_cancelled() {
            return;
        }
        match run_res {
            Ok(Ok(stats)) => {
                self.complete_with_mp4_file(out_mp4, build_meta(stats))
                    .await
            }
            Ok(Err(err)) => self.fail(err.to_string()),
            Err(join_err) => self.fail(format!("{worker_label} panicked: {join_err}")),
        }
    }

    #[cfg(feature = "music")]
    pub(crate) async fn finish_music_job<T, E: std::fmt::Display>(
        &self,
        worker_label: &str,
        run_res: Result<Result<T, E>, tokio::task::JoinError>,
        is_cancelled: impl FnOnce(&E) -> bool,
        into_wav_and_meta: impl FnOnce(T) -> (Vec<u8>, serde_json::Value),
    ) {
        match run_res {
            Ok(Ok(out)) => {
                let (wav_bytes, meta) = into_wav_and_meta(out);
                self.complete_with_bytes("audio/wav", "wav", &wav_bytes, meta)
                    .await;
            }
            Ok(Err(err)) if is_cancelled(&err) => self.cancel(),
            Ok(Err(err)) => self.fail(err.to_string()),
            Err(join_err) => self.fail(format!("{worker_label} panicked: {join_err}")),
        }
    }

    #[cfg(feature = "video")]
    pub(crate) fn create_tempdir(&self, prefix: &str) -> Option<tempfile::TempDir> {
        match tempfile::Builder::new().prefix(prefix).tempdir() {
            Ok(d) => Some(d),
            Err(err) => {
                self.fail(format!("tempdir creation failed: {err}"));
                None
            }
        }
    }
}

#[cfg(any(feature = "music", feature = "video"))]
pub(crate) fn spawn_media_job<F, Fut>(
    state: tensa_server::TensaServerState,
    headers: &axum::http::HeaderMap,
    capability: tensa_runtime::ModelCapability,
    model_id: String,
    title: String,
    loading_meta: serde_json::Value,
    run: F,
) -> Response
where
    F: FnOnce(MediaJobCtx, tensa_runtime::ModelLease) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let keep_alive = tensa_server::routes::parse_keep_alive_header(headers);
    let (record, cancel_token) = state.jobs.create(capability, &model_id);
    let ctx = MediaJobCtx {
        state: state.clone(),
        job_id: record.id.clone(),
        model_id,
        capability,
        title,
        cancel_token,
    };
    let work_guard = state.work_tracker().track();

    tokio::spawn(async move {
        let _work_guard = work_guard;
        if ctx.is_aborted() {
            return;
        }
        let _ = ctx.state.jobs.update_progress_with_meta(
            &ctx.job_id,
            tensa_runtime::JobState::LoadingModel,
            0.02,
            format!("loading {}", ctx.model_id),
            Some(loading_meta),
        );
        let opts = tensa_runtime::AcquireOptions {
            keep_alive,
            ..tensa_runtime::AcquireOptions::default()
        };
        let lease = match ctx.state.models.acquire(&ctx.model_id, opts).await {
            Ok(l) => l,
            Err(err) => {
                ctx.fail(err.to_string());
                return;
            }
        };
        if !ctx.is_aborted() {
            run(ctx, lease).await;
        }
    });

    (StatusCode::ACCEPTED, axum::Json(record)).into_response()
}

#[cfg(feature = "video")]
pub(crate) fn is_model_family(
    state: &tensa_server::TensaServerState,
    model_id: &str,
    family: &str,
    prefix: &str,
) -> bool {
    state
        .models
        .list_models()
        .iter()
        .any(|m| m.descriptor.id == model_id && m.descriptor.family == family)
        || model_id.to_ascii_lowercase().starts_with(prefix)
}

#[cfg(feature = "video")]
pub(crate) fn bridge_shutdown_to_cancel(
    shutdown: tensa_server::ShutdownSignal,
    cancel_flag: Arc<AtomicBool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        shutdown.wait().await;
        cancel_flag.store(true, Ordering::Relaxed);
    })
}
