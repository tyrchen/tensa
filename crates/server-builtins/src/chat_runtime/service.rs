//! Shared service-shell primitives (`FamilyMetrics`, macros for `LoadedModel` /
//! `ChatEngineBackend` / family metrics, and typed `ModelManager` acquisition).
#![forbid(unsafe_code)]

use std::{fmt, marker::PhantomData, ops::Deref, time::Duration};

use tensa_runtime::{AcquireOptions, LoadedModel, ModelLease, ModelManager};

use super::{ChatApiError, ChatMetricsCounters};

/// Marker trait identifying a chat model family's Prometheus metric prefix.
pub trait MetricsFamily: fmt::Debug + Default + Send + Sync + 'static {
    /// Prometheus metric family prefix (e.g. `"gemma4"`, `"nemotron"`, `"mla_lm"`).
    const PROMETHEUS_PREFIX: &'static str;
}

/// Family-typed lock-free Prometheus telemetry registry wrapping [`ChatMetricsCounters`].
#[derive(Debug, Default)]
pub struct FamilyMetrics<F> {
    inner: ChatMetricsCounters,
    _marker: PhantomData<fn() -> F>,
}

impl<F> Deref for FamilyMetrics<F> {
    type Target = ChatMetricsCounters;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<F: MetricsFamily> FamilyMetrics<F> {
    /// Creates a zeroed metrics registry for family `F`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: ChatMetricsCounters::new(),
            _marker: PhantomData,
        }
    }

    /// Renders all metrics in Prometheus exposition text format (`0.0.4`).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        self.inner.render_prometheus(F::PROMETHEUS_PREFIX)
    }
}

/// Acquires a [`ModelLease`] from `models`, downcasts to `T`, and extracts a handle bundle.
///
/// # Errors
///
/// Returns [`ChatApiError`] when model acquisition fails, downcast mismatches, or `extract` fails.
pub async fn acquire_loaded_with<T, R>(
    models: &ModelManager,
    model_id: &str,
    keep_alive: Option<Duration>,
    type_mismatch_msg: impl FnOnce() -> String,
    extract: impl FnOnce(&T) -> Result<R, ChatApiError>,
) -> Result<(ModelLease, R), ChatApiError>
where
    T: LoadedModel + 'static,
{
    let lease = models
        .acquire(
            model_id,
            AcquireOptions {
                keep_alive,
                pin: false,
            },
        )
        .await
        .map_err(ChatApiError::from_runtime_error)?;
    let loaded = lease
        .downcast_ref::<T>()
        .ok_or_else(|| ChatApiError::internal(type_mismatch_msg()))?;
    let extracted = extract(loaded)?;
    Ok((lease, extracted))
}

/// Declares a family marker struct, [`MetricsFamily`] impl, and `pub type` metrics alias.
#[macro_export]
#[doc(hidden)]
macro_rules! define_family_metrics {
    ($family:ident, $metrics:ident, $prefix:literal) => {
        /// Marker type for family-scoped Prometheus telemetry.
        #[derive(Debug, Default)]
        pub struct $family;
        impl $crate::chat_runtime::service::MetricsFamily for $family {
            const PROMETHEUS_PREFIX: &'static str = $prefix;
        }
        /// Lock-free Prometheus telemetry registry.
        pub type $metrics = $crate::chat_runtime::service::FamilyMetrics<$family>;
    };
}

/// Implements [`tensa_runtime::LoadedModel`] for a loaded chat model struct storing
/// `capabilities`, `memory_bytes`, and `runtime_metadata`.
#[macro_export]
#[doc(hidden)]
macro_rules! impl_loaded_chat_model {
    ($ty:ty) => {
        impl tensa_runtime::LoadedModel for $ty {
            fn capabilities(&self) -> &[tensa_runtime::ModelCapability] {
                &self.capabilities
            }
            fn memory_bytes(&self) -> u64 {
                self.memory_bytes
            }
            fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
                self.runtime_metadata.clone()
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
    };
}

/// Implements [`crate::chat_runtime::ChatEngineBackend`] for an `AppState` struct.
#[macro_export]
#[doc(hidden)]
macro_rules! impl_chat_engine_backend {
    ($ty:ty, $family:literal, |$s:ident| $default_id:expr) => {
        impl $crate::chat_runtime::ChatEngineBackend for $ty {
            fn family(&self) -> &'static str {
                $family
            }
            fn default_model_id(&self) -> &str {
                let $s = self;
                $default_id
            }
            fn matches_model(&self, requested: &str) -> bool {
                Self::matches_model(self, requested)
            }
            fn metrics(&self) -> &$crate::chat_runtime::ChatMetricsCounters {
                &self.metrics
            }
            fn shutdown_signal(&self) -> &tensa_server::ShutdownSignal {
                &self.shutdown
            }
        }
    };
}
