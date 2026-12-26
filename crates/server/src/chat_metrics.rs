//! Prometheus samples are composed before formatting. Only counters and
//! disjoint resource counts have a meaningful family sum.

use std::{
    collections::BTreeMap,
    fmt::Write,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
};

use crate::{
    chat_catalog::{ChatCatalog, ChatEntry},
    host::ChatMetrics,
};

/// Atomic chat telemetry counters retained independently of model leases and routers.
#[derive(Debug, Default)]
pub struct ChatCounters {
    requests_total: AtomicU64,
    requests_failed: AtomicU64,
    requests_cancelled: AtomicU64,
    in_flight_requests: AtomicUsize,
    prompt_tokens_total: AtomicU64,
    cached_prefix_tokens_total: AtomicU64,
    prefix_cache_hits_total: AtomicU64,
    generated_tokens_total: AtomicU64,
    ttft_micros_total: AtomicU64,
    decode_micros_total: AtomicU64,
}

impl ChatCounters {
    /// Increments the active in-flight HTTP inference request count.
    pub fn inc_in_flight(&self) {
        self.in_flight_requests.fetch_add(1, Ordering::Relaxed);
    }

    /// Decrements the active in-flight HTTP inference request count.
    pub fn dec_in_flight(&self) {
        self.in_flight_requests.fetch_sub(1, Ordering::Relaxed);
    }

    /// Records a failed inference request.
    pub fn record_failure(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_failed.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a cancelled inference request.
    pub fn record_cancelled(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_cancelled.fetch_add(1, Ordering::Relaxed);
    }

    /// Records completed or cancelled generation token and latency counters.
    pub fn record_generation(
        &self,
        prompt: usize,
        cached: usize,
        generated: usize,
        ttft_secs: f64,
        decode_secs: f64,
        cancelled: bool,
    ) {
        if cancelled {
            self.record_cancelled();
        } else {
            self.requests_total.fetch_add(1, Ordering::Relaxed);
        }
        self.prompt_tokens_total
            .fetch_add(prompt as u64, Ordering::Relaxed);
        self.cached_prefix_tokens_total
            .fetch_add(cached as u64, Ordering::Relaxed);
        if cached > 0 {
            self.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
        }
        self.generated_tokens_total
            .fetch_add(generated as u64, Ordering::Relaxed);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let micros = |seconds: f64| (seconds * 1e6).max(0.0) as u64;
        self.ttft_micros_total
            .fetch_add(micros(ttft_secs), Ordering::Relaxed);
        self.decode_micros_total
            .fetch_add(micros(decode_secs), Ordering::Relaxed);
    }

    /// Captures a point-in-time [`ChatMetrics`] snapshot.
    #[must_use]
    pub fn snapshot(&self) -> ChatMetrics {
        let load = |value: &AtomicU64| value.load(Ordering::Relaxed);
        let generated = load(&self.generated_tokens_total);
        let decode = load(&self.decode_micros_total);
        ChatMetrics {
            requests_total: load(&self.requests_total),
            requests_failed_total: load(&self.requests_failed),
            requests_cancelled_total: load(&self.requests_cancelled),
            in_flight_requests: self.in_flight_requests.load(Ordering::Relaxed),
            prompt_tokens_total: load(&self.prompt_tokens_total),
            cached_prefix_tokens_total: load(&self.cached_prefix_tokens_total),
            prefix_cache_hits_total: load(&self.prefix_cache_hits_total),
            generated_tokens_total: generated,
            ttft_micros_total: load(&self.ttft_micros_total),
            decode_micros_total: decode,
            decode_tokens_per_second: if decode == 0 {
                0.0
            } else {
                generated as f64 / (decode as f64 / 1e6)
            },
        }
    }

    /// Converts the current counters into Prometheus [`Samples`].
    #[must_use]
    pub fn samples(&self) -> Samples {
        use Sample::*;
        let chat = self.snapshot();
        vec![
            ("requests_total", Counter(chat.requests_total)),
            ("requests_failed_total", Counter(chat.requests_failed_total)),
            (
                "requests_cancelled_total",
                Counter(chat.requests_cancelled_total),
            ),
            ("in_flight_requests", Gauge(chat.in_flight_requests as u64)),
            ("prompt_tokens_total", Counter(chat.prompt_tokens_total)),
            (
                "cached_prefix_tokens_total",
                Counter(chat.cached_prefix_tokens_total),
            ),
            (
                "prefix_cache_hits_total",
                Counter(chat.prefix_cache_hits_total),
            ),
            (
                "tokens_generated_total",
                Counter(chat.generated_tokens_total),
            ),
            ("ttft_seconds_total", Micros(chat.ttft_micros_total)),
            ("decode_seconds_total", Micros(chat.decode_micros_total)),
            (
                "decode_tok_per_sec",
                Observation(format!("{:.2}", chat.decode_tokens_per_second)),
            ),
        ]
    }
}

/// Single typed Prometheus metric sample used for family-level composition.
#[derive(Debug, Clone)]
pub enum Sample {
    /// Monotonically increasing integer counter (summed across checkpoints).
    Counter(u64),
    /// Cumulative duration in microseconds, formatted as fractional seconds (summed across
    /// checkpoints).
    Micros(u64),
    /// Disjoint resource gauge (summed across checkpoints).
    Gauge(u64),
    /// Non-additive per-checkpoint observation (e.g. throughput or ratio).
    Observation(String),
    /// Process-wide counter emitted once without per-checkpoint labels.
    ProcessCounter(u64),
}

impl Sample {
    fn kind(&self) -> &'static str {
        match self {
            Self::Observation(_) | Self::Gauge(_) => "gauge",
            _ => "counter",
        }
    }

    fn value(&self) -> String {
        match self {
            Self::Observation(value) => value.clone(),
            Self::Micros(n) => seconds(u128::from(*n)),
            Self::Gauge(n) | Self::Counter(n) | Self::ProcessCounter(n) => n.to_string(),
        }
    }
}

fn seconds(us: u128) -> String {
    format!("{}.{:06}", us / 1_000_000, us % 1_000_000)
}

/// Ordered list of `(metric_suffix, Sample)` entries for one checkpoint.
pub type Samples = Vec<(&'static str, Sample)>;

/// Formats a single checkpoint's Prometheus samples with `family` prefix.
#[must_use]
pub fn single(family: &str, samples: Samples) -> String {
    let mut out = String::new();
    for (key, sample) in samples {
        let _ = writeln!(out, "# TYPE {family}_{key} {}", sample.kind());
        let _ = writeln!(out, "{family}_{key} {}", sample.value());
    }
    out
}

fn escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

pub(crate) fn multiple(catalog: &ChatCatalog) -> String {
    render(catalog.entries.iter().filter_map(|(id, entry)| {
        let (family, samples) = match entry {
            #[cfg(feature = "qwen4")]
            ChatEntry::Qwen4(qwen) => ("qwen4", qwen.metrics.samples()),
            #[cfg(feature = "gemma4")]
            ChatEntry::Gemma4(gemma) => ("gemma4", gemma.metrics.samples()),
            #[cfg(feature = "train")]
            ChatEntry::CausalLm(_) => return None,
            ChatEntry::Custom(backend) => (backend.family(), backend.prometheus_samples()?),
        };
        Some((id.as_str(), family, samples))
    }))
}

/// Renders multi-checkpoint Prometheus samples with `model` / `family` labels and additive totals.
pub fn render<'a>(checkpoints: impl Iterator<Item = (&'a str, &'static str, Samples)>) -> String {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for (id, family, samples) in checkpoints {
        let labels = format!("model=\"{}\",family=\"{}\"", escape(id), escape(family));
        for (key, sample) in samples {
            groups
                .entry((family, key))
                .or_default()
                .push((labels.clone(), sample));
        }
    }
    let mut out = String::new();
    for ((family, key), samples) in groups {
        let Some((_, first)) = samples.first() else {
            continue;
        };
        let kind = first.kind();
        let _ = writeln!(out, "# TYPE {family}_{key} {kind}");
        if let Sample::ProcessCounter(value) = first {
            // Process-wide counters are emitted once even with several checkpoints.
            let _ = writeln!(out, "{family}_{key} {value}");
            continue;
        }
        let mut sum = None;
        for (labels, sample) in &samples {
            let _ = writeln!(out, "{family}_{key}{{{labels}}} {}", sample.value());
            if let Sample::Counter(n) | Sample::Micros(n) | Sample::Gauge(n) = sample {
                *sum.get_or_insert(0_u128) += u128::from(*n);
            }
        }
        // Separate names keep a sum() over checkpoint series from double counting.
        if let Some(sum) = sum {
            let total = if matches!(first, Sample::Micros(_)) {
                seconds(sum)
            } else {
                sum.to_string()
            };
            let _ = writeln!(out, "# TYPE tensa_{family}_{key} {kind}");
            let _ = writeln!(out, "tensa_{family}_{key} {total}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{Sample, render};

    #[test]
    fn sums_only_additive_samples_and_escapes_label_values() {
        let samples = [("a", 1), ("b", 2)].into_iter().map(|(id, value)| {
            (
                id,
                "fixture",
                vec![
                    ("requests_total", Sample::Counter(value)),
                    ("in_flight_requests", Sample::Gauge(value)),
                    ("decode_seconds_total", Sample::Micros(value)),
                    ("active_gpu_bytes", Sample::Observation(value.to_string())),
                ],
            )
        });
        let text = render(samples);
        assert!(text.contains("tensa_fixture_requests_total 3\n"));
        assert!(text.contains("tensa_fixture_in_flight_requests 3\n"));
        assert!(text.contains("tensa_fixture_decode_seconds_total 0.000003\n"));
        assert!(!text.contains("tensa_fixture_active_gpu_bytes"));
        assert_eq!(text.matches("fixture_active_gpu_bytes{").count(), 2);
        assert_eq!(super::escape("a\nb"), "a\\nb");
    }
}
