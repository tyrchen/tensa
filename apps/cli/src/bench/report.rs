//! Benchmark report types, SSE line parser, percentile aggregation, and baseline delta formatting.
#![forbid(unsafe_code)]

use std::{collections::HashMap, fmt::Write as _, path::Path};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Single completed HTTP/SSE request measurement.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RequestSample {
    pub(crate) ttft_ms: f64,
    pub(crate) total_ms: f64,
    pub(crate) prompt_tokens: usize,
    pub(crate) completion_tokens: usize,
    pub(crate) decode_tok_s: f64,
    pub(crate) per_req_tok_s: f64,
    pub(crate) usage_reported: bool,
    pub(crate) saw_done: bool,
}

/// Aggregated metrics for one benchmark case (e.g. `same_b16`, `distinct_b32`, `long_warm`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CaseSummary {
    pub(crate) name: String,
    pub(crate) batch_size: usize,
    pub(crate) succeeded: usize,
    pub(crate) failed: usize,
    pub(crate) usage_parity_ok: bool,
    pub(crate) wall_elapsed_s: f64,
    pub(crate) ttft_p50_ms: f64,
    pub(crate) ttft_p95_ms: f64,
    pub(crate) ttft_mean_ms: f64,
    pub(crate) decode_tok_s: f64,
    pub(crate) per_req_tok_s: f64,
    pub(crate) agg_tok_s: f64,
    pub(crate) prompt_tokens_mean: f64,
    pub(crate) completion_tokens_mean: f64,
}

/// Offline `ContinuousBatchEngine` benchmark metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BatchBenchMetrics {
    pub(crate) model: String,
    pub(crate) device: String,
    pub(crate) dtype: String,
    pub(crate) kv_dtype: String,
    pub(crate) num_prompts: usize,
    pub(crate) max_tokens: usize,
    pub(crate) max_num_seqs: usize,
    pub(crate) kv_blocks_total: usize,
    pub(crate) total_prompt_tokens: u64,
    pub(crate) total_completion_tokens: u64,
    pub(crate) elapsed_s: f64,
    pub(crate) agg_tok_s: f64,
    pub(crate) req_per_sec: f64,
    pub(crate) prefix_hit_rate: f64,
}

/// Top-level JSON report persisted by `--json-out` and consumed by `--baseline`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BenchReport {
    pub(crate) kind: String,
    pub(crate) model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) url: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) cases: Vec<CaseSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) batch: Option<BatchBenchMetrics>,
}

/// Incremental SSE byte-stream accumulator extracting first-token timestamp, token counts,
/// OpenAI `usage`, and `[DONE]` marker across arbitrary TCP chunk boundaries.
#[derive(Debug, Default)]
pub(crate) struct SseStreamAccumulator {
    pending: String,
    pub(crate) first_token_ms: Option<f64>,
    pub(crate) content_chunks: usize,
    pub(crate) prompt_tokens: Option<usize>,
    pub(crate) completion_tokens: Option<usize>,
    pub(crate) saw_done: bool,
}

impl SseStreamAccumulator {
    /// Feeds raw UTF-8 chunk bytes received at `elapsed_ms` since request launch.
    pub(crate) fn push_bytes(&mut self, bytes: &[u8], elapsed_ms: f64) {
        self.pending.push_str(&String::from_utf8_lossy(bytes));
        while let Some(pos) = self.pending.find('\n') {
            let line = self.pending[..pos].trim_end_matches('\r').to_owned();
            self.pending.drain(..=pos);
            self.process_line(&line, elapsed_ms);
        }
    }

    /// Processes any remaining unterminated trailing line on EOF.
    pub(crate) fn finish(&mut self, elapsed_ms: f64) {
        if !self.pending.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            let line = tail.trim_end_matches('\r');
            self.process_line(line, elapsed_ms);
        }
    }

    fn process_line(&mut self, line: &str, elapsed_ms: f64) {
        let Some(payload) = line.strip_prefix("data:") else {
            return;
        };
        let payload = payload.trim();
        if payload.is_empty() {
            return;
        }
        if payload == "[DONE]" {
            self.saw_done = true;
            return;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(payload) else {
            return;
        };
        if let Some(delta) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(|c| c.get("delta"))
        {
            let has_text = delta
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
                || delta
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty());
            if has_text {
                if self.first_token_ms.is_none() {
                    self.first_token_ms = Some(elapsed_ms);
                }
                self.content_chunks += 1;
            }
        }
        if let Some(usage) = chunk.get("usage").filter(|u| u.is_object()) {
            if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                self.prompt_tokens = usize::try_from(pt).ok();
            }
            if let Some(ct) = usage.get("completion_tokens").and_then(Value::as_u64) {
                self.completion_tokens = usize::try_from(ct).ok();
            }
        }
    }

    /// Finalizes a [`RequestSample`] given total wall duration in milliseconds.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn into_sample(self, total_ms: f64) -> RequestSample {
        let usage_reported = self.completion_tokens.is_some();
        let completion_tokens = self.completion_tokens.unwrap_or(self.content_chunks);
        let prompt_tokens = self.prompt_tokens.unwrap_or(0);
        let ttft_ms = self.first_token_ms.unwrap_or(total_ms);
        let decode_s = ((total_ms - ttft_ms).max(0.0)) / 1000.0;
        let decode_tok_s = if completion_tokens > 1 && decode_s > 1e-6 {
            (completion_tokens - 1) as f64 / decode_s
        } else if completion_tokens == 1 && total_ms > 1e-3 {
            1000.0 / total_ms
        } else {
            0.0
        };
        let total_s = (total_ms / 1000.0).max(1e-6);
        let per_req_tok_s = completion_tokens as f64 / total_s;
        RequestSample {
            ttft_ms,
            total_ms,
            prompt_tokens,
            completion_tokens,
            decode_tok_s,
            per_req_tok_s,
            usage_reported,
            saw_done: self.saw_done,
        }
    }
}

/// Computes an interpolated percentile in `[0.0, 1.0]` over a pre-sorted non-empty slice.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub(crate) fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Aggregates a batch of completed [`RequestSample`]s into a [`CaseSummary`].
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub(crate) fn aggregate_case_samples(
    name: &str,
    batch_size: usize,
    wall_elapsed_s: f64,
    samples: &[RequestSample],
    failed: usize,
) -> CaseSummary {
    if samples.is_empty() {
        return CaseSummary {
            name: name.to_owned(),
            batch_size,
            succeeded: 0,
            failed,
            usage_parity_ok: false,
            wall_elapsed_s,
            ttft_p50_ms: 0.0,
            ttft_p95_ms: 0.0,
            ttft_mean_ms: 0.0,
            decode_tok_s: 0.0,
            per_req_tok_s: 0.0,
            agg_tok_s: 0.0,
            prompt_tokens_mean: 0.0,
            completion_tokens_mean: 0.0,
        };
    }

    let n = samples.len() as f64;
    let mut ttfts: Vec<f64> = samples.iter().map(|s| s.ttft_ms).collect();
    ttfts.sort_by(f64::total_cmp);

    let ttft_mean_ms = ttfts.iter().sum::<f64>() / n;
    let decode_tok_s = samples.iter().map(|s| s.decode_tok_s).sum::<f64>() / n;
    let per_req_tok_s = samples.iter().map(|s| s.per_req_tok_s).sum::<f64>() / n;
    let total_comp: usize = samples.iter().map(|s| s.completion_tokens).sum();
    let total_prompt: usize = samples.iter().map(|s| s.prompt_tokens).sum();
    let agg_tok_s = total_comp as f64 / wall_elapsed_s.max(1e-6);
    let usage_parity_ok = failed == 0
        && samples
            .iter()
            .all(|s| s.usage_reported && s.completion_tokens > 0 && s.saw_done);

    CaseSummary {
        name: name.to_owned(),
        batch_size,
        succeeded: samples.len(),
        failed,
        usage_parity_ok,
        wall_elapsed_s,
        ttft_p50_ms: percentile(&ttfts, 0.50),
        ttft_p95_ms: percentile(&ttfts, 0.95),
        ttft_mean_ms,
        decode_tok_s,
        per_req_tok_s,
        agg_tok_s,
        prompt_tokens_mean: total_prompt as f64 / n,
        completion_tokens_mean: total_comp as f64 / n,
    }
}

/// Formats relative delta percentage (`+X.X%` means improvement when `lower_is_better` is honored).
#[must_use]
pub(crate) fn format_delta_pct(curr: f64, base: f64, lower_is_better: bool) -> String {
    if !curr.is_finite() || !base.is_finite() || base.abs() < 1e-9 {
        return "-".to_owned();
    }
    let pct = if lower_is_better {
        (base - curr) / base * 100.0
    } else {
        (curr - base) / base * 100.0
    };
    format!("{pct:+.1}%")
}

/// Renders a human-readable ASCII summary table for `tensa bench serve` (with optional baseline
/// deltas).
#[must_use]
pub(crate) fn render_serve_table(cases: &[CaseSummary], baseline: Option<&BenchReport>) -> String {
    let base_map: HashMap<&str, &CaseSummary> = baseline
        .map(|b| b.cases.iter().map(|c| (c.name.as_str(), c)).collect())
        .unwrap_or_default();
    let has_base = !base_map.is_empty();

    let mut out = String::new();
    if has_base {
        let _ = writeln!(
            out,
            "{:<14} {:>3} {:>6} {:>9} {:>9} {:>10} {:>10} {:>10} {:>8} {:>8} {:>8} {:>6}",
            "CASE",
            "B",
            "PTOK",
            "TTFT p50",
            "TTFT p95",
            "DEC tok/s",
            "REQ tok/s",
            "AGG tok/s",
            "dTTFT",
            "dDEC",
            "dAGG",
            "USAGE"
        );
    } else {
        let _ = writeln!(
            out,
            "{:<14} {:>3} {:>6} {:>9} {:>9} {:>10} {:>10} {:>10} {:>6}",
            "CASE",
            "B",
            "PTOK",
            "TTFT p50",
            "TTFT p95",
            "DEC tok/s",
            "REQ tok/s",
            "AGG tok/s",
            "USAGE"
        );
    }

    for c in cases {
        let usage = if c.failed > 0 {
            format!("ERR({})", c.failed)
        } else if c.usage_parity_ok {
            "ok".to_owned()
        } else {
            "warn".to_owned()
        };
        if has_base {
            let (d_ttft, d_dec, d_agg) = base_map.get(c.name.as_str()).map_or_else(
                || ("-".to_owned(), "-".to_owned(), "-".to_owned()),
                |b| {
                    (
                        format_delta_pct(c.ttft_p50_ms, b.ttft_p50_ms, true),
                        format_delta_pct(c.decode_tok_s, b.decode_tok_s, false),
                        format_delta_pct(c.agg_tok_s, b.agg_tok_s, false),
                    )
                },
            );
            let _ = writeln!(
                out,
                "{:<14} {:>3} {:>6.0} {:>7.1}ms {:>7.1}ms {:>10.1} {:>10.1} {:>10.1} {:>8} {:>8} \
                 {:>8} {:>6}",
                c.name,
                c.batch_size,
                c.prompt_tokens_mean,
                c.ttft_p50_ms,
                c.ttft_p95_ms,
                c.decode_tok_s,
                c.per_req_tok_s,
                c.agg_tok_s,
                d_ttft,
                d_dec,
                d_agg,
                usage
            );
        } else {
            let _ = writeln!(
                out,
                "{:<14} {:>3} {:>6.0} {:>7.1}ms {:>7.1}ms {:>10.1} {:>10.1} {:>10.1} {:>6}",
                c.name,
                c.batch_size,
                c.prompt_tokens_mean,
                c.ttft_p50_ms,
                c.ttft_p95_ms,
                c.decode_tok_s,
                c.per_req_tok_s,
                c.agg_tok_s,
                usage
            );
        }
    }
    out
}

/// Renders a human-readable summary for `tensa bench batch` (with optional baseline delta).
#[must_use]
pub(crate) fn render_batch_summary(
    m: &BatchBenchMetrics,
    baseline: Option<&BenchReport>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "tensa bench batch summary");
    let _ = writeln!(out, "  model            : {}", m.model);
    let _ = writeln!(
        out,
        "  device / dtype   : {} / weights={} / kv={}",
        m.device, m.dtype, m.kv_dtype
    );
    let _ = writeln!(
        out,
        "  workload         : {} prompts x max {} tokens (max_num_seqs={}, kv_blocks={})",
        m.num_prompts, m.max_tokens, m.max_num_seqs, m.kv_blocks_total
    );
    let _ = writeln!(
        out,
        "  tokens           : prompt={} completion={}",
        m.total_prompt_tokens, m.total_completion_tokens
    );
    let _ = writeln!(out, "  elapsed          : {:.2} s", m.elapsed_s);
    if let Some(base) = baseline.and_then(|b| b.batch.as_ref()) {
        let _ = writeln!(
            out,
            "  throughput       : {:.1} tok/s ({}) | {:.2} req/s ({})",
            m.agg_tok_s,
            format_delta_pct(m.agg_tok_s, base.agg_tok_s, false),
            m.req_per_sec,
            format_delta_pct(m.req_per_sec, base.req_per_sec, false),
        );
    } else {
        let _ = writeln!(
            out,
            "  throughput       : {:.1} tok/s | {:.2} req/s",
            m.agg_tok_s, m.req_per_sec
        );
    }
    let _ = writeln!(
        out,
        "  prefix hit rate  : {:.1}%",
        m.prefix_hit_rate * 100.0
    );
    out
}

/// Reads an optional baseline [`BenchReport`] JSON file.
pub(crate) async fn load_baseline(path: Option<&Path>) -> Result<Option<BenchReport>> {
    let Some(p) = path else {
        return Ok(None);
    };
    let raw = tokio::fs::read_to_string(p)
        .await
        .with_context(|| format!("failed to read baseline JSON `{}`", p.display()))?;
    let report: BenchReport = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse baseline JSON `{}`", p.display()))?;
    Ok(Some(report))
}

/// Writes a [`BenchReport`] JSON file to `path` (creating parent directories if needed).
pub(crate) async fn write_report_json(path: &Path, report: &BenchReport) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        tokio::fs::create_dir_all(parent).await?;
    }
    let json = serde_json::to_string_pretty(report)?;
    tokio::fs::write(path, json)
        .await
        .with_context(|| format!("failed to write benchmark JSON `{}`", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_accumulate_sse_chunks_across_split_boundaries_and_compute_metrics() {
        let mut acc = SseStreamAccumulator::default();
        // Split a single SSE event across two TCP chunks!
        acc.push_bytes(
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"choi",
            10.0,
        );
        assert!(acc.first_token_ms.is_none());
        acc.push_bytes(b"ces\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n", 22.5);
        assert_eq!(acc.first_token_ms, Some(22.5));
        acc.push_bytes(
            b"data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n\
              data: {\"choices\":[],\"usage\":{\"prompt_tokens\":48,\"completion_tokens\":11}}\n\n\
              data: [DONE]\n\n",
            122.5,
        );
        acc.finish(122.5);

        let sample = acc.into_sample(122.5);
        assert_eq!(sample.ttft_ms, 22.5);
        assert_eq!(sample.prompt_tokens, 48);
        assert_eq!(sample.completion_tokens, 11);
        assert!(sample.usage_reported);
        assert!(sample.saw_done);
        // 10 decode tokens over 100 ms = 100.0 tok/s
        assert!((sample.decode_tok_s - 100.0).abs() < 1e-6);
    }

    #[test]
    fn test_should_aggregate_case_percentiles_and_render_baseline_deltas() {
        let s1 = RequestSample {
            ttft_ms: 20.0,
            total_ms: 520.0,
            prompt_tokens: 40,
            completion_tokens: 101,
            decode_tok_s: 200.0,
            per_req_tok_s: 194.2,
            usage_reported: true,
            saw_done: true,
        };
        let s2 = RequestSample {
            ttft_ms: 30.0,
            total_ms: 530.0,
            prompt_tokens: 40,
            completion_tokens: 101,
            decode_tok_s: 200.0,
            per_req_tok_s: 190.6,
            usage_reported: true,
            saw_done: true,
        };
        let curr = aggregate_case_samples("distinct_b4", 4, 0.5, &[s1, s2], 0);
        assert_eq!(curr.succeeded, 2);
        assert!(curr.usage_parity_ok);
        assert!((curr.ttft_p50_ms - 25.0).abs() < 1e-6);
        assert!((curr.agg_tok_s - 404.0).abs() < 1e-6);

        let mut base_case = curr.clone();
        base_case.ttft_p50_ms = 50.0; // curr is 50% faster (lower TTFT -> +50.0%)
        base_case.decode_tok_s = 160.0; // curr is +25.0% faster
        base_case.agg_tok_s = 320.0; // curr is +26.25% faster
        let baseline = BenchReport {
            kind: "serve".to_owned(),
            model: "test".to_owned(),
            url: None,
            cases: vec![base_case],
            batch: None,
        };
        let table = render_serve_table(&[curr], Some(&baseline));
        assert!(table.contains("distinct_b4"));
        assert!(table.contains("+50.0%"));
        assert!(table.contains("+25.0%"));
        assert!(table.contains("+26.2%") || table.contains("+26.3%"));
    }
}
