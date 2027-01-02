//! Concurrent barrier-synchronized OpenAI HTTP/SSE benchmark driver (`tensa bench serve`).
#![forbid(unsafe_code)]

use std::{
    io::{self, Write as _},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::sync::Barrier;

use super::{
    BenchMode, BenchServeArgs, parse_batches_csv,
    report::{
        BenchReport, CaseSummary, RequestSample, SseStreamAccumulator, aggregate_case_samples,
        load_baseline, render_serve_table, write_report_json,
    },
};

/// Minimal valid 1x1 RGB PNG (base64) for deterministic VLM streaming benchmarks.
const TINY_PNG_DATA_URL: &str = "data:image/png;base64,\
iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

const SAME_PROMPT_TEXT: &str = "Explain how block-paged KV caches, radix prefix caching, and \
                                continuous batching work together to maximize single-GPU LLM \
                                serving throughput. Keep your explanation crisp, concrete, and \
                                structured with numbered points.";

const DISTINCT_TOPICS: &[&str] = &[
    "write a concise technical overview of lock-free ring buffers in systems programming",
    "explain how FlashAttention-2 tiles Q, K, and V in on-chip SRAM to cut HBM traffic",
    "describe the tradeoffs between BF16 and FP8 E4M3 quantization for KV caches",
    "compare work-stealing async executors against actor message passing in Rust",
    "explain how RoPE rotary position embeddings encode relative token distances",
    "summarize how grouped-query attention reduces memory bandwidth during decode",
    "describe how CUDA Graphs eliminate per-kernel host launch overhead on NVIDIA GPUs",
    "explain how speculative decoding verifies draft tokens in a single target forward pass",
    "describe how B-tree and LSM-tree storage engines differ on write amplification",
    "explain the mechanics of online numerically stable softmax across KV splits",
    "summarize how zero-copy mmap weight loading speeds up local model cold starts",
    "describe how token-level continuous batching prevents head-of-line blocking",
    "explain how SwiGLU feed-forward blocks differ from standard GELU MLPs",
    "describe how RMSNorm improves stability and bandwidth over standard LayerNorm",
    "explain how copy-on-write radix trees share system prompts across concurrent chats",
    "summarize the roofline model for distinguishing compute-bound and bandwidth-bound ops",
];

fn build_distinct_prompt(idx: usize) -> String {
    let topic = DISTINCT_TOPICS[idx % DISTINCT_TOPICS.len()];
    format!(
        "[Request #{idx:03} | Seed {seed}] In a clear, self-contained technical response, \
         {topic}. Include concrete performance numbers or complexity bounds where applicable.",
        seed = idx.wrapping_mul(37).wrapping_add(11)
    )
}

fn build_long_context_prefix() -> String {
    // Deterministic ~6.5K-token technical document (~26 KB of realistic prose) exercising chunked
    // prefill (> 4096 tokens) and RadixPrefixCache reuse across `long_cold` -> `long_warm`.
    let mut doc = String::with_capacity(28_000);
    doc.push_str("Technical Architecture Compendium for GPU Inference Systems:\n\n");
    for section in 0..95_usize {
        let topic = DISTINCT_TOPICS[section % DISTINCT_TOPICS.len()];
        doc.push_str(&format!(
            "Section {section:03}: In high-throughput single-GPU inference engines, engineers \
             regularly {topic}. When scaling context windows beyond 4096 tokens, chunked prefill \
             partitions long prompts into fixed token budgets while block-paged KV pools map \
             logical 16-token blocks onto physical device memory pages. FP8 E4M3 quantization \
             with per-token-head FP32 absmax scales halves HBM traffic during autoregressive \
             decoding, and Split-KV FlashDecoding partitions long sequences across streaming \
             multiprocessors to maintain high occupancy even at batch size one. Reference \
             checksum token seg_{section:03}_v1.\n"
        ));
    }
    doc
}

fn build_chat_body(
    model: &str,
    messages: Value,
    max_tokens: usize,
    temperature: f32,
    seed: u64,
) -> Value {
    json!({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": true,
        "stream_options": { "include_usage": true }
    })
}

async fn send_sse_request(
    client: &reqwest::Client,
    endpoint: &str,
    api_key: Option<&str>,
    body: Value,
    barrier: Option<Arc<Barrier>>,
) -> Result<RequestSample> {
    if let Some(b) = barrier {
        b.wait().await;
    }
    let t0 = Instant::now();
    let mut req = client.post(endpoint).json(&body);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    let resp = req.send().await.context("HTTP request failed")?;
    let status = resp.status();
    if !status.is_success() {
        let err_body = resp.text().await.unwrap_or_default();
        bail!("server returned HTTP {status}: {err_body}");
    }

    let mut acc = SseStreamAccumulator::default();
    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let bytes = chunk_res.context("SSE stream read error")?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        acc.push_bytes(&bytes, elapsed_ms);
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    acc.finish(total_ms);
    Ok(acc.into_sample(total_ms))
}

async fn run_concurrent_case(
    client: &reqwest::Client,
    endpoint: &str,
    api_key: Option<&str>,
    name: &str,
    bodies: Vec<Value>,
) -> CaseSummary {
    let batch_size = bodies.len();
    let barrier = Arc::new(Barrier::new(batch_size + 1));
    let mut handles = Vec::with_capacity(batch_size);
    for body in bodies {
        let c = client.clone();
        let ep = endpoint.to_owned();
        let key = api_key.map(str::to_owned);
        let b = Arc::clone(&barrier);
        handles.push(tokio::spawn(async move {
            send_sse_request(&c, &ep, key.as_deref(), body, Some(b)).await
        }));
    }

    barrier.wait().await;
    let wall_t0 = Instant::now();
    let mut samples = Vec::with_capacity(batch_size);
    let mut failed = 0_usize;
    for handle in handles {
        match handle.await {
            Ok(Ok(sample)) => samples.push(sample),
            Ok(Err(err)) => {
                tracing::warn!(case = name, error = %err, "bench request failed");
                failed += 1;
            }
            Err(err) => {
                tracing::warn!(case = name, error = %err, "bench task panicked");
                failed += 1;
            }
        }
    }
    let wall_elapsed_s = wall_t0.elapsed().as_secs_f64();
    aggregate_case_samples(name, batch_size, wall_elapsed_s, &samples, failed)
}

pub(super) async fn run_bench_serve(url: &str, args: BenchServeArgs) -> Result<()> {
    if args.max_tokens == 0 {
        bail!("--max-tokens must be >= 1");
    }
    let batches = parse_batches_csv(&args.batches)?;
    let baseline = load_baseline(args.baseline.as_deref()).await?;
    let endpoint = format!("{}/v1/chat/completions", url.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(300))
        .pool_max_idle_per_host(128)
        .build()
        .context("failed to build HTTP client")?;

    // Warmup phase (compiles/captures first-step graphs & warms HTTP pool).
    for w in 0..args.warmup {
        let body = build_chat_body(
            &args.model,
            json!([{"role": "user", "content": format!("Warmup turn {w}: reply with OK.")}]),
            8,
            args.temperature,
            42 + w as u64,
        );
        let _ = send_sse_request(&client, &endpoint, args.api_key.as_deref(), body, None)
            .await
            .context("warmup request failed")?;
    }

    let mut cases = Vec::new();
    let run_same = matches!(args.mode, BenchMode::All | BenchMode::Same);
    let run_distinct = matches!(args.mode, BenchMode::All | BenchMode::Distinct);
    let run_long = matches!(args.mode, BenchMode::All | BenchMode::Long);
    let run_vlm = matches!(args.mode, BenchMode::Vlm);

    if run_same {
        // Prime shared prefix once before sweeping `same_b*` so RadixPrefixCache behavior is
        // consistently measured across all concurrency levels.
        for &b in &batches {
            let bodies: Vec<Value> = (0..b)
                .map(|i| {
                    build_chat_body(
                        &args.model,
                        json!([{"role": "user", "content": SAME_PROMPT_TEXT}]),
                        args.max_tokens,
                        args.temperature,
                        100 + i as u64,
                    )
                })
                .collect();
            let case = run_concurrent_case(
                &client,
                &endpoint,
                args.api_key.as_deref(),
                &format!("same_b{b}"),
                bodies,
            )
            .await;
            cases.push(case);
        }
    }

    if run_distinct {
        let mut offset = 0_usize;
        for &b in &batches {
            let bodies: Vec<Value> = (0..b)
                .map(|i| {
                    let prompt = build_distinct_prompt(offset + i);
                    build_chat_body(
                        &args.model,
                        json!([{"role": "user", "content": prompt}]),
                        args.max_tokens,
                        args.temperature,
                        1_000 + (offset + i) as u64,
                    )
                })
                .collect();
            offset += b;
            let case = run_concurrent_case(
                &client,
                &endpoint,
                args.api_key.as_deref(),
                &format!("distinct_b{b}"),
                bodies,
            )
            .await;
            cases.push(case);
        }
    }

    if run_long {
        let prefix = build_long_context_prefix();
        let cold_prompt = format!(
            "{prefix}\nQuestion: Summarize the three biggest single-GPU memory bandwidth \
             optimizations described above."
        );
        let warm_prompt = format!(
            "{prefix}\nQuestion: Explain how Split-KV FlashDecoding and FP8 scales interact above \
             4096 tokens."
        );
        cases.push(
            run_concurrent_case(
                &client,
                &endpoint,
                args.api_key.as_deref(),
                "long_cold",
                vec![build_chat_body(
                    &args.model,
                    json!([{"role": "user", "content": cold_prompt}]),
                    args.max_tokens,
                    args.temperature,
                    5_001,
                )],
            )
            .await,
        );
        cases.push(
            run_concurrent_case(
                &client,
                &endpoint,
                args.api_key.as_deref(),
                "long_warm",
                vec![build_chat_body(
                    &args.model,
                    json!([{"role": "user", "content": warm_prompt}]),
                    args.max_tokens,
                    args.temperature,
                    5_002,
                )],
            )
            .await,
        );
    }

    if run_vlm {
        let vlm_messages = json!([{
            "role": "user",
            "content": [
                { "type": "image_url", "image_url": { "url": TINY_PNG_DATA_URL } },
                { "type": "text", "text": "Describe the color and content of this image concisely." }
            ]
        }]);
        cases.push(
            run_concurrent_case(
                &client,
                &endpoint,
                args.api_key.as_deref(),
                "vlm_b1",
                vec![build_chat_body(
                    &args.model,
                    vlm_messages,
                    args.max_tokens,
                    args.temperature,
                    9_001,
                )],
            )
            .await,
        );
    }

    let report = BenchReport {
        kind: "serve".to_owned(),
        model: args.model.clone(),
        url: Some(url.to_owned()),
        cases,
        batch: None,
    };

    let table = render_serve_table(&report.cases, baseline.as_ref());
    {
        let mut out = io::stdout().lock();
        writeln!(out, "tensa bench serve ({} @ {})\n", args.model, url)?;
        write!(out, "{table}")?;
    }

    if let Some(ref json_out) = args.json_out {
        write_report_json(json_out, &report).await?;
        let mut out = io::stdout().lock();
        writeln!(out, "\nWrote JSON report to {}", json_out.display())?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use axum::{Router, http::header::CONTENT_TYPE, routing::post};

    use super::*;

    #[tokio::test]
    async fn test_should_measure_concurrent_sse_requests_and_usage_parity_over_http() {
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let body = concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\" there\"}}]}\n\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":\
                     2}}\n\n",
                    "data: [DONE]\n\n",
                );
                ([(CONTENT_TYPE, "text/event-stream")], body)
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let ep = format!("http://{addr}/v1/chat/completions");
        let bodies: Vec<Value> = (0..4)
            .map(|i| {
                build_chat_body(
                    "mock-model",
                    json!([{"role": "user", "content": build_distinct_prompt(i)}]),
                    8,
                    0.0,
                    i as u64,
                )
            })
            .collect();
        let summary = run_concurrent_case(&client, &ep, None, "distinct_b4", bodies).await;
        server.abort();

        assert_eq!(summary.batch_size, 4);
        assert_eq!(summary.succeeded, 4);
        assert_eq!(summary.failed, 0);
        assert!(summary.usage_parity_ok);
        assert!((summary.prompt_tokens_mean - 16.0).abs() < 1e-6);
        assert!((summary.completion_tokens_mean - 2.0).abs() < 1e-6);
        assert!(summary.agg_tok_s > 0.0);
    }
}
