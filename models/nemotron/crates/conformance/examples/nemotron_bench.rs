//! Real-checkpoint smoke verification, reasoning/tool-calling check, prefix-cache speedup test,
//! and Metal/CUDA throughput benchmark for `Nemotron-Labs Cascade-3-30B-A3B` (`clade:RFC-160`,
//! `clade:PLAN-122` Phase 4 & 5).
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::print_stderr
)]

#[cfg(not(any(target_os = "macos", target_os = "ios", feature = "cuda")))]
fn main() {
    eprintln!(
        "nemotron_bench requires Apple Silicon Metal (macOS/iOS) or `--features cuda` on NVIDIA \
         GPUs"
    );
}

#[cfg(any(target_os = "macos", target_os = "ios", feature = "cuda"))]
fn main() {
    gpu_bench::run();
}

#[cfg(any(target_os = "macos", target_os = "ios", feature = "cuda"))]
mod gpu_bench {
    use std::{
        env,
        path::{Path, PathBuf},
        sync::Arc,
        time::Instant,
    };

    use tensa_core::Backend;
    #[cfg(feature = "cuda")]
    use tensa_cuda::CudaContext as BenchBackend;
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    use tensa_metal::MetalContext as BenchBackend;
    use tensa_nemotron::{
        ChatMessage, ChatRole, GenerationOptions, NemotronChatModel, NemotronKvPrecision,
        NemotronSessionId, SamplingParams, ToolDefinition,
    };

    fn new_bench_dev() -> Arc<BenchBackend> {
        #[cfg(feature = "cuda")]
        {
            Arc::new(BenchBackend::with_ordinal(0).expect("CudaContext"))
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
        {
            Arc::new(BenchBackend::new().expect("MetalContext"))
        }
    }

    fn find_cascade3_snapshot() -> Option<PathBuf> {
        if let Ok(explicit) = env::var("NEMOTRON_MODEL_DIR") {
            let p = PathBuf::from(explicit);
            if p.is_dir() {
                return Some(p);
            }
        }
        let home = env::var_os("HOME").map(PathBuf::from)?;
        let hub = home.join(".cache/huggingface/hub");
        for repo in [
            "models--mlx-community--Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit",
            "models--vroomfondel--Nemotron-Labs-Cascade-3-30B-A3B-NVFP4-ModelOpt",
            "models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B",
        ] {
            let snaps = hub.join(repo).join("snapshots");
            if let Ok(rd) = std::fs::read_dir(&snaps) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.join("config.json").is_file() && p.join("tokenizer.json").is_file() {
                        return Some(p);
                    }
                }
            }
        }
        None
    }

    fn bench_prefill_and_decode(
        model: &mut NemotronChatModel<BenchBackend>,
        label: &str,
        prompt_len: usize,
        decode_steps: usize,
    ) {
        model.reset_cache().expect("reset");
        model.clear_prefix_cache();
        let prompt: Vec<u32> = (0..prompt_len)
            .map(|i| 100 + ((i * 37 + 13) % 8000) as u32)
            .collect();
        let t0 = Instant::now();
        let logits = {
            let (eng, cache) = model.engine_and_cache_mut();
            eng.forward_last_logits_f32(&prompt, cache)
                .expect("prefill")
        };
        let prefill_s = t0.elapsed().as_secs_f64();
        let mut tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(1, |(i, _)| i as u32);

        // Warmup 2 steps
        for _ in 0..2 {
            let (eng, cache) = model.engine_and_cache_mut();
            tok = eng.decode_greedy_step(tok, cache).expect("warmup");
        }

        let mut step_ms = Vec::with_capacity(decode_steps);
        let d0 = Instant::now();
        for _ in 0..decode_steps {
            let s0 = Instant::now();
            let (eng, cache) = model.engine_and_cache_mut();
            tok = eng.decode_greedy_step(tok, cache).expect("decode");
            step_ms.push(s0.elapsed().as_secs_f64() * 1000.0);
        }
        let decode_s = d0.elapsed().as_secs_f64();
        step_ms.sort_by(f64::total_cmp);
        let min_ms = step_ms.first().copied().unwrap_or(0.0);
        let p50_ms = step_ms.get(step_ms.len() / 2).copied().unwrap_or(0.0);
        println!(
            "[{label:<14}] T={prompt_len:>5} | prefill={:>7.1} ms ({:>7.1} tok/s) | \
             decode({decode_steps}t)={:>6.2} tok/s ({:>5.2} ms/tok, p50={:>5.2}ms/{:>5.1}t/s, \
             min={:>5.2}ms/{:>5.1}t/s) | last_tok={tok}",
            prefill_s * 1000.0,
            prompt_len as f64 / prefill_s,
            decode_steps as f64 / decode_s,
            (decode_s * 1000.0) / decode_steps as f64,
            p50_ms,
            1000.0 / p50_ms.max(1e-6),
            min_ms,
            1000.0 / min_ms.max(1e-6),
        );
    }

    fn run_suite(model_dir: &Path, kv_prec: NemotronKvPrecision, max_ctx: usize) {
        let dev = new_bench_dev();
        let alloc_before = dev.current_allocated_bytes();
        println!("\n=== Nemotron-H Benchmark ({kv_prec:?}, max_ctx={max_ctx}) ===");
        println!("Checkpoint: {}", model_dir.display());
        println!(
            "Device: {:?} (NAX={}) | initial GPU alloc: {:.3} GiB",
            dev.caps().metal_tier,
            dev.caps().has_matrix_units,
            alloc_before as f64 / (1024.0 * 1024.0 * 1024.0)
        );

        let t_load = Instant::now();
        let mut chat =
            NemotronChatModel::load_from_dir(Arc::clone(&dev), model_dir, max_ctx, kv_prec)
                .expect("load model");
        let load_s = t_load.elapsed().as_secs_f64();
        let alloc_loaded = dev.current_allocated_bytes();
        println!(
            "Loaded in {load_s:.2} s | format={:?} | resident={:.2} GiB | driver_alloc={:.2} GiB",
            chat.engine().weight_format(),
            chat.resident_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            alloc_loaded as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        // 1. Coherent reasoning + text smoke test
        let msgs = vec![
            ChatMessage::text(ChatRole::System, "You are a concise, accurate assistant."),
            ChatMessage::text(ChatRole::User, "What is 17 * 23? Answer briefly."),
        ];
        let opts = GenerationOptions {
            max_tokens: 160,
            sampling: SamplingParams::greedy(),
            enable_thinking: true,
            ..GenerationOptions::default()
        };
        let sid = NemotronSessionId::new("smoke-math");
        let r = chat
            .generate_chat_stream_for_session(&sid, &msgs, &[], &opts, None, |_| {})
            .expect("smoke chat");
        println!(
            "\n[Smoke Math] prompt={}t completion={}t finish={:?} ttft={:.1}ms decode={:.2} tok/s",
            r.prompt_tokens, r.completion_tokens, r.finish_reason, r.ttft_ms, r.decode_tok_s
        );
        println!("  <think>: {}", r.reasoning.trim().replace('\n', " "));
        println!("  answer : {}", r.text.trim().replace('\n', " "));

        // 2. Tool calling XML smoke test
        let tools = vec![ToolDefinition {
            name: "get_weather".to_owned(),
            description: "Get current weather for a city.".to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string", "description": "City name" }
                },
                "required": ["city"]
            }),
        }];
        let tool_msgs = vec![ChatMessage::text(
            ChatRole::User,
            "What is the weather in Tokyo right now?",
        )];
        let tool_opts = GenerationOptions {
            max_tokens: 256,
            sampling: SamplingParams::greedy(),
            enable_thinking: true,
            ..GenerationOptions::default()
        };
        let sid_tool = NemotronSessionId::new("smoke-tool");
        let rt = chat
            .generate_chat_stream_for_session(
                &sid_tool,
                &tool_msgs,
                &tools,
                &tool_opts,
                None,
                |_| {},
            )
            .expect("tool chat");
        println!(
            "\n[Smoke Tool] prompt={}t completion={}t finish={:?} tool_calls={:?} text={:?}",
            rt.prompt_tokens,
            rt.completion_tokens,
            rt.finish_reason,
            rt.tool_calls,
            rt.text.trim()
        );

        // 3. Prefix Cache hit TTFT test (cold vs warm on ~1024-token shared system prompt)
        chat.reset_cache().expect("reset");
        chat.clear_prefix_cache();
        let long_sys = "System policy rule: follow engineering best practices and keep answers \
                        crisp. "
            .repeat(70);
        let prefix_msgs_1 = vec![
            ChatMessage::text(ChatRole::System, &long_sys),
            ChatMessage::text(ChatRole::User, "Summarize rule 1 in 5 words."),
        ];
        let prefix_msgs_2 = vec![
            ChatMessage::text(ChatRole::System, &long_sys),
            ChatMessage::text(ChatRole::User, "Summarize rule 1 in 5 words."),
            ChatMessage::text(ChatRole::Assistant, "Follow best practices concisely."),
            ChatMessage::text(ChatRole::User, "Now say OK."),
        ];
        let p_opts = GenerationOptions {
            max_tokens: 16,
            sampling: SamplingParams::greedy(),
            enable_thinking: false,
            ..GenerationOptions::default()
        };
        let s1 = NemotronSessionId::new("prefix-a");
        let r_cold = chat
            .generate_chat_stream_for_session(&s1, &prefix_msgs_1, &[], &p_opts, None, |_| {})
            .expect("cold prefix");
        let s2 = NemotronSessionId::new("prefix-b");
        let r_warm = chat
            .generate_chat_stream_for_session(&s2, &prefix_msgs_2, &[], &p_opts, None, |_| {})
            .expect("warm prefix");
        println!(
            "\n[PrefixCache] cold: prompt={}t cached={}t ttft={:.1}ms | warm: prompt={}t \
             cached={}t ttft={:.1}ms | stats={:?}",
            r_cold.prompt_tokens,
            r_cold.cached_prompt_tokens,
            r_cold.ttft_ms,
            r_warm.prompt_tokens,
            r_warm.cached_prompt_tokens,
            r_warm.ttft_ms,
            chat.prefix_cache_stats()
        );

        // 4. Synthetic prefill & decode latency/throughput sweep
        println!("\n[Throughput Sweep]");
        for &plen in &[128usize, 512, 2048, 4096] {
            if plen + 80 <= max_ctx {
                bench_prefill_and_decode(&mut chat, &format!("{kv_prec:?}"), plen, 64);
            }
        }

        // 5. Unload & zero-leak memory verification
        dev.with_autoreleasepool(|| {
            drop(chat);
        });
        let alloc_after = dev.current_allocated_bytes();
        println!(
            "\n[Unload] GPU alloc after drop: {:.4} GiB (delta from start: {} bytes)",
            alloc_after as f64 / (1024.0 * 1024.0 * 1024.0),
            alloc_after.saturating_sub(alloc_before),
        );
    }

    fn run_spec_suite(model_dir: &Path, max_ctx: usize) {
        let dev = new_bench_dev();
        let mut chat = NemotronChatModel::load_from_dir(
            Arc::clone(&dev),
            model_dir,
            max_ctx,
            NemotronKvPrecision::Bf16,
        )
        .expect("load model");
        println!("\n=== Route A+B Real 30B Speculative & GPU Top-K Benchmark ===");

        let code_src = r#"pub struct HybridCacheConfig {
    pub max_context_tokens: usize,
    pub mamba_state_bytes: usize,
    pub attention_kv_heads: usize,
    pub attention_head_dim: usize,
    pub prefix_cache_slots: usize,
}

impl HybridCacheConfig {
    pub fn total_kv_bytes(&self) -> usize {
        self.max_context_tokens * self.attention_kv_heads * self.attention_head_dim * 2 * 2
    }

    pub fn summary_line(&self) -> String {
        format!(
            "ctx={} mamba={} kv_heads={} head_dim={} slots={}",
            self.max_context_tokens,
            self.mamba_state_bytes,
            self.attention_kv_heads,
            self.attention_head_dim,
            self.prefix_cache_slots,
        )
    }
}"#;
        let workloads = [
            (
                "code-edit",
                format!(
                    "Refactor the Rust code below by renaming `HybridCacheConfig` to \
                     `NemotronCacheConfig` and adding a `pub enable_rotq4: bool` field. Output \
                     ONLY the updated Rust code, nothing else.\n\n```rust\n{code_src}\n```"
                ),
                220usize,
            ),
            (
                "json-echo",
                "Convert the following inventory list into a JSON array keeping exact field names \
                 (`item_id`, `warehouse_zone`, `unit_price_usd`, `in_stock`) and exact \
                 values:\n1. item_id=SKU-1001, warehouse_zone=US-WEST-2, unit_price_usd=49.50, \
                 in_stock=true\n2. item_id=SKU-1002, warehouse_zone=US-WEST-2, \
                 unit_price_usd=129.00, in_stock=true\n3. item_id=SKU-1003, \
                 warehouse_zone=EU-CENTRAL-1, unit_price_usd=19.95, in_stock=false\n4. \
                 item_id=SKU-1004, warehouse_zone=EU-CENTRAL-1, unit_price_usd=299.00, \
                 in_stock=true\nOutput ONLY the JSON array."
                    .to_owned(),
                220usize,
            ),
            (
                "free-prose",
                "Explain in 4 concise sentences how Mamba-2 selective state spaces differ from \
                 standard softmax attention for long-context decoding."
                    .to_owned(),
                160usize,
            ),
        ];

        for (name, prompt, max_tokens) in workloads {
            let msgs = vec![
                ChatMessage::text(ChatRole::System, "You are a precise assistant."),
                ChatMessage::text(ChatRole::User, prompt),
            ];
            let base_opts = GenerationOptions {
                max_tokens,
                sampling: SamplingParams::greedy(),
                enable_thinking: false,
                enable_speculative: false,
                ..GenerationOptions::default()
            };
            let spec_opts = GenerationOptions {
                enable_speculative: true,
                ..base_opts.clone()
            };

            chat.reset_cache().expect("reset");
            chat.clear_prefix_cache();
            let s_off = NemotronSessionId::new(format!("spec-off-{name}"));
            let r_off = chat
                .generate_chat_stream_for_session(&s_off, &msgs, &[], &base_opts, None, |_| {})
                .expect("off");

            chat.reset_cache().expect("reset");
            chat.clear_prefix_cache();
            let s_on = NemotronSessionId::new(format!("spec-on-{name}"));
            let r_on = chat
                .generate_chat_stream_for_session(&s_on, &msgs, &[], &spec_opts, None, |_| {})
                .expect("on");

            assert_eq!(
                r_on.text, r_off.text,
                "LOSSY SPECULATION DETECTED on {name}!\noff={:?}\non ={:?}",
                r_off.text, r_on.text
            );
            assert_eq!(r_on.completion_tokens, r_off.completion_tokens);
            let speedup = r_on.decode_tok_s / r_off.decode_tok_s.max(1e-6);
            println!(
                "[Spec {name:<10}] out={:>3}t | off={:>6.2} tok/s | on={:>6.2} tok/s | \
                 speedup={:.2}x | EXACT MATCH=OK",
                r_on.completion_tokens, r_off.decode_tok_s, r_on.decode_tok_s, speedup
            );
        }

        // Studio default non-greedy GPU Top-K sampling (temperature=0.6, top_k=40, rep=1.0)
        let studio_msgs = vec![
            ChatMessage::text(ChatRole::System, "You are a precise coding assistant."),
            ChatMessage::text(
                ChatRole::User,
                format!(
                    "Refactor `HybridCacheConfig` -> `NemotronCacheConfig` and output ONLY the \
                     Rust code:\n\n```rust\n{code_src}\n```"
                ),
            ),
        ];
        for enable_spec in [false, true] {
            let studio_opts = GenerationOptions {
                max_tokens: 180,
                sampling: SamplingParams {
                    temperature: 0.6,
                    top_p: 0.95,
                    top_k: 40,
                    repetition_penalty: 1.0,
                    seed: 42,
                },
                enable_thinking: false,
                enable_speculative: enable_spec,
                ..GenerationOptions::default()
            };
            chat.reset_cache().expect("reset");
            chat.clear_prefix_cache();
            let sid = NemotronSessionId::new(format!("studio-topk-{enable_spec}"));
            let r = chat
                .generate_chat_stream_for_session(
                    &sid,
                    &studio_msgs,
                    &[],
                    &studio_opts,
                    None,
                    |_| {},
                )
                .expect("studio topk");
            println!(
                "[Studio TopK40 spec={enable_spec:<5}] out={:>3}t | ttft={:>6.1}ms | \
                 decode={:>6.2} tok/s",
                r.completion_tokens, r.ttft_ms, r.decode_tok_s
            );
        }
    }

    pub(super) fn run() {
        let model_dir = env::args()
            .nth(1)
            .map(PathBuf::from)
            .or_else(find_cascade3_snapshot)
            .expect("Cascade-3 checkpoint not found; run `tensa pull cascade3-4bit` or pass path");
        let mode = env::args().nth(2).unwrap_or_else(|| "both".to_owned());
        let max_ctx: usize = env::args()
            .nth(3)
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);

        match mode.as_str() {
            "bf16" => run_suite(&model_dir, NemotronKvPrecision::Bf16, max_ctx),
            "rotq4" => run_suite(&model_dir, NemotronKvPrecision::RotQ4, max_ctx),
            "spec" => run_spec_suite(&model_dir, max_ctx),
            "profile" => {
                let dev = new_bench_dev();
                let mut chat = NemotronChatModel::load_from_dir(
                    Arc::clone(&dev),
                    &model_dir,
                    max_ctx,
                    NemotronKvPrecision::Bf16,
                )
                .expect("load");
                let p512: Vec<u32> = (0..512).map(|i| 100 + (i % 4000) as u32).collect();
                let b512 = {
                    let (e, c) = chat.engine_and_cache_mut();
                    e.profile_chunk(&p512, c).expect("prof 512")
                };
                println!("[Profile T=512 ] {b512:#?}");
                let b1 = {
                    let (e, c) = chat.engine_and_cache_mut();
                    e.profile_chunk(&[42], c).expect("prof 1")
                };
                println!("[Profile T=1   ] {b1:#?}");
                // Also profile chunk #8 (kv_len=4096) to see attention scaling
                for _ in 0..6 {
                    let (e, c) = chat.engine_and_cache_mut();
                    e.prefill_chunk_no_logits(&p512, c).expect("fill");
                }
                let b4096 = {
                    let (e, c) = chat.engine_and_cache_mut();
                    e.profile_chunk(&p512, c).expect("prof 4096")
                };
                println!("[Profile T=512@4K] {b4096:#?}");
            }
            _ => {
                run_suite(&model_dir, NemotronKvPrecision::Bf16, max_ctx);
                run_suite(&model_dir, NemotronKvPrecision::RotQ4, max_ctx);
            }
        }
    }
}
