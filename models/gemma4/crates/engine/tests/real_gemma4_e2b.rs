//! Real-checkpoint Gemma 4 E2B end-to-end parity & benchmark verification (`clade:DES-479` Phase
//! 5).
//!
//! Run serially (`--ignored --test-threads=1 --nocapture`) with a local Gemma 4 checkpoint
//! (defaults to
//! `~/.cache/huggingface/hub/models--StrandsAgents--strands-decider-E2B-gemma4-v2-2611/snapshots/*`
//! or `GEMMA4_MODEL_DIR`). Loads strictly one model at a time and reclaims GPU memory between
//! precision passes (`BF16`, `Q8`, `Q4`).
#![forbid(unsafe_code)]

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod real_metal {
    use std::{path::PathBuf, sync::Arc, time::Instant};

    use tensa_core::Backend;
    use tensa_gemma4::{
        BaseQuantMode, ChatContent, ChatMessage, DefaultBackend, Gemma4ChatModel,
        GenerationOptions, LoadOptions, Result,
    };

    #[allow(clippy::disallowed_methods)]
    fn resolve_model_dir() -> Option<PathBuf> {
        if let Ok(dir) = std::env::var("GEMMA4_MODEL_DIR") {
            let p = PathBuf::from(dir);
            if p.join("config.json").is_file() {
                return Some(p);
            }
        }
        let home = std::env::var_os("HOME")?;
        let base = PathBuf::from(home).join(
            ".cache/huggingface/hub/models--StrandsAgents--strands-decider-E2B-gemma4-v2-2611/\
             snapshots",
        );
        let entries = std::fs::read_dir(base).ok()?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.join("config.json").is_file() {
                return Some(p);
            }
        }
        None
    }

    #[test]
    #[ignore = "loads real Gemma 4 E2B checkpoint serially across BF16/Q8/Q4; run with --ignored \
                --test-threads=1 --nocapture"]
    #[allow(clippy::disallowed_methods)]
    fn test_should_match_cold_vs_cached_prefix_and_cross_sliding_window() -> Result<()> {
        let Some(model_dir) = resolve_model_dir() else {
            return Ok(());
        };
        let backend =
            Arc::new(DefaultBackend::new().map_err(tensa_gemma4_backbone::Gemma4Error::from)?);
        let modes = [
            ("Q4", BaseQuantMode::Q4 { group_size: 64 }),
            ("Q8", BaseQuantMode::Q8 { group_size: 64 }),
            ("BF16", BaseQuantMode::Bf16),
        ];

        for (label, quant_mode) in modes {
            let t_load = Instant::now();
            let mut opts = LoadOptions::default();
            opts.quant_mode = quant_mode;
            opts.load_vision = false;
            let model = Gemma4ChatModel::load(Arc::clone(&backend), &model_dir, opts)?;
            let load_secs = t_load.elapsed().as_secs_f64();
            let vram_gib = model.memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);

            let turn1 = vec![ChatMessage {
                role: "user".to_owned(),
                content: ChatContent::Text(
                    "Answer in one short sentence: what is 2 + 2?".to_owned(),
                ),
            }];
            let greedy = GenerationOptions {
                max_tokens: 64,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 1,
                stop_sequences: Vec::new(),
            };

            // 1. Cold prefill + greedy decode
            let p1 = model.prepare_chat(&turn1, &[], false)?;
            let r1 = model.generate_stream(p1, &greedy, |_| Ok(()), |_| {})?;
            assert!(r1.generated_tokens > 0);
            assert_eq!(r1.cached_prefix_tokens, 0);

            // 2. Multi-turn continuation reusing KV prefix from turn 1
            let turn2 = vec![
                turn1[0].clone(),
                ChatMessage {
                    role: "assistant".to_owned(),
                    content: ChatContent::Text(r1.text.clone()),
                },
                ChatMessage {
                    role: "user".to_owned(),
                    content: ChatContent::Text("Now add 3 to that number.".to_owned()),
                },
            ];
            let p2_cached = model.prepare_chat(&turn2, &[], false)?;
            let r2_cached = model.generate_stream(p2_cached, &greedy, |_| Ok(()), |_| {})?;
            assert!(
                r2_cached.cached_prefix_tokens >= r1.prompt_tokens,
                "[{label}] expected KV prefix hit >= {} tokens, got {}",
                r1.prompt_tokens,
                r2_cached.cached_prefix_tokens
            );

            // 3. Cold re-run of turn 2 must match cached continuation bit-for-bit!
            model.clear_kv_cache();
            let p2_cold = model.prepare_chat(&turn2, &[], false)?;
            let r2_cold = model.generate_stream(p2_cold, &greedy, |_| Ok(()), |_| {})?;
            assert_eq!(
                r2_cached.text, r2_cold.text,
                "[{label}] cold vs prefix-cached mismatch"
            );

            // 4. Long prompt > 600 tokens crossing 512 chunk + sliding-window boundary, then verify
            //    cold vs cached continuation across the wrap boundary!
            model.clear_kv_cache();
            let long_text = "The quick brown fox jumps over the lazy dog. ".repeat(70);
            let long_turn1 = vec![ChatMessage {
                role: "user".to_owned(),
                content: ChatContent::Text(format!("{long_text}\nSummarize in 5 words.")),
            }];
            let p_long = model.prepare_chat(&long_turn1, &[], false)?;
            assert!(
                p_long.token_count() > 600,
                "[{label}] expected prompt > 600 tokens to cross 512 sliding window, got {}",
                p_long.token_count()
            );
            let r_long = model.generate_stream(p_long, &greedy, |_| Ok(()), |_| {})?;
            assert!(r_long.generated_tokens > 0);

            let long_turn2 = vec![
                long_turn1[0].clone(),
                ChatMessage {
                    role: "assistant".to_owned(),
                    content: ChatContent::Text(r_long.text.clone()),
                },
                ChatMessage {
                    role: "user".to_owned(),
                    content: ChatContent::Text("Repeat that in uppercase.".to_owned()),
                },
            ];
            let p_long2_cached = model.prepare_chat(&long_turn2, &[], false)?;
            let r_long2_cached =
                model.generate_stream(p_long2_cached, &greedy, |_| Ok(()), |_| {})?;
            assert!(r_long2_cached.cached_prefix_tokens >= r_long.prompt_tokens);

            model.clear_kv_cache();
            let p_long2_cold = model.prepare_chat(&long_turn2, &[], false)?;
            let r_long2_cold = model.generate_stream(p_long2_cold, &greedy, |_| Ok(()), |_| {})?;
            assert_eq!(
                r_long2_cached.text, r_long2_cold.text,
                "[{label}] >512 sliding-window cold vs cached continuation mismatch"
            );

            let prefill_tps = if r_long.ttft_secs > 0.0 {
                r_long.prompt_tokens as f64 / r_long.ttft_secs
            } else {
                0.0
            };
            let decode_tps = if r_long.decode_secs > 0.0 {
                r_long.generated_tokens as f64 / r_long.decode_secs
            } else {
                0.0
            };
            eprintln!(
                "[Gemma 4 E2B | {label} | {}] load={load_secs:.2}s vram={vram_gib:.2}GiB \
                 long_prompt={}tok ttft={:.1}ms prefill={prefill_tps:.1}tok/s \
                 decode={}tok@{decode_tps:.1}tok/s prefix_hit={}/{}tok",
                backend.device_name(),
                r_long.prompt_tokens,
                r_long.ttft_secs * 1000.0,
                r_long.generated_tokens,
                r_long2_cached.cached_prefix_tokens,
                r_long2_cached.prompt_tokens,
            );

            backend.with_autoreleasepool(|| {
                drop(model);
            });
        }
        Ok(())
    }
}
