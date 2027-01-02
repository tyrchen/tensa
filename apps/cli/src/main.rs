//! Unified `tensa` CLI and multi-model local inference daemon (`clade:RFC-109`).
//!
//! Single binary hosting:
//! - Unified GPU runtime (`tensa serve`) with on-demand model loading, RAII lease protection,
//!   memory-budget LRU eviction, idle TTL auto-unloading, and embedded Tensa Studio UI.
//! - Platform control commands (`hardware`, `ps`, `models`, `load`, `unload`, `jobs`, `pull`).
//! - Capability commands (`chat`, plus `tts`, `asr`, `music`, `video`, `svg` wired for P2–P4).
#![forbid(unsafe_code)]

mod audio;
mod audio_verify;
mod batch_infer;
mod bench;
mod chat;
mod cli_args;
mod client;
mod commands;
mod daemon_guard;
mod hf_hub_io;
mod hub;
#[cfg(test)]
mod main_tests;
mod plugins;
mod serve_args;
mod train;
mod train_ops;

use std::io::{self, Write};

use anyhow::{Context, Result};
use clap::Parser;
use secrecy::SecretString;

use crate::{
    audio::{
        AsrCliOptions, DecideCliOptions, EmbedCliOptions, ImageCliOptions, MusicCliOptions,
        RealtimeCliOptions, SvgCliOptions, TtsCliOptions, VideoCliOptions, run_asr, run_decide,
        run_embed, run_image, run_music, run_realtime, run_svg, run_tts, run_video,
    },
    chat::{ChatCliOptions, run_chat},
    cli_args::{
        AsrArgs, ChatArgs, DecideArgs, EmbedArgs, ImageArgs, MusicArgs, SvgArgs, TtsArgs, VideoArgs,
    },
    commands::{
        cmd_hardware, cmd_jobs, cmd_load, cmd_models, cmd_ps, cmd_pull, cmd_rerank, cmd_run_script,
        cmd_serve, cmd_unload,
    },
    daemon_guard::{
        DaemonGuardPolicy, DaemonTarget, estimate_local_model_bytes, guard_local_gpu_load,
        resolve_daemon_target,
    },
};
pub(crate) use crate::{
    cli_args::{Cli, Command},
    serve_args::ServeArgs,
};

pub(crate) const VERSION: &str = env!("CARGO_PKG_VERSION");
pub(crate) const DEFAULT_URL: &str = "http://127.0.0.1:8420";
pub(crate) const GIB: u64 = 1024 * 1024 * 1024;

fn default_log_filter(is_serve: bool, verbose: bool) -> &'static str {
    if is_serve || verbose { "info" } else { "warn" }
}

#[tokio::main]
async fn main() -> Result<()> {
    hf_hub_io::set_client_version(VERSION);
    let cli = Cli::parse();
    let is_serve = matches!(cli.command, Command::Serve(_));
    let default_filter = default_log_filter(is_serve, cli.verbose);
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_filter)),
        )
        .init();

    let guard_policy = DaemonGuardPolicy {
        evict_daemon: cli.evict_daemon,
        strict_no_local: cli.strict_no_local,
    };
    let daemon_target = if matches!(
        cli.command,
        Command::Ps
            | Command::Models
            | Command::Load { .. }
            | Command::Unload { .. }
            | Command::Jobs { .. }
            | Command::Chat(_)
            | Command::Tts(_)
            | Command::Asr(_)
            | Command::Music(_)
            | Command::Video(_)
            | Command::Svg(_)
            | Command::Image(_)
            | Command::Realtime { .. }
            | Command::Decide(_)
            | Command::Embed(_)
    ) {
        resolve_daemon_target(&cli.url, DEFAULT_URL).await
    } else {
        DaemonTarget {
            base_url: cli.url.clone(),
            uds_path: None,
        }
    };
    let effective_url = daemon_target.base_url.clone();

    match cli.command {
        Command::Hardware => cmd_hardware(),
        Command::Run {
            script,
            code,
            device,
            allow_dirs,
            read_dirs,
            max_heap_mb,
            max_vram_mb,
            timeout_ms,
            audit_sync,
            emit_stubs,
            stats,
            script_args,
        } => {
            if !device.eq_ignore_ascii_case("cpu") {
                let floor = (max_vram_mb as u64).saturating_mul(1024 * 1024).max(GIB);
                guard_local_gpu_load("run", floor, guard_policy).await?;
            }
            cmd_run_script(
                script,
                code,
                &device,
                allow_dirs,
                read_dirs,
                max_heap_mb,
                max_vram_mb,
                timeout_ms,
                audit_sync,
                emit_stubs,
                stats,
                script_args,
            )
            .await
        }
        Command::Serve(args) => cmd_serve(*args).await,
        Command::Ps => cmd_ps(&daemon_target).await,
        Command::Models => cmd_models(&daemon_target).await,
        Command::Load {
            model_id,
            pin,
            keep_alive_s,
        } => cmd_load(&daemon_target, &model_id, pin, keep_alive_s).await,
        Command::Unload { model_id, all } => {
            cmd_unload(&daemon_target, model_id.as_deref(), all).await
        }
        Command::Jobs { cancel } => cmd_jobs(&daemon_target, cancel.as_deref()).await,
        Command::Pull {
            model,
            list,
            hf_endpoint,
            update,
        } => cmd_pull(&model, list, hf_endpoint, update).await,
        Command::Chat(args) => {
            let ChatArgs {
                model,
                lm_model,
                quant,
                adapter,
                cartridge,
                system,
                temperature,
                max_tokens,
                reasoning_effort,
                api_key,
                prompt,
            } = *args;
            let resolved_local_model = if let Some(local_model) = lm_model {
                Some(local_model)
            } else if adapter.is_some() || cartridge.is_some() {
                if model != "qwen4-35b-a3b" {
                    Some(model.clone())
                } else if let Some(ref dir) = adapter {
                    let (base_model, _) = tensa_lm_train::read_peft_adapter_metadata(dir);
                    Some(base_model.ok_or_else(|| {
                        anyhow::anyhow!(
                            "could not infer base model from `{}`; pass `--model <preset-or-path>`",
                            dir.display()
                        )
                    })?)
                } else {
                    anyhow::bail!(
                        "--cartridge requires `--model <preset-or-path>` (or `--lm-model`)"
                    );
                }
            } else {
                None
            };
            if let Some(local_model) = resolved_local_model {
                let est = estimate_local_model_bytes(Some(&local_model), Some(&quant), 2 * GIB);
                guard_local_gpu_load("chat --lm-model", est, guard_policy).await?;
                tokio::task::spawn_blocking(move || {
                    train::run_local_lm_chat(train::LocalLmChatOptions {
                        model: local_model,
                        quant,
                        adapter,
                        cartridge,
                        system,
                        max_tokens,
                        temperature: temperature.unwrap_or(0.0),
                        prompt,
                    })
                })
                .await
                .context("local chat worker panicked")?
            } else {
                run_chat(ChatCliOptions {
                    url: effective_url,
                    model,
                    system,
                    temperature,
                    max_tokens,
                    reasoning_effort,
                    api_key: api_key.map(SecretString::from),
                    prompt,
                })
                .await
            }
        }
        Command::BatchInfer(args) => {
            if !args.device.eq_ignore_ascii_case("cpu") {
                let est = estimate_local_model_bytes(Some(&args.model), Some(&args.dtype), 2 * GIB);
                guard_local_gpu_load("batch-infer", est, guard_policy).await?;
            }
            tokio::task::spawn_blocking(move || batch_infer::run_batch_infer(*args))
                .await
                .context("batch-infer worker panicked")?
        }
        Command::Bench(args) => bench::run_bench(&effective_url, args, guard_policy).await,
        Command::Route {
            model,
            router,
            quant,
            lambda,
            json,
            prompt,
        } => {
            let est = estimate_local_model_bytes(Some(&model), Some(&quant), GIB);
            guard_local_gpu_load("route", est, guard_policy).await?;
            tokio::task::spawn_blocking(move || {
                train::run_route(&model, &router, &quant, lambda, json, &prompt)
            })
            .await
            .context("router worker panicked")?
        }
        Command::Tts(args) => {
            let TtsArgs {
                text,
                list_voices,
                model,
                voice,
                instruct,
                ref_audio,
                prompt_audio,
                prompt_text,
                speed,
                pitch,
                emo,
                emo_alpha,
                temperature,
                top_k,
                language,
                format,
                keep_alive,
                output,
            } = *args;
            run_tts(TtsCliOptions {
                url: effective_url,
                text,
                list_voices,
                model,
                voice,
                instruct,
                ref_audio,
                prompt_audio,
                prompt_text,
                speed,
                pitch,
                emo,
                emo_alpha,
                temperature,
                top_k,
                language,
                format,
                keep_alive,
                output,
            })
            .await
        }
        Command::Asr(args) => {
            let AsrArgs {
                audio,
                model,
                language,
                format,
                verbatim,
                timestamps,
                dual,
                align_text,
                keep_alive,
                output,
            } = *args;
            run_asr(AsrCliOptions {
                url: effective_url,
                audio,
                model,
                language,
                format,
                verbatim,
                timestamps,
                dual,
                align_text,
                keep_alive,
                output,
            })
            .await
        }
        Command::Music(args) => {
            let MusicArgs {
                prompt,
                preset,
                list_presets,
                lyrics,
                duration,
                bpm,
                seed,
                model,
                keep_alive,
                output,
            } = *args;
            run_music(MusicCliOptions {
                url: effective_url,
                prompt,
                preset,
                list_presets,
                lyrics,
                duration,
                bpm,
                seed,
                model,
                keep_alive,
                output,
            })
            .await
        }
        Command::Video(args) => {
            let VideoArgs {
                prompt,
                quality,
                width,
                height,
                frames,
                fps,
                events,
                stream_playback,
                context_noise,
                steps,
                guidance_scale,
                negative_prompt,
                shift,
                seed,
                no_audio,
                image,
                last_image,
                loop_image,
                conditioning_strength,
                model,
                keep_alive,
                output,
            } = *args;
            run_video(VideoCliOptions {
                url: effective_url,
                prompt,
                quality,
                frames,
                fps,
                events,
                stream_playback,
                context_noise,
                seed,
                no_audio,
                image,
                last_image,
                loop_image,
                conditioning_strength,
                width,
                height,
                steps,
                guidance_scale,
                negative_prompt,
                shift,
                model,
                keep_alive,
                output,
            })
            .await
        }
        Command::Svg(args) => {
            let SvgArgs {
                image,
                max_tokens,
                temperature,
                top_p,
                seed,
                model,
                keep_alive,
                output,
            } = *args;
            run_svg(SvgCliOptions {
                url: effective_url,
                image,
                max_tokens,
                temperature,
                top_p,
                seed,
                model,
                keep_alive,
                output,
            })
            .await
        }
        Command::Image(args) => {
            let ImageArgs {
                prompt,
                size,
                steps,
                seed,
                loras,
                model,
                keep_alive,
                output,
            } = *args;
            run_image(ImageCliOptions {
                url: effective_url,
                prompt,
                size,
                steps,
                seed,
                loras,
                model,
                keep_alive,
                output,
            })
            .await
        }
        Command::Realtime {
            wav,
            prompt,
            system,
            no_think,
            max_tokens,
            keep_alive,
        } => {
            run_realtime(RealtimeCliOptions {
                url: effective_url,
                wav,
                prompt,
                system,
                enable_thinking: !no_think,
                max_tokens,
                keep_alive,
            })
            .await
        }
        Command::Decide(args) => {
            let DecideArgs {
                state,
                images,
                nouls,
                choices,
                scores,
                json_file,
                model,
                keep_alive,
                raw,
            } = *args;
            run_decide(DecideCliOptions {
                url: effective_url,
                state,
                images,
                nouls,
                choices,
                scores,
                json_file,
                model,
                keep_alive,
                json_output: raw,
            })
            .await
        }
        Command::Embed(args) => {
            let EmbedArgs {
                inputs,
                images,
                model,
                dimensions,
                task,
                title,
                encoding_format,
                no_normalize,
                cosine,
                keep_alive,
                raw,
            } = *args;
            run_embed(EmbedCliOptions {
                url: effective_url,
                inputs,
                images,
                model,
                dimensions,
                task,
                title,
                encoding_format,
                no_normalize,
                cosine,
                keep_alive,
                raw,
            })
            .await
        }
        Command::Rerank(args) => cmd_rerank(&daemon_target, *args).await,
        Command::Train(args) => {
            guard_local_gpu_load("train", 2 * GIB, guard_policy).await?;
            tokio::task::spawn_blocking(move || train::run_train(args))
                .await
                .context("training worker panicked")?
        }
        Command::AudioVerify(args) => {
            guard_local_gpu_load("audio-verify", 2 * GIB, guard_policy).await?;
            tokio::task::spawn_blocking(move || audio_verify::run_audio_verify(args))
                .await
                .context("audio-verify worker panicked")?
        }
        #[cfg(feature = "train")]
        Command::ImportTrain {
            ir,
            weights,
            out_weights,
            dataset,
            batch_size,
            device,
            optimizer,
            steps,
            lr,
            seed,
            profile,
            detect_anomaly,
        } => {
            use tensa_server_builtins::universal_train::{
                ComputeDeviceKind, UniversalImportTrainRequest, UniversalOptimizerKind,
                run_imported_training,
            };
            let dev_kind = match device.to_ascii_lowercase().as_str() {
                "auto" => ComputeDeviceKind::Auto,
                "cpu" => ComputeDeviceKind::Cpu,
                "metal" => ComputeDeviceKind::Metal,
                "cuda" => ComputeDeviceKind::Cuda,
                other => anyhow::bail!(
                    "unknown --device '{other}': expected one of auto, cpu, metal, cuda"
                ),
            };
            if !matches!(dev_kind, ComputeDeviceKind::Cpu) {
                let est = estimate_local_model_bytes(
                    weights.as_ref().and_then(|p| p.to_str()),
                    None,
                    GIB,
                );
                guard_local_gpu_load("import-train", est, guard_policy).await?;
            }
            let opt_kind = match optimizer.to_ascii_lowercase().as_str() {
                "sgd" => UniversalOptimizerKind::Sgd,
                "muon" => UniversalOptimizerKind::Muon,
                "lion" => UniversalOptimizerKind::Lion,
                _ => UniversalOptimizerKind::AdamW,
            };
            let req = UniversalImportTrainRequest {
                program: None,
                ir_path: Some(ir),
                weights_path: weights,
                out_weights_path: out_weights,
                dataset_path: dataset,
                batch_size,
                device: dev_kind,
                optimizer: opt_kind,
                steps,
                lr,
                weight_decay: 0.0,
                seed,
                profile_path: profile,
                detect_anomaly,
            };
            let report = tokio::task::spawn_blocking(move || run_imported_training(&req))
                .await
                .context("import-train worker panicked")?
                .map_err(anyhow::Error::msg)?;
            let mut out = io::stdout().lock();
            writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
            Ok(())
        }
        #[cfg(feature = "train")]
        Command::ImportVerify {
            ir,
            weights,
            ref_pt,
            tol,
            device,
        } => {
            use tensa_server_builtins::universal_train::{
                ComputeDeviceKind, UniversalImportVerifyRequest, run_imported_verify,
            };
            let dev_kind = match device.to_ascii_lowercase().as_str() {
                "auto" => ComputeDeviceKind::Auto,
                "cpu" => ComputeDeviceKind::Cpu,
                "metal" => ComputeDeviceKind::Metal,
                "cuda" => ComputeDeviceKind::Cuda,
                other => anyhow::bail!(
                    "unknown --device '{other}': expected one of auto, cpu, metal, cuda"
                ),
            };
            if !matches!(dev_kind, ComputeDeviceKind::Cpu) {
                let est = estimate_local_model_bytes(weights.to_str(), None, GIB);
                guard_local_gpu_load("import-verify", est, guard_policy).await?;
            }
            let req = UniversalImportVerifyRequest {
                ir_path: ir,
                weights_path: weights,
                ref_path: ref_pt,
                tol,
                device: dev_kind,
            };
            let report = tokio::task::spawn_blocking(move || run_imported_verify(&req))
                .await
                .context("import-verify worker panicked")?
                .map_err(anyhow::Error::msg)?;
            let mut out = io::stdout().lock();
            writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
            if !report.all_passed {
                anyhow::bail!(
                    "import-verify failed: {}",
                    report.failure_summary.unwrap_or_else(|| format!(
                        "worst_max_abs_err={:.3e} > tol={:.3e}",
                        report.worst_max_abs_err, report.tolerance
                    ))
                );
            }
            Ok(())
        }
        Command::Data(args) => tokio::task::spawn_blocking(move || train::run_data(args))
            .await
            .context("data worker panicked")?,
        Command::Eval(args) => {
            guard_local_gpu_load("eval", 2 * GIB, guard_policy).await?;
            tokio::task::spawn_blocking(move || train::run_eval(args))
                .await
                .context("eval worker panicked")?
        }
        Command::Push {
            path,
            repo,
            dataset,
            private,
            message,
            hf_endpoint,
            token_env,
        } => {
            let token = hf_hub_io::require_hf_token(&token_env)?;
            let endpoint = hf_endpoint
                .or_else(|| {
                    std::env::var("HF_ENDPOINT")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                })
                .unwrap_or_else(|| hub::DEFAULT_HF_ENDPOINT.to_owned());
            let report = hf_hub_io::push_to_hf_hub(&hf_hub_io::PushHubOptions {
                source_path: path,
                repo_id: repo,
                is_dataset: dataset,
                private,
                commit_message: message,
                endpoint,
                token,
            })
            .await?;
            let mut out = io::stdout().lock();
            writeln!(
                out,
                "Pushed {} regular + {} LFS file(s) ({:.2} MiB) -> {}",
                report.regular_files,
                report.lfs_files,
                report.total_bytes as f64 / (1024.0 * 1024.0),
                report.repo_url,
            )?;
            if let Some(url) = report.commit_url {
                writeln!(out, "  commit: {url}")?;
            }
            Ok(())
        }
    }
}
