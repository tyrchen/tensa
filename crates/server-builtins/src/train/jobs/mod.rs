//! Managed single-GPU training job lifecycle (`/v1/train/jobs/*`) and SQLite run history
//! (`/v1/train/runs*`).
#![forbid(unsafe_code)]

mod handlers;
mod runs;

use std::{
    sync::{Arc, RwLock, atomic::AtomicBool},
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use tensa_core::Backend;
use tensa_lm_train::{
    BaseQuantMode, CausalLmConfig, CausalLmModel, DetectedDatasetKind, Fp8TrainConfig, LoraTarget,
    SftJobConfig, SftJobReport, TrainJobEvent, TrainPrecision, compute_tokenizer_fingerprint,
    count_jsonl_examples, default_tok_cache_dir, derive_auto_sft_config, detect_dataset_kind,
    estimate_auto_max_seq_len, load_or_build_tokenized_dataset, load_sft_jsonl_with_template,
    run_sft_job_dataset,
};
use tensa_server::TensaServerState;
use tokio::sync::broadcast;
use uuid::Uuid;

use self::runs::{record_train_run_finish, record_train_run_start};
pub(super) use self::{
    handlers::{
        delete_train_job, get_train_job, list_train_jobs, pause_train_job, resume_train_job,
        train_job_events,
    },
    runs::{get_train_run_details, list_train_runs},
};
use super::{
    jobs_rl::{run_studio_dpo_job, run_studio_grpo_job},
    manager::{JobHandle, PauseControl},
    types::{
        EVENT_CHANNEL_CAPACITY, MAX_INLINE_DATA_BYTES, MAX_SEQ_LEN, StartTrainJobRequest,
        TrainApiError, TrainJobInfo, parse_quant_mode, resolve_model_path_async,
        resolve_output_dir,
    },
};
use crate::hf_hub::{HfDatasetPullOptions, HfDatasetSpec, resolve_or_download_hf_dataset};

/// `POST /v1/train/jobs` — launches a background single-GPU SFT job with Auto-Config,
/// automatic held-out validation, early stopping, and Before vs After comparison reporting.
#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
pub(super) async fn start_train_job(
    State(state): State<TensaServerState>,
    Json(req): Json<StartTrainJobRequest>,
) -> Response {
    let permit = match Arc::clone(&crate::train_manager(&state).session_slots).try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return TrainApiError::capacity(format!(
                "maximum concurrent GPU training slots ({}) reached; wait for an active job or \
                 close a training session first",
                crate::train_manager(&state).config.max_sessions
            ))
            .into_response();
        }
    };

    let model_dir = match resolve_model_path_async(
        &req.model,
        &crate::train_manager(&state).config.allowed_model_roots,
    )
    .await
    {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let out_dir = match resolve_output_dir(
        &req.out_dir,
        "outDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        false,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };

    if req.data_path.is_none() && req.inline_data.is_none() {
        return TrainApiError::bad_request(
            "either `dataPath` or `inlineData` must be provided".to_owned(),
        )
        .into_response();
    }
    if let Some(ref raw) = req.inline_data
        && (raw.trim().is_empty() || raw.len() > MAX_INLINE_DATA_BYTES)
    {
        return TrainApiError::bad_request(format!(
            "`inlineData` must be non-empty and <= {MAX_INLINE_DATA_BYTES} bytes"
        ))
        .into_response();
    }
    let resolved_data_path = if let Some(ref dp) = req.data_path {
        let trimmed = dp.trim();
        if let Some(spec) = HfDatasetSpec::parse(trimmed)
            .map_err(|e| TrainApiError::bad_request(e.to_string()))
            .transpose()
        {
            match spec {
                Ok(parsed) => {
                    let opts = HfDatasetPullOptions::from_env();
                    match resolve_or_download_hf_dataset(&parsed, &opts).await {
                        Ok((local_dir, _)) => Some(local_dir),
                        Err(e) => {
                            return TrainApiError::bad_request(format!(
                                "failed to pull HuggingFace dataset `{trimmed}`: {e}"
                            ))
                            .into_response();
                        }
                    }
                }
                Err(e) => return e.into_response(),
            }
        } else {
            match resolve_output_dir(
                trimmed,
                "dataPath",
                crate::train_manager(&state)
                    .config
                    .allowed_output_root
                    .as_deref(),
                true,
            ) {
                Ok(p) => Some(p),
                Err(e) => return e.into_response(),
            }
        }
    } else {
        None
    };

    let resolved_eval_path = if let Some(ref ep) = req.eval_data_path
        && !ep.trim().is_empty()
    {
        let trimmed = ep.trim();
        if let Some(spec) = HfDatasetSpec::parse(trimmed)
            .map_err(|e| TrainApiError::bad_request(e.to_string()))
            .transpose()
        {
            match spec {
                Ok(parsed) => {
                    let opts = HfDatasetPullOptions::from_env();
                    match resolve_or_download_hf_dataset(&parsed, &opts).await {
                        Ok((local_dir, _)) => Some(local_dir),
                        Err(e) => {
                            return TrainApiError::bad_request(format!(
                                "failed to pull HuggingFace eval dataset `{trimmed}`: {e}"
                            ))
                            .into_response();
                        }
                    }
                }
                Err(e) => return e.into_response(),
            }
        } else {
            match resolve_output_dir(
                trimmed,
                "evalDataPath",
                crate::train_manager(&state)
                    .config
                    .allowed_output_root
                    .as_deref(),
                true,
            ) {
                Ok(p) => Some(p),
                Err(e) => return e.into_response(),
            }
        }
    } else {
        None
    };

    let inline_ext = match req
        .inline_format
        .as_deref()
        .unwrap_or("jsonl")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "jsonl" => "jsonl",
        "csv" => "csv",
        "tsv" => "tsv",
        "md" => "md",
        "txt" => "txt",
        other => {
            return TrainApiError::bad_request(format!(
                "unsupported `inlineFormat` `{other}` (expected jsonl, csv, tsv, md, txt)"
            ))
            .into_response();
        }
    };

    let cfg_peek = match CausalLmConfig::from_file(&model_dir.join("config.json")) {
        Ok(c) => c,
        Err(e) => {
            return TrainApiError::bad_request(format!("failed to read model config.json: {e}"))
                .into_response();
        }
    };

    let approx_rows = if let Some(ref p) = resolved_data_path {
        count_jsonl_examples(p).unwrap_or(32).max(1)
    } else {
        req.inline_data
            .as_ref()
            .map_or(32, |s| s.lines().filter(|l| !l.trim().is_empty()).count())
            .max(1)
    };
    let mut plan = derive_auto_sft_config(approx_rows, 0, cfg_peek.hidden_size);
    let mut resolved_fp8_cfg = Fp8TrainConfig::default();
    let mut explicit_precision_label: Option<String> = None;
    if let Some(ref prec_raw) = req.precision
        && !prec_raw.trim().is_empty()
    {
        match TrainPrecision::parse_with_options(prec_raw, 64, req.fp8_amax_history, req.fp8_margin)
        {
            Ok(tp) => {
                plan.quant = tp.base_quant_mode();
                resolved_fp8_cfg = tp.fp8_config();
                explicit_precision_label = Some(tp.as_str().to_owned());
            }
            Err(e) => return TrainApiError::bad_request(e.to_string()).into_response(),
        }
    } else if let Some(ref q) = req.quant {
        match parse_quant_mode(q, 64) {
            Ok(qm) => plan.quant = qm,
            Err(e) => return e.into_response(),
        }
    }
    if req.fp8 == Some(true) {
        resolved_fp8_cfg.enabled = true;
        if let Some(h) = req.fp8_amax_history {
            resolved_fp8_cfg.amax_history_len = h;
        }
        if let Some(m) = req.fp8_margin {
            resolved_fp8_cfg.margin = m;
        }
        if let Err(e) = resolved_fp8_cfg.validate() {
            return TrainApiError::bad_request(e.to_string()).into_response();
        }
        plan.quant = BaseQuantMode::Bf16;
        explicit_precision_label = Some("fp8".to_owned());
    }
    if let Some(r) = req.rank {
        if r == 0 || r > 1024 {
            return TrainApiError::bad_request("`rank` must be in 1..=1024".to_owned())
                .into_response();
        }
        plan.rank = r;
        #[allow(clippy::cast_precision_loss)]
        {
            plan.alpha = (r * 2) as f32;
        }
    }
    if let Some(ep) = req.epochs {
        if ep == 0 || ep > 100 {
            return TrainApiError::bad_request("`epochs` must be in 1..=100".to_owned())
                .into_response();
        }
        plan.epochs = ep;
    }
    if let Some(lr) = req.lr {
        if !lr.is_finite() || lr <= 0.0 || lr > 1.0 {
            return TrainApiError::bad_request("`lr` must be finite in (0, 1]".to_owned())
                .into_response();
        }
        plan.lr = lr;
    }
    if let Some(msl) = req.max_seq_len {
        if !(16..=MAX_SEQ_LEN).contains(&msl) {
            return TrainApiError::bad_request(format!(
                "`maxSeqLen` must be in 16..={MAX_SEQ_LEN}"
            ))
            .into_response();
        }
        plan.max_seq_len = msl;
    } else if let Some(ref p) = resolved_data_path
        && let Some((auto_msl, p95)) = estimate_auto_max_seq_len(p, &model_dir, 0)
    {
        plan.max_seq_len = auto_msl;
        plan.rationale = format!(
            "{} · auto max_seq_len={auto_msl} (p95={p95} tok)",
            plan.rationale
        );
    }

    // Release any previously hot-mounted inference engine before starting GPU training so VRAM is
    // never oversubscribed on single-GPU machines.
    let req_method_str = req
        .method
        .as_deref()
        .unwrap_or("auto")
        .trim()
        .to_ascii_lowercase();
    let explicit_lora_kind = match req_method_str.as_str() {
        "auto" => None,
        "sft_lora" => Some(DetectedDatasetKind::Sft),
        "dpo" => Some(DetectedDatasetKind::Dpo),
        "grpo" => Some(DetectedDatasetKind::Grpo),
        _ => None,
    };
    let mut local_track_method = match req_method_str.as_str() {
        "asr" => Some(crate::train_local_tracks::LocalTrackMethod::Asr {
            encoder_policy: req
                .encoder_policy
                .clone()
                .unwrap_or_else(|| "lora".to_owned()),
            projector_policy: req
                .projector_policy
                .clone()
                .unwrap_or_else(|| "full".to_owned()),
            llm_policy: req.llm_policy.clone().unwrap_or_else(|| "lora".to_owned()),
            kl_coef: req.kl_coef.unwrap_or(0.05).clamp(0.0, 10.0),
            rank: plan.rank,
        }),
        "reranker" => Some(crate::train_local_tracks::LocalTrackMethod::Reranker {
            num_layers: req.num_layers,
            qat_bits: req.qat_bits,
            teacher_kl_weight: req.teacher_kl_weight.unwrap_or(0.0).clamp(0.0, 10.0),
            base_score_weight: req.base_score_weight.unwrap_or(0.0).clamp(0.0, 10.0),
        }),
        _ => None,
    };
    let unified_full_method = match req_method_str.as_str() {
        "auto" | "sft_lora" | "dpo" | "grpo" | "asr" | "reranker" => None,
        "simpo" | "orpo" | "kto" => {
            return TrainApiError::bad_request(format!(
                "`method: \"{req_method_str}\"` executes via `TrainRecipeV2` on the Remote Worker \
                 Queue (`POST /v1/train/worker/enqueue`) or `tensa train run`; local Studio jobs \
                 support `auto`, `sft_lora`, `dpo`, `grpo`, `full_ft`, `full_qat`, `distill`, \
                 `asr`, and `reranker`"
            ))
            .into_response();
        }
        "full_ft" => Some(crate::train_flywheel::LocalUnifiedMethod::FullFt),
        "full_qat" => {
            let bits = req.qat_bits.unwrap_or(4);
            if !matches!(bits, 4 | 8) {
                return TrainApiError::bad_request("`qatBits` must be 4 or 8".to_owned())
                    .into_response();
            }
            Some(crate::train_flywheel::LocalUnifiedMethod::FullQat {
                bits,
                export_quantized: req.export_quantized.unwrap_or(true),
            })
        }
        "distill" => {
            let teacher_model = if let Some(ref tm) = req.teacher_model
                && !tm.trim().is_empty()
            {
                match resolve_model_path_async(
                    tm.trim(),
                    &crate::train_manager(&state).config.allowed_model_roots,
                )
                .await
                {
                    Ok(p) => Some(p),
                    Err(e) => return e.into_response(),
                }
            } else {
                None
            };
            let teacher_cache = if let Some(ref tc) = req.teacher_cache
                && !tc.trim().is_empty()
            {
                match resolve_output_dir(
                    tc.trim(),
                    "teacherCache",
                    crate::train_manager(&state)
                        .config
                        .allowed_output_root
                        .as_deref(),
                    true,
                ) {
                    Ok(p) => Some(p),
                    Err(e) => return e.into_response(),
                }
            } else {
                None
            };
            if teacher_model.is_none() && teacher_cache.is_none() {
                return TrainApiError::bad_request(
                    "`method: \"distill\"` requires `teacherModel` or `teacherCache`".to_owned(),
                )
                .into_response();
            }
            Some(crate::train_flywheel::LocalUnifiedMethod::Distill {
                teacher_model,
                teacher_cache,
            })
        }
        other => {
            return TrainApiError::bad_request(format!(
                "unsupported `method` `{other}` (expected auto, sft_lora, dpo, grpo, full_ft, \
                 full_qat, distill)"
            ))
            .into_response();
        }
    };
    if resolved_fp8_cfg.enabled
        && matches!(
            unified_full_method,
            Some(crate::train_flywheel::LocalUnifiedMethod::FullQat { .. })
        )
    {
        return TrainApiError::bad_request(
            "`precision: \"fp8\"` cannot be combined with `method: \"full_qat\"`".to_owned(),
        )
        .into_response();
    }
    let req_varlen_packing = req.varlen_packing.unwrap_or(true);

    let system_prompt = match req.system_prompt {
        Some(ref s) if s.len() > 4096 => {
            return TrainApiError::bad_request("`systemPrompt` must be <= 4096 bytes".to_owned())
                .into_response();
        }
        Some(s) => {
            let trimmed = s.trim().to_owned();
            (!trimmed.is_empty()).then_some(trimmed)
        }
        None => None,
    };
    let mut job_cfg = SftJobConfig::from_auto_plan(&plan, out_dir.clone());
    job_cfg.compare_samples = req.compare_samples.unwrap_or(3).min(8);
    job_cfg.seed = req.seed.unwrap_or(42);
    job_cfg.fp8 = resolved_fp8_cfg;
    if let Some(ref targets_spec) = req.targets
        && !targets_spec.trim().is_empty()
    {
        if let Err(e) = LoraTarget::parse_spec(targets_spec) {
            return TrainApiError::bad_request(e.to_string()).into_response();
        }
        job_cfg.targets = targets_spec.trim().to_owned();
    }
    if let Some(na) = req.neftune_alpha {
        if !na.is_finite() || !(0.0..=50.0).contains(&na) {
            return TrainApiError::bad_request("`neftuneAlpha` must be in 0..=50".to_owned())
                .into_response();
        }
        job_cfg.neftune_alpha = na;
    }
    if let Some(ref raw_init) = req.init_adapter
        && !raw_init.trim().is_empty()
    {
        match resolve_output_dir(
            raw_init.trim(),
            "initAdapter",
            crate::train_manager(&state)
                .config
                .allowed_output_root
                .as_deref(),
            true,
        ) {
            Ok(p) => job_cfg.init_adapter = Some(p),
            Err(e) => return e.into_response(),
        }
    }

    if let Ok(mut g) = crate::train_manager(&state).mounted.write() {
        *g = None;
    }
    let reclaimed_inference = state.models.unload_all_idle().await;
    if reclaimed_inference > 0 {
        tracing::info!(
            reclaimed_inference,
            "unloaded idle inference models before launching local training job"
        );
    }

    let quant_str = if unified_full_method.is_some() || resolved_fp8_cfg.enabled {
        "bf16".to_owned()
    } else {
        match plan.quant {
            BaseQuantMode::Bf16 => "bf16",
            BaseQuantMode::Q8 { .. } => "q8",
            BaseQuantMode::Q4 { .. } => "q4",
            BaseQuantMode::DynamicQ4 { .. } => "dynamic_q4",
        }
        .to_owned()
    };
    let precision_str = explicit_precision_label.unwrap_or_else(|| quant_str.clone());
    let effective_rank = if unified_full_method.is_some() {
        0
    } else {
        plan.rank
    };

    let job_id = format!("job_{}", Uuid::new_v4().simple());
    let created_at_unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let initial_info = TrainJobInfo {
        job_id: job_id.clone(),
        status: "running".to_owned(),
        phase: "loading_model".to_owned(),
        phase_detail: Some(format!("Loading {} weights onto GPU…", req.model.trim())),
        model: model_dir.display().to_string(),
        out_dir: out_dir.display().to_string(),
        quant: quant_str,
        precision: precision_str,
        fp8_telemetry: None,
        rank: effective_rank,
        epochs: plan.epochs,
        current_epoch: 0,
        step: 0,
        total_steps: 0,
        progress: 0.0,
        train_nll: None,
        val_nll: None,
        best_val_nll: None,
        tokens_per_sec: None,
        elapsed_secs: Some(0.0),
        eta_secs: None,
        rationale: plan.rationale.clone(),
        created_at_unix_s,
        report: None,
        error: None,
    };

    let state_arc = Arc::new(RwLock::new(initial_info.clone()));
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let pause_ctrl = Arc::new(PauseControl::default());
    let (events_tx, _) = broadcast::channel::<TrainJobEvent>(EVENT_CHANNEL_CAPACITY);

    crate::train_manager(&state).jobs.insert(
        job_id.clone(),
        JobHandle {
            state: Arc::clone(&state_arc),
            cancel: Arc::clone(&cancel_flag),
            pause_ctrl: Arc::clone(&pause_ctrl),
            events: events_tx.clone(),
        },
    );

    let inline_data = req.inline_data;
    let reward_spec = req.reward;
    let req_model_label = req.model.clone();
    let quant_label_for_db = initial_info.quant.clone();
    let job_id_for_db = job_id.clone();

    let spawn_res = thread::Builder::new()
        .name(format!("tensa-train-job-{job_id}"))
        .spawn(move || {
            let _permit = permit;
            let run = (|| -> Result<SftJobReport, String> {
                let data_file = if let Some(p) = resolved_data_path {
                    p
                } else {
                    let raw = inline_data.as_deref().unwrap_or("");
                    std::fs::create_dir_all(&out_dir)
                        .map_err(|e| format!("failed to create output dir: {e}"))?;
                    let f = out_dir.join(format!("uploaded_data.{inline_ext}"));
                    std::fs::write(&f, raw)
                        .map_err(|e| format!("failed to write uploaded dataset: {e}"))?;
                    f
                };

                let kind = explicit_lora_kind.unwrap_or_else(|| {
                    detect_dataset_kind(&data_file).unwrap_or(DetectedDatasetKind::Sft)
                });
                let mode_tag = if let Some(ref um) = unified_full_method {
                    match um {
                        crate::train_flywheel::LocalUnifiedMethod::FullFt => "studio_full_ft",
                        crate::train_flywheel::LocalUnifiedMethod::FullQat { .. } => {
                            "studio_full_qat"
                        }
                        crate::train_flywheel::LocalUnifiedMethod::Distill { .. } => {
                            "studio_distill"
                        }
                    }
                } else {
                    match kind {
                        DetectedDatasetKind::Dpo => "studio_dpo",
                        DetectedDatasetKind::Grpo => "studio_grpo",
                        _ => "studio_sft",
                    }
                };
                record_train_run_start(
                    &job_id_for_db,
                    mode_tag,
                    &req_model_label,
                    &quant_label_for_db,
                    if unified_full_method.is_some() {
                        0
                    } else {
                        plan.rank
                    },
                    &out_dir,
                );

                let backend = Arc::new(
                    tensa::DefaultBackend::open()
                        .map_err(|e| format!("GPU backend init failed: {e}"))?,
                );
                let job_started = Instant::now();

                if local_track_method.is_none() && req_method_str == "auto" {
                    if kind == DetectedDatasetKind::Asr {
                        local_track_method =
                            Some(crate::train_local_tracks::LocalTrackMethod::Asr {
                                encoder_policy: "lora".to_owned(),
                                projector_policy: "full".to_owned(),
                                llm_policy: "lora".to_owned(),
                                kl_coef: 0.05,
                                rank: plan.rank,
                            });
                    } else if kind == DetectedDatasetKind::Reranker {
                        local_track_method =
                            Some(crate::train_local_tracks::LocalTrackMethod::Reranker {
                                num_layers: req.num_layers,
                                qat_bits: req.qat_bits,
                                teacher_kl_weight: req.teacher_kl_weight.unwrap_or(0.0),
                                base_score_weight: req.base_score_weight.unwrap_or(0.0),
                            });
                    }
                }
                if let Some(ref lt) = local_track_method {
                    return crate::train_local_tracks::run_studio_local_track_job(
                        backend,
                        &model_dir,
                        &req_model_label,
                        &data_file,
                        resolved_eval_path.as_deref(),
                        &out_dir,
                        lt,
                        plan.epochs,
                        plan.lr,
                        plan.max_seq_len,
                        job_started,
                        &state_arc,
                        &events_tx,
                        cancel_flag.as_ref(),
                        pause_ctrl.as_ref(),
                    );
                }

                if let Some(ref um) = unified_full_method {
                    return crate::train_flywheel::run_studio_full_or_distill_job(
                        backend,
                        &model_dir,
                        &data_file,
                        resolved_eval_path.as_deref(),
                        &out_dir,
                        um,
                        plan.epochs,
                        plan.lr,
                        resolved_fp8_cfg,
                        req_varlen_packing,
                        plan.max_seq_len,
                        system_prompt.as_deref(),
                        job_started,
                        &state_arc,
                        &events_tx,
                        cancel_flag.as_ref(),
                        pause_ctrl.as_ref(),
                    );
                }

                let model = Arc::new(
                    CausalLmModel::load_with_quant(backend, &model_dir, plan.quant)
                        .map_err(|e| format!("model load failed: {e}"))?
                        .with_system_prompt(system_prompt.as_deref()),
                );
                let eos = model.config().eos_token_ids.first().copied();
                if let Ok(mut guard) = state_arc.write() {
                    guard.phase = "tokenizing".to_owned();
                    guard.phase_detail =
                        Some("Tokenizing dataset & preparing zero-copy mmap cache…".to_owned());
                }

                match kind {
                    DetectedDatasetKind::Dpo => run_studio_dpo_job(
                        model,
                        &data_file,
                        resolved_eval_path.as_deref(),
                        &out_dir,
                        &req_model_label,
                        &quant_label_for_db,
                        &job_cfg,
                        plan.max_seq_len,
                        eos,
                        job_started,
                        &state_arc,
                        &events_tx,
                        cancel_flag.as_ref(),
                        pause_ctrl.as_ref(),
                    ),
                    DetectedDatasetKind::Grpo => run_studio_grpo_job(
                        model,
                        &data_file,
                        resolved_eval_path.as_deref(),
                        &out_dir,
                        &req_model_label,
                        &quant_label_for_db,
                        &job_cfg,
                        plan.max_seq_len,
                        reward_spec.as_deref(),
                        job_started,
                        &state_arc,
                        &events_tx,
                        cancel_flag.as_ref(),
                        pause_ctrl.as_ref(),
                    ),
                    _ => {
                        let tok_hash = compute_tokenizer_fingerprint(&model_dir);
                        let (tok_ds, _, _) = load_or_build_tokenized_dataset(
                            &data_file,
                            &default_tok_cache_dir(),
                            model.tokenizer(),
                            &tok_hash,
                            model.chat_template(),
                            &tok_hash,
                            eos,
                            plan.max_seq_len,
                        )
                        .map_err(|e| format!("dataset load failed: {e}"))?;
                        let explicit_eval = match resolved_eval_path {
                            Some(ref ep) => Some(
                                load_sft_jsonl_with_template(
                                    ep,
                                    model.tokenizer(),
                                    model.chat_template(),
                                    eos,
                                    plan.max_seq_len,
                                )
                                .map_err(|e| format!("eval dataset load failed: {e}"))?,
                            ),
                            None => None,
                        };
                        let mut eff_cfg = job_cfg.clone();
                        if explicit_eval.is_some() {
                            eff_cfg.val_ratio = 0.0;
                        }

                        let state_cb = Arc::clone(&state_arc);
                        let tx_cb = events_tx.clone();
                        let pause_cb = Arc::clone(&pause_ctrl);
                        let cancel_cb = Arc::clone(&cancel_flag);
                        run_sft_job_dataset(
                            model,
                            &tok_ds,
                            explicit_eval.as_deref(),
                            &eff_cfg,
                            cancel_flag.as_ref(),
                            move |ev| {
                                let is_terminal = matches!(ev, TrainJobEvent::Completed { .. });
                                let cancelled_now = if is_terminal {
                                    false
                                } else {
                                    pause_cb.wait_if_paused(cancel_cb.as_ref())
                                };
                                if let Ok(mut guard) = state_cb.write() {
                                    let elapsed = job_started.elapsed().as_secs_f64();
                                    guard.elapsed_secs = Some(elapsed);
                                    let can_update_phase =
                                        !cancelled_now && guard.status == "running";
                                    match &ev {
                                        TrainJobEvent::Started {
                                            total_steps,
                                            epochs,
                                            ..
                                        } => {
                                            if can_update_phase {
                                                guard.phase = "training".to_owned();
                                                guard.phase_detail = Some(format!(
                                                    "Training started ({epochs} passes, \
                                                     {total_steps} steps)…"
                                                ));
                                            }
                                            guard.total_steps = *total_steps;
                                            guard.epochs = *epochs;
                                        }
                                        TrainJobEvent::Step {
                                            epoch,
                                            epochs,
                                            step,
                                            total_steps,
                                            progress,
                                            train_nll,
                                            tok_per_sec,
                                            fp8,
                                            ..
                                        } => {
                                            if can_update_phase {
                                                guard.phase = "training".to_owned();
                                                guard.phase_detail = Some(format!(
                                                    "Pass {epoch}/{epochs} · Step \
                                                     {step}/{total_steps}"
                                                ));
                                            }
                                            guard.current_epoch = *epoch;
                                            guard.step = *step;
                                            guard.total_steps = *total_steps;
                                            guard.progress = *progress;
                                            guard.train_nll = Some(*train_nll);
                                            guard.tokens_per_sec = Some(*tok_per_sec);
                                            if fp8.is_some() {
                                                guard.fp8_telemetry = *fp8;
                                            }
                                            if *progress > 0.02 && *progress < 1.0 {
                                                guard.eta_secs = Some(
                                                    (elapsed * (1.0 - *progress) / *progress)
                                                        .max(0.0),
                                                );
                                            } else {
                                                guard.eta_secs = Some(0.0);
                                            }
                                        }
                                        TrainJobEvent::Eval {
                                            epoch,
                                            epochs,
                                            val_nll,
                                            best_val_nll,
                                            ..
                                        } => {
                                            if can_update_phase {
                                                guard.phase = "evaluating".to_owned();
                                                guard.phase_detail = Some(format!(
                                                    "Checked held-out validation (pass \
                                                     {epoch}/{epochs})"
                                                ));
                                            }
                                            guard.current_epoch = *epoch;
                                            guard.val_nll = Some(*val_nll);
                                            guard.best_val_nll = Some(*best_val_nll);
                                        }
                                        TrainJobEvent::Comparison { .. } => {
                                            if can_update_phase {
                                                guard.phase = "evaluating".to_owned();
                                                guard.phase_detail = Some(
                                                    "Generating Before vs After comparison \
                                                     samples…"
                                                        .to_owned(),
                                                );
                                            }
                                            guard.eta_secs = Some(0.0);
                                        }
                                        TrainJobEvent::Paused | TrainJobEvent::Resumed => {}
                                        TrainJobEvent::Completed { .. } => {
                                            guard.phase = "completed".to_owned();
                                            guard.phase_detail = None;
                                            guard.eta_secs = Some(0.0);
                                        }
                                    }
                                }
                                let _ = tx_cb.send(ev);
                            },
                        )
                        .map_err(|e| e.to_string())
                    }
                }
            })();

            if let Ok(mut guard) = state_arc.write() {
                match run {
                    Ok(report) => {
                        guard.status = if report.cancelled {
                            "cancelled".to_owned()
                        } else {
                            "completed".to_owned()
                        };
                        guard.phase = guard.status.clone();
                        guard.phase_detail = None;
                        guard.progress = if report.cancelled {
                            guard.progress
                        } else {
                            1.0
                        };
                        record_train_run_finish(
                            &job_id_for_db,
                            if report.cancelled {
                                "failed"
                            } else {
                                "succeeded"
                            },
                            &serde_json::json!({
                                "initialTrainNll": report.initial_train_nll,
                                "finalTrainNll": report.final_train_nll,
                                "bestValNll": report.best_val_nll,
                                "elapsedSecs": report.elapsed_secs,
                                "stepsCompleted": report.steps_completed,
                            }),
                        );
                        if report.fp8_telemetry.is_some() {
                            guard.fp8_telemetry = report.fp8_telemetry;
                        }
                        guard.report = Some(report);
                    }
                    Err(err) => {
                        record_train_run_finish(
                            &job_id_for_db,
                            "failed",
                            &serde_json::json!({ "error": err }),
                        );
                        guard.status = "failed".to_owned();
                        guard.phase = "failed".to_owned();
                        guard.phase_detail = None;
                        guard.error = Some(err);
                    }
                }
            }
        });

    if let Err(err) = spawn_res {
        crate::train_manager(&state).jobs.remove(&job_id);
        return TrainApiError::internal(format!("failed to spawn train job thread: {err}"))
            .into_response();
    }

    (StatusCode::CREATED, Json(initial_info)).into_response()
}
