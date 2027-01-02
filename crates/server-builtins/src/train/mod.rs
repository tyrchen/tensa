//! Interactive 7-primitive Causal LM Trainer HTTP/SSE API (`/v1/train/*`), managed single-GPU
//! training jobs, unified `tensa.artifact/1` registry, Context Cartridge & Model Router workbench,
//! shared-base hyperparameter sweeps, and sandboxed PocketPy scripting workbench.
#![forbid(unsafe_code)]

mod artifacts;
mod datasets;
mod flywheel_runs;
mod jobs;
mod jobs_rl;
mod manager;
mod mounted;
mod script;
mod session_actor;
mod sessions;
mod sweep;
mod types;
mod vlm;
pub(crate) mod workbench;

use axum::{
    Router,
    routing::{delete, get, post},
};
use tensa_server::TensaServerState;

pub use self::{
    artifacts::{
        ArtifactEvalGateSummary, ArtifactFileDigest, ArtifactIntegrityStatus,
        ArtifactRegistryEntry, EvalGateStatus, PromotionRecord,
    },
    flywheel_runs::{
        FlywheelEvalComparison, FlywheelEvalGateRequest, FlywheelMountRequest,
        FlywheelRecommendedAction, FlywheelRunRecord, FlywheelStage, MountedRollbackTarget,
        StartFlywheelRunRequest,
    },
    manager::TrainSessionManager,
    script::{RunScriptRequest, RunScriptResponse, ScriptExampleTemplate},
    sweep::{CreateSweepRequest, ExplicitSweepTrialInput, SweepRecord, SweepTrial},
    types::{
        CreateSessionRequest, ExportPeftRequest, ExportPeftResponse, ForwardBackwardExampleResult,
        ForwardBackwardLoss, ForwardBackwardRequest, ForwardBackwardResponse, ForwardExampleResult,
        ForwardRequest, ForwardResponse, LoadStateRequest, OptimStepRequest, OptimStepResponse,
        PromptInput, RestoreSnapshotRequest, SampleRequest, SampleResponse, SampledCompletion,
        SaveStateRequest, SaveStateResponse, SequenceInput, SessionInfoResponse, SnapshotRequest,
        SnapshotResponse, StartTrainJobRequest, TrainEvent, TrainJobInfo, TrainManagerConfig,
    },
    vlm::StartVlmSftJobRequest,
    workbench::{RouterCandidateSpec, WorkbenchCartridgeRecord, WorkbenchRouterRecord},
};
use self::{
    artifacts::{list_train_artifacts, promote_train_artifact, rollback_train_artifact},
    datasets::{
        clean_train_dataset, list_train_presets, preview_train_dataset, synth_train_dataset,
    },
    flywheel_runs::{
        cancel_flywheel_run, delete_flywheel_run, get_flywheel_run, list_flywheel_runs,
        mount_flywheel_run, rollback_flywheel_run, run_flywheel_eval_gate, start_flywheel_run,
    },
    jobs::{
        delete_train_job, get_train_job, get_train_run_details, list_train_jobs, list_train_runs,
        pause_train_job, resume_train_job, start_train_job, train_job_events,
    },
    mounted::{
        chat_with_mounted_adapter, compare_train_job, get_mounted_adapter, merge_train_adapter,
        mount_train_job_adapter, push_train_artifact, unmount_live_adapter,
    },
    script::{list_script_examples, run_sandboxed_script},
    sessions::{
        create_session, delete_session, get_session, list_sessions, session_delete_snapshot,
        session_events, session_export, session_forward, session_forward_backward,
        session_load_state, session_optim_step, session_restore, session_sample,
        session_save_state, session_snapshot,
    },
    sweep::{create_train_sweep, get_train_sweep, list_train_sweeps},
    workbench::{
        delete_workbench_router, get_standalone_lm_models, launch_cartridge_train,
        launch_router_train, list_standalone_cartridges, list_workbench_routers,
        register_standalone_cartridge, remove_standalone_cartridge, standalone_route_query,
        upsert_workbench_router,
    },
};
pub(crate) use self::{manager::PauseControl, types::resolve_model_path_async};

/// Builds the `/v1/train/*` sub-router mounted inside [`crate::build_unified_router`].
pub fn build_train_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/train/presets", get(list_train_presets))
        .route(
            "/train/openapi.json",
            get(crate::train_extras::get_train_openapi),
        )
        .route("/train/plan", post(crate::train_extras::post_train_plan))
        .route(
            "/train/trace-import",
            post(crate::train_extras::post_trace_import),
        )
        .route("/train/artifacts", get(list_train_artifacts))
        .route("/train/artifacts/promote", post(promote_train_artifact))
        .route("/train/artifacts/rollback", post(rollback_train_artifact))
        .route(
            "/train/artifacts/verify",
            post(crate::train_extras::post_verify_artifact),
        )
        .route("/train/workbench/models", get(get_standalone_lm_models))
        .route(
            "/train/workbench/cartridges",
            get(list_standalone_cartridges).post(register_standalone_cartridge),
        )
        .route(
            "/train/workbench/cartridges/{name}",
            delete(remove_standalone_cartridge),
        )
        .route("/train/workbench/route", post(standalone_route_query))
        .route(
            "/train/workbench/routers",
            get(list_workbench_routers).post(upsert_workbench_router),
        )
        .route(
            "/train/workbench/routers/{name}",
            delete(delete_workbench_router),
        )
        .route(
            "/train/workbench/cartridge/train",
            post(launch_cartridge_train),
        )
        .route("/train/workbench/router/train", post(launch_router_train))
        .route(
            "/train/sweeps",
            post(create_train_sweep).get(list_train_sweeps),
        )
        .route("/train/sweeps/{id}", get(get_train_sweep))
        .route("/train/script/examples", get(list_script_examples))
        .route("/train/script/run", post(run_sandboxed_script))
        .route(
            "/train/worker/register",
            post(crate::train_worker::post_worker_register),
        )
        .route(
            "/train/worker/enqueue",
            post(crate::train_worker::post_worker_enqueue),
        )
        .route(
            "/train/worker/lease",
            post(crate::train_worker::post_worker_lease),
        )
        .route(
            "/train/worker/heartbeat",
            post(crate::train_worker::post_worker_heartbeat),
        )
        .route(
            "/train/worker/park",
            post(crate::train_worker::post_worker_park),
        )
        .route(
            "/train/worker/complete",
            post(crate::train_worker::post_worker_complete),
        )
        .route(
            "/train/worker/status",
            get(crate::train_worker::get_worker_status),
        )
        .route(
            "/train/universal/capabilities",
            get(crate::universal_train::get_universal_capabilities),
        )
        .route(
            "/train/universal/import/run",
            post(crate::universal_train::post_universal_import_run),
        )
        .route("/train/preview", post(preview_train_dataset))
        .route("/train/clean", post(clean_train_dataset))
        .route("/train/synth", post(synth_train_dataset))
        .route(
            "/train/synth-factory",
            post(crate::train_flywheel::post_synth_factory),
        )
        .route(
            "/train/eval-gate",
            post(crate::train_flywheel::post_eval_gate),
        )
        .route(
            "/train/audio-flywheel",
            post(crate::train_flywheel::post_audio_flywheel),
        )
        .route(
            "/train/inspect-tokens",
            post(crate::train_dx::post_inspect_tokens),
        )
        .route("/train/probe", post(crate::train_dx::post_preflight_probe))
        .route(
            "/train/export-gguf",
            post(crate::train_dx::post_export_gguf),
        )
        .route(
            "/train/curriculum-export",
            post(crate::train_dx::post_curriculum_export),
        )
        .route(
            "/train/feedback",
            post(crate::train_feedback::post_feedback).get(crate::train_feedback::list_feedback),
        )
        .route(
            "/train/feedback/{id}",
            delete(crate::train_feedback::delete_feedback),
        )
        .route(
            "/train/feedback/promote",
            post(crate::train_feedback::promote_feedback),
        )
        .route(
            "/train/flywheel/runs",
            get(list_flywheel_runs).post(start_flywheel_run),
        )
        .route(
            "/train/flywheel/runs/{id}",
            get(get_flywheel_run).delete(delete_flywheel_run),
        )
        .route(
            "/train/flywheel/runs/{id}/eval-gate",
            post(run_flywheel_eval_gate),
        )
        .route("/train/flywheel/runs/{id}/mount", post(mount_flywheel_run))
        .route(
            "/train/flywheel/runs/{id}/rollback",
            post(rollback_flywheel_run),
        )
        .route(
            "/train/flywheel/runs/{id}/cancel",
            post(cancel_flywheel_run),
        )
        .route("/train/merge", post(merge_train_adapter))
        .route("/train/push", post(push_train_artifact))
        .route("/train/runs", get(list_train_runs))
        .route("/train/runs/{id}/details", get(get_train_run_details))
        .route("/train/jobs", post(start_train_job).get(list_train_jobs))
        .route("/train/vlm/sft", post(vlm::start_vlm_sft_job))
        .route(
            "/train/jobs/{id}",
            get(get_train_job).delete(delete_train_job),
        )
        .route("/train/jobs/{id}/events", get(train_job_events))
        .route("/train/jobs/{id}/pause", post(pause_train_job))
        .route("/train/jobs/{id}/resume", post(resume_train_job))
        .route("/train/jobs/{id}/compare", post(compare_train_job))
        .route("/train/jobs/{id}/mount", post(mount_train_job_adapter))
        .route(
            "/train/mounted",
            get(get_mounted_adapter).delete(unmount_live_adapter),
        )
        .route("/train/mounted/chat", post(chat_with_mounted_adapter))
        .route("/train/sessions", post(create_session).get(list_sessions))
        .route(
            "/train/sessions/{id}",
            get(get_session).delete(delete_session),
        )
        .route("/train/sessions/{id}/events", get(session_events))
        .route(
            "/train/sessions/{id}/render",
            post(crate::train_extras::post_session_render),
        )
        .route(
            "/train/sessions/{id}/agent_rollout",
            post(crate::train_flywheel::post_session_agent_rollout),
        )
        .route("/train/sessions/{id}/forward", post(session_forward))
        .route(
            "/train/sessions/{id}/forward_backward",
            post(session_forward_backward),
        )
        .route("/train/sessions/{id}/optim_step", post(session_optim_step))
        .route("/train/sessions/{id}/sample", post(session_sample))
        .route("/train/sessions/{id}/snapshot", post(session_snapshot))
        .route("/train/sessions/{id}/restore", post(session_restore))
        .route(
            "/train/sessions/{id}/snapshots/{name}",
            delete(session_delete_snapshot),
        )
        .route("/train/sessions/{id}/save_state", post(session_save_state))
        .route("/train/sessions/{id}/load_state", post(session_load_state))
        .route("/train/sessions/{id}/export", post(session_export))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        thread,
        time::Duration,
    };

    use super::{
        manager::PauseControl,
        types::{
            WeightSelector, parse_weight_selector, resolve_output_dir, validate_identifier,
            validate_raw_path_str,
        },
    };

    #[test]
    fn test_should_validate_identifiers_and_weight_selectors() {
        assert!(validate_identifier("snap_v1-ok", "snapshot").is_ok());
        assert!(validate_identifier("", "snapshot").is_err());
        assert!(validate_identifier("../escape", "snapshot").is_err());
        assert!(validate_identifier("bad/name", "snapshot").is_err());
        assert!(validate_identifier(&"a".repeat(65), "snapshot").is_err());

        assert_eq!(
            parse_weight_selector("current").expect("current"),
            WeightSelector::Current
        );
        assert_eq!(
            parse_weight_selector("base").expect("base"),
            WeightSelector::Base
        );
        assert_eq!(
            parse_weight_selector("snapshot:step_10").expect("snap"),
            WeightSelector::Snapshot("step_10".to_owned())
        );
        assert!(parse_weight_selector("snapshot:../bad").is_err());
        assert!(parse_weight_selector("unknown").is_err());
    }

    #[test]
    fn test_should_reject_path_traversal_and_root_escape() {
        let root = tempfile::tempdir().expect("tempdir");
        assert!(validate_raw_path_str("", "outDir").is_err());
        assert!(validate_raw_path_str("a\0b", "outDir").is_err());
        assert!(validate_raw_path_str("../etc", "outDir").is_err());
        assert!(resolve_output_dir("sub/ok", "outDir", Some(root.path()), false).is_ok());
        assert!(
            resolve_output_dir("/tmp/outside_escape", "outDir", Some(root.path()), false).is_err()
        );
    }

    #[test]
    fn test_pause_control_resumes_and_cancels_without_deadlock() {
        let pause = Arc::new(PauseControl::default());
        let cancel = Arc::new(AtomicBool::new(false));

        // 1. Fast path when unpaused
        assert!(!pause.wait_if_paused(&cancel));

        // 2. Pause -> resume unblocks worker with cancelled=false
        pause.pause();
        let p1 = Arc::clone(&pause);
        let c1 = Arc::clone(&cancel);
        let h1 = thread::spawn(move || p1.wait_if_paused(&c1));
        thread::sleep(Duration::from_millis(20));
        pause.resume();
        assert!(!h1.join().expect("resume join"));

        // 3. Pause -> cancel_and_wake unblocks worker with cancelled=true
        pause.pause();
        let p2 = Arc::clone(&pause);
        let c2 = Arc::clone(&cancel);
        let h2 = thread::spawn(move || p2.wait_if_paused(&c2));
        thread::sleep(Duration::from_millis(20));
        cancel.store(true, Ordering::Release);
        pause.cancel_and_wake();
        assert!(h2.join().expect("cancel join"));
    }
}
