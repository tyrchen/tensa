#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use clap::Parser;

use super::super::*;

#[derive(Debug, Parser)]
struct TestCli {
    #[command(flatten)]
    train: TrainArgs,
}

#[test]
fn test_should_parse_phase2_cli_subcommands_full_dus_merge_and_run_v2() {
    let cli_full = TestCli::try_parse_from([
        "tensa",
        "full",
        "--model",
        "qwen3-0.6b",
        "--data",
        "train.jsonl",
        "--out",
        "out_full",
        "--qat-bits",
        "4",
        "--qat-group-size",
        "64",
        "--export-quantized",
        "--sync-audit",
    ])
    .expect("parse full");
    match cli_full.train.mode {
        TrainMode::Full(a) => {
            assert_eq!(a.qat_bits, Some(4));
            assert_eq!(a.qat_group_size, 64);
            assert!(a.export_quantized);
            assert!(a.sync_audit);
        }
        other => panic!("expected Full, got {other:?}"),
    }

    let cli_dus = TestCli::try_parse_from([
        "tensa",
        "dus",
        "--model",
        "qwen3-0.6b",
        "--target-layers",
        "32",
        "--out",
        "out_dus",
        "--verify-step0-identity",
    ])
    .expect("parse dus");
    match cli_dus.train.mode {
        TrainMode::Dus(a) => {
            assert_eq!(a.target_layers, 32);
            assert!(a.verify_step0_identity);
        }
        other => panic!("expected Dus, got {other:?}"),
    }

    let cli_merge = TestCli::try_parse_from([
        "tensa",
        "merge",
        "--method",
        "ties",
        "--model",
        "base_dir",
        "--inputs",
        "ckpt_a,ckpt_b",
        "--weights",
        "0.5,0.5",
        "--density",
        "0.2",
        "--out",
        "merged_out",
    ])
    .expect("parse merge ties");
    match cli_merge.train.mode {
        TrainMode::Merge(a) => {
            assert_eq!(a.method, "ties");
            assert_eq!(a.inputs.len(), 2);
            assert_eq!(a.weights, vec![0.5, 0.5]);
        }
        other => panic!("expected Merge, got {other:?}"),
    }

    // Silent V1 -> V2 dry-run & plan-json via `run_train_from_config`
    let tmp = tempfile::tempdir().expect("tmp");
    let v2_path = tmp.path().join("v2.yaml");
    std::fs::write(
        &v2_path,
        "schemaVersion: 2\nmethod: full_qat\nmodel:\n  path: qwen3-0.6b\nprecision:\n  dtype: \
         bf16\n  qat:\n    defaultScheme:\n      bits: 4\n      groupSize: 64\n      scheme: \
         mlxAffine\ndata:\n  trainPath: train.jsonl\ntrain:\n  out: ./out\n  epochs: 1\n  batch: \
         2\n",
    )
    .expect("write v2");
    run_train_from_config(TrainRunConfigArgs {
        config: v2_path.clone(),
        dry_run: true,
        plan_json: false,
    })
    .expect("v2 dry_run");
    run_train_from_config(TrainRunConfigArgs {
        config: v2_path,
        dry_run: false,
        plan_json: true,
    })
    .expect("v2 plan_json");
}

#[test]
fn test_should_parse_asr_and_reranker_cli_and_studio_v2_recipes_dry_run() {
    let cli_asr = TestCli::try_parse_from([
        "tensa",
        "asr",
        "--model",
        "Qwen/Qwen3-ASR-0.6B",
        "--arch",
        "aut-asr",
        "--data",
        "asr.jsonl",
        "--out",
        "out_asr",
        "--encoder-policy",
        "lora",
        "--projector-policy",
        "full",
        "--llm-policy",
        "dora",
        "--kl-coef",
        "0.15",
        "--dry-run",
    ])
    .expect("parse asr");
    match cli_asr.train.mode {
        TrainMode::Asr(a) => {
            assert_eq!(a.arch, "aut-asr");
            assert_eq!(a.encoder_policy, "lora");
            assert_eq!(a.projector_policy, "full");
            assert_eq!(a.llm_policy, "dora");
            assert!((a.kl_coef - 0.15).abs() < 1e-6);
            assert!(a.dry_run);
        }
        other => panic!("expected Asr, got {other:?}"),
    }

    let cli_rr = TestCli::try_parse_from([
        "tensa",
        "reranker",
        "--model",
        "qwen3-0.6b",
        "--data",
        "rerank.jsonl",
        "--out",
        "out_rr",
        "--num-layers",
        "6",
        "--teacher-kl-coef",
        "0.25",
        "--base-score-weight",
        "0.1",
        "--qat-bits",
        "4",
        "--dry-run",
    ])
    .expect("parse reranker");
    match cli_rr.train.mode {
        TrainMode::Reranker(a) => {
            assert_eq!(a.num_layers, Some(6));
            assert_eq!(a.qat_bits, Some(4));
            assert!((a.teacher_kl_coef - 0.25).abs() < 1e-6);
            assert!((a.base_score_weight - 0.1).abs() < 1e-6);
            assert!(a.dry_run);
        }
        other => panic!("expected Reranker, got {other:?}"),
    }

    // Exact JSON shape emitted by Studio `buildTrainRecipeV2` for `asr` and `reranker`.
    let tmp = tempfile::tempdir().expect("tmp");
    let asr_data = tmp.path().join("asr.jsonl");
    std::fs::write(&asr_data, "{\"audio\":\"a.wav\",\"text\":\"hi\"}\n").expect("write");
    let asr_recipe = tmp.path().join("studio_asr.json");
    std::fs::write(
        &asr_recipe,
        serde_json::json!({
            "schemaVersion": 2,
            "method": "asr",
            "model": {
                "path": "Qwen/Qwen3-ASR-0.6B",
                "family": "aut-asr",
                "rank": 16,
                "submodules": {
                    "audio_tower": "lora",
                    "projector": "full",
                    "llm": "dora"
                }
            },
            "precision": { "dtype": "bf16" },
            "losses": [
                { "kind": "anchorSelfKl", "weight": 0.1, "temperature": 1.0 }
            ],
            "data": {
                "trainPath": asr_data.display().to_string(),
                "format": "audio"
            },
            "train": {
                "out": tmp.path().join("out_asr").display().to_string(),
                "epochs": 2,
                "exportQuantized": false
            }
        })
        .to_string(),
    )
    .expect("write asr recipe");
    run_train_from_config(TrainRunConfigArgs {
        config: asr_recipe,
        dry_run: true,
        plan_json: false,
    })
    .expect("studio asr recipe dry_run");

    let rr_data = tmp.path().join("rerank.jsonl");
    std::fs::write(
        &rr_data,
        "{\"context\":\"c\",\"query\":\"q\",\"candidates\":[\"a\",\"b\"],\"gold_idx\":0}\n",
    )
    .expect("write");
    let rr_recipe = tmp.path().join("studio_reranker.json");
    std::fs::write(
        &rr_recipe,
        serde_json::json!({
            "schemaVersion": 2,
            "method": "reranker",
            "model": {
                "path": "qwen3-0.6b",
                "numLayers": 6
            },
            "precision": {
                "dtype": "bf16",
                "qat": {
                    "defaultScheme": { "scheme": "mlxAffine", "bits": 4, "groupSize": 64 },
                    "rules": [],
                    "warmupSteps": 0,
                    "clipGradOutsideRange": false
                }
            },
            "losses": [
                {
                    "kind": "listwiseRerank",
                    "weight": 1.0,
                    "teacherKlWeight": 0.2,
                    "temperature": 1.5,
                    "baseScoreWeight": 0.1
                }
            ],
            "data": {
                "trainPath": rr_data.display().to_string(),
                "maxSeqLen": 256
            },
            "train": {
                "out": tmp.path().join("out_rr").display().to_string(),
                "epochs": 2,
                "exportQuantized": false
            }
        })
        .to_string(),
    )
    .expect("write rr recipe");
    run_train_from_config(TrainRunConfigArgs {
        config: rr_recipe,
        dry_run: true,
        plan_json: false,
    })
    .expect("studio reranker recipe dry_run");
}
