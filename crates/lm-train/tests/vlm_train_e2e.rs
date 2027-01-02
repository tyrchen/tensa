//! Comprehensive E2E integration tests for the Generic VLM Multimodal Training Engine
//! (`VisionTowerEncoder`, `vlm_data`, `VlmSftTrainer`, `tensa.artifact/1` export, precision
//! matrix, security boundary rejections, and Metal/CUDA device parity).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::disallowed_methods)]

use std::{fs, path::Path, sync::Arc};

use tensa_core::Backend;
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    ARTIFACT_MANIFEST_FILE, ARTIFACT_SCHEMA_V1, ArtifactVerifyOptions, ChatTemplate,
    Fp8TrainConfig, ImagePreprocessConfig, LlmTrainPolicy, LmTrainError, ProjectorTrainPolicy,
    TrainPrecision, VisionArchKind, VisionTrainPolicy, VlmDataConfig, VlmModelSpec, VlmSftConfig,
    VlmSftExample, VlmSftTrainer, VlmSubmoduleConfig, encode_rgb8_png, format_vlm_colt_metric_line,
    load_vlm_sft_jsonl, parse_vlm_jsonl_line, verify_artifact_dir,
};
use tensa_ops::CCE_IGNORE_INDEX;
use tensa_tensor::Device;

fn cpu_device() -> Device<CpuContext> {
    let backend = Arc::new(CpuContext::open().expect("open CPU backend"));
    Device::new(backend).expect("create CPU device")
}

fn write_synthetic_png(path: &Path, width: u32, height: u32, r: u8, g: u8, b: u8) {
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for y in 0..height {
        for x in 0..width {
            rgb.push(r.wrapping_add((x * 7) as u8));
            rgb.push(g.wrapping_add((y * 11) as u8));
            rgb.push(b);
        }
    }
    let bytes = encode_rgb8_png(width, height, &rgb).expect("encode synthetic PNG");
    fs::write(path, bytes).expect("write PNG file");
}

fn encode_base64_std(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map_or(0, u32::from);
        let b2 = chunk.get(2).copied().map_or(0, u32::from);
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn create_synthetic_vlm_dataset(
    dir: &Path,
    spec: &VlmModelSpec,
) -> (std::path::PathBuf, Vec<VlmSftExample>) {
    write_synthetic_png(&dir.join("red.png"), 8, 8, 220, 20, 20);
    write_synthetic_png(&dir.join("blue.png"), 8, 8, 20, 40, 230);

    let line1 = serde_json::json!({
        "messages": [
            {"role": "system", "content": "Be concise."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "red.png"}},
                    {"type": "text", "text": "What color is this?"}
                ]
            },
            {"role": "assistant", "content": "red square"}
        ]
    });
    let line2 = serde_json::json!({
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "blue.png"},
                    {"type": "text", "text": "Color?"}
                ]
            },
            {"role": "assistant", "content": [{"type": "text", "text": "blue square"}]}
        ]
    });
    let jsonl_path = dir.join("train.jsonl");
    fs::write(&jsonl_path, format!("{line1}\n{line2}\n")).expect("write train.jsonl");

    let data_cfg = spec.data_config(64, 512, 4);
    let examples = load_vlm_sft_jsonl(&jsonl_path, dir, None, &data_cfg).expect("load VLM dataset");
    (jsonl_path, examples)
}

fn assert_assistant_only_loss_mask(ex: &VlmSftExample, image_token_id: u32) {
    assert_eq!(ex.input_ids.len(), ex.targets.len());
    assert!(ex.supervised_tokens > 0);
    assert_eq!(ex.targets[ex.seq_len() - 1], CCE_IGNORE_INDEX);

    // Every image placeholder span and every token predicting an image placeholder MUST be masked!
    for sp in &ex.image_spans {
        for pos in sp.start_token..(sp.start_token + sp.num_tokens) {
            assert_eq!(ex.input_ids[pos], image_token_id);
            assert_eq!(
                ex.targets[pos], CCE_IGNORE_INDEX,
                "image placeholder token at pos {pos} must not be supervised"
            );
            if pos > 0 {
                assert_eq!(
                    ex.targets[pos - 1],
                    CCE_IGNORE_INDEX,
                    "position predicting image placeholder at {pos} must be masked"
                );
            }
        }
    }
    for &t in &ex.targets {
        assert_ne!(t, image_token_id);
    }
}

#[test]
fn test_should_train_frozen_vision_full_projector_lora_llm_and_seal_artifact() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dev = cpu_device();
    let spec = VlmModelSpec::nano(VisionArchKind::Qwen2_5Vl, 256);
    let (_jsonl, examples) = create_synthetic_vlm_dataset(tmp.path(), &spec);

    for ex in &examples {
        assert_assistant_only_loss_mask(ex, spec.image_token_id);
    }

    let cfg = VlmSftConfig {
        submodules: VlmSubmoduleConfig {
            vision_policy: VisionTrainPolicy::Frozen,
            projector_policy: ProjectorTrainPolicy::Full,
            llm_policy: LlmTrainPolicy::Lora {
                rank: 4,
                alpha: 8.0,
            },
            vision_lr_scale: 0.1,
            projector_lr_scale: 2.0,
            llm_lr_scale: 1.0,
            ..VlmSubmoduleConfig::default()
        },
        precision: TrainPrecision::Bf16,
        lr: 1e-2,
        epochs: 10,
        grad_accum: 2,
        max_grad_norm: 1.0,
        seed: 7,
        base_model_id: Some("nano/qwen2.5-vl".to_owned()),
        ..VlmSftConfig::default()
    };

    let trainer = VlmSftTrainer::new(&dev, spec.clone(), cfg).expect("init trainer");

    // Snapshot frozen vision weights and trainable projector/LoRA weights before training.
    let vision_before: Vec<(String, Vec<f32>)> = trainer
        .vision_parameters()
        .into_iter()
        .map(|(k, p)| (k, p.data().to_vec_f32().expect("read vision")))
        .collect();
    let proj_before: Vec<(String, Vec<f32>)> = trainer
        .projector_parameters()
        .into_iter()
        .map(|(k, p)| (k, p.data().to_vec_f32().expect("read proj")))
        .collect();
    let lora_b_before: Vec<(String, Vec<f32>)> = trainer
        .llm_parameters()
        .into_iter()
        .filter(|(k, _)| k.ends_with(".lora_b"))
        .map(|(k, p)| (k, p.data().to_vec_f32().expect("read lora_b")))
        .collect();

    // Verify single-step backward produces ZERO gradients on every frozen vision parameter!
    let (loss_var, sup) = trainer.compute_sft_loss(&examples[0]).expect("sft loss");
    assert!(sup > 0);
    loss_var.backward().expect("backward");
    for (name, param) in trainer.vision_parameters() {
        assert!(
            param.grad().is_none(),
            "frozen vision parameter `{name}` must have ZERO gradient (no_grad fast-path)"
        );
    }

    let mut step_losses = Vec::new();
    let mut colt_lines = Vec::new();
    let report = trainer
        .fit_with_control(
            &examples,
            |m| {
                step_losses.push(m.loss);
                colt_lines.push(format_vlm_colt_metric_line("vlm_sft", m));
            },
            |_| {},
            || false,
        )
        .expect("fit frozen vision");

    assert!(report.steps_completed >= 10);
    assert!(report.initial_loss.is_finite());
    assert!(report.final_loss.is_finite());
    assert!(
        report.final_loss < report.initial_loss * 0.80,
        "expected strong loss decrease: initial={}, final={}, curve={step_losses:?}",
        report.initial_loss,
        report.final_loss
    );
    // Verify strictly monotonic convergence across all steps.
    for w in step_losses.windows(2) {
        assert!(
            w[1] <= w[0] + 1e-4,
            "expected monotonic loss decrease across steps, got curve={step_losses:?}"
        );
    }

    // Verify CTTP v1 `@@colt-metric` JSON format.
    assert!(!colt_lines.is_empty());
    let first_colt = colt_lines[0]
        .strip_prefix("@@colt-metric ")
        .expect("@@colt-metric prefix");
    let parsed_colt: serde_json::Value = serde_json::from_str(first_colt).expect("valid JSON");
    assert_eq!(parsed_colt["phase"], "vlm_sft");
    assert_eq!(parsed_colt["vision_policy"], "frozen");
    assert!(parsed_colt["tok_per_sec"].as_f64().is_some());
    assert!(parsed_colt["img_per_sec"].as_f64().is_some());

    // Frozen vision weights MUST remain bit-for-bit identical.
    for (name, before_vals) in vision_before {
        let after_vals = trainer.vision_parameters()[&name]
            .data()
            .to_vec_f32()
            .expect("read vision after");
        assert_eq!(
            before_vals, after_vals,
            "frozen vision weight `{name}` must not change"
        );
    }

    // Projector and LLM LoRA B weights MUST have non-zero updates.
    let proj_delta: f32 = proj_before
        .iter()
        .map(|(k, b)| {
            let a = trainer.projector_parameters()[k]
                .data()
                .to_vec_f32()
                .expect("read proj after");
            b.iter().zip(&a).map(|(x, y)| (x - y).abs()).sum::<f32>()
        })
        .sum();
    assert!(
        proj_delta > 1e-4,
        "projector must update: delta={proj_delta}"
    );

    let lora_delta: f32 = lora_b_before
        .iter()
        .map(|(k, b)| {
            let a = trainer.llm_parameters()[k]
                .data()
                .to_vec_f32()
                .expect("read lora_b after");
            b.iter().zip(&a).map(|(x, y)| (x - y).abs()).sum::<f32>()
        })
        .sum();
    assert!(
        lora_delta > 1e-4,
        "LLM LoRA must update: delta={lora_delta}"
    );

    // Export and strictly verify sealed `tensa.artifact/1` bundle!
    let out_dir = tmp.path().join("sealed_vlm_adapter");
    let tpl = ChatTemplate::fallback_chatml();
    let export = trainer
        .export_artifact(&out_dir, Some(&tpl), None, None)
        .expect("export sealed artifact");
    assert_eq!(export.manifest_schema, ARTIFACT_SCHEMA_V1);
    assert_eq!(export.weights_file, "adapter_model.safetensors");
    assert!(out_dir.join(ARTIFACT_MANIFEST_FILE).is_file());
    assert!(out_dir.join("adapter_config.json").is_file());

    let verify_report = verify_artifact_dir(
        &out_dir,
        &ArtifactVerifyOptions {
            strict: true,
            expected_template: Some(tpl),
            expected_tokenizer_sha256: None,
            expected_model_type: Some(spec.model_type),
        },
    )
    .expect("verify tensa.artifact/1");
    assert!(verify_report.verified);
    assert!(verify_report.probe_verified);
}

#[test]
fn test_should_propagate_gradients_through_vision_lora_and_vision_full() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dev = cpu_device();

    // 1. Vision LoRA + Projector Full + LLM LoRA (Qwen3-VL + inline base64 PNG!)
    let spec_q3 = VlmModelSpec::nano(VisionArchKind::Qwen3Vl, 256);
    let png_bytes = encode_rgb8_png(8, 8, &[90_u8; 8 * 8 * 3]).expect("encode png");
    let data_uri = format!("data:image/png;base64,{}", encode_base64_std(&png_bytes));
    let line = serde_json::json!({
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": "describe"}
                ]
            },
            {"role": "assistant", "content": "dark tile"}
        ]
    })
    .to_string();
    let data_cfg = spec_q3.data_config(64, 512, 4);
    let ex = parse_vlm_jsonl_line(&line, tmp.path(), None, &data_cfg).expect("parse data URI");

    let cfg_lora = VlmSftConfig {
        submodules: VlmSubmoduleConfig {
            vision_policy: VisionTrainPolicy::Lora {
                rank: 4,
                alpha: 8.0,
            },
            projector_policy: ProjectorTrainPolicy::Full,
            llm_policy: LlmTrainPolicy::Lora {
                rank: 4,
                alpha: 8.0,
            },
            ..VlmSubmoduleConfig::default()
        },
        lr: 1e-2,
        epochs: 3,
        grad_checkpoint: true,
        ..VlmSftConfig::default()
    };
    let trainer_lora = VlmSftTrainer::new(&dev, spec_q3, cfg_lora).expect("init vision lora");

    let (loss_var, _) = trainer_lora.compute_sft_loss(&ex).expect("loss");
    loss_var.backward().expect("backward");
    let vision_lora_grad_norm: f32 = trainer_lora
        .vision_parameters()
        .iter()
        .filter(|(k, _)| k.ends_with(".lora_b") || k.ends_with(".lora_a"))
        .filter_map(|(_, p)| p.grad())
        .map(|g| {
            g.to_vec_f32()
                .expect("grad")
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
        })
        .sum::<f32>()
        .sqrt();
    assert!(
        vision_lora_grad_norm > 1e-6,
        "expected non-zero gradient flow into Vision Tower LoRA adapters, got \
         {vision_lora_grad_norm}"
    );
    // Base frozen vision weights under Vision LoRA must STILL have zero gradient.
    for (k, p) in trainer_lora.vision_parameters() {
        if k.ends_with(".weight") {
            assert!(
                p.grad().is_none(),
                "base vision weight `{k}` must stay frozen under VisionTrainPolicy::Lora"
            );
        }
    }

    // 2. Vision Full + Projector Full + LLM Full (Gemma3/SigLIP2 + Pixtral architectures)
    for arch in [VisionArchKind::Gemma3Siglip, VisionArchKind::PixtralLlava] {
        let spec = VlmModelSpec::nano(arch, 256);
        let (_, examples) = create_synthetic_vlm_dataset(tmp.path(), &spec);
        let cfg_full = VlmSftConfig {
            submodules: VlmSubmoduleConfig {
                vision_policy: VisionTrainPolicy::Full,
                projector_policy: ProjectorTrainPolicy::Full,
                llm_policy: LlmTrainPolicy::Full,
                ..VlmSubmoduleConfig::default()
            },
            lr: 1e-2,
            epochs: 3,
            ..VlmSftConfig::default()
        };
        let trainer_full = VlmSftTrainer::new(&dev, spec, cfg_full).expect("init full");
        let (l, _) = trainer_full.compute_sft_loss(&examples[0]).expect("loss");
        l.backward().expect("backward");
        let vision_grad_norm: f32 = trainer_full
            .vision_parameters()
            .values()
            .filter_map(|p| p.grad())
            .map(|g| {
                g.to_vec_f32()
                    .expect("grad")
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
            })
            .sum::<f32>()
            .sqrt();
        assert!(
            vision_grad_norm > 1e-6,
            "expected non-zero vision gradient in Full mode for {arch}: {vision_grad_norm}"
        );
        let rep = trainer_full.fit(&examples).expect("fit full");
        assert!(rep.final_loss.is_finite());
        assert!(rep.final_loss < rep.initial_loss);
    }
}

#[test]
fn test_should_converge_across_bf16_q4_qlora_and_fp8_delayed_precision_matrix() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dev = cpu_device();
    let spec = VlmModelSpec::nano(VisionArchKind::Qwen2_5Vl, 256);
    let (_, examples) = create_synthetic_vlm_dataset(tmp.path(), &spec);

    // 1. BF16 + Q8 AdamW + Group-STE QAT
    let cfg_bf16 = VlmSftConfig {
        submodules: VlmSubmoduleConfig {
            vision_policy: VisionTrainPolicy::Frozen,
            projector_policy: ProjectorTrainPolicy::Full,
            llm_policy: LlmTrainPolicy::Full,
            qat_bits: Some(4),
            qat_group_size: 32,
            qat_start_step: 0,
            ..VlmSubmoduleConfig::default()
        },
        precision: TrainPrecision::Bf16,
        optimizer_8bit: true,
        lr: 1e-2,
        epochs: 4,
        ..VlmSftConfig::default()
    };
    let rep_bf16 = VlmSftTrainer::new(&dev, spec.clone(), cfg_bf16)
        .expect("bf16 trainer")
        .fit(&examples)
        .expect("bf16 fit");
    assert!(rep_bf16.final_loss.is_finite());
    assert!(rep_bf16.final_loss < rep_bf16.initial_loss);

    // 2. Q4 QLoRA
    let cfg_q4 = VlmSftConfig {
        submodules: VlmSubmoduleConfig {
            vision_policy: VisionTrainPolicy::Frozen,
            projector_policy: ProjectorTrainPolicy::Full,
            llm_policy: LlmTrainPolicy::QLora {
                rank: 4,
                alpha: 8.0,
                bits: 4,
                group_size: 32,
            },
            ..VlmSubmoduleConfig::default()
        },
        precision: TrainPrecision::Q4 { group_size: 32 },
        lr: 2e-2,
        epochs: 5,
        ..VlmSftConfig::default()
    };
    let rep_q4 = VlmSftTrainer::new(&dev, spec.clone(), cfg_q4)
        .expect("q4 trainer")
        .fit(&examples)
        .expect("q4 fit");
    assert!(rep_q4.final_loss.is_finite());
    assert!(rep_q4.final_loss < rep_q4.initial_loss);

    // 3. Delayed FP8
    let cfg_fp8 = VlmSftConfig {
        submodules: VlmSubmoduleConfig {
            vision_policy: VisionTrainPolicy::Frozen,
            projector_policy: ProjectorTrainPolicy::Full,
            llm_policy: LlmTrainPolicy::Fp8Delayed {
                config: Fp8TrainConfig::enabled_default(),
            },
            ..VlmSubmoduleConfig::default()
        },
        precision: TrainPrecision::fp8_default(),
        lr: 1e-2,
        epochs: 4,
        ..VlmSftConfig::default()
    };
    let rep_fp8 = VlmSftTrainer::new(&dev, spec, cfg_fp8)
        .expect("fp8 trainer")
        .fit(&examples)
        .expect("fp8 fit");
    assert!(rep_fp8.final_loss.is_finite());
    assert!(
        rep_fp8.fp8_gemms > 0,
        "expected FP8 delayed linear GEMMs > 0, got {}",
        rep_fp8.fp8_gemms
    );
    assert!(rep_fp8.final_loss < rep_fp8.initial_loss);
}

#[test]
fn test_should_reject_path_traversal_symlink_ssrf_oversized_and_malformed_jsonl() {
    let outer = tempfile::tempdir().expect("outer tempdir");
    let sandbox = outer.path().join("sandbox");
    fs::create_dir_all(&sandbox).expect("create sandbox");
    write_synthetic_png(&outer.path().join("secret.png"), 8, 8, 255, 0, 0);

    let spec = VlmModelSpec::nano(VisionArchKind::Qwen2_5Vl, 256);
    let data_cfg = spec.data_config(64, 512, 4);

    // 1. Path traversal `../secret.png`
    let traversal = serde_json::json!({
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "../secret.png"}}]},
            {"role": "assistant", "content": "nope"}
        ]
    })
    .to_string();
    let err = parse_vlm_jsonl_line(&traversal, &sandbox, None, &data_cfg)
        .expect_err("must reject path traversal");
    assert!(matches!(err, LmTrainError::InvalidInput(_)));

    // 2. Symlink escaping sandbox root
    #[cfg(unix)]
    {
        let link_path = sandbox.join("escape_link.png");
        std::os::unix::fs::symlink(outer.path().join("secret.png"), &link_path).expect("symlink");
        let sym_line = serde_json::json!({
            "messages": [
                {"role": "user", "content": [{"type": "image", "image": "escape_link.png"}]},
                {"role": "assistant", "content": "nope"}
            ]
        })
        .to_string();
        let sym_err = parse_vlm_jsonl_line(&sym_line, &sandbox, None, &data_cfg)
            .expect_err("must reject symlink escaping sandbox");
        assert!(matches!(sym_err, LmTrainError::InvalidInput(_)));
    }

    // 3. Remote HTTP / HTTPS SSRF image URLs
    for ssrf_url in [
        "http://169.254.169.254/latest/meta-data/iam",
        "https://evil.example/image.png",
        "file:///etc/passwd",
    ] {
        let ssrf_line = serde_json::json!({
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": ssrf_url}}]},
                {"role": "assistant", "content": "nope"}
            ]
        })
        .to_string();
        let err = parse_vlm_jsonl_line(&ssrf_line, &sandbox, None, &data_cfg)
            .expect_err("must reject remote SSRF URL");
        assert!(matches!(err, LmTrainError::InvalidInput(_)));
    }

    // 4. Oversized image dimensions exceeding `max_dimension`
    write_synthetic_png(&sandbox.join("too_big.png"), 64, 64, 10, 20, 30);
    let tight_cfg = VlmDataConfig {
        image: ImagePreprocessConfig {
            max_dimension: 32,
            ..data_cfg.image.clone()
        },
        ..data_cfg.clone()
    };
    let big_line = serde_json::json!({
        "messages": [
            {"role": "user", "content": [{"type": "image", "image": "too_big.png"}]},
            {"role": "assistant", "content": "big"}
        ]
    })
    .to_string();
    let big_err = parse_vlm_jsonl_line(&big_line, &sandbox, None, &tight_cfg)
        .expect_err("must reject oversized image dimensions");
    assert!(matches!(big_err, LmTrainError::InvalidInput(_)));

    // 5. Malformed JSONL & missing assistant turn
    assert!(matches!(
        parse_vlm_jsonl_line("{not valid json", &sandbox, None, &data_cfg),
        Err(LmTrainError::InvalidInput(_))
    ));
    let no_assistant = serde_json::json!({
        "messages": [{"role": "user", "content": "only prompt"}]
    })
    .to_string();
    assert!(matches!(
        parse_vlm_jsonl_line(&no_assistant, &sandbox, None, &data_cfg),
        Err(LmTrainError::InvalidInput(_))
    ));
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_run_vlm_sft_on_metal_gpu() {
    use tensa_core::BackendError;
    use tensa_metal::MetalContext;

    let backend = match MetalContext::open() {
        Ok(b) => Arc::new(b),
        Err(BackendError::NoDevice) => return,
        Err(e) => panic!("unexpected MetalContext::open error: {e}"),
    };
    let dev = Device::new(backend).expect("metal device");
    let tmp = tempfile::tempdir().expect("tempdir");
    let spec = VlmModelSpec::nano(VisionArchKind::Qwen2_5Vl, 256);
    let (_, examples) = create_synthetic_vlm_dataset(tmp.path(), &spec);
    let cfg = VlmSftConfig {
        submodules: VlmSubmoduleConfig {
            vision_policy: VisionTrainPolicy::Lora {
                rank: 4,
                alpha: 8.0,
            },
            projector_policy: ProjectorTrainPolicy::Full,
            llm_policy: LlmTrainPolicy::Lora {
                rank: 4,
                alpha: 8.0,
            },
            ..VlmSubmoduleConfig::default()
        },
        precision: TrainPrecision::Bf16,
        lr: 1e-2,
        epochs: 2,
        ..VlmSftConfig::default()
    };
    let report = VlmSftTrainer::new(&dev, spec, cfg)
        .expect("metal trainer")
        .fit(&examples)
        .expect("metal fit");
    assert!(report.final_loss.is_finite());
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_run_vlm_sft_on_cuda_gpu() {
    use tensa_core::BackendError;
    use tensa_cuda::CudaContext;

    let backend = match CudaContext::open() {
        Ok(b) => Arc::new(b),
        Err(BackendError::NoDevice) => return,
        Err(e) => panic!("unexpected CudaContext::open error: {e}"),
    };
    let dev = Device::new(backend).expect("cuda device");
    let tmp = tempfile::tempdir().expect("tempdir");
    let spec = VlmModelSpec::nano(VisionArchKind::Qwen2_5Vl, 256);
    let (_, examples) = create_synthetic_vlm_dataset(tmp.path(), &spec);
    let cfg = VlmSftConfig {
        submodules: VlmSubmoduleConfig {
            vision_policy: VisionTrainPolicy::Frozen,
            projector_policy: ProjectorTrainPolicy::Full,
            llm_policy: LlmTrainPolicy::Fp8Delayed {
                config: Fp8TrainConfig::enabled_default(),
            },
            ..VlmSubmoduleConfig::default()
        },
        precision: TrainPrecision::fp8_default(),
        lr: 1e-2,
        epochs: 2,
        ..VlmSftConfig::default()
    };
    let report = VlmSftTrainer::new(&dev, spec, cfg)
        .expect("cuda trainer")
        .fit(&examples)
        .expect("cuda fit");
    assert!(report.final_loss.is_finite());
    assert!(report.fp8_gemms > 0);
}
