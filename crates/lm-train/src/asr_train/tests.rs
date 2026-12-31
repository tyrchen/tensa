use std::{path::Path, sync::Arc};

use tensa_cpu::CpuContext;
use tensa_tensor::{Device, Tensor};

use super::*;
use crate::{
    multimodal::{AuTAudioTowerConfig, MultimodalWrapperConfig},
    recipe_v2::SubmodulePolicy,
};

fn write_test_wav_pcm16(path: &Path, sample_rate: u32, samples: &[i16]) {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut buf = Vec::with_capacity((44 + data_bytes) as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1_u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2_u16.to_le_bytes());
    buf.extend_from_slice(&16_u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, buf).expect("write wav");
}

#[test]
fn test_should_detect_asr_arch_from_config_json_and_presets() {
    let tmp = tempfile::tempdir().expect("tmp");
    let qwen_dir = tmp.path().join("qwen_asr");
    std::fs::create_dir_all(&qwen_dir).expect("mkdir");
    std::fs::write(
        qwen_dir.join("config.json"),
        r#"{"model_type":"qwen3_asr","thinker_config":{"audio_config":{"num_mel_bins":128,"d_model":896,"encoder_attention_heads":14,"encoder_layers":18},"text_config":{"hidden_size":1024,"vocab_size":151936}}}"#,
    )
    .expect("write");
    assert_eq!(
        detect_asr_arch(&qwen_dir.to_string_lossy()),
        AsrArchKind::AutAsr
    );
    let spec = AutAsrModelSpec::from_model_spec(&qwen_dir.to_string_lossy()).expect("spec");
    assert_eq!(spec.audio.d_model, 896);
    assert_eq!(spec.llm_hidden_size, 1024);

    let cohere_dir = tmp.path().join("cohere_asr");
    std::fs::create_dir_all(&cohere_dir).expect("mkdir");
    std::fs::write(
        cohere_dir.join("config.json"),
        r#"{"model_type":"cohere_asr"}"#,
    )
    .expect("write");
    assert_eq!(
        detect_asr_arch(&cohere_dir.to_string_lossy()),
        AsrArchKind::Cohere
    );
    assert_eq!(detect_asr_arch("Qwen/Qwen3-ASR-0.6B"), AsrArchKind::AutAsr);
    assert_eq!(detect_asr_arch("nano"), AsrArchKind::Cohere);
}

#[test]
fn test_should_read_wav_and_extract_log_mel_features() {
    let tmp = tempfile::tempdir().expect("tmp");
    let wav_path = tmp.path().join("tone.wav");
    let pcm: Vec<i16> = (0..3200)
        .map(|i| ((i as f32 * 0.1).sin() * 12_000.0) as i16)
        .collect();
    write_test_wav_pcm16(&wav_path, 16_000, &pcm);

    let mono = read_wav_mono_16k(&wav_path).expect("read wav");
    assert_eq!(mono.len(), 3200);
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let mel = extract_asr_mel_tensor(&dev, &mono, 16).expect("mel");
    assert_eq!(mel.dims()[0], 1);
    assert_eq!(mel.dims()[1], 1);
    assert_eq!(mel.dims()[2], 16);
    assert!(mel.dims()[3] >= 8);
    assert!(
        mel.to_vec_f32()
            .expect("host")
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn test_should_train_aut_asr_forward_backward_export_and_reload_on_cpu() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let spec = AutAsrModelSpec {
        model_type: "qwen3_asr".to_owned(),
        audio: AuTAudioTowerConfig {
            num_mel_bins: 16,
            cnn_channels: 8,
            d_model: 16,
            num_heads: 4,
            ffn_dim: 32,
            num_layers: 1,
            window_size: 4,
        },
        llm_hidden_size: 16,
        llm_vocab_size: 12,
    };
    let wrapper_cfg = MultimodalWrapperConfig {
        encoder_policy: SubmodulePolicy::Lora,
        projector_policy: SubmodulePolicy::Full,
        llm_policy: SubmodulePolicy::Lora,
        encoder_lr_scale: 1.0,
        projector_lr_scale: 2.0,
        llm_lr_scale: 1.0,
        adapter_rank: 4,
        adapter_alpha: 8.0,
        qat_bits: 4,
        qat_group_size: 32,
    };
    let plan = estimate_aut_asr_plan(&spec, &wrapper_cfg, 2, 6, 1);
    assert!(plan.total_trainable_params > 0);
    assert!(plan.format_table().contains("aut-asr"));

    let cfg = AutAsrTrainConfig {
        wrapper: wrapper_cfg.clone(),
        lr: 2e-2,
        weight_decay: 0.0,
        kl_coef: 0.05,
        epochs: 8,
        max_grad_norm: 1.0,
        init_adapter: None,
    };
    let trainer = AutAsrTrainer::new(&dev, spec.clone(), cfg).expect("trainer");
    let mel1 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel1");
    let mel2 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel2");
    let samples = vec![
        AutAsrSample {
            mel: mel1.clone(),
            target_ids: vec![2, 5, 7],
        },
        AutAsrSample {
            mel: mel2,
            target_ids: vec![1, 3, 9],
        },
    ];

    let history = trainer.fit(&samples, |_| {}).expect("fit");
    assert_eq!(history.len(), 8);
    assert!(
        history.last().expect("last").ce_loss < history.first().expect("first").ce_loss,
        "ASR CE loss must decrease: first={:?} last={:?}",
        history.first(),
        history.last()
    );

    // Export adapter safetensors and verify reload into a fresh trainer matches weights.
    let tmp = tempfile::tempdir().expect("tmp");
    let exp = trainer.export_safetensors(tmp.path()).expect("export");
    assert_eq!(exp.weights_file, "adapter_model.safetensors");
    assert!(exp.tensor_count > 0);
    assert!(tmp.path().join("adapter_config.json").is_file());

    let reloaded = AutAsrTrainer::new(
        &dev,
        spec,
        AutAsrTrainConfig {
            wrapper: wrapper_cfg,
            init_adapter: Some(tmp.path().to_path_buf()),
            ..AutAsrTrainConfig::default()
        },
    )
    .expect("reload");
    let orig_params = trainer.optim_params();
    let new_params = reloaded.optim_params();
    assert_eq!(orig_params.len(), new_params.len());
    for (a, b) in orig_params.iter().zip(&new_params) {
        let va = a.param.data().to_vec_f32().expect("va");
        let vb = b.param.data().to_vec_f32().expect("vb");
        assert_eq!(va.len(), vb.len());
        for (x, y) in va.iter().zip(&vb) {
            assert!(
                (x - y).abs() < 1e-6,
                "param `{}` mismatch: {x} vs {y}",
                a.name
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_train_aut_asr_bf16_gpu_argmax_on_metal() {
    let Ok(metal) = tensa_metal::MetalContext::new() else {
        return;
    };
    let dev = Device::new(Arc::new(metal)).expect("metal device");
    let spec = AutAsrModelSpec {
        model_type: "qwen3_asr".to_owned(),
        audio: AuTAudioTowerConfig {
            num_mel_bins: 16,
            cnn_channels: 8,
            d_model: 16,
            num_heads: 4,
            ffn_dim: 32,
            num_layers: 1,
            window_size: 4,
        },
        llm_hidden_size: 16,
        llm_vocab_size: 12,
    };
    let wrapper_cfg = MultimodalWrapperConfig {
        encoder_policy: SubmodulePolicy::Lora,
        projector_policy: SubmodulePolicy::Full,
        llm_policy: SubmodulePolicy::Lora,
        encoder_lr_scale: 1.0,
        projector_lr_scale: 2.0,
        llm_lr_scale: 1.0,
        adapter_rank: 4,
        adapter_alpha: 8.0,
        qat_bits: 4,
        qat_group_size: 32,
    };
    let cfg = AutAsrTrainConfig {
        wrapper: wrapper_cfg,
        lr: 2e-2,
        weight_decay: 0.0,
        kl_coef: 0.05,
        epochs: 6,
        max_grad_norm: 1.0,
        init_adapter: None,
    };
    let trainer = AutAsrTrainer::new(&dev, spec, cfg).expect("trainer");
    let mel1 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel1");
    let mel2 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel2");
    let samples = vec![
        AutAsrSample {
            mel: mel1,
            target_ids: vec![2, 5, 7],
        },
        AutAsrSample {
            mel: mel2,
            target_ids: vec![1, 3, 9],
        },
    ];
    let history = trainer.fit(&samples, |_| {}).expect("fit on metal");
    assert_eq!(history.len(), 6);
    let first = history.first().expect("first");
    let last = history.last().expect("last");
    assert!(first.ce_loss.is_finite() && last.ce_loss.is_finite());
    assert!(
        last.ce_loss < first.ce_loss,
        "Metal BF16 ASR CE loss must decrease: first={first:?} last={last:?}"
    );
}
