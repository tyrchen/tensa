use std::{path::Path, sync::Arc};

use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, Tensor};

use super::*;
use crate::{
    multimodal::{AuTAudioTowerConfig, MultimodalWrapperConfig},
    recipe_v2::SubmodulePolicy,
};

fn tiny_spec(
    d_model: usize,
    llm_hidden: usize,
    llm_layers: usize,
    vocab: usize,
) -> AutAsrModelSpec {
    let hq = 4_usize;
    let hkv = 2_usize;
    let head_dim = (llm_hidden / hq).max(2);
    AutAsrModelSpec {
        model_type: "qwen3_asr".to_owned(),
        audio: AuTAudioTowerConfig {
            num_mel_bins: 16,
            cnn_channels: 8,
            d_model,
            num_heads: 4,
            ffn_dim: d_model * 2,
            num_layers: 1,
            window_size: 4,
            chunk_size: 100,
            max_source_positions: 256,
        },
        llm_hidden_size: llm_hidden,
        llm_vocab_size: vocab,
        llm_intermediate_size: llm_hidden * 2,
        llm_num_layers: llm_layers,
        llm_num_attention_heads: hq,
        llm_num_key_value_heads: hkv,
        llm_head_dim: head_dim,
        llm_rms_norm_eps: 1e-6,
        llm_rope_theta: 1_000_000.0,
        llm_max_position_embeddings: 256,
        llm_has_qk_norm: true,
        tie_word_embeddings: true,
        audio_token_id: (vocab - 1) as u32,
        audio_start_token_id: (vocab - 2) as u32,
        audio_end_token_id: (vocab - 3) as u32,
        im_start_token_id: (vocab - 4) as u32,
        im_end_token_id: (vocab - 5) as u32,
    }
}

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

fn write_f32_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
    let mut bufs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(tensors.len());
    for (name, shape, vals) in tensors {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bufs.push(((*name).to_owned(), shape.clone(), bytes));
    }
    let views: Vec<(&str, TensorView<'_>)> = bufs
        .iter()
        .map(|(n, s, b)| {
            (
                n.as_str(),
                TensorView::new(StDtype::F32, s.clone(), b).expect("tv"),
            )
        })
        .collect();
    let bytes = safetensors::serialize(views, None).expect("serialize st");
    std::fs::write(path, bytes).expect("write st");
}

#[test]
fn test_should_detect_asr_arch_from_config_json_and_presets() {
    let tmp = tempfile::tempdir().expect("tmp");
    let qwen_dir = tmp.path().join("qwen_asr");
    std::fs::create_dir_all(&qwen_dir).expect("mkdir");
    std::fs::write(
        qwen_dir.join("config.json"),
        r#"{"model_type":"qwen3_asr","thinker_config":{"audio_token_id":151676,"audio_start_token_id":151669,"audio_end_token_id":151670,"audio_config":{"num_mel_bins":128,"d_model":896,"encoder_attention_heads":14,"encoder_layers":18},"text_config":{"hidden_size":1024,"intermediate_size":3072,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"tie_word_embeddings":true}}}"#,
    )
    .expect("write");
    assert_eq!(
        detect_asr_arch(&qwen_dir.to_string_lossy()),
        AsrArchKind::AutAsr
    );
    let spec = AutAsrModelSpec::from_model_spec(&qwen_dir.to_string_lossy()).expect("spec");
    assert_eq!(spec.audio.d_model, 896);
    assert_eq!(spec.llm_hidden_size, 1024);
    assert_eq!(spec.llm_num_layers, 28);
    assert_eq!(spec.llm_num_attention_heads, 16);
    assert_eq!(spec.llm_num_key_value_heads, 8);
    assert_eq!(spec.llm_head_dim, 128);
    assert_eq!(spec.audio_token_id, 151_676);
    assert_eq!(spec.audio_start_token_id, 151_669);
    assert_eq!(spec.audio_end_token_id, 151_670);
    assert!(spec.tie_word_embeddings);

    // Verify `to_hf_config_json` round-trips cleanly.
    let rt = AutAsrModelSpec::from_json_value(&spec.to_hf_config_json()).expect("roundtrip");
    assert_eq!(rt.llm_num_layers, 28);
    assert_eq!(rt.audio_token_id, 151_676);
    assert_eq!(rt.tie_word_embeddings, spec.tie_word_embeddings);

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
    let spec = tiny_spec(16, 16, 1, 20);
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
        ..MultimodalWrapperConfig::default()
    };
    let plan = estimate_aut_asr_plan(&spec, &wrapper_cfg, 2, 6, 1);
    assert!(plan.total_trainable_params > 0);
    assert!(plan.llm_total_params > spec.llm_hidden_size * spec.llm_vocab_size);
    assert!(plan.format_table().contains("aut-asr"));

    let cfg = AutAsrTrainConfig {
        wrapper: wrapper_cfg.clone(),
        lr: 2e-2,
        weight_decay: 0.0,
        kl_coef: 0.05,
        epochs: 8,
        max_grad_norm: 1.0,
        init_adapter: None,
        ..AutAsrTrainConfig::default()
    };
    let trainer = AutAsrTrainer::new(&dev, spec.clone(), cfg).expect("trainer");
    let mel1 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel1");
    let mel2 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel2");
    let samples = vec![
        AutAsrSample::new(mel1, vec![2, 5, 7]),
        AutAsrSample::new(mel2, vec![1, 3, 9]),
    ];

    let history = trainer.fit(&samples, |_| {}).expect("fit");
    assert_eq!(history.len(), 8);
    assert!(
        history.last().expect("last").ce_loss < history.first().expect("first").ce_loss,
        "ASR CE loss must decrease: first={:?} last={:?}",
        history.first(),
        history.last()
    );

    // Export adapter safetensors and verify `tensa-qwen3-asr` adapter key convention + reload.
    let tmp = tempfile::tempdir().expect("tmp");
    let exp = trainer.export_safetensors(tmp.path()).expect("export");
    assert_eq!(exp.weights_file, "adapter_model.safetensors");
    assert!(exp.tensor_count > 0);
    assert!(tmp.path().join("adapter_config.json").is_file());

    let st_raw = std::fs::read(tmp.path().join("adapter_model.safetensors")).expect("read st");
    let st = SafeTensors::deserialize(&st_raw).expect("parse st");
    let names = st.names();
    assert!(
        names
            .iter()
            .any(|k| k.starts_with("audio_tower.layers.0.") && k.ends_with(".lora_A.weight")),
        "missing audio_tower LoRA key in {names:?}"
    );
    assert!(
        names
            .iter()
            .any(|k| k.starts_with("model.layers.0.") && k.ends_with(".lora_B.weight")),
        "missing decoder LoRA key in {names:?}"
    );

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

#[test]
fn test_should_propagate_finite_grads_through_full_multilayer_aut_decoder_and_audio_pad_splice() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let spec = tiny_spec(16, 16, 2, 24);
    let wrapper_cfg = MultimodalWrapperConfig {
        encoder_policy: SubmodulePolicy::Full,
        projector_policy: SubmodulePolicy::Full,
        llm_policy: SubmodulePolicy::Full,
        ..MultimodalWrapperConfig::default()
    };
    let cfg = AutAsrTrainConfig {
        wrapper: wrapper_cfg,
        lr: 1e-2,
        weight_decay: 0.0,
        kl_coef: 0.0,
        epochs: 4,
        max_grad_norm: 1.0,
        ..AutAsrTrainConfig::default()
    };
    let trainer = AutAsrTrainer::new(&dev, spec.clone(), cfg).expect("trainer");
    let mel = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel");
    // Explicit ChatML-style prefix & suffix with assistant marker `[im_start, 10]`.
    let prefix = vec![spec.im_start_token_id, 11, spec.audio_start_token_id];
    let suffix = vec![
        spec.audio_end_token_id,
        spec.im_end_token_id,
        spec.im_start_token_id,
        10,
    ];
    let sample = AutAsrSample::new(mel, vec![2, 4, 6, spec.im_end_token_id])
        .with_prompt_framing(prefix, suffix);

    let (full_logits, seq) = trainer.forward_multimodal(&sample).expect("forward");
    let found_resp = find_assistant_response_start(&seq.input_ids, spec.im_start_token_id, &[10]);
    assert_eq!(found_resp, Some(seq.response_start));
    assert_eq!(seq.pred_start, seq.response_start - 1);
    assert_eq!(seq.response_targets, vec![2, 4, 6, spec.im_end_token_id]);

    // Shifted response-only CE backward.
    let resp_logits = full_logits
        .narrow(0, seq.pred_start, seq.response_targets.len())
        .expect("narrow");
    let tgt_i32: Vec<i32> = seq.response_targets.iter().map(|&id| id as i32).collect();
    let tgt_t = Tensor::from_slice_i32(&dev, &tgt_i32, [tgt_i32.len()]).expect("tgt");
    let loss = resp_logits.cross_entropy_logits(&tgt_t).expect("ce");
    loss.backward().expect("backward");

    let params = trainer.all_parameters();
    for key in [
        "audio_tower.conv1.weight",
        "audio_tower.layers.0.self_attn.q_proj.weight",
        "projector.proj1.weight",
        "projector.proj2.weight",
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
        "model.norm.weight",
    ] {
        let p = params
            .get(key)
            .unwrap_or_else(|| panic!("missing param {key}"));
        let grad = p
            .var()
            .grad()
            .unwrap_or_else(|| panic!("missing grad on {key}"))
            .to_vec_f32()
            .expect("grad f32");
        assert!(
            grad.iter().all(|g| g.is_finite()),
            "non-finite grad on {key}"
        );
        assert!(grad.iter().any(|g| g.abs() > 0.0), "all-zero grad on {key}");
    }

    // Verify full-parameter training step decreases CE loss cleanly.
    let history = trainer.fit(&[sample], |_| {}).expect("fit");
    assert!(
        history.last().expect("last").ce_loss < history.first().expect("first").ce_loss,
        "full-decoder CE must decrease: {:?}",
        history
    );
}

#[test]
fn test_should_apply_delayed_mixed_precision_a8e8d4_qat_with_single_tied_embed_param() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let spec = tiny_spec(32, 32, 2, 24);
    let wrapper_cfg = MultimodalWrapperConfig {
        encoder_policy: SubmodulePolicy::Qat,
        projector_policy: SubmodulePolicy::Qat,
        llm_policy: SubmodulePolicy::Qat,
        qat_bits: 4,
        encoder_qat_bits: Some(8),
        embed_qat_bits: Some(8),
        llm_qat_bits: Some(4),
        qat_group_size: 32,
        qat_start_step: 2,
        ..MultimodalWrapperConfig::default()
    };
    let cfg = AutAsrTrainConfig {
        wrapper: wrapper_cfg,
        lr: 5e-3,
        weight_decay: 0.0,
        kl_coef: 0.0,
        epochs: 4,
        max_grad_norm: 1.0,
        ..AutAsrTrainConfig::default()
    };
    let trainer = AutAsrTrainer::new(&dev, spec, cfg).expect("qat trainer");

    // Verify single tied `embed_tokens` parameter (zero duplicate `lm_head`).
    assert!(!trainer.decoder().has_untied_lm_head());
    assert_eq!(trainer.decoder().embed_qat_bits(), 8);
    assert_eq!(trainer.decoder().llm_qat_bits(), 4);
    let all_p = trainer.all_parameters();
    assert!(all_p.contains_key("model.embed_tokens.weight"));
    assert!(!all_p.contains_key("lm_head.weight"));
    let embed_optim_count = trainer
        .optim_params()
        .iter()
        .filter(|e| e.name.contains("embed_tokens") || e.name.contains("lm_head"))
        .count();
    assert_eq!(embed_optim_count, 1, "tied embed/lm_head must appear once");

    // Before step 2, QAT starts disabled; flipping it on changes logits via Group-STE quantization.
    assert!(!trainer.is_qat_active());
    let mel = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel");
    let sample = AutAsrSample::new(mel, vec![2, 5, 8]);
    let (logits_no_qat, _) = trainer.forward_multimodal(&sample).expect("fwd no qat");
    trainer.set_qat_active(true);
    let (logits_qat, _) = trainer.forward_multimodal(&sample).expect("fwd qat");
    let a = logits_no_qat.data().to_vec_f32().expect("a");
    let b = logits_qat.data().to_vec_f32().expect("b");
    let max_diff = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-5,
        "enabling a8e8d4 Group-STE QAT must affect forward logits (max_diff={max_diff})"
    );

    // Run 4 single-sample epochs: steps 0, 1 have QAT off; steps 2, 3 have QAT active.
    trainer.set_qat_active(false);
    let history = trainer.fit(&[sample], |_| {}).expect("delayed qat fit");
    assert_eq!(history.len(), 4);
    assert!(
        !history[0].qat_active,
        "step 0 should run before qat_start_step=2"
    );
    assert!(
        !history[1].qat_active,
        "step 1 should run before qat_start_step=2"
    );
    assert!(
        history[2].qat_active,
        "step 2 must activate delayed STE QAT"
    );
    assert!(
        history[3].qat_active,
        "step 3 must keep delayed STE QAT active"
    );
    assert!(
        history
            .iter()
            .all(|m| m.ce_loss.is_finite() && m.total_loss.is_finite())
    );
}

#[test]
fn test_should_distill_cross_size_teacher_with_lora_fold_and_skip_kd_silence_masking() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let tmp = tempfile::tempdir().expect("tmp");

    // 1. Build wider teacher (d_model=32, hidden=32, layers=2) and save base checkpoint + LoRA.
    let teacher_spec = tiny_spec(32, 32, 2, 24);
    let teacher_dir = tmp.path().join("teacher_model");
    let teacher_base = AutAsrTrainer::new(
        &dev,
        teacher_spec.clone(),
        AutAsrTrainConfig {
            wrapper: MultimodalWrapperConfig {
                encoder_policy: SubmodulePolicy::Full,
                projector_policy: SubmodulePolicy::Full,
                llm_policy: SubmodulePolicy::Full,
                ..MultimodalWrapperConfig::default()
            },
            export_dtype: AutAsrExportDtype::F32,
            ..AutAsrTrainConfig::default()
        },
    )
    .expect("teacher base");
    let _ = teacher_base
        .export_safetensors(&teacher_dir)
        .expect("export teacher");

    let lora_path = tmp.path().join("teacher_lora.safetensors");
    let r = 4_usize;
    let a_audio = vec![0.1_f32; r * 32];
    let b_audio = vec![0.2_f32; 32 * r];
    let a_dec = vec![0.05_f32; r * 32];
    let b_dec = vec![0.15_f32; 32 * r];
    let a_gate = vec![0.05_f32; r * 32];
    let b_gate = vec![0.1_f32; 64 * r];
    write_f32_safetensors(
        &lora_path,
        &[
            (
                "thinker.audio_tower.layers.0.self_attn.q_proj.lora_A.weight",
                vec![r, 32],
                a_audio,
            ),
            (
                "thinker.audio_tower.layers.0.self_attn.q_proj.lora_B.weight",
                vec![32, r],
                b_audio,
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                vec![r, 32],
                a_dec,
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                vec![32, r],
                b_dec,
            ),
            (
                "model.layers.1.mlp.gate_proj.lora_A.weight",
                vec![r, 32],
                a_gate,
            ),
            (
                "model.layers.1.mlp.gate_proj.lora_B.weight",
                vec![64, r],
                b_gate,
            ),
        ],
    );
    std::fs::write(
        lora_path.with_extension("json"),
        r#"{"rank": 4, "alpha": 8.0}"#,
    )
    .expect("write lora json");

    // Bad LoRA with unmatched module must fail strictly.
    let bad_lora = tmp.path().join("bad_lora.safetensors");
    write_f32_safetensors(
        &bad_lora,
        &[
            (
                "model.layers.99.self_attn.q_proj.lora_A.weight",
                vec![4, 32],
                vec![0.1; 128],
            ),
            (
                "model.layers.99.self_attn.q_proj.lora_B.weight",
                vec![32, 4],
                vec![0.1; 128],
            ),
        ],
    );
    assert!(
        AutAsrTeacher::from_dir(&dev, &teacher_dir, Some(&bad_lora)).is_err(),
        "unmatched teacher LoRA target module must fail strictly"
    );

    // 2. Build smaller student (d_model=16, hidden=16, layers=1) distilling from wider teacher.
    let student_spec = tiny_spec(16, 16, 1, 24);
    let student_cfg = AutAsrTrainConfig {
        wrapper: MultimodalWrapperConfig {
            encoder_policy: SubmodulePolicy::Full,
            projector_policy: SubmodulePolicy::Full,
            llm_policy: SubmodulePolicy::Full,
            ..MultimodalWrapperConfig::default()
        },
        lr: 1e-2,
        weight_decay: 0.0,
        kl_coef: 0.0,
        epochs: 3,
        max_grad_norm: 1.0,
        teacher_model: Some(teacher_dir),
        teacher_lora: Some(lora_path),
        kd_kl_coef: 0.5,
        kd_topk: 8,
        kd_temp: 2.0,
        ..AutAsrTrainConfig::default()
    };
    let trainer = AutAsrTrainer::new(&dev, student_spec.clone(), student_cfg).expect("kd trainer");
    let teacher = trainer.teacher().expect("attached teacher");
    let fold = teacher.lora_fold_report().expect("fold report");
    assert_eq!(fold.matched_modules, 3);
    assert_eq!(fold.expected_modules, 3);
    assert_eq!(fold.rank, 4);
    assert!((fold.scale - 2.0).abs() < 1e-6);

    // Snapshot teacher weights before training to verify teacher stays 100% frozen.
    let teacher_before: Vec<(String, Vec<f32>)> = teacher
        .all_parameters()
        .into_iter()
        .map(|(k, p)| {
            assert!(!p.requires_grad(), "teacher param {k} must be frozen");
            (k, p.data().to_vec_f32().expect("t f32"))
        })
        .collect();

    let mel_speech = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel speech");
    let mel_silence = Tensor::zeros(&dev, [1, 1, 16, 24], tensa_core::DType::F32).expect("mel sil");
    let speech_sample = AutAsrSample::new(mel_speech, vec![2, 5, 9]);
    let silence_sample = AutAsrSample::new(mel_silence.clone(), vec![student_spec.im_end_token_id])
        .with_skip_kd(true);

    // Verify `skip_kd` JSONL parsing with empty silence transcript.
    let jsonl_path = tmp.path().join("mix.jsonl");
    std::fs::write(
        &jsonl_path,
        concat!(
            r#"{"audio":"a.wav","text":"hello"}"#,
            "\n",
            r#"{"audio":"sil.wav","text":"","skip_kd":true}"#,
            "\n",
        ),
    )
    .expect("write jsonl");
    let parsed_pairs = load_asr_pairs_jsonl(&jsonl_path).expect("parse pairs");
    assert_eq!(parsed_pairs.len(), 2);
    assert!(!parsed_pairs[0].skip_kd);
    assert!(parsed_pairs[1].skip_kd);
    assert!(parsed_pairs[1].text.is_empty());

    // Run mixed speech + silence KD training.
    let history = trainer
        .fit(&[speech_sample, silence_sample.clone()], |_| {})
        .expect("kd fit");
    assert_eq!(history.len(), 3);
    for m in &history {
        assert!(m.ce_loss.is_finite() && m.ce_loss > 0.0);
        assert!(m.kl_loss.is_finite() && m.kl_loss > 0.0);
        assert!(m.total_loss.is_finite());
    }

    // Verify teacher stayed 100% frozen with zero gradients and unchanged weights.
    let teacher_after = trainer.teacher().expect("teacher").all_parameters();
    for (k, before_vals) in teacher_before {
        let p = teacher_after.get(&k).expect("teacher key");
        assert!(p.var().grad().is_none(), "teacher {k} must have grad=None");
        let after_vals = p.data().to_vec_f32().expect("after");
        assert_eq!(before_vals, after_vals, "teacher {k} weights mutated");
    }

    // Verify `skip_kd == true` skips KL completely while CE still trains silence rejection.
    let sil_history = trainer.fit(&[silence_sample], |_| {}).expect("silence fit");
    for m in &sil_history {
        assert_eq!(
            m.kl_loss, 0.0,
            "skip_kd sample must yield exact kl_loss=0.0"
        );
        assert!(m.ce_loss.is_finite());
    }
    assert!(sil_history.last().expect("l").ce_loss < sil_history.first().expect("f").ce_loss);
}

#[test]
fn test_should_export_clean_unwrapped_fp16_safetensors_and_roundtrip_reload() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let spec = tiny_spec(32, 32, 2, 24);
    let wrapper_cfg = MultimodalWrapperConfig {
        encoder_policy: SubmodulePolicy::Qat,
        projector_policy: SubmodulePolicy::Qat,
        llm_policy: SubmodulePolicy::Qat,
        encoder_qat_bits: Some(8),
        embed_qat_bits: Some(8),
        llm_qat_bits: Some(4),
        qat_group_size: 32,
        qat_start_step: 0,
        ..MultimodalWrapperConfig::default()
    };
    let trainer = AutAsrTrainer::new(
        &dev,
        spec.clone(),
        AutAsrTrainConfig {
            wrapper: wrapper_cfg.clone(),
            lr: 5e-3,
            weight_decay: 0.0,
            kl_coef: 0.0,
            epochs: 2,
            export_dtype: AutAsrExportDtype::F16,
            ..AutAsrTrainConfig::default()
        },
    )
    .expect("trainer");
    let mel = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel");
    let sample = AutAsrSample::new(mel, vec![3, 7, 11]);
    let _ = trainer
        .fit(std::slice::from_ref(&sample), |_| {})
        .expect("fit");

    let tmp = tempfile::tempdir().expect("tmp");
    let exp = trainer.export_safetensors(tmp.path()).expect("export fp16");
    assert_eq!(exp.weights_file, "model.safetensors");
    assert!(tmp.path().join("config.json").is_file());

    let raw = std::fs::read(tmp.path().join("model.safetensors")).expect("read st");
    let st = SafeTensors::deserialize(&raw).expect("parse st");
    let names = st.names();
    assert!(!names.is_empty());
    for name in &names {
        let tv = st.tensor(name).expect("tv");
        assert_eq!(tv.dtype(), StDtype::F16, "expected FP16 tensor on `{name}`");
        assert!(
            !name.contains("lora")
                && !name.contains("dora")
                && !name.contains("qat")
                && !name.contains("wrapper"),
            "wrapper/QAT key leaked into full export: `{name}`"
        );
        assert!(
            !name.ends_with("lm_head.weight"),
            "duplicate tied lm_head key leaked into export: `{name}`"
        );
    }
    for required in [
        "thinker.audio_tower.conv2d1.weight",
        "thinker.audio_tower.layers.0.self_attn_layer_norm.weight",
        "thinker.audio_tower.proj1.weight",
        "thinker.model.embed_tokens.weight",
        "thinker.model.layers.0.self_attn.q_proj.weight",
        "thinker.model.layers.1.mlp.down_proj.weight",
        "thinker.model.norm.weight",
    ] {
        assert!(
            st.tensor(required).is_ok(),
            "missing canonical HF key `{required}`"
        );
    }

    // Fresh reload from exported directory (config.json + model.safetensors) matches weights.
    let reloaded_spec =
        AutAsrModelSpec::from_model_spec(&tmp.path().to_string_lossy()).expect("reload spec");
    assert_eq!(reloaded_spec.llm_num_layers, spec.llm_num_layers);
    assert!(reloaded_spec.tie_word_embeddings);

    let reloaded = AutAsrTrainer::new(
        &dev,
        reloaded_spec,
        AutAsrTrainConfig {
            wrapper: MultimodalWrapperConfig {
                encoder_policy: SubmodulePolicy::Full,
                projector_policy: SubmodulePolicy::Full,
                llm_policy: SubmodulePolicy::Full,
                ..MultimodalWrapperConfig::default()
            },
            ..AutAsrTrainConfig::default()
        },
    )
    .expect("reloaded trainer");
    let matched = reloaded
        .load_safetensors_dir(tmp.path(), true)
        .expect("load");
    assert_eq!(matched, trainer.all_parameters().len());

    // Disable QAT on original for apples-to-apples FP16 weight comparison.
    trainer.set_qat_active(false);
    let (orig_logits, _) = trainer.forward_multimodal(&sample).expect("orig fwd");
    let (new_logits, _) = reloaded.forward_multimodal(&sample).expect("new fwd");
    let va = orig_logits.data().to_vec_f32().expect("va");
    let vb = new_logits.data().to_vec_f32().expect("vb");
    let max_err = va
        .iter()
        .zip(&vb)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err < 5e-2,
        "FP16 round-trip logit drift too large: max_err={max_err}"
    );
}

#[test]
fn test_should_format_asr_colt_metric_line_with_ce_and_kl() {
    let line = format_asr_colt_metric_line("asr_train", 12, 100, 1.25, 0.9, 0.7, 1e-4);
    assert!(line.starts_with("@@colt-metric "));
    let val: serde_json::Value =
        serde_json::from_str(line.trim_start_matches("@@colt-metric ")).expect("json");
    assert_eq!(val["phase"], "asr_train");
    assert_eq!(val["step"], 12);
    assert_eq!(val["total_steps"], 100);
    assert!((val["loss"].as_f64().unwrap() - 1.25).abs() < 1e-6);
    assert!((val["ce"].as_f64().unwrap() - 0.9).abs() < 1e-5);
    assert!((val["kl"].as_f64().unwrap() - 0.7).abs() < 1e-5);
    assert!((val["lr"].as_f64().unwrap() - 1e-4).abs() < 1e-7);
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_train_aut_asr_bf16_gpu_argmax_on_metal() {
    let Ok(metal) = tensa_metal::MetalContext::new() else {
        return;
    };
    let dev = Device::new(Arc::new(metal)).expect("metal device");
    let spec = tiny_spec(16, 16, 1, 20);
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
        ..MultimodalWrapperConfig::default()
    };
    let cfg = AutAsrTrainConfig {
        wrapper: wrapper_cfg,
        lr: 2e-2,
        weight_decay: 0.0,
        kl_coef: 0.05,
        epochs: 6,
        max_grad_norm: 1.0,
        init_adapter: None,
        ..AutAsrTrainConfig::default()
    };
    let trainer = AutAsrTrainer::new(&dev, spec, cfg).expect("trainer");
    let mel1 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel1");
    let mel2 = Tensor::randn(&dev, [1, 1, 16, 24]).expect("mel2");
    let samples = vec![
        AutAsrSample::new(mel1, vec![2, 5, 7]),
        AutAsrSample::new(mel2, vec![1, 3, 9]),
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
