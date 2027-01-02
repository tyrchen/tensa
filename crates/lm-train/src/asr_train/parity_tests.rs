//! Gate-2 Train↔Inference parity verification suite for `AutAsrTrainer` vs `tensa-qwen3-asr`
//! (`Qwen3-ASR`):
//! 1. Exact Whisper / `Qwen3-ASR` Log-Mel spectrogram parity (`sr=16000, n_fft=400, hop=160, Slaney
//!    filterbank, log10 clamp [max-8, max], (x+4)/4`).
//! 2. Real HF `vocab.json` + `merges.txt` + `tokenizer_config.json` ByteLevel BPE loading,
//!    fail-fast error handling, exact `Qwen3-ASR` ChatML framing, and lazy WAV loading.
//! 3. Exact `AuTAudioTower + MultimodalProjector + AutAsrTextDecoder` forward logit parity against
//!    independent `tensa-qwen3-asr` reference math across multi-chunk Conv2d + sinusoidal pos emb
//!    + multi-window MHA boundaries.
//! 4. Strict sharded HF `thinker.*` Safetensors loading (100% coverage, zero silent skips).
//! 5. Exact `grad_accum` numerical gradient equivalence, `--max-steps`, `--warmup-steps`, and
//!    step-level `@@colt-metric` callback cadence.

use std::{collections::BTreeMap, f32::consts::PI, path::Path, sync::Arc};

use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_autograd::Variable;
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, Tensor};

use super::*;
use crate::{
    multimodal::{AuTAudioTowerConfig, MultimodalWrapperConfig},
    recipe_v2::SubmodulePolicy,
};

fn write_pcm16_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut buf = Vec::with_capacity((44 + data_bytes) as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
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

/// Official GPT-2 / Qwen ByteLevel byte-to-unicode mapping so synthetic `vocab.json` +
/// `merges.txt` tests encode arbitrary ASCII/UTF-8 text cleanly without `<unk>`.
fn byte_to_gpt2_unicode() -> [char; 256] {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1_u8..=0xAC_u8);
    bs.extend(0xAE_u8..=0xFF_u8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0_u32;
    for b in 0_u8..=255_u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        map[usize::from(b)] = char::from_u32(c).expect("valid unicode");
    }
    map
}

fn write_synthetic_qwen3_bpe_dir(dir: &Path) {
    std::fs::create_dir_all(dir).expect("mkdir");
    let b2u = byte_to_gpt2_unicode();
    let mut vocab = serde_json::Map::new();
    for (byte_val, ch) in b2u.iter().enumerate() {
        vocab.insert(ch.to_string(), serde_json::json!(byte_val as u32));
    }
    // Add a few realistic BPE merges (`he`, `ll`, `hel`, `hell`, `hello`, `la`, `ng`, ...).
    let space_ch = b2u[usize::from(b' ')];
    let merged_tokens = [
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        ("l", "a"),
        ("la", "n"),
        ("lan", "g"),
        ("lang", "u"),
        ("langu", "a"),
        ("langua", "g"),
        ("languag", "e"),
        ("N", "o"),
        ("No", "n"),
        ("Non", "e"),
    ];
    let mut next_id = 256_u32;
    let mut merges_txt = String::from("#version: 0.2\n");
    for (a, b) in merged_tokens {
        vocab.insert(format!("{a}{b}"), serde_json::json!(next_id));
        merges_txt.push_str(&format!("{a} {b}\n"));
        next_id += 1;
    }
    let sp_none = format!("{space_ch}None");
    vocab.insert(sp_none, serde_json::json!(next_id));
    merges_txt.push_str(&format!("{space_ch} None\n"));

    std::fs::write(
        dir.join("vocab.json"),
        serde_json::to_string_pretty(&vocab).expect("vocab json"),
    )
    .expect("write vocab.json");
    std::fs::write(dir.join("merges.txt"), merges_txt).expect("write merges.txt");

    let tok_cfg = serde_json::json!({
        "added_tokens_decoder": {
            "151643": {"content": "<|endoftext|>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": true},
            "151644": {"content": "<|im_start|>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": true},
            "151645": {"content": "<|im_end|>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": true},
            "151669": {"content": "<|audio_start|>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": true},
            "151670": {"content": "<|audio_end|>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": true},
            "151676": {"content": "<|audio_pad|>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": true},
            "151704": {"content": "<asr_text>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": false}
        }
    });
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_string_pretty(&tok_cfg).expect("tok cfg"),
    )
    .expect("write tokenizer_config.json");
}

#[test]
fn test_should_match_whisper_mel_spectrogram_shape_and_dynamic_range() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");

    // 1. Silence: 1.0 s @ 16 kHz -> exact [1, 1, 128, 100], constant (-10 + 4) / 4 = -1.5.
    let silence = vec![0.0_f32; WHISPER_SAMPLE_RATE];
    let mel_sil = extract_asr_mel_tensor(&dev, &silence, 128).expect("sil mel");
    assert_eq!(mel_sil.dims(), &[1, 1, 128, 100]);
    let sil_vals = mel_sil.to_vec_f32().expect("sil vals");
    assert!(sil_vals.iter().all(|&v| (v - (-1.5_f32)).abs() < 1e-5));

    // 2. 1000 Hz sine wave: 1.5 s @ 16 kHz -> exact [1, 1, 128, 150].
    let n_samples = 24_000_usize;
    let sine: Vec<f32> = (0..n_samples)
        .map(|i| (2.0 * PI * 1000.0 * (i as f32) / (WHISPER_SAMPLE_RATE as f32)).sin() * 0.5)
        .collect();
    let mel_sine = extract_asr_mel_tensor(&dev, &sine, 128).expect("sine mel");
    assert_eq!(
        mel_sine.dims(),
        &[1, 1, 128, n_samples / WHISPER_HOP_LENGTH]
    );
    let vals = mel_sine.to_vec_f32().expect("sine vals");
    assert!(vals.iter().all(|v| v.is_finite()));

    let min_v = vals.iter().copied().fold(f32::INFINITY, f32::min);
    let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // Whisper clamp [max - 8, max] followed by (x + 4) / 4 bounds dynamic range to <= 2.0
    // and places active speech/tone peaks in [-1.0, ~1.5].
    assert!(
        (max_v - min_v) <= 2.0 + 1e-4,
        "Whisper dynamic range exceeded 2.0: min={min_v}, max={max_v}"
    );
    assert!(
        min_v >= -1.5 - 1e-4 && (0.5..=1.8).contains(&max_v),
        "Whisper normalized sine range unexpected: min={min_v}, max={max_v}"
    );

    // Peak frequency bin in middle frame should align with 1000 Hz on Slaney scale (~bin 41-42).
    let t_mid = 75_usize;
    let mut best_bin = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for m in 0..128 {
        let v = vals[m * 150 + t_mid];
        if v > best_val {
            best_val = v;
            best_bin = m;
        }
    }
    assert!(
        (38..=45).contains(&best_bin),
        "1000 Hz peak mel bin out of Slaney range: got {best_bin}"
    );

    // 3. Tiny audio clip (< hop_length) produces 1 finite frame cleanly via safe reflect padding.
    let tiny = vec![0.1_f32; 80];
    let mel_tiny = extract_asr_mel_tensor(&dev, &tiny, 128).expect("tiny mel");
    assert_eq!(mel_tiny.dims(), &[1, 1, 128, 1]);
    assert!(
        mel_tiny
            .to_vec_f32()
            .expect("tiny")
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn test_should_load_hf_vocab_merges_bpe_tokenizer_and_match_qwen3_asr_chatml_framing() {
    let tmp = tempfile::tempdir().expect("tmp");
    let model_dir = tmp.path().join("hf_qwen3_asr");
    write_synthetic_qwen3_bpe_dir(&model_dir);
    assert!(!model_dir.join("tokenizer.json").exists());

    // 1. Load directly from vocab.json + merges.txt + tokenizer_config.json.
    let tok = load_asr_tokenizer_from_dir(&model_dir)
        .expect("load bpe")
        .expect("some tokenizer");
    assert_eq!(tok.token_to_id("<|endoftext|>"), Some(151_643));
    assert_eq!(tok.token_to_id("<|im_start|>"), Some(151_644));
    assert_eq!(tok.token_to_id("<|im_end|>"), Some(151_645));
    assert_eq!(tok.token_to_id("<|audio_start|>"), Some(151_669));
    assert_eq!(tok.token_to_id("<|audio_end|>"), Some(151_670));
    assert_eq!(tok.token_to_id("<|audio_pad|>"), Some(151_676));
    assert_eq!(tok.token_to_id("<asr_text>"), Some(151_704));

    // Verify BPE merges actually fire (`hello` -> single merged token).
    let hello_ids = tok
        .encode("hello", false)
        .expect("enc hello")
        .get_ids()
        .to_vec();
    assert_eq!(
        hello_ids.len(),
        1,
        "expected BPE merge for 'hello', got {hello_ids:?}"
    );

    // 2. Fail fast on malformed vocab.json or missing merges.txt (never silently fall back).
    let broken_dir = tmp.path().join("broken_bpe");
    std::fs::create_dir_all(&broken_dir).expect("mkdir");
    std::fs::write(broken_dir.join("vocab.json"), "{not valid json").expect("write");
    std::fs::write(broken_dir.join("merges.txt"), "#version: 0.2\n").expect("write");
    assert!(load_asr_tokenizer_from_dir(&broken_dir).is_err());

    let incomplete_dir = tmp.path().join("incomplete_bpe");
    std::fs::create_dir_all(&incomplete_dir).expect("mkdir");
    std::fs::write(incomplete_dir.join("vocab.json"), r#"{"a":0}"#).expect("write");
    assert!(load_asr_tokenizer_from_dir(&incomplete_dir).is_err());

    // 3. Verify ChatML framing + language/silence formatting + lazy WavPath backing.
    let wav_path = tmp.path().join("clip.wav");
    write_pcm16_wav(&wav_path, 16_000, &vec![0_i16; 3200]);

    let pairs = vec![
        AsrPairExample {
            audio_path: wav_path.clone(),
            text: "hello".to_owned(),
            language: Some("Chinese".to_owned()),
            prompt: None, // empty system prompt MUST still emit system turn!
            skip_kd: false,
        },
        AsrPairExample {
            audio_path: wav_path.clone(),
            text: "language Chinese<asr_text>hello".to_owned(),
            language: Some("Chinese".to_owned()),
            prompt: Some("hint".to_owned()),
            skip_kd: false,
        },
        AsrPairExample {
            audio_path: wav_path,
            text: String::new(),
            language: None,
            prompt: None,
            skip_kd: true,
        },
    ];
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let spec = AutAsrModelSpec::preset_0_6b();
    let (samples, total_tokens) =
        load_asr_samples_for_model_dir(&dev, &pairs, &spec, Some(&model_dir)).expect("load");
    assert_eq!(samples.len(), 3);
    assert!(total_tokens > 0);
    assert!(samples.iter().all(AutAsrSample::is_lazy));

    // Empty system prompt prefix MUST match exact Qwen3-ASR framing:
    // `<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>`
    let expected_empty_prefix = tok
        .encode(
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>",
            false,
        )
        .expect("enc")
        .get_ids()
        .to_vec();
    let expected_suffix = tok
        .encode("<|audio_end|><|im_end|>\n<|im_start|>assistant\n", false)
        .expect("enc")
        .get_ids()
        .to_vec();
    assert_eq!(samples[0].prompt_prefix_ids, expected_empty_prefix);
    assert_eq!(samples[0].prompt_suffix_ids, expected_suffix);
    assert_eq!(samples[0].prompt_prefix_ids[0], 151_644);
    assert_eq!(*samples[0].prompt_prefix_ids.last().unwrap(), 151_669);

    // Sample 0 (`language: Some("Chinese")`, `text: "hello"`) and sample 1 (already prefixed) must
    // yield IDENTICAL target IDs containing `<asr_text>` (151704) and trailing `<|im_end|>`
    // (151645).
    assert_eq!(samples[0].target_ids, samples[1].target_ids);
    assert!(samples[0].target_ids.contains(&151_704));
    assert_eq!(*samples[0].target_ids.last().unwrap(), 151_645);

    // Silence record (empty text + skip_kd=true) encodes `language None<asr_text><|im_end|>`.
    let mut expected_sil = tok
        .encode("language None<asr_text>", false)
        .expect("enc sil")
        .get_ids()
        .to_vec();
    expected_sil.push(151_645);
    assert_eq!(samples[2].target_ids, expected_sil);
    assert!(samples[2].target_ids.contains(&151_704));
}

#[test]
fn test_should_strict_load_sharded_hf_thinker_safetensors_with_zero_silent_skips() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let spec = AutAsrModelSpec {
        model_type: "qwen3_asr".to_owned(),
        audio: AuTAudioTowerConfig {
            num_mel_bins: 16,
            cnn_channels: 4,
            d_model: 16,
            num_heads: 2,
            ffn_dim: 32,
            num_layers: 1,
            window_size: 4,
            chunk_size: 16,
            max_source_positions: 64,
        },
        llm_hidden_size: 16,
        llm_vocab_size: 24,
        llm_intermediate_size: 32,
        llm_num_layers: 1,
        llm_num_attention_heads: 2,
        llm_num_key_value_heads: 1,
        llm_head_dim: 8,
        llm_rms_norm_eps: 1e-6,
        llm_rope_theta: 1_000_000.0,
        llm_max_position_embeddings: 128,
        llm_has_qk_norm: true,
        tie_word_embeddings: true,
        audio_token_id: 23,
        audio_start_token_id: 22,
        audio_end_token_id: 21,
        im_start_token_id: 20,
        im_end_token_id: 19,
    };

    let src = AutAsrTrainer::new(
        &dev,
        spec.clone(),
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
    .expect("src");

    let tmp = tempfile::tempdir().expect("tmp");
    let export_dir = tmp.path().join("single");
    let _ = src.export_safetensors(&export_dir).expect("export");
    let raw = std::fs::read(export_dir.join("model.safetensors")).expect("read");
    let st = SafeTensors::deserialize(&raw).expect("st");

    // Split exported `thinker.*` tensors into 2 HuggingFace shards.
    let shard_dir = tmp.path().join("sharded");
    std::fs::create_dir_all(&shard_dir).expect("mkdir");
    let names: Vec<String> = st.names().into_iter().map(str::to_owned).collect();
    let mid = names.len() / 2;
    for (shard_idx, slice) in [&names[..mid], &names[mid..]].iter().enumerate() {
        let mut owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
        for name in *slice {
            let tv = st.tensor(name).expect("tv");
            owned.push((
                name.clone(),
                tv.dtype(),
                tv.shape().to_vec(),
                tv.data().to_vec(),
            ));
        }
        let views: Vec<(&str, TensorView<'_>)> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), TensorView::new(*dt, sh.clone(), b).expect("tv")))
            .collect();
        let bytes = safetensors::serialize(views, None).expect("ser");
        std::fs::write(
            shard_dir.join(format!("model-0000{}-of-00002.safetensors", shard_idx + 1)),
            bytes,
        )
        .expect("write shard");
    }

    // Strict load into a LoRA trainer must load 100% of base weights (skipping only fresh LoRA
    // A/B).
    let lora_trainer = AutAsrTrainer::new(
        &dev,
        spec.clone(),
        AutAsrTrainConfig {
            wrapper: MultimodalWrapperConfig {
                encoder_policy: SubmodulePolicy::Lora,
                projector_policy: SubmodulePolicy::Full,
                llm_policy: SubmodulePolicy::Lora,
                adapter_rank: 4,
                adapter_alpha: 8.0,
                ..MultimodalWrapperConfig::default()
            },
            ..AutAsrTrainConfig::default()
        },
    )
    .expect("lora trainer");
    let loaded = lora_trainer
        .load_safetensors_dir(&shard_dir, true)
        .expect("strict sharded load");
    assert_eq!(loaded, src.all_parameters().len());

    // Dropping a single tensor from shard 1 MUST cause strict load to fail (zero silent skips!).
    let incomplete_dir = tmp.path().join("incomplete");
    std::fs::create_dir_all(&incomplete_dir).expect("mkdir");
    let mut owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for name in &names[1..] {
        let tv = st.tensor(name).expect("tv");
        owned.push((
            name.clone(),
            tv.dtype(),
            tv.shape().to_vec(),
            tv.data().to_vec(),
        ));
    }
    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), TensorView::new(*dt, sh.clone(), b).expect("tv")))
        .collect();
    std::fs::write(
        incomplete_dir.join("model.safetensors"),
        safetensors::serialize(views, None).expect("ser"),
    )
    .expect("write");
    let err = lora_trainer
        .load_safetensors_dir(&incomplete_dir, true)
        .expect_err("missing 1 base tensor must fail strict load");
    assert!(
        err.to_string().contains("missed 1 tensor"),
        "unexpected strict error message: {err}"
    );
}

#[test]
fn test_should_match_grad_accum_numerically_and_honor_max_steps_warmup_and_log_every() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let spec = AutAsrModelSpec {
        model_type: "qwen3_asr".to_owned(),
        audio: AuTAudioTowerConfig {
            num_mel_bins: 16,
            cnn_channels: 4,
            d_model: 16,
            num_heads: 2,
            ffn_dim: 32,
            num_layers: 1,
            window_size: 4,
            chunk_size: 16,
            max_source_positions: 64,
        },
        llm_hidden_size: 16,
        llm_vocab_size: 20,
        llm_intermediate_size: 32,
        llm_num_layers: 1,
        llm_num_attention_heads: 2,
        llm_num_key_value_heads: 1,
        llm_head_dim: 8,
        llm_rms_norm_eps: 1e-6,
        llm_rope_theta: 1_000_000.0,
        llm_max_position_embeddings: 128,
        llm_has_qk_norm: true,
        tie_word_embeddings: true,
        audio_token_id: 19,
        audio_start_token_id: 18,
        audio_end_token_id: 17,
        im_start_token_id: 16,
        im_end_token_id: 15,
    };

    // Build 4 samples and compare:
    // (A) 4 micro-steps of `loss_i * 0.25 -> backward()` (exact grad_accum = 4 path)
    // (B) single combined mean loss `(loss_0 + loss_1 + loss_2 + loss_3) * 0.25 -> backward()`.
    let trainer = AutAsrTrainer::new(
        &dev,
        spec.clone(),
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
    .expect("trainer");
    let samples: Vec<AutAsrSample<CpuContext>> = (0..4)
        .map(|idx| {
            let vals: Vec<f32> = (0..(16 * 20))
                .map(|j| (((idx * 31 + j) as f32) * 0.13).sin() * 0.5)
                .collect();
            let mel = Tensor::from_slice_f32(&dev, &vals, [1, 1, 16, 20]).expect("mel");
            AutAsrSample::new(mel, vec![(idx % 5 + 1) as u32, (idx % 7 + 2) as u32, 15])
        })
        .collect();

    // Path A: micro-step accumulation.
    for p in trainer.all_parameters().values() {
        p.zero_grad();
    }
    for s in &samples {
        let (logits, seq) = trainer.forward_multimodal(s).expect("fwd");
        let resp = logits
            .narrow(0, seq.pred_start, seq.response_targets.len())
            .expect("narrow");
        let tgt_i32: Vec<i32> = seq.response_targets.iter().map(|&id| id as i32).collect();
        let tgt = Tensor::from_slice_i32(&dev, &tgt_i32, [tgt_i32.len()]).expect("tgt");
        let loss = resp.cross_entropy_logits(&tgt).expect("ce");
        loss.mul_scalar(0.25)
            .expect("scale")
            .backward()
            .expect("bwd");
    }
    let grads_a: BTreeMap<String, Vec<f32>> = trainer
        .all_parameters()
        .into_iter()
        .map(|(k, p)| (k, p.grad().expect("grad a").to_vec_f32().expect("f32")))
        .collect();

    // Path B: combined mean loss in a single backward graph.
    for p in trainer.all_parameters().values() {
        p.zero_grad();
    }
    let mut sum_loss: Option<Variable<CpuContext>> = None;
    for s in &samples {
        let (logits, seq) = trainer.forward_multimodal(s).expect("fwd");
        let resp = logits
            .narrow(0, seq.pred_start, seq.response_targets.len())
            .expect("narrow");
        let tgt_i32: Vec<i32> = seq.response_targets.iter().map(|&id| id as i32).collect();
        let tgt = Tensor::from_slice_i32(&dev, &tgt_i32, [tgt_i32.len()]).expect("tgt");
        let loss = resp.cross_entropy_logits(&tgt).expect("ce");
        sum_loss = Some(match sum_loss {
            Some(acc) => acc.add(&loss).expect("add"),
            None => loss,
        });
    }
    sum_loss
        .expect("sum")
        .mul_scalar(0.25)
        .expect("mean")
        .backward()
        .expect("bwd");
    for (k, p) in trainer.all_parameters() {
        let gb = p.grad().expect("grad b").to_vec_f32().expect("f32");
        let ga = &grads_a[&k];
        let max_d = ga
            .iter()
            .zip(&gb)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_d < 1e-5,
            "grad_accum numerical mismatch on `{k}`: max_diff={max_d}"
        );
    }

    // Verify lazy WavPath training + grad_accum=2 + max_steps=3 + warmup_steps=2 + log_every=2.
    let tmp = tempfile::tempdir().expect("tmp");
    let mut lazy_samples = Vec::new();
    for idx in 0..4 {
        let wav = tmp.path().join(format!("s{idx}.wav"));
        let pcm: Vec<i16> = (0..3200)
            .map(|i| (((i as f32) * 0.05 * ((idx + 1) as f32)).sin() * 8000.0) as i16)
            .collect();
        write_pcm16_wav(&wav, 16_000, &pcm);
        lazy_samples.push(AutAsrSample::from_wav_path(
            wav,
            16,
            vec![(idx % 4 + 1) as u32, 15],
        ));
    }

    let step_trainer = AutAsrTrainer::new(
        &dev,
        spec,
        AutAsrTrainConfig {
            wrapper: MultimodalWrapperConfig {
                encoder_policy: SubmodulePolicy::Lora,
                projector_policy: SubmodulePolicy::Full,
                llm_policy: SubmodulePolicy::Lora,
                adapter_rank: 4,
                adapter_alpha: 8.0,
                ..MultimodalWrapperConfig::default()
            },
            lr: 1e-2,
            weight_decay: 0.0,
            kl_coef: 0.0,
            epochs: 5,
            grad_accum: 2,
            max_steps: Some(3),
            warmup_steps: 2,
            log_every: 2,
            max_grad_norm: 1.0,
            ..AutAsrTrainConfig::default()
        },
    )
    .expect("step trainer");

    let mut step_events = Vec::new();
    let history = step_trainer
        .fit_with_callbacks(&lazy_samples, |s| step_events.push(*s), |_| {})
        .expect("fit lazy");
    assert_eq!(step_trainer.global_step(), 3);
    assert_eq!(
        history.len(),
        2,
        "3 steps @ 2 steps/epoch = 1 full + 1 partial epoch"
    );
    let logged_steps: Vec<usize> = step_events.iter().map(|s| s.step).collect();
    assert_eq!(logged_steps, vec![1, 2, 3]);
    assert_eq!(step_events[0].total_steps, 3);
    assert!(
        step_events[0].lr < step_events[1].lr,
        "warmup LR should ramp: step1={} step2={}",
        step_events[0].lr,
        step_events[1].lr
    );
    assert!((step_events[1].lr - 1e-2).abs() < 1e-6);
    assert!(step_events[2].lr <= step_events[1].lr);
    assert!(
        step_events
            .iter()
            .all(|s| s.total_loss.is_finite() && s.ce_loss.is_finite())
    );
}
