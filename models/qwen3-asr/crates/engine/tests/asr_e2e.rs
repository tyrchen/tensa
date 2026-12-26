//! End-to-end synthetic `Qwen3-ASR` GPU verification for `tensa-qwen3-asr` (`clade:DES-509`).
//!
//! Exercises the complete `AuT` 3-layer Conv2d + Windowed `AudioTower` + Qwen3 Text Decoder stack,
//! L1/L2 incremental `AsrAudioCache`, mixed prompt+audio prefill with KV prefix reuse, sparse GPU
//! logit biasing, `argmax+lse`, batch speculative verification, and `trim_memory()` closure.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::disallowed_methods
)]

use std::{collections::HashMap, fs, path::Path};

use half::f16;
use safetensors::{Dtype, tensor::TensorView};
use tensa_qwen3_asr::{AsrAudioCache, AsrVoiceConfig, asr_feat_out_len};

fn build_synthetic_asr_dir(dir: &Path) {
    let n_mels = 32usize; // 3 stride-2 convs -> h3 = 4
    let c_hid = 16usize; // c_hid * h3 = 64 (multiple of group_size=64!)
    let d_model = 128usize;
    let enc_heads = 2usize; // head_dim = 64
    let enc_ffn = 256usize;
    let enc_layers = 1usize;
    let out_dim = 128usize;

    let vocab = 64usize;
    let hidden = 128usize;
    let inter = 256usize;
    let dec_layers = 1usize;
    let dec_heads = 2usize;
    let dec_kv = 1usize;
    let head_dim = 64usize;
    let group_size = 64usize;

    let cfg = serde_json::json!({
        "quantization": {
            "group_size": group_size,
            "audio_bits": 4,
            "embed_bits": 8,
            "decoder_bits": 4
        },
        "audio": {
            "num_mel_bins": n_mels,
            "d_model": d_model,
            "downsample_hidden_size": c_hid,
            "encoder_attention_heads": enc_heads,
            "encoder_ffn_dim": enc_ffn,
            "encoder_layers": enc_layers,
            "max_source_positions": 256,
            "n_window": 50,
            "n_window_infer": 200,
            "output_dim": out_dim
        },
        "text": {
            "vocab_size": vocab,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": dec_layers,
            "num_attention_heads": dec_heads,
            "num_key_value_heads": dec_kv,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0
        }
    });
    fs::write(
        dir.join("voice_config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut seed = 0xCAFE_BABE_1234_5678_u64;

    fn push_f16(
        owned: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        val_fn: &mut dyn FnMut(usize) -> f32,
    ) {
        let count: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(count * 2);
        for i in 0..count {
            bytes.extend_from_slice(&f16::from_f32(val_fn(i)).to_le_bytes());
        }
        owned.push((name, Dtype::F16, shape, bytes));
    }

    fn push_quant(
        owned: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        seed: &mut u64,
        group_size: usize,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        bits: usize,
    ) {
        let u32_per_row = (in_dim * bits) / 32;
        let groups = in_dim / group_size;
        let mut w_bytes = Vec::with_capacity(out_dim * u32_per_row * 4);
        for _ in 0..(out_dim * u32_per_row) {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let word = (*seed >> 32) as u32;
            w_bytes.extend_from_slice(&word.to_le_bytes());
        }
        owned.push((
            format!("{prefix}.weight"),
            Dtype::U32,
            vec![out_dim, u32_per_row],
            w_bytes,
        ));
        let scale_val = if bits == 8 { 0.002_f32 } else { 0.02_f32 };
        let bias_val = if bits == 8 { -0.25_f32 } else { -0.15_f32 };
        push_f16(
            owned,
            format!("{prefix}.scales"),
            vec![out_dim, groups],
            &mut |i| scale_val * (1.0 + ((i % 5) as f32) * 0.1),
        );
        push_f16(
            owned,
            format!("{prefix}.biases"),
            vec![out_dim, groups],
            &mut |i| bias_val + ((i % 7) as f32) * 0.01,
        );
    }

    // Conv2d1..3
    for (name, c_in) in [
        ("audio_tower.conv2d1", 1usize),
        ("audio_tower.conv2d2", c_hid),
        ("audio_tower.conv2d3", c_hid),
    ] {
        push_f16(
            &mut owned,
            format!("{name}.weight"),
            vec![c_hid, 3, 3, c_in],
            &mut |i| (((i % 7) as f32) - 3.0) * 0.02,
        );
        push_f16(&mut owned, format!("{name}.bias"), vec![c_hid], &mut |_| {
            0.01
        });
    }
    push_quant(
        &mut owned,
        &mut seed,
        group_size,
        "audio_tower.conv_out",
        d_model,
        c_hid * 4,
        4,
    );

    // Audio layers
    for l in 0..enc_layers {
        let p = format!("audio_tower.layers.{l}");
        push_f16(
            &mut owned,
            format!("{p}.self_attn_layer_norm.weight"),
            vec![d_model],
            &mut |_| 1.0,
        );
        push_f16(
            &mut owned,
            format!("{p}.self_attn_layer_norm.bias"),
            vec![d_model],
            &mut |_| 0.0,
        );
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            let full = format!("{p}.self_attn.{proj}");
            push_quant(
                &mut owned, &mut seed, group_size, &full, d_model, d_model, 4,
            );
            push_f16(
                &mut owned,
                format!("{full}.bias"),
                vec![d_model],
                &mut |_| 0.0,
            );
        }
        push_f16(
            &mut owned,
            format!("{p}.final_layer_norm.weight"),
            vec![d_model],
            &mut |_| 1.0,
        );
        push_f16(
            &mut owned,
            format!("{p}.final_layer_norm.bias"),
            vec![d_model],
            &mut |_| 0.0,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.fc1"),
            enc_ffn,
            d_model,
            4,
        );
        push_f16(
            &mut owned,
            format!("{p}.fc1.bias"),
            vec![enc_ffn],
            &mut |_| 0.0,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.fc2"),
            d_model,
            enc_ffn,
            4,
        );
        push_f16(
            &mut owned,
            format!("{p}.fc2.bias"),
            vec![d_model],
            &mut |_| 0.0,
        );
    }

    push_f16(
        &mut owned,
        "audio_tower.ln_post.weight".to_owned(),
        vec![d_model],
        &mut |_| 1.0,
    );
    push_f16(
        &mut owned,
        "audio_tower.ln_post.bias".to_owned(),
        vec![d_model],
        &mut |_| 0.0,
    );
    push_f16(
        &mut owned,
        "audio_tower.proj1.weight".to_owned(),
        vec![d_model, d_model],
        &mut |i| (((i % 9) as f32) - 4.0) * 0.01,
    );
    push_f16(
        &mut owned,
        "audio_tower.proj1.bias".to_owned(),
        vec![d_model],
        &mut |_| 0.0,
    );
    push_f16(
        &mut owned,
        "audio_tower.proj2.weight".to_owned(),
        vec![out_dim, d_model],
        &mut |i| (((i % 11) as f32) - 5.0) * 0.01,
    );
    push_f16(
        &mut owned,
        "audio_tower.proj2.bias".to_owned(),
        vec![out_dim],
        &mut |_| 0.0,
    );

    // Decoder weights
    push_quant(
        &mut owned,
        &mut seed,
        group_size,
        "model.embed_tokens",
        vocab,
        hidden,
        8,
    );
    let q_dim = dec_heads * head_dim;
    let kv_dim = dec_kv * head_dim;
    for l in 0..dec_layers {
        let p = format!("model.layers.{l}");
        push_f16(
            &mut owned,
            format!("{p}.input_layernorm.weight"),
            vec![hidden],
            &mut |_| 1.0,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.self_attn.q_proj"),
            q_dim,
            hidden,
            4,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.self_attn.k_proj"),
            kv_dim,
            hidden,
            4,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.self_attn.v_proj"),
            kv_dim,
            hidden,
            4,
        );
        push_f16(
            &mut owned,
            format!("{p}.self_attn.q_norm.weight"),
            vec![head_dim],
            &mut |_| 1.0,
        );
        push_f16(
            &mut owned,
            format!("{p}.self_attn.k_norm.weight"),
            vec![head_dim],
            &mut |_| 1.0,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.self_attn.o_proj"),
            hidden,
            q_dim,
            4,
        );
        push_f16(
            &mut owned,
            format!("{p}.post_attention_layernorm.weight"),
            vec![hidden],
            &mut |_| 1.0,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.mlp.gate_proj"),
            inter,
            hidden,
            4,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.mlp.up_proj"),
            inter,
            hidden,
            4,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.mlp.down_proj"),
            hidden,
            inter,
            4,
        );
    }
    push_f16(
        &mut owned,
        "model.norm.weight".to_owned(),
        vec![hidden],
        &mut |_| 1.0,
    );

    let mut views: HashMap<&str, TensorView<'_>> = HashMap::with_capacity(owned.len());
    for (name, dtype, shape, bytes) in &owned {
        views.insert(
            name.as_str(),
            TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
        );
    }
    fs::write(
        dir.join("model.safetensors"),
        safetensors::serialize(&views, None).unwrap(),
    )
    .unwrap();
}

#[test]
fn voice_config_schema_parses_without_gpu() {
    let dir = tempfile::tempdir().unwrap();
    build_synthetic_asr_dir(dir.path());
    let cfg: AsrVoiceConfig =
        serde_json::from_str(&fs::read_to_string(dir.path().join("voice_config.json")).unwrap())
            .unwrap();
    assert_eq!(cfg.audio.num_mel_bins, 32);
    assert_eq!(cfg.text.vocab_size, 64);
    assert_eq!(asr_feat_out_len(220), 29);
}

#[cfg(target_os = "macos")]
#[test]
fn qwen3_asr_metal_e2e_audio_cache_prefill_bias_lse_verify_and_trim() {
    use tensa_qwen3_asr::Qwen3Asr;

    if tensa_metal::MetalContext::new().is_err() {
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    build_synthetic_asr_dir(dir.path());
    let mut asr = Qwen3Asr::load_metal(dir.path(), 256).unwrap();

    // 1. Encode 220 mel frames (`2 full 100-frame chunks + 20 tail frames` = 29 output frames) both
    //    cold and via L1/L2 incremental `AsrAudioCache`.
    let n_mels = 32usize;
    let total_t = 220usize;
    let full_mel: Vec<f32> = (0..n_mels * total_t)
        .map(|i| (((i % 29) as f32) - 14.0) * 0.05)
        .collect();
    let (cold_feats, cold_seq) = asr.encode_audio_f32(&full_mel, total_t, 1.0, None).unwrap();
    assert_eq!(cold_seq, asr_feat_out_len(total_t));
    assert_eq!(cold_feats.len(), cold_seq * 128);
    assert!(cold_feats.iter().all(|v| v.to_f32().is_finite()));

    let mut cache = AsrAudioCache::new();
    let partial_t = 120usize;
    let mut partial_mel = vec![0.0_f32; n_mels * partial_t];
    for f in 0..n_mels {
        partial_mel[f * partial_t..(f + 1) * partial_t]
            .copy_from_slice(&full_mel[f * total_t..f * total_t + partial_t]);
    }
    let (_, partial_seq) = asr
        .encode_audio_f32(&partial_mel, partial_t, 1.0, Some(&mut cache))
        .unwrap();
    assert_eq!(partial_seq, asr_feat_out_len(partial_t));
    let (inc_feats, inc_seq) = asr
        .encode_audio_f32(&full_mel, total_t, 1.0, Some(&mut cache))
        .unwrap();
    assert_eq!(inc_seq, cold_seq);
    assert_eq!(
        cold_feats, inc_feats,
        "L1/L2 incremental audio cache must match cold encoding bit-for-bit"
    );

    // 2. Mixed prompt+audio prefill with logprob + sparse bias override
    let prefix = [1u32, 2, 3];
    let suffix = [4u32, 5];
    let (tok0, lp0, kv_pos) = asr
        .prefill_prompt_and_audio(&prefix, &cold_feats, cold_seq, &suffix, &[], &[], true)
        .unwrap();
    assert_eq!(kv_pos, prefix.len() + cold_seq + suffix.len());
    assert!(tok0 < 64);
    assert!(lp0.is_finite() && lp0 <= 0.0);

    // Re-running identical prefill hits KV prefix cache and returns exact same token/logprob.
    let (tok0_cached, lp0_cached, _) = asr
        .prefill_prompt_and_audio(&prefix, &cold_feats, cold_seq, &suffix, &[], &[], true)
        .unwrap();
    assert_eq!(tok0, tok0_cached);
    assert!((lp0 - lp0_cached).abs() < 1e-4);

    // Strong positive sparse bias forces chosen token ID deterministically.
    let forced_tok = (tok0 + 7) % 64;
    let (biased_tok, _, _) = asr
        .prefill_prompt_and_audio(
            &prefix,
            &cold_feats,
            cold_seq,
            &suffix,
            &[],
            &[(forced_tok, 50.0)],
            true,
        )
        .unwrap();
    assert_eq!(biased_tok, forced_tok);

    // 3. Single-step decode vs batch `verify_batch_with_biases`
    let (step1_tok, _) = asr
        .decode_step_with_biases(tok0, kv_pos, &[], true)
        .unwrap();
    let (step2_tok, _) = asr
        .decode_step_with_biases(step1_tok, kv_pos + 1, &[], true)
        .unwrap();
    let (batch_toks, batch_lps) = asr
        .verify_batch_with_biases(&[tok0, step1_tok], kv_pos, None, true)
        .unwrap();
    assert_eq!(batch_toks, vec![step1_tok, step2_tok]);
    assert_eq!(batch_lps.len(), 2);
    assert!(batch_lps.iter().all(|v| v.is_finite() && *v <= 0.0));

    // 4. Undersized mel/audio slices and overflowing start_pos must return Err instead of panicking
    assert!(
        asr.encode_audio_f32(&[0.0_f32; 10], 50, 1.0, None).is_err(),
        "undersized mel slice must return error"
    );
    assert!(
        asr.prefill_prompt_and_audio(
            &prefix,
            &cold_feats[..10],
            cold_seq,
            &suffix,
            &[],
            &[],
            false
        )
        .is_err(),
        "undersized audio_feats slice must return error"
    );
    assert!(
        asr.verify_batch_with_biases(&[tok0], usize::MAX, None, false)
            .is_err(),
        "overflowing start_pos must return error"
    );

    // 5. trim_memory and clean text-only prefill recovery
    asr.trim_memory();
    let (text_tok, _, text_kv) = asr.prefill_text_only(&[1, 2, 3, 4]).unwrap();
    assert!(text_tok < 64);
    assert_eq!(text_kv, 4);

    // 6. Config-vs-safetensors architecture mismatch must be rejected on load
    let bad_dir = tempfile::tempdir().unwrap();
    build_synthetic_asr_dir(bad_dir.path());
    let orig = fs::read_to_string(bad_dir.path().join("voice_config.json")).unwrap();
    let bad_cfg = orig.replace("\"encoder_ffn_dim\": 256", "\"encoder_ffn_dim\": 512");
    assert_ne!(orig, bad_cfg);
    fs::write(bad_dir.path().join("voice_config.json"), bad_cfg).unwrap();
    assert!(
        Qwen3Asr::load_metal(bad_dir.path(), 256).is_err(),
        "voice_config.json architecture mismatch must be rejected on load"
    );
}
