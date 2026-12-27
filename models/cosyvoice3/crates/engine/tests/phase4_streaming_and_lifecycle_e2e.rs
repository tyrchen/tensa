//! Phase 4 bi-streaming state machine, seamless HiFT overlap-add continuity, cancellation,
//! circuit-breaker, and cross-session isolation E2E tests (`clade:PLAN-120` Phase 4,
//! `clade:DES-526` §6.1, §6.2).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::{collections::HashMap, sync::atomic::AtomicBool};

use safetensors::{Dtype, serialize_to_file, tensor::TensorView};
use tempfile::tempdir;
use tensa_cosyvoice3::{
    BiStreamSession, COSYVOICE3_SAMPLE_RATE, CausalHiFTGenerator, CausalMaskedDiffWithDiT,
    CloseReason, CosyVoice3Config, CosyVoice3Engine, CosyVoice3Error, CosyVoice3Lm, SessionPhase,
    VoiceProfile, WeightStore, voice_cache::VOICE_PROFILE_SCHEMA_VERSION,
};
use tensa_ops::{CAMP_EMB_DIM, CampPlus, CampTensor};
use tokenizers::Tokenizer;

fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let y = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let u = ((y >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

fn tiny_streaming_engine(dir: &std::path::Path) -> (CosyVoice3Engine, CosyVoice3Config) {
    let mut cfg = CosyVoice3Config::default();
    cfg.chunk_size = 4;
    cfg.llm.llm_input_size = 16;
    cfg.llm.llm_output_size = 16;
    cfg.llm.speech_token_size = 32;
    cfg.llm.extended_vocab_size = 8;
    cfg.llm.mix_ratio = [2, 3];
    cfg.llm.endofprompt_token_id = 2;
    cfg.llm.sos_token_id = 32;
    cfg.llm.eos_token_id = 33;
    cfg.llm.task_id_token_id = 34;
    cfg.llm.fill_token_id = 35;
    cfg.llm.qwen2.hidden_size = 16;
    cfg.llm.qwen2.intermediate_size = 32;
    cfg.llm.qwen2.num_hidden_layers = 1;
    cfg.llm.qwen2.num_attention_heads = 2;
    cfg.llm.qwen2.num_key_value_heads = 1;
    cfg.llm.qwen2.vocab_size = 32;
    cfg.llm.sampling.max_token_text_ratio = 4.0;
    cfg.llm.sampling.min_token_text_ratio = 2.0;

    // Keep mel_dim = 80 so VoiceProfile::validate() passes with zero bypass!
    cfg.flow.input_size = 80;
    cfg.flow.output_size = 80;
    cfg.flow.spk_embed_dim = 192;
    cfg.flow.vocab_size = 32;
    cfg.flow.token_mel_ratio = 2;
    cfg.flow.pre_lookahead_len = 2;
    cfg.flow.pre_lookahead_channels = 16;
    cfg.flow.cfm.n_timesteps = 2;
    cfg.flow.dit.dim = 16;
    cfg.flow.dit.depth = 1;
    cfg.flow.dit.heads = 2;
    cfg.flow.dit.dim_head = 8;
    cfg.flow.dit.ff_mult = 2;
    cfg.flow.dit.mel_dim = 80;
    cfg.flow.dit.mu_dim = 80;
    cfg.flow.dit.spk_dim = 80;
    cfg.flow.dit.static_chunk_size = 8;
    cfg.flow.dit.conv_pos_kernel_size = 3;
    cfg.flow.dit.conv_pos_groups = 2;

    cfg.hifigan.in_channels = 80;
    cfg.hifigan.base_channels = 16;
    cfg.hifigan.nb_harmonics = 2;
    cfg.hifigan.upsample_rates = vec![2, 2];
    cfg.hifigan.upsample_kernel_sizes = vec![4, 4];
    cfg.hifigan.istft_n_fft = 8;
    cfg.hifigan.istft_hop_len = 2;
    cfg.hifigan.resblock_kernel_sizes = vec![3];
    cfg.hifigan.resblock_dilation_sizes = vec![vec![1, 3]];
    cfg.hifigan.source_resblock_kernel_sizes = vec![3, 3];
    cfg.hifigan.source_resblock_dilation_sizes = vec![vec![1, 3], vec![1, 3]];
    cfg.hifigan.conv_pre_look_right = 2;

    let mut raw: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push = |name: String, shape: Vec<usize>, seed: u64, scale: f32| {
        let n: usize = shape.iter().product();
        let vals = det_vec(seed, n, scale);
        let mut bytes = Vec::with_capacity(n * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        raw.push((name, shape, bytes));
    };

    let q = &cfg.llm.qwen2;
    let d = q.hidden_size;
    let inter = q.intermediate_size;
    let kv = q.num_key_value_heads * (d / q.num_attention_heads);
    let srows = cfg.llm.speech_token_size + cfg.llm.extended_vocab_size;
    push(
        "qwen2.model.embed_tokens.weight".into(),
        vec![q.vocab_size, d],
        1,
        0.05,
    );
    push(
        "llm.speech_embedding.weight".into(),
        vec![srows, d],
        2,
        0.05,
    );
    push("llm.llm_decoder.weight".into(), vec![srows, d], 3, 0.05);
    push("qwen2.model.norm.weight".into(), vec![d], 4, 1.0);
    push(
        "qwen2.model.layers.0.input_layernorm.weight".into(),
        vec![d],
        10,
        1.0,
    );
    push(
        "qwen2.model.layers.0.self_attn.q_proj.weight".into(),
        vec![d, d],
        11,
        0.05,
    );
    push(
        "qwen2.model.layers.0.self_attn.q_proj.bias".into(),
        vec![d],
        12,
        0.01,
    );
    push(
        "qwen2.model.layers.0.self_attn.k_proj.weight".into(),
        vec![kv, d],
        13,
        0.05,
    );
    push(
        "qwen2.model.layers.0.self_attn.k_proj.bias".into(),
        vec![kv],
        14,
        0.01,
    );
    push(
        "qwen2.model.layers.0.self_attn.v_proj.weight".into(),
        vec![kv, d],
        15,
        0.05,
    );
    push(
        "qwen2.model.layers.0.self_attn.v_proj.bias".into(),
        vec![kv],
        16,
        0.01,
    );
    push(
        "qwen2.model.layers.0.self_attn.o_proj.weight".into(),
        vec![d, d],
        17,
        0.05,
    );
    push(
        "qwen2.model.layers.0.post_attention_layernorm.weight".into(),
        vec![d],
        18,
        1.0,
    );
    push(
        "qwen2.model.layers.0.mlp.gate_proj.weight".into(),
        vec![inter, d],
        19,
        0.05,
    );
    push(
        "qwen2.model.layers.0.mlp.up_proj.weight".into(),
        vec![inter, d],
        20,
        0.05,
    );
    push(
        "qwen2.model.layers.0.mlp.down_proj.weight".into(),
        vec![d, inter],
        21,
        0.05,
    );

    let f = &cfg.flow;
    let dit = &f.dit;
    let fd = dit.dim;
    let in_cat = dit.mel_dim * 2 + dit.mu_dim + dit.spk_dim;
    push(
        "flow.input_embedding.weight".into(),
        vec![f.vocab_size, f.input_size],
        30,
        0.05,
    );
    push(
        "flow.spk_embed_affine_layer.weight".into(),
        vec![f.output_size, f.spk_embed_dim],
        31,
        0.05,
    );
    push(
        "flow.spk_embed_affine_layer.bias".into(),
        vec![f.output_size],
        32,
        0.01,
    );
    push(
        "flow.pre_lookahead_layer.conv1.weight".into(),
        vec![
            f.pre_lookahead_channels,
            f.input_size,
            f.pre_lookahead_len + 1,
        ],
        33,
        0.05,
    );
    push(
        "flow.pre_lookahead_layer.conv1.bias".into(),
        vec![f.pre_lookahead_channels],
        34,
        0.01,
    );
    push(
        "flow.pre_lookahead_layer.conv2.weight".into(),
        vec![f.input_size, f.pre_lookahead_channels, 3],
        35,
        0.05,
    );
    push(
        "flow.pre_lookahead_layer.conv2.bias".into(),
        vec![f.input_size],
        36,
        0.01,
    );
    let est = "flow.decoder.estimator";
    push(
        format!("{est}.time_embed.time_mlp.0.weight"),
        vec![fd, 256],
        37,
        0.05,
    );
    push(
        format!("{est}.time_embed.time_mlp.0.bias"),
        vec![fd],
        38,
        0.01,
    );
    push(
        format!("{est}.time_embed.time_mlp.2.weight"),
        vec![fd, fd],
        39,
        0.05,
    );
    push(
        format!("{est}.time_embed.time_mlp.2.bias"),
        vec![fd],
        40,
        0.01,
    );
    push(
        format!("{est}.input_embed.proj.weight"),
        vec![fd, in_cat],
        41,
        0.05,
    );
    push(format!("{est}.input_embed.proj.bias"), vec![fd], 42, 0.01);
    push(
        format!("{est}.input_embed.conv_pos_embed.conv1.weight"),
        vec![fd, fd / dit.conv_pos_groups, dit.conv_pos_kernel_size],
        43,
        0.05,
    );
    push(
        format!("{est}.input_embed.conv_pos_embed.conv1.bias"),
        vec![fd],
        44,
        0.01,
    );
    push(
        format!("{est}.input_embed.conv_pos_embed.conv2.weight"),
        vec![fd, fd / dit.conv_pos_groups, dit.conv_pos_kernel_size],
        45,
        0.05,
    );
    push(
        format!("{est}.input_embed.conv_pos_embed.conv2.bias"),
        vec![fd],
        46,
        0.01,
    );
    let b = format!("{est}.transformer_blocks.0");
    push(
        format!("{b}.attn_norm.linear.weight"),
        vec![6 * fd, fd],
        50,
        0.05,
    );
    push(format!("{b}.attn_norm.linear.bias"), vec![6 * fd], 51, 0.01);
    push(format!("{b}.attn.to_q.weight"), vec![fd, fd], 52, 0.05);
    push(format!("{b}.attn.to_q.bias"), vec![fd], 53, 0.01);
    push(format!("{b}.attn.to_k.weight"), vec![fd, fd], 54, 0.05);
    push(format!("{b}.attn.to_k.bias"), vec![fd], 55, 0.01);
    push(format!("{b}.attn.to_v.weight"), vec![fd, fd], 56, 0.05);
    push(format!("{b}.attn.to_v.bias"), vec![fd], 57, 0.01);
    push(format!("{b}.attn.to_out.0.weight"), vec![fd, fd], 58, 0.05);
    push(format!("{b}.attn.to_out.0.bias"), vec![fd], 59, 0.01);
    push(format!("{b}.ff.ff.0.0.weight"), vec![fd * 2, fd], 60, 0.05);
    push(format!("{b}.ff.ff.0.0.bias"), vec![fd * 2], 61, 0.01);
    push(format!("{b}.ff.ff.2.weight"), vec![fd, fd * 2], 62, 0.05);
    push(format!("{b}.ff.ff.2.bias"), vec![fd], 63, 0.01);
    push(
        format!("{est}.norm_out.linear.weight"),
        vec![2 * fd, fd],
        64,
        0.05,
    );
    push(
        format!("{est}.norm_out.linear.bias"),
        vec![2 * fd],
        65,
        0.01,
    );
    push(
        format!("{est}.proj_out.weight"),
        vec![dit.mel_dim, fd],
        66,
        0.05,
    );
    push(format!("{est}.proj_out.bias"), vec![dit.mel_dim], 67, 0.01);

    let h = &cfg.hifigan;
    let bc = h.base_channels;
    for i in 0..5 {
        let cin = if i == 0 { h.in_channels } else { bc };
        let k = if i == 0 { 4 } else { 3 };
        push(
            format!("hifigan.f0_predictor.condnet.{}.weight", i * 2),
            vec![bc, cin, k],
            70 + i as u64,
            0.05,
        );
        push(
            format!("hifigan.f0_predictor.condnet.{}.bias", i * 2),
            vec![bc],
            75 + i as u64,
            0.01,
        );
    }
    push(
        "hifigan.f0_predictor.classifier.weight".into(),
        vec![1, bc],
        80,
        0.05,
    );
    push(
        "hifigan.f0_predictor.classifier.bias".into(),
        vec![1],
        81,
        0.01,
    );
    push(
        "hifigan.m_source.l_linear.weight".into(),
        vec![1, h.nb_harmonics + 1],
        82,
        0.2,
    );
    push("hifigan.m_source.l_linear.bias".into(), vec![1], 83, 0.0);
    push(
        "hifigan.conv_pre.weight".into(),
        vec![bc, h.in_channels, h.conv_pre_look_right + 1],
        84,
        0.05,
    );
    push("hifigan.conv_pre.bias".into(), vec![bc], 85, 0.01);
    for (i, &k) in h.upsample_kernel_sizes.iter().enumerate() {
        let cin = bc >> i;
        let cout = bc >> (i + 1);
        push(
            format!("hifigan.ups.{i}.weight"),
            vec![cout, cin, k],
            90 + i as u64,
            0.05,
        );
        push(
            format!("hifigan.ups.{i}.bias"),
            vec![cout],
            95 + i as u64,
            0.01,
        );
    }
    let stft_ch = h.istft_n_fft + 2;
    for (i, &u) in [2usize, 1usize].iter().enumerate() {
        let cout = bc >> (i + 1);
        let k = if u == 1 { 1 } else { u * 2 };
        push(
            format!("hifigan.source_downs.{i}.weight"),
            vec![cout, stft_ch, k],
            100 + i as u64,
            0.05,
        );
        push(
            format!("hifigan.source_downs.{i}.bias"),
            vec![cout],
            105 + i as u64,
            0.01,
        );
        for d_idx in 0..2 {
            push(
                format!("hifigan.source_resblocks.{i}.convs1.{d_idx}.weight"),
                vec![cout, cout, 3],
                110,
                0.05,
            );
            push(
                format!("hifigan.source_resblocks.{i}.convs1.{d_idx}.bias"),
                vec![cout],
                111,
                0.01,
            );
            push(
                format!("hifigan.source_resblocks.{i}.convs2.{d_idx}.weight"),
                vec![cout, cout, 3],
                112,
                0.05,
            );
            push(
                format!("hifigan.source_resblocks.{i}.convs2.{d_idx}.bias"),
                vec![cout],
                113,
                0.01,
            );
            push(
                format!("hifigan.source_resblocks.{i}.activations1.{d_idx}.alpha"),
                vec![cout],
                114,
                1.0,
            );
            push(
                format!("hifigan.source_resblocks.{i}.activations2.{d_idx}.alpha"),
                vec![cout],
                115,
                1.0,
            );
        }
    }
    for i in 0..h.upsample_rates.len() {
        let ch = bc >> (i + 1);
        for d_idx in 0..2 {
            push(
                format!("hifigan.resblocks.{i}.convs1.{d_idx}.weight"),
                vec![ch, ch, 3],
                120,
                0.05,
            );
            push(
                format!("hifigan.resblocks.{i}.convs1.{d_idx}.bias"),
                vec![ch],
                121,
                0.01,
            );
            push(
                format!("hifigan.resblocks.{i}.convs2.{d_idx}.weight"),
                vec![ch, ch, 3],
                122,
                0.05,
            );
            push(
                format!("hifigan.resblocks.{i}.convs2.{d_idx}.bias"),
                vec![ch],
                123,
                0.01,
            );
            push(
                format!("hifigan.resblocks.{i}.activations1.{d_idx}.alpha"),
                vec![ch],
                124,
                1.0,
            );
            push(
                format!("hifigan.resblocks.{i}.activations2.{d_idx}.alpha"),
                vec![ch],
                125,
                1.0,
            );
        }
    }
    let last_ch = bc >> h.upsample_rates.len();
    push(
        "hifigan.conv_post.weight".into(),
        vec![stft_ch, last_ch, 7],
        130,
        0.05,
    );
    push("hifigan.conv_post.bias".into(), vec![stft_ch], 131, 0.01);

    let st_path = dir.join("stream.safetensors");
    let views: Vec<(&str, TensorView<'_>)> = raw
        .iter()
        .map(|(k, sh, b)| {
            (
                k.as_str(),
                TensorView::new(Dtype::F32, sh.clone(), b).expect("view"),
            )
        })
        .collect();
    serialize_to_file(views, None, &st_path).expect("write");
    let store = WeightStore::open_file(&st_path).expect("open");

    let mut cb = HashMap::<String, CampTensor>::new();
    let add_bn = |m: &mut HashMap<String, CampTensor>, pfx: &str, ch: usize, aff: bool| {
        m.insert(
            format!("{pfx}.running_mean"),
            CampTensor {
                shape: vec![ch],
                data: vec![0.0; ch],
            },
        );
        m.insert(
            format!("{pfx}.running_var"),
            CampTensor {
                shape: vec![ch],
                data: vec![1.0; ch],
            },
        );
        if aff {
            m.insert(
                format!("{pfx}.weight"),
                CampTensor {
                    shape: vec![ch],
                    data: vec![1.0; ch],
                },
            );
            m.insert(
                format!("{pfx}.bias"),
                CampTensor {
                    shape: vec![ch],
                    data: vec![0.0; ch],
                },
            );
        }
    };
    let add_c2 = |m: &mut HashMap<String, CampTensor>,
                  k: &str,
                  co: usize,
                  ci: usize,
                  kh: usize,
                  kw: usize| {
        m.insert(
            k.to_owned(),
            CampTensor {
                shape: vec![co, ci, kh, kw],
                data: vec![0.001; co * ci * kh * kw],
            },
        );
    };
    let add_c1 = |m: &mut HashMap<String, CampTensor>, k: &str, co: usize, ci: usize, kw: usize| {
        m.insert(
            k.to_owned(),
            CampTensor {
                shape: vec![co, ci, kw],
                data: vec![0.001; co * ci * kw],
            },
        );
    };
    add_c2(&mut cb, "head.conv1.weight", 32, 1, 3, 3);
    add_bn(&mut cb, "head.bn1", 32, true);
    for (n, s) in [
        ("layer1.0", 2),
        ("layer1.1", 1),
        ("layer2.0", 2),
        ("layer2.1", 1),
    ] {
        add_c2(&mut cb, &format!("head.{n}.conv1.weight"), 32, 32, 3, 3);
        add_bn(&mut cb, &format!("head.{n}.bn1"), 32, true);
        add_c2(&mut cb, &format!("head.{n}.conv2.weight"), 32, 32, 3, 3);
        add_bn(&mut cb, &format!("head.{n}.bn2"), 32, true);
        if s > 1 {
            add_c2(
                &mut cb,
                &format!("head.{n}.shortcut.0.weight"),
                32,
                32,
                1,
                1,
            );
            add_bn(&mut cb, &format!("head.{n}.shortcut.1"), 32, true);
        }
    }
    add_c2(&mut cb, "head.conv2.weight", 32, 32, 3, 3);
    add_bn(&mut cb, "head.bn2", 32, true);
    add_c1(&mut cb, "xvector.tdnn.linear.weight", 128, 320, 5);
    add_bn(&mut cb, "xvector.tdnn.nonlinear.batchnorm", 128, true);
    let mut ch = 128;
    for (bi, &nl) in [12usize, 24, 16].iter().enumerate() {
        for li in 0..nl {
            let p = format!("xvector.block{}.tdnnd{}", bi + 1, li + 1);
            add_bn(&mut cb, &format!("{p}.nonlinear1.batchnorm"), ch, true);
            add_c1(&mut cb, &format!("{p}.linear1.weight"), 128, ch, 1);
            add_bn(&mut cb, &format!("{p}.nonlinear2.batchnorm"), 128, true);
            add_c1(
                &mut cb,
                &format!("{p}.cam_layer.linear_local.weight"),
                32,
                128,
                3,
            );
            add_c1(
                &mut cb,
                &format!("{p}.cam_layer.linear1.weight"),
                64,
                128,
                1,
            );
            cb.insert(
                format!("{p}.cam_layer.linear1.bias"),
                CampTensor {
                    shape: vec![64],
                    data: vec![0.0; 64],
                },
            );
            add_c1(&mut cb, &format!("{p}.cam_layer.linear2.weight"), 32, 64, 1);
            cb.insert(
                format!("{p}.cam_layer.linear2.bias"),
                CampTensor {
                    shape: vec![32],
                    data: vec![0.0; 32],
                },
            );
            ch += 32;
        }
        let out_ch = ch / 2;
        add_bn(
            &mut cb,
            &format!("xvector.transit{}.nonlinear.batchnorm", bi + 1),
            ch,
            true,
        );
        add_c1(
            &mut cb,
            &format!("xvector.transit{}.linear.weight", bi + 1),
            out_ch,
            ch,
            1,
        );
        ch = out_ch;
    }
    add_bn(&mut cb, "xvector.out_nonlinear.batchnorm", ch, true);
    add_c1(
        &mut cb,
        "xvector.dense.linear.weight",
        CAMP_EMB_DIM,
        ch * 2,
        1,
    );
    add_bn(
        &mut cb,
        "xvector.dense.nonlinear.batchnorm",
        CAMP_EMB_DIM,
        false,
    );

    let tok_json = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        { "id": 2, "content": "<|endofprompt|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
      ],
      "normalizer": null,
      "pre_tokenizer": { "type": "Whitespace" },
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {
          "<unk>": 0, "You": 1, "<|endofprompt|>": 2, "are": 3, "a": 4,
          "helpful": 5, "assistant.": 6, "hello": 7, "world": 8, "fast": 9, "stream": 10
        },
        "unk_token": "<unk>"
      }
    }"#;

    let engine = CosyVoice3Engine::from_parts(
        cfg.clone(),
        Tokenizer::from_bytes(tok_json.as_bytes()).expect("tok"),
        CampPlus::from_tensors(&cb).expect("camp"),
        None,
        CosyVoice3Lm::from_weights(&store, &cfg).expect("lm"),
        CausalMaskedDiffWithDiT::from_weights(&store, &cfg).expect("flow"),
        CausalHiFTGenerator::from_weights(&store, &cfg).expect("hift"),
        None,
        store.total_bytes(),
    );
    (engine, cfg)
}

fn make_profile(cfg: &CosyVoice3Config, id: &str, spk_val: f32) -> VoiceProfile {
    VoiceProfile {
        schema_version: VOICE_PROFILE_SCHEMA_VERSION,
        voice_id: id.to_owned(),
        model_fingerprint: format!("{}:{}:parts", cfg.architecture, cfg.llm_variant),
        audio_sha256: "ab".repeat(32),
        prompt_text: None,
        speaker_embedding: vec![spk_val; 192],
        prompt_speech_tokens: vec![1, 2],
        prompt_mel: vec![0.0_f32; 4 * 80],
        prompt_mel_frames: 4,
    }
}

#[test]
fn bistream_session_lifecycle_interleaving_and_cross_session_isolation() {
    let dir = tempdir().expect("tempdir");
    let (engine, cfg) = tiny_streaming_engine(dir.path());
    let cancel = AtomicBool::new(false);

    // 1. Happy path: Ready -> Streaming -> Closed(Completed)
    let prof_a = make_profile(&cfg, "voice_a", 0.1);
    let mut sess =
        BiStreamSession::open(&engine, prof_a.clone(), None, None, None, 123).expect("open");
    assert_eq!(sess.phase(), SessionPhase::Ready);

    // Control injection inside text delta is rejected cleanly without corrupting Ready state.
    let inj = sess.push_text(&engine, "bad <|endofprompt|> inject", &cancel);
    assert!(matches!(inj, Err(CosyVoice3Error::Validation { .. })));
    assert_eq!(sess.phase(), SessionPhase::Ready);
    // Oversized text delta exceeding MAX_TEXT_BYTES is rejected cleanly.
    let huge = "hello ".repeat(4_000);
    let ovf = sess.push_text(&engine, &huge, &cancel);
    assert!(matches!(ovf, Err(CosyVoice3Error::Validation { .. })));
    assert_eq!(sess.phase(), SessionPhase::Closed(CloseReason::Error));
    // Re-open clean session for full streaming test.
    let mut sess =
        BiStreamSession::open(&engine, prof_a.clone(), None, None, None, 123).expect("reopen a");

    let mut all_chunks = Vec::new();
    all_chunks.extend(
        sess.push_text(&engine, "hello world", &cancel)
            .expect("delta 1"),
    );
    assert_eq!(sess.phase(), SessionPhase::Streaming);
    all_chunks.extend(
        sess.push_text(&engine, "fast stream", &cancel)
            .expect("delta 2"),
    );
    sess.begin_drain().expect("enter draining");
    assert_eq!(sess.phase(), SessionPhase::Draining);
    assert!(matches!(
        sess.push_text(&engine, "after drain", &cancel),
        Err(CosyVoice3Error::SessionState(_))
    ));
    let (final_chunks, stats) = sess.finish(&engine, &cancel).expect("finish");
    all_chunks.extend(final_chunks);
    assert_eq!(sess.phase(), SessionPhase::Closed(CloseReason::Completed));
    assert!(!all_chunks.is_empty());
    assert!(all_chunks.last().expect("last").is_final);
    assert_eq!(stats.sample_rate, COSYVOICE3_SAMPLE_RATE);
    assert!(stats.audio_samples > 0);
    for (idx, chunk) in all_chunks.iter().enumerate() {
        assert_eq!(chunk.chunk_index, idx);
        assert!(
            chunk
                .samples
                .iter()
                .all(|&s| s.is_finite() && s.abs() <= 0.99 + 1e-6)
        );
    }

    // 2. Illegal transitions after Closed are rejected cleanly.
    assert!(matches!(
        sess.push_text(&engine, "late", &cancel),
        Err(CosyVoice3Error::SessionState(_))
    ));
    assert!(matches!(
        sess.finish(&engine, &cancel),
        Err(CosyVoice3Error::SessionState(_))
    ));

    // 3. Mid-stream barge-in cancellation + cross-session isolation:
    // Abort Session B mid-stream, then run Session C with same seed/profile as A -> bit-identical!
    let prof_b = make_profile(&cfg, "voice_b", -0.2);
    let mut sess_b = BiStreamSession::open(&engine, prof_b, None, None, None, 999).expect("open b");
    let _ = sess_b
        .push_text(&engine, "hello world", &cancel)
        .expect("b delta");
    let cancel_b = AtomicBool::new(true);
    let aborted = sess_b.push_text(&engine, "fast stream", &cancel_b);
    assert!(matches!(aborted, Err(CosyVoice3Error::Cancelled)));
    assert_eq!(sess_b.phase(), SessionPhase::Closed(CloseReason::Cancelled));

    let mut sess_c = BiStreamSession::open(&engine, prof_a, None, None, None, 123).expect("open c");
    let mut c_chunks = Vec::new();
    c_chunks.extend(
        sess_c
            .push_text(&engine, "hello world", &cancel)
            .expect("c1"),
    );
    c_chunks.extend(
        sess_c
            .push_text(&engine, "fast stream", &cancel)
            .expect("c2"),
    );
    let (c_final, _) = sess_c.finish(&engine, &cancel).expect("c finish");
    c_chunks.extend(c_final);

    let pcm_a: Vec<f32> = all_chunks.into_iter().flat_map(|c| c.samples).collect();
    let pcm_c: Vec<f32> = c_chunks.into_iter().flat_map(|c| c.samples).collect();
    assert_eq!(pcm_a.len(), pcm_c.len());
    for (x, y) in pcm_a.iter().zip(&pcm_c) {
        assert!(
            (x - y).abs() < 1e-6,
            "cross-session drift detected: {x} vs {y}"
        );
    }

    // 4. Incremental callback forwarding (`push_text_with` / `finish_with`) aborts immediately
    // on slow consumer without synthesizing the remainder of the utterance.
    let prof_d = make_profile(&cfg, "voice_d", 0.1);
    let mut sess_d = BiStreamSession::open(&engine, prof_d, None, None, None, 123).expect("open d");
    let mut seen_during_push = 0usize;
    sess_d
        .push_text_with(
            &engine,
            "hello world fast stream hello world fast stream",
            &cancel,
            |chunk| {
                assert_eq!(chunk.chunk_index, seen_during_push);
                seen_during_push += 1;
                std::ops::ControlFlow::Break(CloseReason::SlowConsumer)
            },
        )
        .expect("push_text_with break");
    if seen_during_push > 0 {
        assert_eq!(
            sess_d.phase(),
            SessionPhase::Closed(CloseReason::SlowConsumer)
        );
        assert!(matches!(
            sess_d.finish(&engine, &cancel),
            Err(CosyVoice3Error::SessionState(_))
        ));
    } else {
        // If no chunk emitted during push_text, abort on the very first chunk during finish_with.
        let mut seen_during_finish = 0usize;
        let _ = sess_d
            .finish_with(&engine, &cancel, |_chunk| {
                seen_during_finish += 1;
                std::ops::ControlFlow::Break(CloseReason::SlowConsumer)
            })
            .expect("finish_with break");
        assert_eq!(seen_during_finish, 1);
        assert_eq!(
            sess_d.phase(),
            SessionPhase::Closed(CloseReason::SlowConsumer)
        );
    }

    // 5. CPU HiFT streaming same-interval overlap-add conserves exact sample count across chunks.
    let mel = det_vec(4242, 6 * 80, 0.2);
    let offline = engine
        .hift_synthesize(&mel, 6, true, None)
        .expect("offline hift");
    for splits in [&[3usize, 3][..], &[2, 2, 2][..], &[1, 5][..]] {
        let mut st = tensa_cosyvoice3::HiFtStreamState::new(cfg.hifigan.nb_harmonics + 1);
        let mut total_streamed = 0usize;
        let mut cursor = 0usize;
        for (i, &n) in splits.iter().enumerate() {
            let finalize = i + 1 == splits.len();
            let pcm = engine
                .hift_synthesize(
                    &mel[cursor * 80..(cursor + n) * 80],
                    n,
                    finalize,
                    Some(&mut st),
                )
                .expect("stream hift");
            total_streamed += pcm.len();
            cursor += n;
        }
        assert_eq!(
            total_streamed,
            offline.len(),
            "CPU HiFT streaming lost or added samples for splits {splits:?}"
        );
        assert!(st.overlap_tail.is_empty() && st.overlap_mel.is_empty());
    }
}

#[test]
fn empty_prompt_speech_tokens_ignores_prompt_text_without_echoing() {
    let dir = tempdir().expect("tempdir");
    let (mut engine, cfg) = tiny_streaming_engine(dir.path());
    let cancel = AtomicBool::new(false);

    // Simulate a saved voice whose profile carries a VoxCPM2 `prompt_text`, on a checkpoint
    // without `speech_tokenizer_v3` (`prompt_speech_tokens` empty). Both offline and streaming
    // must gracefully fall back to CrossLingual and produce identical output to `prompt_text=None`
    // rather than injecting `prompt_text` into the LM text stream or failing.
    let mut prof_with_prompt = make_profile(&cfg, "voice_no_s3", 0.25);
    prof_with_prompt.prompt_speech_tokens.clear();
    prof_with_prompt.prompt_text = Some("hello world".to_owned());

    let mut prof_without_prompt = prof_with_prompt.clone();
    prof_without_prompt.prompt_text = None;

    // 1. Streaming parity: `prompt_text = Some(...)` matches `prompt_text = None` bit-for-bit.
    let mut s_with = BiStreamSession::open(
        &engine,
        prof_with_prompt.clone(),
        Some("hello world"),
        None,
        None,
        777,
    )
    .expect("open with prompt_text");
    let mut pcm_with = Vec::new();
    for ch in s_with
        .push_text(&engine, "fast stream", &cancel)
        .expect("push with")
    {
        pcm_with.extend_from_slice(&ch.samples);
    }
    s_with.begin_drain().expect("drain with");
    let (tail_with, stats_with) = s_with.finish(&engine, &cancel).expect("finish with");
    for ch in tail_with {
        pcm_with.extend_from_slice(&ch.samples);
    }

    let mut s_none = BiStreamSession::open(&engine, prof_without_prompt, None, None, None, 777)
        .expect("open without prompt_text");
    let mut pcm_none = Vec::new();
    for ch in s_none
        .push_text(&engine, "fast stream", &cancel)
        .expect("push none")
    {
        pcm_none.extend_from_slice(&ch.samples);
    }
    s_none.begin_drain().expect("drain none");
    let (tail_none, stats_none) = s_none.finish(&engine, &cancel).expect("finish none");
    for ch in tail_none {
        pcm_none.extend_from_slice(&ch.samples);
    }

    assert_eq!(stats_with.speech_tokens, stats_none.speech_tokens);
    assert_eq!(pcm_with, pcm_none);

    // 2. Offline parity: cached voice with `prompt_text` and empty `prompt_speech_tokens`
    // succeeds cleanly via CrossLingual fallback and matches `prompt_text = None`.
    engine
        .voice_cache_mut()
        .put(prof_with_prompt)
        .expect("cache voice");
    let req_with = tensa_cosyvoice3::SynthesisRequest::builder()
        .text("fast stream")
        .voice_id("voice_no_s3")
        .prompt_text("hello world")
        .seed(777)
        .build();
    let (off_with, off_stats_with) = engine.synthesize(&req_with, &cancel).expect("off with");

    let mut prof_clean = make_profile(&cfg, "voice_no_s3_clean", 0.25);
    prof_clean.prompt_speech_tokens.clear();
    engine
        .voice_cache_mut()
        .put(prof_clean)
        .expect("cache clean voice");
    let req_none = tensa_cosyvoice3::SynthesisRequest::builder()
        .text("fast stream")
        .voice_id("voice_no_s3_clean")
        .seed(777)
        .build();
    let (off_none, off_stats_none) = engine.synthesize(&req_none, &cancel).expect("off none");
    assert_eq!(off_stats_with.speech_tokens, off_stats_none.speech_tokens);
    assert_eq!(off_with, off_none);
}
