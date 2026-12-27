//! Phase 5 server integration tests for Fun-CosyVoice 3.0 (`clade:DES-526`, `clade:PLAN-120`):
//! - Offline `HfCache` detection of canonical & MLX checkpoints (`Family::CosyVoice3`)
//! - `CosyVoice3` `ModelAdapter` validation
//! - End-to-end `TensaHost` + `POST /v1/audio/speech` (WAV & 24 kHz streaming PCM)
//! - `CosyVoice3Talker` implementing `TalkerStream` at native 24 kHz with cooperative barge-in.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

mod common;

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::Result;
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use safetensors::{Dtype, serialize_to_file, tensor::TensorView};
use tensa_cosyvoice3::{COSYVOICE3_SAMPLE_RATE, CosyVoice3Config, audio::encode_wav_pcm16_bytes};
use tensa_fish_realtime::duplex::{TalkerAudioChunk, TalkerStream};
use tensa_server::host::{Family, HostError, ModelDiscovery, TensaHost};
use tensa_server_builtins::{CosyVoice3, cosyvoice3::LoadedCosyVoice3, realtime::CosyVoice3Talker};
use tokio::{fs, sync::mpsc};
use tower::ServiceExt;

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

fn tiny_config() -> CosyVoice3Config {
    let mut cfg = CosyVoice3Config::default();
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
    cfg.llm.qwen2.rope_theta = 10_000.0;
    cfg.llm.qwen2.max_position_embeddings = 256;
    cfg.llm.sampling.top_p = 0.8;
    cfg.llm.sampling.top_k = 8;
    cfg.llm.sampling.win_size = 4;
    cfg.llm.sampling.tau_r = 0.5;
    cfg.llm.sampling.max_token_text_ratio = 4.0;
    cfg.llm.sampling.min_token_text_ratio = 1.0;

    cfg.flow.input_size = 80;
    cfg.flow.output_size = 80;
    cfg.flow.spk_embed_dim = 192;
    cfg.flow.vocab_size = 32;
    cfg.flow.token_mel_ratio = 2;
    cfg.flow.pre_lookahead_len = 3;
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
    cfg.flow.dit.static_chunk_size = 4;
    cfg.flow.dit.conv_pos_kernel_size = 5;
    cfg.flow.dit.conv_pos_groups = 2;

    cfg.hifigan.in_channels = 80;
    cfg.hifigan.base_channels = 16;
    cfg.hifigan.nb_harmonics = 2;
    cfg.hifigan.upsample_rates = vec![8, 5, 3];
    cfg.hifigan.upsample_kernel_sizes = vec![16, 11, 7];
    cfg.hifigan.istft_n_fft = 16;
    cfg.hifigan.istft_hop_len = 4;
    cfg.hifigan.resblock_kernel_sizes = vec![3];
    cfg.hifigan.resblock_dilation_sizes = vec![vec![1, 3]];
    cfg.hifigan.source_resblock_kernel_sizes = vec![3, 3, 3];
    cfg.hifigan.source_resblock_dilation_sizes = vec![vec![1, 3], vec![1, 3], vec![1, 3]];
    cfg.hifigan.conv_pre_look_right = 2;
    cfg
}

fn push_f32(
    raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    vals: &[f32],
) {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    raw.push((name, shape, bytes));
}

fn push_det(
    raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    seed: u64,
    scale: f32,
) {
    let n: usize = shape.iter().product();
    let vals = det_vec(seed, n, scale);
    push_f32(raw, name, shape, &vals);
}

fn push_bn(raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>, pfx: &str, ch: usize, affine: bool) {
    push_f32(raw, format!("{pfx}.running_mean"), vec![ch], &vec![0.0; ch]);
    push_f32(raw, format!("{pfx}.running_var"), vec![ch], &vec![1.0; ch]);
    if affine {
        push_f32(raw, format!("{pfx}.weight"), vec![ch], &vec![1.0; ch]);
        push_f32(raw, format!("{pfx}.bias"), vec![ch], &vec![0.0; ch]);
    }
}

async fn write_synthetic_cosyvoice3_dir(dir: &Path) -> Result<()> {
    let cfg = tiny_config();
    fs::create_dir_all(dir).await?;
    fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg)?).await?;
    fs::write(
        dir.join("tokenizer.json"),
        r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            {
              "id": 2,
              "content": "<|endofprompt|>",
              "single_word": false,
              "lstrip": false,
              "rstrip": false,
              "normalized": false,
              "special": true
            }
          ],
          "normalizer": null,
          "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": null,
          "decoder": null,
          "model": {
            "type": "WordLevel",
            "vocab": {
              "<unk>": 0,
              "hello": 1,
              "<|endofprompt|>": 2,
              "world": 3,
              "test": 4
            },
            "unk_token": "<unk>"
          }
        }"#,
    )
    .await?;

    let mut raw: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let q = &cfg.llm.qwen2;
    let d = q.hidden_size;
    let inter = q.intermediate_size;
    let hd = d / q.num_attention_heads;
    let kv = q.num_key_value_heads * hd;
    let srows = cfg.llm.speech_token_size + cfg.llm.extended_vocab_size;

    push_det(
        &mut raw,
        "qwen2.model.embed_tokens.weight".into(),
        vec![q.vocab_size, d],
        1,
        0.05,
    );
    push_det(
        &mut raw,
        "llm.speech_embedding.weight".into(),
        vec![srows, d],
        2,
        0.05,
    );
    push_det(
        &mut raw,
        "llm.llm_decoder.weight".into(),
        vec![srows, d],
        3,
        0.05,
    );
    push_det(&mut raw, "qwen2.model.norm.weight".into(), vec![d], 4, 1.0);
    for i in 0..q.num_hidden_layers {
        let p = format!("qwen2.model.layers.{i}");
        push_det(
            &mut raw,
            format!("{p}.input_layernorm.weight"),
            vec![d],
            10,
            1.0,
        );
        push_det(
            &mut raw,
            format!("{p}.self_attn.q_proj.weight"),
            vec![d, d],
            11,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{p}.self_attn.q_proj.bias"),
            vec![d],
            12,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{p}.self_attn.k_proj.weight"),
            vec![kv, d],
            13,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{p}.self_attn.k_proj.bias"),
            vec![kv],
            14,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{p}.self_attn.v_proj.weight"),
            vec![kv, d],
            15,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{p}.self_attn.v_proj.bias"),
            vec![kv],
            16,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{p}.self_attn.o_proj.weight"),
            vec![d, d],
            17,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{p}.post_attention_layernorm.weight"),
            vec![d],
            18,
            1.0,
        );
        push_det(
            &mut raw,
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter, d],
            19,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{p}.mlp.up_proj.weight"),
            vec![inter, d],
            20,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{p}.mlp.down_proj.weight"),
            vec![d, inter],
            21,
            0.05,
        );
    }

    let f = &cfg.flow;
    let dit = &f.dit;
    let fd = dit.dim;
    let inner = dit.heads * dit.dim_head;
    let ff = fd * dit.ff_mult;
    let in_cat = dit.mel_dim * 2 + dit.mu_dim + dit.spk_dim;
    push_det(
        &mut raw,
        "flow.input_embedding.weight".into(),
        vec![f.vocab_size, f.input_size],
        30,
        0.05,
    );
    push_det(
        &mut raw,
        "flow.spk_embed_affine_layer.weight".into(),
        vec![f.output_size, f.spk_embed_dim],
        31,
        0.05,
    );
    push_det(
        &mut raw,
        "flow.spk_embed_affine_layer.bias".into(),
        vec![f.output_size],
        32,
        0.01,
    );
    push_det(
        &mut raw,
        "flow.pre_lookahead_layer.conv1.weight".into(),
        vec![
            f.pre_lookahead_channels,
            f.input_size,
            f.pre_lookahead_len + 1,
        ],
        33,
        0.05,
    );
    push_det(
        &mut raw,
        "flow.pre_lookahead_layer.conv1.bias".into(),
        vec![f.pre_lookahead_channels],
        34,
        0.01,
    );
    push_det(
        &mut raw,
        "flow.pre_lookahead_layer.conv2.weight".into(),
        vec![f.input_size, f.pre_lookahead_channels, 3],
        35,
        0.05,
    );
    push_det(
        &mut raw,
        "flow.pre_lookahead_layer.conv2.bias".into(),
        vec![f.input_size],
        36,
        0.01,
    );
    let est = "flow.decoder.estimator";
    push_det(
        &mut raw,
        format!("{est}.time_embed.time_mlp.0.weight"),
        vec![fd, 256],
        37,
        0.05,
    );
    push_det(
        &mut raw,
        format!("{est}.time_embed.time_mlp.0.bias"),
        vec![fd],
        38,
        0.01,
    );
    push_det(
        &mut raw,
        format!("{est}.time_embed.time_mlp.2.weight"),
        vec![fd, fd],
        39,
        0.05,
    );
    push_det(
        &mut raw,
        format!("{est}.time_embed.time_mlp.2.bias"),
        vec![fd],
        40,
        0.01,
    );
    push_det(
        &mut raw,
        format!("{est}.input_embed.proj.weight"),
        vec![fd, in_cat],
        41,
        0.05,
    );
    push_det(
        &mut raw,
        format!("{est}.input_embed.proj.bias"),
        vec![fd],
        42,
        0.01,
    );
    push_det(
        &mut raw,
        format!("{est}.input_embed.conv_pos_embed.conv1.weight"),
        vec![fd, fd / dit.conv_pos_groups, dit.conv_pos_kernel_size],
        43,
        0.05,
    );
    push_det(
        &mut raw,
        format!("{est}.input_embed.conv_pos_embed.conv1.bias"),
        vec![fd],
        44,
        0.01,
    );
    push_det(
        &mut raw,
        format!("{est}.input_embed.conv_pos_embed.conv2.weight"),
        vec![fd, fd / dit.conv_pos_groups, dit.conv_pos_kernel_size],
        45,
        0.05,
    );
    push_det(
        &mut raw,
        format!("{est}.input_embed.conv_pos_embed.conv2.bias"),
        vec![fd],
        46,
        0.01,
    );
    for i in 0..dit.depth {
        let b = format!("{est}.transformer_blocks.{i}");
        push_det(
            &mut raw,
            format!("{b}.attn_norm.linear.weight"),
            vec![6 * fd, fd],
            50,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{b}.attn_norm.linear.bias"),
            vec![6 * fd],
            51,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{b}.attn.to_q.weight"),
            vec![inner, fd],
            52,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{b}.attn.to_q.bias"),
            vec![inner],
            53,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{b}.attn.to_k.weight"),
            vec![inner, fd],
            54,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{b}.attn.to_k.bias"),
            vec![inner],
            55,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{b}.attn.to_v.weight"),
            vec![inner, fd],
            56,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{b}.attn.to_v.bias"),
            vec![inner],
            57,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{b}.attn.to_out.0.weight"),
            vec![fd, inner],
            58,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{b}.attn.to_out.0.bias"),
            vec![fd],
            59,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{b}.ff.ff.0.0.weight"),
            vec![ff, fd],
            60,
            0.05,
        );
        push_det(&mut raw, format!("{b}.ff.ff.0.0.bias"), vec![ff], 61, 0.01);
        push_det(
            &mut raw,
            format!("{b}.ff.ff.2.weight"),
            vec![fd, ff],
            62,
            0.05,
        );
        push_det(&mut raw, format!("{b}.ff.ff.2.bias"), vec![fd], 63, 0.01);
    }
    push_det(
        &mut raw,
        format!("{est}.norm_out.linear.weight"),
        vec![2 * fd, fd],
        64,
        0.05,
    );
    push_det(
        &mut raw,
        format!("{est}.norm_out.linear.bias"),
        vec![2 * fd],
        65,
        0.01,
    );
    push_det(
        &mut raw,
        format!("{est}.proj_out.weight"),
        vec![dit.mel_dim, fd],
        66,
        0.05,
    );
    push_det(
        &mut raw,
        format!("{est}.proj_out.bias"),
        vec![dit.mel_dim],
        67,
        0.01,
    );

    let h = &cfg.hifigan;
    let bc = h.base_channels;
    for i in 0..5 {
        let cin = if i == 0 { h.in_channels } else { bc };
        let k = if i == 0 { 4 } else { 3 };
        push_det(
            &mut raw,
            format!("hifigan.f0_predictor.condnet.{}.weight", i * 2),
            vec![bc, cin, k],
            70 + i as u64,
            0.05,
        );
        push_det(
            &mut raw,
            format!("hifigan.f0_predictor.condnet.{}.bias", i * 2),
            vec![bc],
            75 + i as u64,
            0.01,
        );
    }
    push_det(
        &mut raw,
        "hifigan.f0_predictor.classifier.weight".into(),
        vec![1, bc],
        80,
        0.05,
    );
    push_det(
        &mut raw,
        "hifigan.f0_predictor.classifier.bias".into(),
        vec![1],
        81,
        0.01,
    );
    push_det(
        &mut raw,
        "hifigan.m_source.l_linear.weight".into(),
        vec![1, h.nb_harmonics + 1],
        82,
        0.2,
    );
    push_det(
        &mut raw,
        "hifigan.m_source.l_linear.bias".into(),
        vec![1],
        83,
        0.0,
    );
    push_det(
        &mut raw,
        "hifigan.conv_pre.weight".into(),
        vec![bc, h.in_channels, h.conv_pre_look_right + 1],
        84,
        0.05,
    );
    push_det(&mut raw, "hifigan.conv_pre.bias".into(), vec![bc], 85, 0.01);
    for (i, &k) in h.upsample_kernel_sizes.iter().enumerate() {
        let cin = bc >> i;
        let cout = bc >> (i + 1);
        push_det(
            &mut raw,
            format!("hifigan.ups.{i}.weight"),
            vec![cout, cin, k],
            90 + i as u64,
            0.05,
        );
        push_det(
            &mut raw,
            format!("hifigan.ups.{i}.bias"),
            vec![cout],
            95 + i as u64,
            0.01,
        );
    }
    let stft_ch = h.istft_n_fft + 2;
    for (i, &u) in [15usize, 3usize, 1usize].iter().enumerate() {
        let cout = bc >> (i + 1);
        let k = if u == 1 { 1 } else { u * 2 };
        push_det(
            &mut raw,
            format!("hifigan.source_downs.{i}.weight"),
            vec![cout, stft_ch, k],
            100 + i as u64,
            0.05,
        );
        push_det(
            &mut raw,
            format!("hifigan.source_downs.{i}.bias"),
            vec![cout],
            105 + i as u64,
            0.01,
        );
        for d_idx in 0..2 {
            push_det(
                &mut raw,
                format!("hifigan.source_resblocks.{i}.convs1.{d_idx}.weight"),
                vec![cout, cout, 3],
                110,
                0.05,
            );
            push_det(
                &mut raw,
                format!("hifigan.source_resblocks.{i}.convs1.{d_idx}.bias"),
                vec![cout],
                111,
                0.01,
            );
            push_det(
                &mut raw,
                format!("hifigan.source_resblocks.{i}.convs2.{d_idx}.weight"),
                vec![cout, cout, 3],
                112,
                0.05,
            );
            push_det(
                &mut raw,
                format!("hifigan.source_resblocks.{i}.convs2.{d_idx}.bias"),
                vec![cout],
                113,
                0.01,
            );
            push_det(
                &mut raw,
                format!("hifigan.source_resblocks.{i}.activations1.{d_idx}.alpha"),
                vec![cout],
                114,
                1.0,
            );
            push_det(
                &mut raw,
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
            push_det(
                &mut raw,
                format!("hifigan.resblocks.{i}.convs1.{d_idx}.weight"),
                vec![ch, ch, 3],
                120,
                0.05,
            );
            push_det(
                &mut raw,
                format!("hifigan.resblocks.{i}.convs1.{d_idx}.bias"),
                vec![ch],
                121,
                0.01,
            );
            push_det(
                &mut raw,
                format!("hifigan.resblocks.{i}.convs2.{d_idx}.weight"),
                vec![ch, ch, 3],
                122,
                0.05,
            );
            push_det(
                &mut raw,
                format!("hifigan.resblocks.{i}.convs2.{d_idx}.bias"),
                vec![ch],
                123,
                0.01,
            );
            push_det(
                &mut raw,
                format!("hifigan.resblocks.{i}.activations1.{d_idx}.alpha"),
                vec![ch],
                124,
                1.0,
            );
            push_det(
                &mut raw,
                format!("hifigan.resblocks.{i}.activations2.{d_idx}.alpha"),
                vec![ch],
                125,
                1.0,
            );
        }
    }
    let last_ch = bc >> h.upsample_rates.len();
    push_det(
        &mut raw,
        "hifigan.conv_post.weight".into(),
        vec![stft_ch, last_ch, 7],
        130,
        0.05,
    );
    push_det(
        &mut raw,
        "hifigan.conv_post.bias".into(),
        vec![stft_ch],
        131,
        0.01,
    );

    // CAMPPlus weights under `campplus.*` (MLX unified single-file layout).
    let add_c2 = |raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                  k: &str,
                  co: usize,
                  ci: usize,
                  kh: usize,
                  kw: usize| {
        push_f32(
            raw,
            format!("campplus.{k}"),
            vec![co, ci, kh, kw],
            &vec![0.001; co * ci * kh * kw],
        );
    };
    let add_c1 =
        |raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>, k: &str, co: usize, ci: usize, kw: usize| {
            push_f32(
                raw,
                format!("campplus.{k}"),
                vec![co, ci, kw],
                &vec![0.001; co * ci * kw],
            );
        };
    add_c2(&mut raw, "head.conv1.weight", 32, 1, 3, 3);
    push_bn(&mut raw, "campplus.head.bn1", 32, true);
    for (n, s) in [
        ("layer1.0", 2),
        ("layer1.1", 1),
        ("layer2.0", 2),
        ("layer2.1", 1),
    ] {
        add_c2(&mut raw, &format!("head.{n}.conv1.weight"), 32, 32, 3, 3);
        push_bn(&mut raw, &format!("campplus.head.{n}.bn1"), 32, true);
        add_c2(&mut raw, &format!("head.{n}.conv2.weight"), 32, 32, 3, 3);
        push_bn(&mut raw, &format!("campplus.head.{n}.bn2"), 32, true);
        if s > 1 {
            add_c2(
                &mut raw,
                &format!("head.{n}.shortcut.0.weight"),
                32,
                32,
                1,
                1,
            );
            push_bn(&mut raw, &format!("campplus.head.{n}.shortcut.1"), 32, true);
        }
    }
    add_c2(&mut raw, "head.conv2.weight", 32, 32, 3, 3);
    push_bn(&mut raw, "campplus.head.bn2", 32, true);
    add_c1(&mut raw, "xvector.tdnn.linear.weight", 128, 320, 5);
    push_bn(
        &mut raw,
        "campplus.xvector.tdnn.nonlinear.batchnorm",
        128,
        true,
    );
    let mut ch = 128usize;
    for (bi, &nl) in [12usize, 24, 16].iter().enumerate() {
        for li in 0..nl {
            let p = format!("xvector.block{}.tdnnd{}", bi + 1, li + 1);
            push_bn(
                &mut raw,
                &format!("campplus.{p}.nonlinear1.batchnorm"),
                ch,
                true,
            );
            add_c1(&mut raw, &format!("{p}.linear1.weight"), 128, ch, 1);
            push_bn(
                &mut raw,
                &format!("campplus.{p}.nonlinear2.batchnorm"),
                128,
                true,
            );
            add_c1(
                &mut raw,
                &format!("{p}.cam_layer.linear_local.weight"),
                32,
                128,
                3,
            );
            add_c1(
                &mut raw,
                &format!("{p}.cam_layer.linear1.weight"),
                64,
                128,
                1,
            );
            push_f32(
                &mut raw,
                format!("campplus.{p}.cam_layer.linear1.bias"),
                vec![64],
                &[0.0; 64],
            );
            add_c1(
                &mut raw,
                &format!("{p}.cam_layer.linear2.weight"),
                32,
                64,
                1,
            );
            push_f32(
                &mut raw,
                format!("campplus.{p}.cam_layer.linear2.bias"),
                vec![32],
                &[0.0; 32],
            );
            ch += 32;
        }
        let out_ch = ch / 2;
        push_bn(
            &mut raw,
            &format!("campplus.xvector.transit{}.nonlinear.batchnorm", bi + 1),
            ch,
            true,
        );
        add_c1(
            &mut raw,
            &format!("xvector.transit{}.linear.weight", bi + 1),
            out_ch,
            ch,
            1,
        );
        ch = out_ch;
    }
    push_bn(
        &mut raw,
        "campplus.xvector.out_nonlinear.batchnorm",
        ch,
        true,
    );
    add_c1(&mut raw, "xvector.dense.linear.weight", 192, ch * 2, 1);
    push_bn(
        &mut raw,
        "campplus.xvector.dense.nonlinear.batchnorm",
        192,
        false,
    );

    let views: Vec<(&str, TensorView<'_>)> = raw
        .iter()
        .map(|(k, sh, b)| {
            (
                k.as_str(),
                TensorView::new(Dtype::F32, sh.clone(), b).expect("view"),
            )
        })
        .collect();
    serialize_to_file(views, None, &dir.join("model.safetensors"))?;
    Ok(())
}

async fn make_hf_snapshot(root: &Path, repo: &str, rev: &str, canonical: bool) -> Result<PathBuf> {
    let dir = root.join(format!("models--{repo}/snapshots/{rev}"));
    fs::create_dir_all(&dir).await?;
    fs::write(dir.join("config.json"), r#"{"model_type":"cosyvoice3"}"#).await?;
    fs::write(dir.join("tokenizer.json"), "{}").await?;
    if canonical {
        for name in [
            "llm.safetensors",
            "flow.safetensors",
            "hift.safetensors",
            "campplus.safetensors",
            "speech_tokenizer_v3.safetensors",
        ] {
            fs::write(dir.join(name), b"weights").await?;
        }
    } else {
        fs::write(dir.join("model.safetensors"), b"weights").await?;
    }
    Ok(dir)
}

#[tokio::test]
async fn test_hf_cache_discovers_canonical_and_mlx_cosyvoice3_checkpoints() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();

    let mlx_dir = make_hf_snapshot(
        root,
        "mlx-community--Fun-CosyVoice3-0.5B-2512-8bit",
        "aaa",
        false,
    )
    .await?;
    let canon_dir =
        make_hf_snapshot(root, "FunAudioLLM--Fun-CosyVoice3-0.5B-2512", "bbb", true).await?;
    // Incomplete snapshot (missing hift.safetensors) must be ignored.
    let broken = root.join("models--org--cosyvoice3-broken/snapshots/ccc");
    fs::create_dir_all(&broken).await?;
    fs::write(broken.join("config.json"), r#"{"model_type":"cosyvoice3"}"#).await?;
    fs::write(broken.join("tokenizer.json"), "{}").await?;
    fs::write(broken.join("llm.safetensors"), b"w").await?;

    let found = tensa_server_builtins::hf_cache(root)
        .families([Family::CosyVoice3])
        .discover()?;
    assert_eq!(found.len(), 2);
    for spec in &found {
        spec.validate()?;
    }
    let paths: Vec<PathBuf> = found
        .iter()
        .filter_map(|s| s.path().map(Path::to_owned))
        .collect();
    assert!(paths.contains(&mlx_dir));
    assert!(paths.contains(&canon_dir));
    Ok(())
}

#[tokio::test]
async fn test_cosyvoice3_adapter_rejects_missing_weights_before_load() -> Result<()> {
    let temp = tempfile::tempdir()?;
    fs::write(temp.path().join("config.json"), "{}").await?;
    fs::write(temp.path().join("tokenizer.json"), "{}").await?;
    let res = TensaHost::builder()
        .register(CosyVoice3::new("cv3-bad", temp.path()))
        .build()
        .await;
    assert!(matches!(res, Err(HostError::InvalidCheckpoint { .. })));
    Ok(())
}

#[tokio::test]
async fn test_cosyvoice3_http_speech_wav_stream_and_realtime_talker_e2e() -> Result<()> {
    let Some(backend) = common::open_backend_or_skip()? else {
        return Ok(());
    };
    let temp = tempfile::tempdir()?;
    let model_dir = temp.path().join("cv3-model");
    let voices_dir = temp.path().join("voices");
    write_synthetic_cosyvoice3_dir(&model_dir).await?;

    let ref_wav = encode_wav_pcm16_bytes(&vec![0.05_f32; 24_000], COSYVOICE3_SAMPLE_RATE)?;
    let ref_wav_b64 = BASE64.encode(&ref_wav);

    let host = TensaHost::builder()
        .backend(backend.clone())
        .data_dir(temp.path().join("data"))
        .register(CosyVoice3::new("cosyvoice3", &model_dir).voices_dir(&voices_dir))
        .build()
        .await?;

    // 1. Non-streaming WAV via POST /v1/audio/speech (also extracts & persists `alice.cv3_voice`).
    let wav_resp = host
        .router()
        .oneshot(
            Request::post("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "cosyvoice3",
                        "input": "hello world",
                        "voice": "alice",
                        "refAudioBase64": ref_wav_b64,
                        "response_format": "wav",
                        "seed": 42
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    let status = wav_resp.status();
    let sample_rate_hdr = wav_resp
        .headers()
        .get("x-audio-sample-rate")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let wav_bytes = to_bytes(wav_resp.into_body(), 8 << 20).await?;
    assert_eq!(
        status,
        StatusCode::OK,
        "unexpected error body: {}",
        String::from_utf8_lossy(&wav_bytes)
    );
    assert_eq!(sample_rate_hdr.as_deref(), Some("24000"));
    assert!(wav_bytes.len() > 44);
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");
    assert!(voices_dir.join("alice.cv3_voice").is_file());

    // 2. Streaming raw 24 kHz PCM via POST /v1/audio/speech (stream: true) reusing cached `alice`.
    let stream_resp = host
        .router()
        .oneshot(
            Request::post("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "cosyvoice3",
                        "input": "hello test",
                        "voice": "alice",
                        "stream": true,
                        "seed": 42
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(stream_resp.status(), StatusCode::OK);
    let ct = stream_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    assert!(ct.contains("rate=24000"), "unexpected content-type: {ct}");
    let pcm_bytes = to_bytes(stream_resp.into_body(), 8 << 20).await?;
    assert!(!pcm_bytes.is_empty());
    assert_eq!(pcm_bytes.len() % 2, 0);

    // 2b. Speed & pitch control (`speed: 1.5`) shortens streaming output, and invalid speed -> 400.
    let fast_resp = host
        .router()
        .oneshot(
            Request::post("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "cosyvoice3",
                        "input": "hello test",
                        "voice": "alice",
                        "stream": true,
                        "speed": 1.5,
                        "preserve_pitch": true,
                        "seed": 42
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(fast_resp.status(), StatusCode::OK);
    let fast_pcm = to_bytes(fast_resp.into_body(), 8 << 20).await?;
    assert!(!fast_pcm.is_empty());
    assert_eq!(fast_pcm.len() % 2, 0);
    assert!(
        fast_pcm.len() < pcm_bytes.len(),
        "expected speed=1.5 PCM ({} B) to be shorter than 1.0x PCM ({} B)",
        fast_pcm.len(),
        pcm_bytes.len()
    );

    let bad_speed_resp = host
        .router()
        .oneshot(
            Request::post("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "cosyvoice3",
                        "input": "hello test",
                        "voice": "alice",
                        "stream": true,
                        "speed": 3.0
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(bad_speed_resp.status(), StatusCode::BAD_REQUEST);

    host.shutdown().await?;

    // 3. Direct `CosyVoice3Talker` (`TalkerStream`) verification: native 24 kHz chunks +
    //    cooperative barge-in cancellation.
    let loaded = LoadedCosyVoice3::spawn_on(
        backend.device(),
        "cosyvoice3".to_owned(),
        model_dir,
        Some(voices_dir),
        0,
    )?;
    let talker: Arc<dyn TalkerStream> = Arc::new(CosyVoice3Talker::new(loaded.handle()));
    let (tx, mut rx) = mpsc::channel::<TalkerAudioChunk>(16);
    let cancel = Arc::new(AtomicBool::new(false));
    talker.synthesize_sentence(
        7,
        "hello world".to_owned(),
        Some("alice".to_owned()),
        Arc::clone(&cancel),
        tx,
    );
    let mut total_samples = 0usize;
    let mut saw_end = false;
    while let Some(chunk) = rx.recv().await {
        assert_eq!(chunk.generation_id, 7);
        total_samples += chunk.pcm_24k.len();
        if chunk.is_sentence_end {
            saw_end = true;
            break;
        }
    }
    assert!(
        total_samples > 0,
        "CosyVoice3Talker must emit native 24 kHz PCM"
    );
    assert!(
        saw_end,
        "CosyVoice3Talker must emit terminal is_sentence_end"
    );

    // Pre-cancelled turn produces zero chunks cleanly.
    let (tx2, mut rx2) = mpsc::channel::<TalkerAudioChunk>(4);
    let cancel2 = Arc::new(AtomicBool::new(true));
    cancel2.store(true, Ordering::Release);
    talker.synthesize_sentence(
        8,
        "hello".to_owned(),
        Some("alice".to_owned()),
        cancel2,
        tx2,
    );
    assert!(rx2.recv().await.is_none());
    drop(loaded);
    Ok(())
}
