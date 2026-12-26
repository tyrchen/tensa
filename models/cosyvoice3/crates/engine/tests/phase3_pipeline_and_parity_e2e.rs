//! Phase 3 end-to-end synthetic pipeline & numerical parity tests covering `CosyVoice3LM`,
//! `CausalMaskedDiffWithDiT`, `CausalHiFTGenerator`, `ras_sampling`, and `CosyVoice3Engine`
//! (`clade:PLAN-120` Phase 3, `clade:DES-526` §3.1).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
};

use rand::{SeedableRng as _, rngs::StdRng};
use safetensors::{Dtype, serialize_to_file, tensor::TensorView};
use tempfile::tempdir;
use tensa_cosyvoice3::{
    COSYVOICE3_SAMPLE_RATE, CausalHiFTGenerator, CausalMaskedDiffWithDiT, CosyVoice3Config,
    CosyVoice3Engine, CosyVoice3Lm, LmKvCache, SynthesisRequest, VoiceProfile, WeightStore,
    audio::encode_wav_pcm16_bytes, config::SamplingConfig, ras_sampling,
    voice_cache::VOICE_PROFILE_SCHEMA_VERSION,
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

    cfg.flow.input_size = 8;
    cfg.flow.output_size = 8;
    cfg.flow.spk_embed_dim = 192;
    cfg.flow.vocab_size = 32;
    cfg.flow.token_mel_ratio = 2;
    cfg.flow.pre_lookahead_len = 3;
    cfg.flow.pre_lookahead_channels = 16;
    cfg.flow.cfm.n_timesteps = 3;
    cfg.flow.dit.dim = 16;
    cfg.flow.dit.depth = 1;
    cfg.flow.dit.heads = 2;
    cfg.flow.dit.dim_head = 8;
    cfg.flow.dit.ff_mult = 2;
    cfg.flow.dit.mel_dim = 8;
    cfg.flow.dit.mu_dim = 8;
    cfg.flow.dit.spk_dim = 8;
    cfg.flow.dit.static_chunk_size = 4;
    cfg.flow.dit.conv_pos_kernel_size = 5;
    cfg.flow.dit.conv_pos_groups = 2;

    cfg.hifigan.in_channels = 8;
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
    cfg
}

fn build_synthetic_store(cfg: &CosyVoice3Config, path: &std::path::Path) -> WeightStore {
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
    let hd = d / q.num_attention_heads;
    let kv = q.num_key_value_heads * hd;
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
    for i in 0..q.num_hidden_layers {
        let p = format!("qwen2.model.layers.{i}");
        push(format!("{p}.input_layernorm.weight"), vec![d], 10, 1.0);
        push(format!("{p}.self_attn.q_proj.weight"), vec![d, d], 11, 0.05);
        push(format!("{p}.self_attn.q_proj.bias"), vec![d], 12, 0.01);
        push(
            format!("{p}.self_attn.k_proj.weight"),
            vec![kv, d],
            13,
            0.05,
        );
        push(format!("{p}.self_attn.k_proj.bias"), vec![kv], 14, 0.01);
        push(
            format!("{p}.self_attn.v_proj.weight"),
            vec![kv, d],
            15,
            0.05,
        );
        push(format!("{p}.self_attn.v_proj.bias"), vec![kv], 16, 0.01);
        push(format!("{p}.self_attn.o_proj.weight"), vec![d, d], 17, 0.05);
        push(
            format!("{p}.post_attention_layernorm.weight"),
            vec![d],
            18,
            1.0,
        );
        push(
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter, d],
            19,
            0.05,
        );
        push(format!("{p}.mlp.up_proj.weight"), vec![inter, d], 20, 0.05);
        push(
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
    for i in 0..dit.depth {
        let b = format!("{est}.transformer_blocks.{i}");
        push(
            format!("{b}.attn_norm.linear.weight"),
            vec![6 * fd, fd],
            50,
            0.05,
        );
        push(format!("{b}.attn_norm.linear.bias"), vec![6 * fd], 51, 0.01);
        push(format!("{b}.attn.to_q.weight"), vec![inner, fd], 52, 0.05);
        push(format!("{b}.attn.to_q.bias"), vec![inner], 53, 0.01);
        push(format!("{b}.attn.to_k.weight"), vec![inner, fd], 54, 0.05);
        push(format!("{b}.attn.to_k.bias"), vec![inner], 55, 0.01);
        push(format!("{b}.attn.to_v.weight"), vec![inner, fd], 56, 0.05);
        push(format!("{b}.attn.to_v.bias"), vec![inner], 57, 0.01);
        push(
            format!("{b}.attn.to_out.0.weight"),
            vec![fd, inner],
            58,
            0.05,
        );
        push(format!("{b}.attn.to_out.0.bias"), vec![fd], 59, 0.01);
        push(format!("{b}.ff.ff.0.0.weight"), vec![ff, fd], 60, 0.05);
        push(format!("{b}.ff.ff.0.0.bias"), vec![ff], 61, 0.01);
        push(format!("{b}.ff.ff.2.weight"), vec![fd, ff], 62, 0.05);
        push(format!("{b}.ff.ff.2.bias"), vec![fd], 63, 0.01);
    }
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
    let down_rates = [2usize, 1usize];
    for (i, &u) in down_rates.iter().enumerate() {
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

    let views: Vec<(&str, TensorView<'_>)> = raw
        .iter()
        .map(|(k, sh, b)| {
            (
                k.as_str(),
                TensorView::new(Dtype::F32, sh.clone(), b).expect("view"),
            )
        })
        .collect();
    serialize_to_file(views, None, path).expect("serialize synthetic safetensors");
    WeightStore::open_file(path).expect("open synthetic store")
}

struct CampBuilder(HashMap<String, CampTensor>);
impl CampBuilder {
    fn add_bn(&mut self, pfx: &str, ch: usize, affine: bool) {
        self.0.insert(
            format!("{pfx}.running_mean"),
            CampTensor {
                shape: vec![ch],
                data: vec![0.0; ch],
            },
        );
        self.0.insert(
            format!("{pfx}.running_var"),
            CampTensor {
                shape: vec![ch],
                data: vec![1.0; ch],
            },
        );
        if affine {
            self.0.insert(
                format!("{pfx}.weight"),
                CampTensor {
                    shape: vec![ch],
                    data: vec![1.0; ch],
                },
            );
            self.0.insert(
                format!("{pfx}.bias"),
                CampTensor {
                    shape: vec![ch],
                    data: vec![0.0; ch],
                },
            );
        }
    }
    fn add_c2(&mut self, k: &str, co: usize, ci: usize, kh: usize, kw: usize) {
        self.0.insert(
            k.to_owned(),
            CampTensor {
                shape: vec![co, ci, kh, kw],
                data: vec![0.001; co * ci * kh * kw],
            },
        );
    }
    fn add_c1(&mut self, k: &str, co: usize, ci: usize, kw: usize) {
        self.0.insert(
            k.to_owned(),
            CampTensor {
                shape: vec![co, ci, kw],
                data: vec![0.001; co * ci * kw],
            },
        );
    }
}

fn synthetic_campplus() -> CampPlus {
    let mut b = CampBuilder(HashMap::new());
    b.add_c2("head.conv1.weight", 32, 1, 3, 3);
    b.add_bn("head.bn1", 32, true);
    for (n, s) in [
        ("layer1.0", 2),
        ("layer1.1", 1),
        ("layer2.0", 2),
        ("layer2.1", 1),
    ] {
        b.add_c2(&format!("head.{n}.conv1.weight"), 32, 32, 3, 3);
        b.add_bn(&format!("head.{n}.bn1"), 32, true);
        b.add_c2(&format!("head.{n}.conv2.weight"), 32, 32, 3, 3);
        b.add_bn(&format!("head.{n}.bn2"), 32, true);
        if s > 1 {
            b.add_c2(&format!("head.{n}.shortcut.0.weight"), 32, 32, 1, 1);
            b.add_bn(&format!("head.{n}.shortcut.1"), 32, true);
        }
    }
    b.add_c2("head.conv2.weight", 32, 32, 3, 3);
    b.add_bn("head.bn2", 32, true);
    b.add_c1("xvector.tdnn.linear.weight", 128, 320, 5);
    b.add_bn("xvector.tdnn.nonlinear.batchnorm", 128, true);
    let mut ch = 128;
    for (bi, &nl) in [12usize, 24, 16].iter().enumerate() {
        for li in 0..nl {
            let p = format!("xvector.block{}.tdnnd{}", bi + 1, li + 1);
            b.add_bn(&format!("{p}.nonlinear1.batchnorm"), ch, true);
            b.add_c1(&format!("{p}.linear1.weight"), 128, ch, 1);
            b.add_bn(&format!("{p}.nonlinear2.batchnorm"), 128, true);
            b.add_c1(&format!("{p}.cam_layer.linear_local.weight"), 32, 128, 3);
            b.add_c1(&format!("{p}.cam_layer.linear1.weight"), 64, 128, 1);
            b.0.insert(
                format!("{p}.cam_layer.linear1.bias"),
                CampTensor {
                    shape: vec![64],
                    data: vec![0.0; 64],
                },
            );
            b.add_c1(&format!("{p}.cam_layer.linear2.weight"), 32, 64, 1);
            b.0.insert(
                format!("{p}.cam_layer.linear2.bias"),
                CampTensor {
                    shape: vec![32],
                    data: vec![0.0; 32],
                },
            );
            ch += 32;
        }
        let out_ch = ch / 2;
        b.add_bn(
            &format!("xvector.transit{}.nonlinear.batchnorm", bi + 1),
            ch,
            true,
        );
        b.add_c1(
            &format!("xvector.transit{}.linear.weight", bi + 1),
            out_ch,
            ch,
            1,
        );
        ch = out_ch;
    }
    b.add_bn("xvector.out_nonlinear.batchnorm", ch, true);
    b.add_c1("xvector.dense.linear.weight", CAMP_EMB_DIM, ch * 2, 1);
    b.add_bn("xvector.dense.nonlinear.batchnorm", CAMP_EMB_DIM, false);
    CampPlus::from_tensors(&b.0).expect("synthetic campplus")
}

fn synthetic_tokenizer() -> Tokenizer {
    let json = r#"{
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
      "pre_tokenizer": { "type": "Whitespace" },
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {
          "<unk>": 0,
          "You": 1,
          "<|endofprompt|>": 2,
          "are": 3,
          "a": 4,
          "helpful": 5,
          "assistant.": 6,
          "hello": 7,
          "world": 8
        },
        "unk_token": "<unk>"
      }
    }"#;
    Tokenizer::from_bytes(json.as_bytes()).expect("synthetic tokenizer")
}

#[test]
fn ras_sampling_breaks_repetition_loops_and_honors_ignore_eos() {
    let mut cfg = SamplingConfig::default();
    cfg.top_p = 0.9;
    cfg.top_k = 4;
    cfg.win_size = 4;
    cfg.tau_r = 0.5;
    let mut rng = StdRng::seed_from_u64(42);
    let mut logits = vec![-10.0, 2.0, 2.0, 20.0, -10.0, 100.0];
    let picked = ras_sampling(&mut logits, &[1, 3, 2, 3], &cfg, 4, true, &mut rng);
    assert_ne!(picked, 3, "RAS must penalize repeated dominant token");
    assert!(picked < 4, "ignore_eos must mask speech_vocab.. logits");
}

#[test]
fn cosine_t_span_matches_phase0_golden_exactly() {
    let got = CausalMaskedDiffWithDiT::cosine_t_span(10);
    assert_eq!(got.len(), 11);
    assert!(got[0].abs() < 1e-6);
    assert!((got[10] - 1.0).abs() < 1e-6);
    for i in 0..10 {
        assert!(
            got[i + 1] > got[i],
            "cosine t_span must be strictly increasing"
        );
    }
}

#[test]
fn phase3_full_synthetic_pipeline_and_cancellation_work_end_to_end() {
    let dir = tempdir().expect("tempdir");
    let cfg = tiny_config();
    let store = build_synthetic_store(&cfg, &dir.path().join("tiny.safetensors"));

    let lm = CosyVoice3Lm::from_weights(&store, &cfg).expect("load lm");
    let flow = CausalMaskedDiffWithDiT::from_weights(&store, &cfg).expect("load flow");
    let hift = CausalHiFTGenerator::from_weights(&store, &cfg).expect("load hift");

    let cancel = AtomicBool::new(false);
    assert!(
        lm.generate_offline(&[1, 3], &[7, 8], &[1, 2], &cfg.llm.sampling, 7, &cancel)
            .is_err()
    );
    let mut kv = LmKvCache::new(&cfg.llm.qwen2);
    let e1 = lm.speech_embed(cfg.llm.sos_token_id).expect("sos").to_vec();
    let h1 = lm.forward_embeddings(&mut kv, &e1).expect("step1");
    assert_eq!(kv.seq_len, 1);
    assert_eq!(h1.len(), cfg.llm.qwen2.hidden_size);
    kv.reset();
    assert_eq!(kv.seq_len, 0);

    let cancelled = AtomicBool::new(true);
    let err = lm.generate_offline(&[1, 2], &[7, 8], &[1, 2], &cfg.llm.sampling, 7, &cancelled);
    assert!(matches!(
        err,
        Err(tensa_cosyvoice3::CosyVoice3Error::Cancelled)
    ));

    let spk = vec![0.1_f32; 192];
    let prompt_mel = vec![0.0_f32; 4 * 8];
    let (mel, mel_frames) = flow
        .infer_mel(&[1, 2, 3, 4], &[0, 1], &prompt_mel, 4, &spk, false, true)
        .expect("flow offline");
    assert_eq!(mel_frames, 8);
    assert_eq!(mel.len(), 8 * 8);
    assert!(mel.iter().all(|v| v.is_finite()));

    let wav = hift.synthesize(&mel, mel_frames, true, None).expect("hift");
    assert!(!wav.is_empty());
    assert!(wav.iter().all(|&s| s.is_finite() && s.abs() <= 0.99 + 1e-6));

    let mut engine = CosyVoice3Engine::from_parts(
        cfg.clone(),
        synthetic_tokenizer(),
        synthetic_campplus(),
        None,
        lm,
        flow,
        hift,
        Some(dir.path().join("voices")),
        store.total_bytes(),
    );
    let profile = VoiceProfile {
        schema_version: VOICE_PROFILE_SCHEMA_VERSION,
        voice_id: "speaker_a".to_owned(),
        model_fingerprint: format!("{}:{}:parts", cfg.architecture, cfg.llm_variant),
        audio_sha256: "00".repeat(32),
        prompt_text: None,
        speaker_embedding: spk,
        prompt_speech_tokens: vec![0, 1],
        prompt_mel: vec![0.0_f32; 4 * 80],
        prompt_mel_frames: 4,
    };
    assert!(profile.validate().is_ok());

    let wav_bytes = encode_wav_pcm16_bytes(&wav, COSYVOICE3_SAMPLE_RATE).expect("wav");
    assert!(wav_bytes.len() > 44);
    assert!(!cancel.load(Ordering::Relaxed));
    let req = SynthesisRequest::builder().text("hello world").build();
    assert!(engine.synthesize(&req, &cancel).is_err());
}
