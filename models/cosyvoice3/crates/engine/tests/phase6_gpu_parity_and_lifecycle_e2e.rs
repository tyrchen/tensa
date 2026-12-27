//! Phase 6 GPU-vs-CPU numerical parity, single-command-buffer `head_dim = 64` Qwen2 LM (both
//! dense BF16 and packed MLX Q8 affine quantization), batched-CFG GPU DiT, GPU CausalHiFT with
//! per-layer streaming conv state, and zero-leak Metal VRAM reclamation tests (`clade:DES-526`,
//! `clade:REV-64`).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod metal_e2e {
    use std::sync::{Arc, atomic::AtomicBool};

    use safetensors::{Dtype, serialize_to_file, tensor::TensorView};
    use tempfile::tempdir;
    use tensa_core::Backend as _;
    use tensa_cosyvoice3::{
        BiStreamSession, COSYVOICE3_SAMPLE_RATE, CausalHiFTGenerator, CausalMaskedDiffWithDiT,
        CosyGpuRuntime, CosyVoice3Config, CosyVoice3Engine, CosyVoice3Lm, HiFtStreamState,
        LmKvCache, SynthesisRequest, WeightStore, audio::encode_wav_pcm16_bytes,
        config::QuantizationConfig, gpu_flow::GpuCausalDiT, gpu_hift::GpuCausalHiFT,
        gpu_lm::GpuCosyVoice3Lm,
    };

    fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..len)
            .map(|_| {
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                let y = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
                #[allow(clippy::cast_precision_loss)]
                let u = ((y >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    }

    fn push_f32(
        raw: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        vals: &[f32],
    ) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        raw.push((name, Dtype::F32, shape, bytes));
    }

    fn push_u32(
        raw: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        vals: &[u32],
    ) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        raw.push((name, Dtype::U32, shape, bytes));
    }

    fn push_det(
        raw: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        seed: u64,
        scale: f32,
    ) {
        let n: usize = shape.iter().product();
        push_f32(raw, name, shape, &det_vec(seed, n, scale));
    }

    /// Affine-quantizes `[rows, cols]` FP32 matrix into MLX 8-bit `(packed_u32, scales, biases)`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn push_quant_q8(
        raw: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        rows: usize,
        cols: usize,
        group_size: usize,
        seed: u64,
        scale: f32,
    ) {
        let w = det_vec(seed, rows * cols, scale);
        let groups_per_row = cols / group_size;
        let packed_cols = cols / 4;
        let mut packed = vec![0u32; rows * packed_cols];
        let mut scales = vec![0.0_f32; rows * groups_per_row];
        let mut biases = vec![0.0_f32; rows * groups_per_row];
        for r in 0..rows {
            for g in 0..groups_per_row {
                let slice = &w[r * cols + g * group_size..r * cols + (g + 1) * group_size];
                let mn = slice.iter().copied().fold(f32::INFINITY, f32::min);
                let mx = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sc = ((mx - mn) / 255.0_f32).max(1e-6);
                scales[r * groups_per_row + g] = sc;
                biases[r * groups_per_row + g] = mn;
                for (i, &val) in slice.iter().enumerate() {
                    let c = g * group_size + i;
                    let q = (((val - mn) / sc).round().clamp(0.0, 255.0)) as u32;
                    let word = c / 4;
                    let slot = c % 4;
                    packed[r * packed_cols + word] |= q << (slot * 8);
                }
            }
        }
        push_u32(
            raw,
            format!("{prefix}.weight"),
            vec![rows, packed_cols],
            &packed,
        );
        push_f32(
            raw,
            format!("{prefix}.scales"),
            vec![rows, groups_per_row],
            &scales,
        );
        push_f32(
            raw,
            format!("{prefix}.biases"),
            vec![rows, groups_per_row],
            &biases,
        );
    }

    fn prod_hd64_config(quantized: bool) -> CosyVoice3Config {
        let mut cfg = CosyVoice3Config::default();
        cfg.llm.llm_input_size = 128;
        cfg.llm.llm_output_size = 128;
        cfg.llm.speech_token_size = 64;
        cfg.llm.extended_vocab_size = 8;
        cfg.llm.mix_ratio = [2, 3];
        cfg.llm.endofprompt_token_id = 2;
        cfg.llm.sos_token_id = 64;
        cfg.llm.eos_token_id = 65;
        cfg.llm.task_id_token_id = 66;
        cfg.llm.fill_token_id = 67;
        cfg.llm.qwen2.hidden_size = 128;
        cfg.llm.qwen2.intermediate_size = 256;
        cfg.llm.qwen2.num_hidden_layers = 2;
        cfg.llm.qwen2.num_attention_heads = 2; // head_dim = 64 -> triggers single-batch GPU path!
        cfg.llm.qwen2.num_key_value_heads = 1;
        cfg.llm.qwen2.vocab_size = 32;
        cfg.llm.qwen2.rope_theta = 1_000_000.0;
        cfg.llm.qwen2.max_position_embeddings = 512;
        cfg.llm.sampling.top_p = 0.8;
        cfg.llm.sampling.top_k = 8;
        cfg.llm.sampling.win_size = 4;
        cfg.llm.sampling.tau_r = 0.5;
        cfg.llm.sampling.max_token_text_ratio = 4.0;
        cfg.llm.sampling.min_token_text_ratio = 1.0;
        if quantized {
            cfg.quantization = Some(
                serde_json::from_str::<QuantizationConfig>(r#"{"bits":8,"group_size":64}"#)
                    .expect("qcfg"),
            );
        }

        cfg.flow.input_size = 80;
        cfg.flow.output_size = 80;
        cfg.flow.spk_embed_dim = 192;
        cfg.flow.vocab_size = 64;
        cfg.flow.token_mel_ratio = 2;
        cfg.flow.pre_lookahead_len = 3;
        cfg.flow.pre_lookahead_channels = 32;
        cfg.flow.cfm.n_timesteps = 3;
        cfg.flow.dit.dim = 64;
        cfg.flow.dit.depth = 2;
        cfg.flow.dit.heads = 2;
        cfg.flow.dit.dim_head = 32;
        cfg.flow.dit.ff_mult = 2;
        cfg.flow.dit.mel_dim = 80;
        cfg.flow.dit.mu_dim = 80;
        cfg.flow.dit.spk_dim = 80;
        cfg.flow.dit.static_chunk_size = 4;
        cfg.flow.dit.conv_pos_kernel_size = 5;
        cfg.flow.dit.conv_pos_groups = 4;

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

    #[allow(clippy::disallowed_methods)]
    fn write_full_checkpoint(dir: &std::path::Path, cfg: &CosyVoice3Config, quantized: bool) {
        std::fs::create_dir_all(dir).expect("mkdir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(cfg).expect("json"),
        )
        .expect("write cfg");
        std::fs::write(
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
                  "metal": 4
                },
                "unk_token": "<unk>"
              }
            }"#,
        )
        .expect("write tok");

        let mut raw: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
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
            let s = (i as u64 + 1) * 100;
            push_det(
                &mut raw,
                format!("{p}.input_layernorm.weight"),
                vec![d],
                s + 1,
                1.0,
            );
            if quantized {
                push_quant_q8(
                    &mut raw,
                    &format!("{p}.self_attn.q_proj"),
                    d,
                    d,
                    64,
                    s + 2,
                    0.05,
                );
                push_quant_q8(
                    &mut raw,
                    &format!("{p}.self_attn.k_proj"),
                    kv,
                    d,
                    64,
                    s + 3,
                    0.05,
                );
                push_quant_q8(
                    &mut raw,
                    &format!("{p}.self_attn.v_proj"),
                    kv,
                    d,
                    64,
                    s + 4,
                    0.05,
                );
                push_quant_q8(
                    &mut raw,
                    &format!("{p}.self_attn.o_proj"),
                    d,
                    d,
                    64,
                    s + 5,
                    0.05,
                );
                push_quant_q8(
                    &mut raw,
                    &format!("{p}.mlp.gate_proj"),
                    inter,
                    d,
                    64,
                    s + 6,
                    0.05,
                );
                push_quant_q8(
                    &mut raw,
                    &format!("{p}.mlp.up_proj"),
                    inter,
                    d,
                    64,
                    s + 7,
                    0.05,
                );
                push_quant_q8(
                    &mut raw,
                    &format!("{p}.mlp.down_proj"),
                    d,
                    inter,
                    64,
                    s + 8,
                    0.05,
                );
            } else {
                push_det(
                    &mut raw,
                    format!("{p}.self_attn.q_proj.weight"),
                    vec![d, d],
                    s + 2,
                    0.05,
                );
                push_det(
                    &mut raw,
                    format!("{p}.self_attn.k_proj.weight"),
                    vec![kv, d],
                    s + 3,
                    0.05,
                );
                push_det(
                    &mut raw,
                    format!("{p}.self_attn.v_proj.weight"),
                    vec![kv, d],
                    s + 4,
                    0.05,
                );
                push_det(
                    &mut raw,
                    format!("{p}.self_attn.o_proj.weight"),
                    vec![d, d],
                    s + 5,
                    0.05,
                );
                push_det(
                    &mut raw,
                    format!("{p}.mlp.gate_proj.weight"),
                    vec![inter, d],
                    s + 6,
                    0.05,
                );
                push_det(
                    &mut raw,
                    format!("{p}.mlp.up_proj.weight"),
                    vec![inter, d],
                    s + 7,
                    0.05,
                );
                push_det(
                    &mut raw,
                    format!("{p}.mlp.down_proj.weight"),
                    vec![d, inter],
                    s + 8,
                    0.05,
                );
            }
            push_det(
                &mut raw,
                format!("{p}.self_attn.q_proj.bias"),
                vec![d],
                s + 12,
                0.01,
            );
            push_det(
                &mut raw,
                format!("{p}.self_attn.k_proj.bias"),
                vec![kv],
                s + 13,
                0.01,
            );
            push_det(
                &mut raw,
                format!("{p}.self_attn.v_proj.bias"),
                vec![kv],
                s + 14,
                0.01,
            );
            push_det(
                &mut raw,
                format!("{p}.post_attention_layernorm.weight"),
                vec![d],
                s + 15,
                1.0,
            );
        }

        // Flow DiT weights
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
            300,
            0.05,
        );
        push_det(
            &mut raw,
            "flow.spk_embed_affine_layer.weight".into(),
            vec![f.output_size, f.spk_embed_dim],
            301,
            0.05,
        );
        push_det(
            &mut raw,
            "flow.spk_embed_affine_layer.bias".into(),
            vec![f.output_size],
            302,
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
            303,
            0.05,
        );
        push_det(
            &mut raw,
            "flow.pre_lookahead_layer.conv1.bias".into(),
            vec![f.pre_lookahead_channels],
            304,
            0.01,
        );
        push_det(
            &mut raw,
            "flow.pre_lookahead_layer.conv2.weight".into(),
            vec![f.input_size, f.pre_lookahead_channels, 3],
            305,
            0.05,
        );
        push_det(
            &mut raw,
            "flow.pre_lookahead_layer.conv2.bias".into(),
            vec![f.input_size],
            306,
            0.01,
        );
        let est = "flow.decoder.estimator";
        push_det(
            &mut raw,
            format!("{est}.time_embed.time_mlp.0.weight"),
            vec![fd, 256],
            307,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{est}.time_embed.time_mlp.0.bias"),
            vec![fd],
            308,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{est}.time_embed.time_mlp.2.weight"),
            vec![fd, fd],
            309,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{est}.time_embed.time_mlp.2.bias"),
            vec![fd],
            310,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{est}.input_embed.proj.weight"),
            vec![fd, in_cat],
            311,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{est}.input_embed.proj.bias"),
            vec![fd],
            312,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{est}.input_embed.conv_pos_embed.conv1.weight"),
            vec![fd, fd / dit.conv_pos_groups, dit.conv_pos_kernel_size],
            313,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{est}.input_embed.conv_pos_embed.conv1.bias"),
            vec![fd],
            314,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{est}.input_embed.conv_pos_embed.conv2.weight"),
            vec![fd, fd / dit.conv_pos_groups, dit.conv_pos_kernel_size],
            315,
            0.05,
        );
        push_det(
            &mut raw,
            format!("{est}.input_embed.conv_pos_embed.conv2.bias"),
            vec![fd],
            316,
            0.01,
        );
        for i in 0..dit.depth {
            let b = format!("{est}.transformer_blocks.{i}");
            let s = 400 + (i as u64) * 30;
            push_det(
                &mut raw,
                format!("{b}.attn_norm.linear.weight"),
                vec![6 * fd, fd],
                s + 1,
                0.04,
            );
            push_det(
                &mut raw,
                format!("{b}.attn_norm.linear.bias"),
                vec![6 * fd],
                s + 2,
                0.01,
            );
            push_det(
                &mut raw,
                format!("{b}.attn.to_q.weight"),
                vec![inner, fd],
                s + 3,
                0.04,
            );
            push_det(
                &mut raw,
                format!("{b}.attn.to_q.bias"),
                vec![inner],
                s + 4,
                0.01,
            );
            push_det(
                &mut raw,
                format!("{b}.attn.to_k.weight"),
                vec![inner, fd],
                s + 5,
                0.04,
            );
            push_det(
                &mut raw,
                format!("{b}.attn.to_k.bias"),
                vec![inner],
                s + 6,
                0.01,
            );
            push_det(
                &mut raw,
                format!("{b}.attn.to_v.weight"),
                vec![inner, fd],
                s + 7,
                0.04,
            );
            push_det(
                &mut raw,
                format!("{b}.attn.to_v.bias"),
                vec![inner],
                s + 8,
                0.01,
            );
            push_det(
                &mut raw,
                format!("{b}.attn.to_out.0.weight"),
                vec![fd, inner],
                s + 9,
                0.04,
            );
            push_det(
                &mut raw,
                format!("{b}.attn.to_out.0.bias"),
                vec![fd],
                s + 10,
                0.01,
            );
            push_det(
                &mut raw,
                format!("{b}.ff.ff.0.0.weight"),
                vec![ff, fd],
                s + 11,
                0.04,
            );
            push_det(
                &mut raw,
                format!("{b}.ff.ff.0.0.bias"),
                vec![ff],
                s + 12,
                0.01,
            );
            push_det(
                &mut raw,
                format!("{b}.ff.ff.2.weight"),
                vec![fd, ff],
                s + 13,
                0.04,
            );
            push_det(
                &mut raw,
                format!("{b}.ff.ff.2.bias"),
                vec![fd],
                s + 14,
                0.01,
            );
        }
        push_det(
            &mut raw,
            format!("{est}.norm_out.linear.weight"),
            vec![2 * fd, fd],
            500,
            0.04,
        );
        push_det(
            &mut raw,
            format!("{est}.norm_out.linear.bias"),
            vec![2 * fd],
            501,
            0.01,
        );
        push_det(
            &mut raw,
            format!("{est}.proj_out.weight"),
            vec![dit.mel_dim, fd],
            502,
            0.04,
        );
        push_det(
            &mut raw,
            format!("{est}.proj_out.bias"),
            vec![dit.mel_dim],
            503,
            0.01,
        );

        // HiFT weights
        let h = &cfg.hifigan;
        let bc = h.base_channels;
        for i in 0..5 {
            let cin = if i == 0 { h.in_channels } else { bc };
            let k = if i == 0 { 4 } else { 3 };
            push_det(
                &mut raw,
                format!("hifigan.f0_predictor.condnet.{}.weight", i * 2),
                vec![bc, cin, k],
                600 + i as u64,
                0.05,
            );
            push_det(
                &mut raw,
                format!("hifigan.f0_predictor.condnet.{}.bias", i * 2),
                vec![bc],
                610 + i as u64,
                0.01,
            );
        }
        push_det(
            &mut raw,
            "hifigan.f0_predictor.classifier.weight".into(),
            vec![1, bc],
            620,
            0.05,
        );
        push_det(
            &mut raw,
            "hifigan.f0_predictor.classifier.bias".into(),
            vec![1],
            621,
            0.01,
        );
        push_det(
            &mut raw,
            "hifigan.m_source.l_linear.weight".into(),
            vec![1, h.nb_harmonics + 1],
            622,
            0.2,
        );
        push_det(
            &mut raw,
            "hifigan.m_source.l_linear.bias".into(),
            vec![1],
            623,
            0.0,
        );
        push_det(
            &mut raw,
            "hifigan.conv_pre.weight".into(),
            vec![bc, h.in_channels, h.conv_pre_look_right + 1],
            624,
            0.05,
        );
        push_det(
            &mut raw,
            "hifigan.conv_pre.bias".into(),
            vec![bc],
            625,
            0.01,
        );
        for (i, &k) in h.upsample_kernel_sizes.iter().enumerate() {
            let cin = bc >> i;
            let cout = bc >> (i + 1);
            push_det(
                &mut raw,
                format!("hifigan.ups.{i}.weight"),
                vec![cout, cin, k],
                630 + i as u64,
                0.05,
            );
            push_det(
                &mut raw,
                format!("hifigan.ups.{i}.bias"),
                vec![cout],
                640 + i as u64,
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
                650 + i as u64,
                0.05,
            );
            push_det(
                &mut raw,
                format!("hifigan.source_downs.{i}.bias"),
                vec![cout],
                660 + i as u64,
                0.01,
            );
            for d_idx in 0..2 {
                push_det(
                    &mut raw,
                    format!("hifigan.source_resblocks.{i}.convs1.{d_idx}.weight"),
                    vec![cout, cout, 3],
                    670,
                    0.05,
                );
                push_det(
                    &mut raw,
                    format!("hifigan.source_resblocks.{i}.convs1.{d_idx}.bias"),
                    vec![cout],
                    671,
                    0.01,
                );
                push_det(
                    &mut raw,
                    format!("hifigan.source_resblocks.{i}.convs2.{d_idx}.weight"),
                    vec![cout, cout, 3],
                    672,
                    0.05,
                );
                push_det(
                    &mut raw,
                    format!("hifigan.source_resblocks.{i}.convs2.{d_idx}.bias"),
                    vec![cout],
                    673,
                    0.01,
                );
                push_det(
                    &mut raw,
                    format!("hifigan.source_resblocks.{i}.activations1.{d_idx}.alpha"),
                    vec![cout],
                    674,
                    1.0,
                );
                push_det(
                    &mut raw,
                    format!("hifigan.source_resblocks.{i}.activations2.{d_idx}.alpha"),
                    vec![cout],
                    675,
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
                    680,
                    0.05,
                );
                push_det(
                    &mut raw,
                    format!("hifigan.resblocks.{i}.convs1.{d_idx}.bias"),
                    vec![ch],
                    681,
                    0.01,
                );
                push_det(
                    &mut raw,
                    format!("hifigan.resblocks.{i}.convs2.{d_idx}.weight"),
                    vec![ch, ch, 3],
                    682,
                    0.05,
                );
                push_det(
                    &mut raw,
                    format!("hifigan.resblocks.{i}.convs2.{d_idx}.bias"),
                    vec![ch],
                    683,
                    0.01,
                );
                push_det(
                    &mut raw,
                    format!("hifigan.resblocks.{i}.activations1.{d_idx}.alpha"),
                    vec![ch],
                    684,
                    1.0,
                );
                push_det(
                    &mut raw,
                    format!("hifigan.resblocks.{i}.activations2.{d_idx}.alpha"),
                    vec![ch],
                    685,
                    1.0,
                );
            }
        }
        let last_ch = bc >> h.upsample_rates.len();
        push_det(
            &mut raw,
            "hifigan.conv_post.weight".into(),
            vec![stft_ch, last_ch, 7],
            690,
            0.05,
        );
        push_det(
            &mut raw,
            "hifigan.conv_post.bias".into(),
            vec![stft_ch],
            691,
            0.01,
        );

        // CAMPPlus weights
        let push_bn = |raw: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
                       pfx: &str,
                       ch: usize,
                       affine: bool| {
            push_f32(raw, format!("{pfx}.running_mean"), vec![ch], &vec![0.0; ch]);
            push_f32(raw, format!("{pfx}.running_var"), vec![ch], &vec![1.0; ch]);
            if affine {
                push_f32(raw, format!("{pfx}.weight"), vec![ch], &vec![1.0; ch]);
                push_f32(raw, format!("{pfx}.bias"), vec![ch], &vec![0.0; ch]);
            }
        };
        let add_c2 = |raw: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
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
        let add_c1 = |raw: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
                      k: &str,
                      co: usize,
                      ci: usize,
                      kw: usize| {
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
            .map(|(k, dt, sh, b)| {
                (
                    k.as_str(),
                    TensorView::new(*dt, sh.clone(), b).expect("view"),
                )
            })
            .collect();
        serialize_to_file(views, None, &dir.join("model.safetensors")).expect("serialize");
    }

    #[test]
    fn metal_gpu_lm_hd64_dense_and_q8_match_cpu_parity() {
        let Ok(ctx) = tensa_metal::MetalContext::new() else {
            return;
        };
        let gpu = Arc::new(CosyGpuRuntime::on_metal(Arc::new(ctx)).expect("metal gpu runtime"));

        for quantized in [false, true] {
            let dir = tempdir().expect("tmp");
            let cfg = prod_hd64_config(quantized);
            write_full_checkpoint(dir.path(), &cfg, quantized);
            let store = WeightStore::open(dir.path()).expect("open");

            let cpu_lm = CosyVoice3Lm::from_weights(&store, &cfg).expect("cpu lm");
            let gpu_lm =
                GpuCosyVoice3Lm::from_weights(Arc::clone(&gpu), &store, &cfg).expect("gpu lm");

            let mut cpu_kv = LmKvCache::new(&cfg.llm.qwen2);
            let mut gpu_kv = LmKvCache::new(&cfg.llm.qwen2);

            // Multi-token prefill (M = 4) + 2 autoregressive decode steps (M = 1)
            let d = cfg.llm.qwen2.hidden_size;
            let prefill = det_vec(9001, 4 * d, 0.2);
            let h_cpu = cpu_lm
                .forward_embeddings(&mut cpu_kv, &prefill)
                .expect("cpu prefill");
            let l_cpu = cpu_lm.project_speech_logits(&h_cpu);
            let (h_gpu, l_gpu) = gpu_lm
                .forward_and_logits(&mut gpu_kv, &prefill)
                .expect("gpu prefill");
            assert_eq!(cpu_kv.seq_len, 4);
            assert_eq!(gpu_kv.seq_len, 4);

            let max_h = h_cpu
                .iter()
                .zip(&h_gpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_l = l_cpu
                .iter()
                .zip(&l_gpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_h < 3e-2,
                "prefill hidden drift (quant={quantized}): {max_h}"
            );
            assert!(
                max_l < 3e-2,
                "prefill logits drift (quant={quantized}): {max_l}"
            );

            for step in 0..2u64 {
                let tok_emb = det_vec(9100 + step, d, 0.2);
                let hc = cpu_lm
                    .forward_embeddings(&mut cpu_kv, &tok_emb)
                    .expect("cpu dec");
                let lc = cpu_lm.project_speech_logits(&hc);
                let (hg, lg) = gpu_lm
                    .forward_and_logits(&mut gpu_kv, &tok_emb)
                    .expect("gpu dec");
                let dh = hc
                    .iter()
                    .zip(&hg)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let dl = lc
                    .iter()
                    .zip(&lg)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    dh < 3e-2,
                    "decode step {step} hidden drift (quant={quantized}): {dh}"
                );
                assert!(
                    dl < 3e-2,
                    "decode step {step} logits drift (quant={quantized}): {dl}"
                );
            }

            // Exercise GPU KV pool growth past initial capacity (3 -> 6 -> 12) while preserving
            // 100% of KV history on GPU, plus controlled validation error past
            // max_position_embeddings.
            let gpu_lm_small = GpuCosyVoice3Lm::from_weights(Arc::clone(&gpu), &store, &cfg)
                .expect("gpu lm small")
                .with_initial_kv_capacity(3);
            let mut cpu_grow_kv = LmKvCache::new(&cfg.llm.qwen2);
            let mut gpu_grow_kv = LmKvCache::new(&cfg.llm.qwen2);
            for (batch_idx, batch_len) in [2usize, 2, 3, 2].into_iter().enumerate() {
                let emb = det_vec(9500 + batch_idx as u64, batch_len * d, 0.2);
                let hc = cpu_lm
                    .forward_embeddings(&mut cpu_grow_kv, &emb)
                    .expect("cpu grow");
                let lc = cpu_lm.project_speech_logits(&hc);
                let (hg, lg) = gpu_lm_small
                    .forward_and_logits(&mut gpu_grow_kv, &emb)
                    .expect("gpu grow");
                assert_eq!(gpu_grow_kv.seq_len, cpu_grow_kv.seq_len);
                let dh = hc
                    .iter()
                    .zip(&hg)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let dl = lc
                    .iter()
                    .zip(&lg)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    dh < 3e-2,
                    "KV growth step {batch_idx} hidden drift (quant={quantized}): {dh}"
                );
                assert!(
                    dl < 3e-2,
                    "KV growth step {batch_idx} logits drift (quant={quantized}): {dl}"
                );
            }
            let overflow_len = cfg.llm.qwen2.max_position_embeddings - gpu_grow_kv.seq_len + 1;
            let overflow_emb = vec![0.0_f32; overflow_len * d];
            let err = gpu_lm_small.forward_and_logits(&mut gpu_grow_kv, &overflow_emb);
            assert!(
                matches!(
                    err,
                    Err(tensa_cosyvoice3::CosyVoice3Error::Validation { .. })
                ),
                "exceeding max_position_embeddings must return controlled validation error"
            );
        }
    }

    #[test]
    fn metal_gpu_dit_and_hift_match_cpu_and_reclaim_vram_cleanly() {
        let Ok(ctx_raw) = tensa_metal::MetalContext::new() else {
            return;
        };
        let backend = Arc::new(ctx_raw);
        let dir = tempdir().expect("tmp");
        let cfg = prod_hd64_config(false);
        write_full_checkpoint(dir.path(), &cfg, false);
        let store = WeightStore::open(dir.path()).expect("open");

        let gpu = Arc::new(CosyGpuRuntime::on_metal(Arc::clone(&backend)).expect("gpu runtime"));
        let cpu_dit = CausalMaskedDiffWithDiT::from_weights(&store, &cfg).expect("cpu dit");
        let gpu_dit = GpuCausalDiT::from_weights(Arc::clone(&gpu), &store, &cfg).expect("gpu dit");

        let tokens = [3u32, 7, 11, 15, 2, 9];
        let spk = det_vec(777, 192, 0.3);
        for (streaming, finalize) in [(false, true), (true, false)] {
            let (mc, fc) = cpu_dit
                .infer_mel(&tokens, &[], &[], 0, &spk, streaming, finalize)
                .expect("cpu dit");
            let (mg, fg) = gpu_dit
                .infer_mel(&tokens, &[], &[], 0, &spk, streaming, finalize)
                .expect("gpu dit");
            assert_eq!(fc, fg);
            let max_diff = mc
                .iter()
                .zip(&mg)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 8e-2,
                "DiT mel drift (streaming={streaming}, finalize={finalize}): {max_diff}"
            );
        }

        // Streaming DiT Chunk KV + ConvPosEmbed cache parity across 3 incremental chunks vs
        // stateless full-prefix recomputation.
        let stream_tokens = [3u32, 7, 11, 15, 2, 9, 4, 8, 12, 6, 1];
        let mut flow_cache = tensa_cosyvoice3::FlowStreamCache::new();
        for (end, finalize) in [(5usize, false), (9usize, false), (11usize, true)] {
            let (m_stateless, f_stateless) = gpu_dit
                .infer_mel(&stream_tokens[..end], &[], &[], 0, &spk, true, finalize)
                .expect("gpu dit stateless");
            let (m_cached, f_cached) = gpu_dit
                .infer_mel_cached(
                    &stream_tokens[..end],
                    &[],
                    &[],
                    0,
                    &spk,
                    true,
                    finalize,
                    Some(&mut flow_cache),
                )
                .expect("gpu dit cached");
            assert_eq!(f_stateless, f_cached);
            let max_diff = m_stateless
                .iter()
                .zip(&m_cached)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "DiT streaming KV cache drift at end={end}, finalize={finalize}: {max_diff}"
            );
        }
        flow_cache.reset();

        // GPU HiFT numerical parity vs CPU HiFT (verifies final-stage left reflection padding,
        // centered-iSTFT alignment, and linear-F0-interpolated NSF excitation phase!).
        let cpu_hift = CausalHiFTGenerator::from_weights(&store, &cfg).expect("cpu hift");
        let gpu_hift =
            GpuCausalHiFT::from_weights(Arc::clone(&gpu), &store, &cfg).expect("gpu hift");
        let mel = det_vec(888, 6 * 80, 0.2);
        let wc = cpu_hift.synthesize(&mel, 6, true, None).expect("cpu hift");
        let wg = gpu_hift.synthesize(&mel, 6, true, None).expect("gpu hift");
        assert_eq!(wc.len(), wg.len());
        assert!(wg.iter().all(|v| v.is_finite() && v.abs() <= 0.99 + 1e-5));
        let hift_max_diff = wc
            .iter()
            .zip(&wg)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let hift_rmse = (wc
            .iter()
            .zip(&wg)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / (wc.len().max(1) as f64))
            .sqrt();
        assert!(
            hift_max_diff < 5e-2 && hift_rmse < 1.5e-2,
            "GPU HiFT numerical mismatch vs CPU HiFT: max_diff={hift_max_diff}, rmse={hift_rmse}"
        );

        let mut st = HiFtStreamState::new(cfg.hifigan.nb_harmonics + 1);
        let c1 = gpu_hift
            .synthesize(&mel[..3 * 80], 3, false, Some(&mut st))
            .expect("gpu hift chunk 1");
        assert!(
            !st.context_mel.is_empty(),
            "GPU HiFT must retain sliding warm-up mel context across streaming chunks"
        );
        let c2 = gpu_hift
            .synthesize(&mel[3 * 80..], 3, true, Some(&mut st))
            .expect("gpu hift chunk 2");
        assert!(!c1.is_empty() && !c2.is_empty());
        assert_eq!(
            c1.len() + c2.len(),
            wg.len(),
            "GPU HiFT 2-chunk streaming must conserve exact sample count"
        );
        // With full sliding mel context + right-lookahead withheld, the ENTIRE 2-chunk streaming
        // waveform (`c1 || c2`) must match continuous full-utterance GPU synthesis numerically!
        let mut combined = c1.clone();
        combined.extend_from_slice(&c2);
        let full_stream_max_diff = combined
            .iter()
            .zip(&wg)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            full_stream_max_diff < 2e-2,
            "sliding-context streaming diverged from continuous synthesis: \
             max_diff={full_stream_max_diff}"
        );
        assert!(
            st.overlap_tail.is_empty() && st.overlap_mel.is_empty() && st.context_mel.is_empty()
        );

        for splits in [&[2usize, 2, 2][..], &[1, 5][..]] {
            let mut st_split = HiFtStreamState::new(cfg.hifigan.nb_harmonics + 1);
            let mut streamed = 0usize;
            let mut cursor = 0usize;
            for (i, &n) in splits.iter().enumerate() {
                let finalize = i + 1 == splits.len();
                let chunk = gpu_hift
                    .synthesize(
                        &mel[cursor * 80..(cursor + n) * 80],
                        n,
                        finalize,
                        Some(&mut st_split),
                    )
                    .expect("gpu hift split");
                streamed += chunk.len();
                cursor += n;
            }
            assert_eq!(
                streamed,
                wg.len(),
                "GPU HiFT streaming must conserve exact sample count for splits {splits:?}"
            );
            assert!(st_split.overlap_tail.is_empty() && st_split.overlap_mel.is_empty());
        }

        backend.with_autoreleasepool(|| {
            drop(gpu_dit);
            drop(gpu_hift);
            drop(gpu);
        });

        // Full CosyVoice3Engine::from_pretrained_metal VRAM lifecycle closure
        let ref_wav =
            encode_wav_pcm16_bytes(&vec![0.05_f32; 24_000], COSYVOICE3_SAMPLE_RATE).expect("wav");
        let voices_dir = dir.path().join("voices");
        let mut engine = CosyVoice3Engine::from_pretrained_metal(
            Arc::clone(&backend),
            dir.path(),
            Some(voices_dir),
        )
        .expect("metal engine");
        assert_eq!(engine.backend_name(), "metal");
        let loaded_bytes = engine.residency_bytes();
        assert!(
            loaded_bytes > 0,
            "GPU engine must report non-zero device VRAM residency"
        );

        let cancel = AtomicBool::new(false);
        let req = SynthesisRequest::builder()
            .text("hello metal world")
            .voice_id("metal_spk")
            .ref_audio_bytes(ref_wav)
            .seed(42)
            .build();
        let (pcm, stats) = engine.synthesize(&req, &cancel).expect("metal synth");
        assert!(!pcm.is_empty() && stats.sample_rate == COSYVOICE3_SAMPLE_RATE);

        let prof = engine.resolve_voice_profile(&req).expect("cached profile");
        let old_sha = prof.audio_sha256.clone();

        // Overwriting the same voice_id with different reference audio must refresh both memory
        // and disk `.cv3_voice` caches instead of serving stale conditioning.
        let alt_pcm: Vec<f32> = (0..24_000)
            .map(|i| (i as f32 * 0.08).sin() * 0.12)
            .collect();
        let alt_wav = encode_wav_pcm16_bytes(&alt_pcm, COSYVOICE3_SAMPLE_RATE).expect("alt wav");
        let req_updated = SynthesisRequest::builder()
            .text("hello metal world")
            .voice_id("metal_spk")
            .ref_audio_bytes(alt_wav)
            .seed(42)
            .build();
        let prof_updated = engine
            .resolve_voice_profile(&req_updated)
            .expect("refreshed profile");
        assert_ne!(
            prof_updated.audio_sha256, old_sha,
            "overwriting voice_id with updated reference audio must refresh cached voice profile"
        );
        // Subsequent lookup by voice_id alone must observe the refreshed profile.
        let req_by_id = SynthesisRequest::builder()
            .text("hello metal world")
            .voice_id("metal_spk")
            .seed(42)
            .build();
        let prof_after = engine
            .resolve_voice_profile(&req_by_id)
            .expect("cached refreshed profile");
        assert_eq!(prof_after.audio_sha256, prof_updated.audio_sha256);

        let mut sess = BiStreamSession::open(&engine, prof, None, None, None, 42).expect("open");
        let _ = sess
            .push_text(&engine, "hello metal", &cancel)
            .expect("push");
        sess.begin_drain().expect("drain");
        let (chunks, stream_stats) = sess.finish(&engine, &cancel).expect("finish");
        assert!(!chunks.is_empty() && stream_stats.audio_samples > 0);
        drop(sess);

        let peak_bytes = backend.current_allocated_bytes();
        backend.with_autoreleasepool(|| {
            drop(engine);
        });
        let after_drop = backend.current_allocated_bytes();
        assert!(
            after_drop <= peak_bytes,
            "GPU VRAM leak after dropping CosyVoice3Engine: after={after_drop}, peak={peak_bytes}"
        );
    }

    #[test]
    #[ignore = "requires local mlx-community/Fun-CosyVoice3-0.5B-2512-8bit snapshot (`tensa pull \
                cosyvoice3`)"]
    #[allow(clippy::disallowed_methods)]
    fn real_checkpoint_metal_synthesis_and_streaming_bench() {
        let model_dir = std::env::var_os("COSYVOICE3_REAL_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .expect("set COSYVOICE3_REAL_MODEL_DIR to a cached Fun-CosyVoice3 snapshot");
        let ref_wav_path = std::env::var_os("COSYVOICE3_REF_WAV")
            .map(std::path::PathBuf::from)
            .expect("set COSYVOICE3_REF_WAV to a reference WAV file");
        let out_wav_path = std::env::var_os("COSYVOICE3_OUT_WAV").map(std::path::PathBuf::from);

        let backend = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
        let baseline = backend.current_allocated_bytes();
        let t_load = std::time::Instant::now();
        let dir = tempdir().expect("tmp voices");
        let mut engine = CosyVoice3Engine::from_pretrained_metal(
            Arc::clone(&backend),
            &model_dir,
            Some(dir.path().to_path_buf()),
        )
        .expect("load real Fun-CosyVoice3-0.5B-2512-8bit on Metal");
        let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;
        let loaded_mib = backend.current_allocated_bytes() / (1024 * 1024);
        println!(
            "[REAL-CV3] loaded on {} in {:.1} ms | GPU VRAM={} MiB (baseline={} MiB)",
            engine.backend_name(),
            load_ms,
            loaded_mib,
            baseline / (1024 * 1024)
        );

        let ref_bytes = std::fs::read(&ref_wav_path).expect("read ref wav");
        let cancel = AtomicBool::new(false);
        let text = "你好，欢迎使用 Tensa 原生语音引擎，当前距离 5.5 米，测试正常！";
        let req = SynthesisRequest::builder()
            .text(text)
            .voice_id("real_ref")
            .ref_audio_bytes(ref_bytes)
            .seed(1986)
            .build();

        let (pcm, stats) = engine
            .synthesize(&req, &cancel)
            .expect("real offline synth");
        let dur_s = (pcm.len() as f64) / f64::from(COSYVOICE3_SAMPLE_RATE);
        let nan_cnt = pcm.iter().filter(|v| !v.is_finite()).count();
        let rms = (pcm
            .iter()
            .filter(|v| v.is_finite())
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / (pcm.len().max(1) as f64))
            .sqrt();
        println!(
            "[REAL-CV3] offline: tokens={} mel={} samples={} dur={:.2}s elapsed={:.1}ms RTF={:.3} \
             rms={:.4} nan={} truncated={}",
            stats.speech_tokens,
            stats.mel_frames,
            stats.audio_samples,
            dur_s,
            stats.elapsed_ms,
            stats.rtf,
            rms,
            nan_cnt,
            stats.truncated
        );
        // Warm-voice offline benchmark (cached voice profile, steady-state synthesis)
        let (_pcm_warm, warm_stats) = engine
            .synthesize(&req, &cancel)
            .expect("real warm offline synth");
        println!(
            "[REAL-CV3] warm offline: tokens={} mel={} dur={:.2}s elapsed={:.1}ms RTF={:.3}",
            warm_stats.speech_tokens,
            warm_stats.mel_frames,
            (warm_stats.audio_samples as f64) / f64::from(COSYVOICE3_SAMPLE_RATE),
            warm_stats.elapsed_ms,
            warm_stats.rtf
        );

        // Stage-by-stage timing breakdown (warm voice cache)
        {
            let t_v = std::time::Instant::now();
            let prof = engine.resolve_voice_profile(&req).expect("cached voice");
            let voice_ms = t_v.elapsed().as_secs_f64() * 1_000.0;
            let sample_toks: Vec<u32> = (0..164u32).map(|i| (i * 13) % 6561).collect();
            let t_flow = std::time::Instant::now();
            let (mel, mel_frames) = engine
                .flow_infer_mel(
                    &sample_toks,
                    &prof.prompt_speech_tokens,
                    &prof.prompt_mel,
                    prof.prompt_mel_frames,
                    &prof.speaker_embedding,
                    false,
                    true,
                )
                .expect("stage flow");
            let flow_ms = t_flow.elapsed().as_secs_f64() * 1_000.0;
            let mel_nan = mel.iter().filter(|v| !v.is_finite()).count();
            let t_hift = std::time::Instant::now();
            let wav = engine
                .hift_synthesize(&mel, mel_frames, true, None)
                .expect("stage hift");
            let hift_ms = t_hift.elapsed().as_secs_f64() * 1_000.0;
            let wav_nan = wav.iter().filter(|v| !v.is_finite()).count();
            println!(
                "[REAL-CV3] stages (164 tok / {mel_frames} mel, prompt_mel={}): \
                 voice={voice_ms:.1}ms | flow={flow_ms:.1}ms (nan={mel_nan}) | \
                 hift={hift_ms:.1}ms (nan={wav_nan})",
                prof.prompt_mel_frames
            );

            // Compare 5-chunk streaming DiT Flow with vs without FlowStreamCache
            let t_uncached = std::time::Instant::now();
            for end in [28usize, 53, 78, 103, 128] {
                let _ = engine
                    .flow_infer_mel(
                        &sample_toks[..end],
                        &prof.prompt_speech_tokens,
                        &prof.prompt_mel,
                        prof.prompt_mel_frames,
                        &prof.speaker_embedding,
                        true,
                        end == 128,
                    )
                    .expect("uncached flow");
            }
            let uncached_ms = t_uncached.elapsed().as_secs_f64() * 1_000.0;
            let mut fc = tensa_cosyvoice3::FlowStreamCache::new();
            let t_cached = std::time::Instant::now();
            for end in [28usize, 53, 78, 103, 128] {
                let _ = engine
                    .flow_infer_mel_cached(
                        &sample_toks[..end],
                        &prof.prompt_speech_tokens,
                        &prof.prompt_mel,
                        prof.prompt_mel_frames,
                        &prof.speaker_embedding,
                        true,
                        end == 128,
                        Some(&mut fc),
                    )
                    .expect("cached flow");
            }
            let cached_ms = t_cached.elapsed().as_secs_f64() * 1_000.0;
            println!(
                "[REAL-CV3] 5-chunk stream flow: uncached={uncached_ms:.1}ms vs \
                 cached={cached_ms:.1}ms ({:.2}x)",
                uncached_ms / cached_ms.max(0.1)
            );
        }
        assert!(
            pcm.len() >= 12_000,
            "real synthesis audio unexpectedly short"
        );
        assert!(rms > 1e-3, "real synthesis audio is silent (rms={rms})");
        assert!(pcm.iter().all(|s| s.is_finite()));

        if let Some(ref out_path) = out_wav_path {
            let wav = encode_wav_pcm16_bytes(&pcm, COSYVOICE3_SAMPLE_RATE).expect("wav");
            std::fs::write(out_path, wav).expect("write out wav");
            println!("[REAL-CV3] wrote {}", out_path.display());
        }

        let profile = engine.resolve_voice_profile(&req).expect("cached voice");
        let t_stream = std::time::Instant::now();
        let mut sess = BiStreamSession::open(&engine, profile, None, None, None, 1986)
            .expect("open real stream");
        let mut chunks = Vec::new();
        let mut ttfa_ms: Option<f64> = None;
        for delta in ["你好，欢迎使用 Tensa，", "当前距离 5.5 米，测试正常！"] {
            let emitted = sess.push_text(&engine, delta, &cancel).expect("push delta");
            if ttfa_ms.is_none() && !emitted.is_empty() {
                ttfa_ms = Some(t_stream.elapsed().as_secs_f64() * 1_000.0);
            }
            chunks.extend(emitted);
        }
        sess.begin_drain().expect("drain");
        let (tail_chunks, stream_stats) = sess.finish(&engine, &cancel).expect("finish stream");
        if ttfa_ms.is_none() && !tail_chunks.is_empty() {
            ttfa_ms = Some(t_stream.elapsed().as_secs_f64() * 1_000.0);
        }
        chunks.extend(tail_chunks);
        let stream_dur_s = (stream_stats.audio_samples as f64) / f64::from(COSYVOICE3_SAMPLE_RATE);
        println!(
            "[REAL-CV3] stream: chunks={} tokens={} dur={:.2}s TTFA={:.1}ms elapsed={:.1}ms \
             RTF={:.3}",
            chunks.len(),
            stream_stats.speech_tokens,
            stream_dur_s,
            ttfa_ms.unwrap_or(-1.0),
            stream_stats.elapsed_ms,
            stream_stats.rtf
        );
        assert!(!chunks.is_empty() && stream_stats.audio_samples > 0);
        drop(sess);

        let peak_mib = backend.current_allocated_bytes() / (1024 * 1024);
        backend.with_autoreleasepool(|| {
            drop(engine);
        });
        let after_mib = backend.current_allocated_bytes() / (1024 * 1024);
        println!(
            "[REAL-CV3] VRAM lifecycle: peak={} MiB -> after_drop={} MiB",
            peak_mib, after_mib
        );
        assert!(after_mib < peak_mib);
    }
}
