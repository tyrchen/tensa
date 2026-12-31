//! Real-GPU CUDA Graph E2E parity & `set_len` / fallback-guard verification for `tensa-voxcpm`
//! (`VoxCpm2Model` AR patch step zero-update graph capture + `MetalModelKvCache::set_len`).
//!
//! Gracefully skips when no NVIDIA CUDA device is present so GPU-less CI stays green.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::{path::Path, sync::Arc};

use half::bf16;
use tensa_voxcpm::core::{
    config::{LmConfig, VoxCpmConfig},
    hub::ResolvedModelFiles,
    model::{
        metal_layers::MetalModelKvCache,
        voxcpm2::{SynthesisRequest, VoxCpm2Model},
    },
};

fn try_cuda_ctx() -> Option<Arc<tensa_cuda::CudaContext>> {
    match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(c) => Some(Arc::new(c)),
        Err(tensa_core::BackendError::NoDevice) => None,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    }
}

fn det_f32(len: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_bf16(xs: &[f32]) -> Vec<bf16> {
    xs.iter().map(|&v| bf16::from_f32(v)).collect()
}

fn bf16_bytes(xs: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

struct StBuilder {
    tensors: Vec<(String, String, Vec<usize>, Vec<u8>)>,
}

impl StBuilder {
    fn new() -> Self {
        Self {
            tensors: Vec::new(),
        }
    }

    fn add_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[bf16]) {
        self.tensors
            .push((name.into(), "BF16".into(), shape, bf16_bytes(vals)));
    }

    fn add_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        self.tensors
            .push((name.into(), "F32".into(), shape, f32_bytes(vals)));
    }

    fn write(&self, path: &Path) -> std::io::Result<()> {
        let mut header = String::from("{");
        let mut data = Vec::new();
        for (idx, (name, dtype, shape, bytes)) in self.tensors.iter().enumerate() {
            if idx > 0 {
                header.push(',');
            }
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            let shape_s = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":\
                 [{start},{end}]}}"
            ));
        }
        header.push('}');
        let hb = header.as_bytes();
        let mut out = Vec::with_capacity(8 + hb.len() + data.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(hb);
        out.extend_from_slice(&data);
        std::fs::write(path, out)
    }
}

fn add_linear_bf16(
    st: &mut StBuilder,
    prefix: &str,
    out_f: usize,
    in_f: usize,
    bias: bool,
    seed: u64,
) {
    let w = to_bf16(&det_f32(out_f * in_f, 0.15, seed));
    st.add_bf16(format!("{prefix}.weight"), vec![out_f, in_f], &w);
    if bias {
        let b = to_bf16(&det_f32(out_f, 0.05, seed + 1));
        st.add_bf16(format!("{prefix}.bias"), vec![out_f], &b);
    }
}

fn add_minicpm_weights(st: &mut StBuilder, prefix: &str, cfg: &LmConfig, seed: u64) {
    let h = cfg.hidden_size;
    let hd = cfg.head_dim();
    let q_out = cfg.num_attention_heads * hd;
    let kv_out = cfg.num_key_value_heads * hd;
    let inter = cfg.intermediate_size;
    if cfg.vocab_size > 0 {
        let emb = to_bf16(&det_f32(cfg.vocab_size * h, 0.2, seed));
        st.add_bf16(
            format!("{prefix}.embed_tokens.weight"),
            vec![cfg.vocab_size, h],
            &emb,
        );
    }
    for i in 0..cfg.num_hidden_layers {
        let lp = format!("{prefix}.layers.{i}");
        let s = seed + (i as u64 + 1) * 31;
        add_linear_bf16(st, &format!("{lp}.self_attn.q_proj"), q_out, h, false, s);
        add_linear_bf16(
            st,
            &format!("{lp}.self_attn.k_proj"),
            kv_out,
            h,
            false,
            s + 2,
        );
        add_linear_bf16(
            st,
            &format!("{lp}.self_attn.v_proj"),
            kv_out,
            h,
            false,
            s + 4,
        );
        add_linear_bf16(
            st,
            &format!("{lp}.self_attn.o_proj"),
            h,
            q_out,
            false,
            s + 6,
        );
        add_linear_bf16(st, &format!("{lp}.mlp.gate_proj"), inter, h, false, s + 8);
        add_linear_bf16(st, &format!("{lp}.mlp.up_proj"), inter, h, false, s + 10);
        add_linear_bf16(st, &format!("{lp}.mlp.down_proj"), h, inter, false, s + 12);
        let ones = vec![bf16::from_f32(1.0); h];
        st.add_bf16(format!("{lp}.input_layernorm.weight"), vec![h], &ones);
        st.add_bf16(
            format!("{lp}.post_attention_layernorm.weight"),
            vec![h],
            &ones,
        );
    }
    let ones = vec![bf16::from_f32(1.0); h];
    st.add_bf16(format!("{prefix}.norm.weight"), vec![h], &ones);
}

fn add_res_unit_f32(st: &mut StBuilder, prefix: &str, ch: usize, seed: u64) {
    let alpha = vec![1.0_f32; ch];
    st.add_f32(format!("{prefix}.snake1.alpha"), vec![ch], &alpha);
    st.add_f32(
        format!("{prefix}.conv1.weight"),
        vec![ch, 7, ch],
        &det_f32(ch * 7 * ch, 0.08, seed),
    );
    st.add_f32(
        format!("{prefix}.conv1.bias"),
        vec![ch],
        &det_f32(ch, 0.02, seed + 1),
    );
    st.add_f32(format!("{prefix}.snake2.alpha"), vec![ch], &alpha);
    st.add_f32(
        format!("{prefix}.conv2.weight"),
        vec![ch, 1, ch],
        &det_f32(ch * ch, 0.08, seed + 2),
    );
    st.add_f32(
        format!("{prefix}.conv2.bias"),
        vec![ch],
        &det_f32(ch, 0.02, seed + 3),
    );
}

fn add_tiny_vae_weights(st: &mut StBuilder, prefix: &str, seed: u64) {
    let enc = format!("{prefix}.encoder");
    st.add_f32(
        format!("{enc}.conv_in.weight"),
        vec![4, 7, 1],
        &det_f32(4 * 7, 0.1, seed),
    );
    st.add_f32(
        format!("{enc}.conv_in.bias"),
        vec![4],
        &det_f32(4, 0.02, seed + 1),
    );
    let eb = format!("{enc}.blocks.layers.0");
    add_res_unit_f32(st, &format!("{eb}.res1"), 4, seed + 10);
    add_res_unit_f32(st, &format!("{eb}.res2"), 4, seed + 20);
    add_res_unit_f32(st, &format!("{eb}.res3"), 4, seed + 30);
    st.add_f32(format!("{eb}.snake.alpha"), vec![4], &[1.0; 4]);
    st.add_f32(
        format!("{eb}.conv.weight"),
        vec![8, 4, 4],
        &det_f32(8 * 4 * 4, 0.1, seed + 40),
    );
    st.add_f32(
        format!("{eb}.conv.bias"),
        vec![8],
        &det_f32(8, 0.02, seed + 41),
    );
    st.add_f32(
        format!("{enc}.fc_mu.weight"),
        vec![8, 3, 8],
        &det_f32(8 * 3 * 8, 0.1, seed + 50),
    );
    st.add_f32(
        format!("{enc}.fc_mu.bias"),
        vec![8],
        &det_f32(8, 0.02, seed + 51),
    );

    let dec = format!("{prefix}.decoder");
    st.add_f32(
        format!("{dec}.conv_in.weight"),
        vec![16, 7, 8],
        &det_f32(16 * 7 * 8, 0.08, seed + 60),
    );
    st.add_f32(
        format!("{dec}.conv_in.bias"),
        vec![16],
        &det_f32(16, 0.02, seed + 61),
    );
    st.add_f32(
        format!("{dec}.sr_cond_layers.0.scale_embed.weight"),
        vec![4, 16],
        &vec![1.0_f32; 4 * 16],
    );
    st.add_f32(
        format!("{dec}.sr_cond_layers.0.bias_embed.weight"),
        vec![4, 16],
        &det_f32(4 * 16, 0.02, seed + 62),
    );
    let db = format!("{dec}.blocks.layers.0");
    st.add_f32(format!("{db}.snake.alpha"), vec![16], &[1.0; 16]);
    st.add_f32(
        format!("{db}.conv_t.weight"),
        vec![8, 4, 16],
        &det_f32(8 * 4 * 16, 0.08, seed + 70),
    );
    st.add_f32(
        format!("{db}.conv_t.bias"),
        vec![8],
        &det_f32(8, 0.02, seed + 71),
    );
    add_res_unit_f32(st, &format!("{db}.res1"), 8, seed + 80);
    add_res_unit_f32(st, &format!("{db}.res2"), 8, seed + 90);
    add_res_unit_f32(st, &format!("{db}.res3"), 8, seed + 100);
    st.add_f32(format!("{dec}.snake_out.alpha"), vec![8], &[1.0; 8]);
    st.add_f32(
        format!("{dec}.conv_out.weight"),
        vec![1, 7, 8],
        &det_f32(7 * 8, 0.08, seed + 110),
    );
    st.add_f32(format!("{dec}.conv_out.bias"), vec![1], &[0.0_f32]);
}

#[test]
fn voxcpm_cuda_graph_patch_step_parity_and_set_len_fallback_guard() {
    let Some(cuda) = try_cuda_ctx() else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let model_dir = dir.path().join("tiny_voxcpm2_cuda");
    std::fs::create_dir_all(&model_dir).expect("mkdir");

    let config_json = r#"{
        "architecture": "voxcpm2",
        "lm_config": {
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 64,
            "vocab_size": 128,
            "kv_channels": 8,
            "max_position_embeddings": 256
        },
        "patch_size": 2,
        "feat_dim": 8,
        "scalar_quantization_latent_dim": 16,
        "scalar_quantization_scale": 4,
        "residual_lm_num_layers": 1,
        "residual_lm_no_rope": true,
        "encoder_config": {
            "hidden_dim": 16,
            "ffn_dim": 32,
            "num_heads": 2,
            "num_layers": 1,
            "kv_channels": 8
        },
        "dit_config": {
            "hidden_dim": 16,
            "ffn_dim": 32,
            "num_heads": 2,
            "num_layers": 1,
            "kv_channels": 8
        },
        "audio_vae_config": {
            "encoder_dim": 4,
            "encoder_rates": [2],
            "latent_dim": 8,
            "decoder_dim": 16,
            "decoder_rates": [2],
            "depthwise": false,
            "sample_rate": 16000,
            "out_sample_rate": 48000,
            "use_noise_block": false,
            "sr_bin_boundaries": [20000, 30000, 40000],
            "cond_type": "scale_bias",
            "cond_out_layer": false
        }
    }"#;
    let cfg_path = model_dir.join("config.json");
    std::fs::write(&cfg_path, config_json).expect("config.json");
    let cfg = VoxCpmConfig::from_file(&cfg_path).expect("VoxCpmConfig");

    let tok_path = model_dir.join("tokenizer.json");
    std::fs::write(
        &tok_path,
        r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "<unk>": 0, "hello": 5, "world": 6 },
                "unk_token": "<unk>"
            }
        }"#,
    )
    .expect("tokenizer.json");

    let weights_path = model_dir.join("model.safetensors");
    let mut st = StBuilder::new();
    let lm_h = cfg.lm_config.hidden_size;
    let enc_h = cfg.encoder_config.hidden_dim;
    let dit_h = cfg.dit_config.hidden_dim;
    let feat_dim = cfg.feat_dim;

    add_minicpm_weights(&mut st, "base_lm", &cfg.lm_config, 100);
    add_minicpm_weights(&mut st, "residual_lm", &cfg.residual_lm_config(), 200);
    st.add_bf16(
        "feat_encoder.special_token",
        vec![1, 1, enc_h],
        &to_bf16(&det_f32(enc_h, 0.2, 300)),
    );
    add_linear_bf16(&mut st, "feat_encoder.in_proj", enc_h, feat_dim, true, 301);
    add_minicpm_weights(
        &mut st,
        "feat_encoder.encoder",
        &cfg.loc_enc_lm_config(),
        310,
    );

    add_linear_bf16(
        &mut st,
        "feat_decoder.estimator.in_proj",
        dit_h,
        feat_dim,
        true,
        400,
    );
    add_linear_bf16(
        &mut st,
        "feat_decoder.estimator.cond_proj",
        dit_h,
        feat_dim,
        true,
        401,
    );
    add_linear_bf16(
        &mut st,
        "feat_decoder.estimator.out_proj",
        feat_dim,
        dit_h,
        true,
        402,
    );
    add_linear_bf16(
        &mut st,
        "feat_decoder.estimator.time_mlp.linear_1",
        dit_h,
        dit_h,
        true,
        403,
    );
    add_linear_bf16(
        &mut st,
        "feat_decoder.estimator.time_mlp.linear_2",
        dit_h,
        dit_h,
        true,
        404,
    );
    add_linear_bf16(
        &mut st,
        "feat_decoder.estimator.delta_time_mlp.linear_1",
        dit_h,
        dit_h,
        true,
        405,
    );
    add_linear_bf16(
        &mut st,
        "feat_decoder.estimator.delta_time_mlp.linear_2",
        dit_h,
        dit_h,
        true,
        406,
    );
    add_minicpm_weights(
        &mut st,
        "feat_decoder.estimator.decoder",
        &cfg.loc_dit_lm_config(),
        410,
    );

    add_linear_bf16(
        &mut st,
        "fsq_layer.in_proj",
        cfg.scalar_quantization_latent_dim,
        lm_h,
        true,
        500,
    );
    add_linear_bf16(
        &mut st,
        "fsq_layer.out_proj",
        lm_h,
        cfg.scalar_quantization_latent_dim,
        true,
        502,
    );
    add_linear_bf16(&mut st, "enc_to_lm_proj", lm_h, enc_h, true, 510);
    add_linear_bf16(&mut st, "lm_to_dit_proj", dit_h, lm_h, true, 512);
    add_linear_bf16(&mut st, "res_to_dit_proj", dit_h, lm_h, true, 514);
    add_linear_bf16(&mut st, "fusion_concat_proj", lm_h, lm_h * 2, true, 516);
    add_linear_bf16(&mut st, "stop_proj", lm_h, lm_h, true, 518);
    add_linear_bf16(&mut st, "stop_head", 2, lm_h, false, 520);
    add_tiny_vae_weights(&mut st, "audio_vae", 600);
    st.write(&weights_path).expect("write safetensors");

    let resolved = ResolvedModelFiles {
        model_dir: model_dir.clone(),
        config_path: cfg_path,
        tokenizer_path: tok_path,
        weight_files: vec![weights_path],
    };
    let model = VoxCpm2Model::from_resolved_files_on(Arc::clone(&cuda), &resolved)
        .expect("from_resolved_files_on");

    // Force 8 AR patch steps so zero-update graph captures on step 1 and replays steps 1..8.
    let req = SynthesisRequest::builder()
        .text("hello world")
        .inference_timesteps(2)
        .min_tokens(8)
        .max_tokens(8)
        .retry_badcase(false)
        .seed(42)
        .build();

    model.set_decode_graph_enabled(false);
    let (pcm_eager, stats_eager) = model.synthesize(&req).expect("eager synth");
    assert_eq!(stats_eager.audio_patches, 8);
    assert_eq!(model.last_decode_graph_stats().captures, 0);

    model.set_decode_graph_enabled(true);
    let (pcm_graphed, stats_graphed) = model.synthesize(&req).expect("graphed synth");
    assert_eq!(stats_graphed.audio_patches, 8);
    assert_eq!(pcm_graphed.len(), pcm_eager.len());
    assert!(pcm_graphed.iter().all(|v| v.is_finite()));
    let max_diff = pcm_graphed
        .iter()
        .zip(pcm_eager.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-3,
        "VoxCPM2 CUDA Graph vs eager PCM drift {max_diff}"
    );

    let gstats = model.last_decode_graph_stats();
    assert!(
        gstats.captures >= 1 && gstats.replays >= 1 && gstats.capture_fallbacks == 0,
        "expected CUDA Graph capture+replay on VoxCPM2 patch steps: {gstats:?}"
    );

    // Verify `MetalModelKvCache::set_len` idempotency guard used on graph replay & capture
    // fallback.
    let mctx = tensa_voxcpm::metal_runtime::MetalContext::from_shared(cuda).expect("mctx");
    let mut kv = MetalModelKvCache::new(&mctx, 1, 2, 8).expect("kv");
    kv.set_len(5);
    assert_eq!(kv.offset(), 5);
    kv.set_len(5);
    assert_eq!(kv.offset(), 5);
    kv.set_len(6);
    assert_eq!(kv.offset(), 6);
    kv.reset();
    assert_eq!(kv.offset(), 0);
}
