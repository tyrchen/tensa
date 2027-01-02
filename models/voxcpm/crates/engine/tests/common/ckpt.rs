//! Pure-Rust safetensors serializer and synthetic VoxCPM2 / AudioVAE / LoRA checkpoint builders.

#![forbid(unsafe_code)]

use std::path::Path;

use half::bf16;
use tensa_voxcpm::core::{
    SynthesisRequest,
    config::{AudioVaeConfig, LmConfig, VoxCpmConfig},
    hub::ResolvedModelFiles,
};

use super::{bf16_bytes, det_f32, f32_bytes, to_bf16};

/// Minimal pure-Rust `.safetensors` builder supporting arbitrary dtypes and shapes.
pub struct StBuilder {
    tensors: Vec<(String, String, Vec<usize>, Vec<u8>)>,
}

impl StBuilder {
    pub fn new() -> Self {
        Self {
            tensors: Vec::new(),
        }
    }

    pub fn add_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[bf16]) {
        self.tensors
            .push((name.into(), "BF16".into(), shape, bf16_bytes(vals)));
    }

    pub fn add_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        self.tensors
            .push((name.into(), "F32".into(), shape, f32_bytes(vals)));
    }

    pub fn add_raw(
        &mut self,
        name: impl Into<String>,
        dtype: &str,
        shape: Vec<usize>,
        raw: Vec<u8>,
    ) {
        self.tensors.push((name.into(), dtype.into(), shape, raw));
    }

    pub fn write(&self, path: &Path) -> std::io::Result<()> {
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

pub fn write_safetensors(
    path: &Path,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) -> std::io::Result<()> {
    let mut st = StBuilder::new();
    for (name, dtype, shape, bytes) in tensors {
        st.add_raw(*name, dtype, shape.clone(), bytes.clone());
    }
    st.write(path)
}

pub fn add_linear_bf16(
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

pub fn add_minicpm_weights(st: &mut StBuilder, prefix: &str, cfg: &LmConfig, seed: u64) {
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
    let ones = vec![bf16::from_f32(1.0); h];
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
        st.add_bf16(format!("{lp}.input_layernorm.weight"), vec![h], &ones);
        st.add_bf16(
            format!("{lp}.post_attention_layernorm.weight"),
            vec![h],
            &ones,
        );
    }
    st.add_bf16(format!("{prefix}.norm.weight"), vec![h], &ones);
}

fn add_conv_f32(
    st: &mut StBuilder,
    prefix: &str,
    w_shape: Vec<usize>,
    w_scale: f32,
    b_scale: f32,
    seed: u64,
) {
    let n_w: usize = w_shape.iter().product();
    let out_c = w_shape[0];
    st.add_f32(
        format!("{prefix}.weight"),
        w_shape,
        &det_f32(n_w, w_scale, seed),
    );
    let bias = if b_scale == 0.0 {
        vec![0.0_f32; out_c]
    } else {
        det_f32(out_c, b_scale, seed + 1)
    };
    st.add_f32(format!("{prefix}.bias"), vec![out_c], &bias);
}

pub fn add_res_unit_f32(st: &mut StBuilder, prefix: &str, ch: usize, seed: u64) {
    let alpha = vec![1.0_f32; ch];
    st.add_f32(format!("{prefix}.snake1.alpha"), vec![ch], &alpha);
    add_conv_f32(
        st,
        &format!("{prefix}.conv1"),
        vec![ch, 7, ch],
        0.08,
        0.02,
        seed,
    );
    st.add_f32(format!("{prefix}.snake2.alpha"), vec![ch], &alpha);
    add_conv_f32(
        st,
        &format!("{prefix}.conv2"),
        vec![ch, 1, ch],
        0.08,
        0.02,
        seed + 2,
    );
}

pub fn add_tiny_vae_weights(st: &mut StBuilder, prefix: &str, seed: u64) {
    let enc = format!("{prefix}.encoder");
    add_conv_f32(
        st,
        &format!("{enc}.conv_in"),
        vec![4, 7, 1],
        0.1,
        0.02,
        seed,
    );
    let eb = format!("{enc}.blocks.layers.0");
    add_res_unit_f32(st, &format!("{eb}.res1"), 4, seed + 10);
    add_res_unit_f32(st, &format!("{eb}.res2"), 4, seed + 20);
    add_res_unit_f32(st, &format!("{eb}.res3"), 4, seed + 30);
    st.add_f32(format!("{eb}.snake.alpha"), vec![4], &[1.0; 4]);
    add_conv_f32(
        st,
        &format!("{eb}.conv"),
        vec![8, 4, 4],
        0.1,
        0.02,
        seed + 40,
    );
    add_conv_f32(
        st,
        &format!("{enc}.fc_mu"),
        vec![8, 3, 8],
        0.1,
        0.02,
        seed + 50,
    );

    let dec = format!("{prefix}.decoder");
    add_conv_f32(
        st,
        &format!("{dec}.conv_in"),
        vec![16, 7, 8],
        0.08,
        0.02,
        seed + 60,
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
    add_conv_f32(
        st,
        &format!("{db}.conv_t"),
        vec![8, 4, 16],
        0.08,
        0.02,
        seed + 70,
    );
    add_res_unit_f32(st, &format!("{db}.res1"), 8, seed + 80);
    add_res_unit_f32(st, &format!("{db}.res2"), 8, seed + 90);
    add_res_unit_f32(st, &format!("{db}.res3"), 8, seed + 100);
    st.add_f32(format!("{dec}.snake_out.alpha"), vec![8], &[1.0; 8]);
    add_conv_f32(
        st,
        &format!("{dec}.conv_out"),
        vec![1, 7, 8],
        0.08,
        0.0,
        seed + 110,
    );
}

pub fn tiny_vae_config() -> AudioVaeConfig {
    AudioVaeConfig {
        encoder_dim: 4,
        encoder_rates: vec![2],
        latent_dim: 8,
        decoder_dim: 16,
        decoder_rates: vec![2],
        depthwise: false,
        sample_rate: 16_000,
        out_sample_rate: 48_000,
        use_noise_block: false,
        sr_bin_boundaries: Some(vec![20_000, 30_000, 40_000]),
        cond_type: "scale_bias".into(),
        cond_dim: 8,
        cond_out_layer: false,
    }
}

pub fn tiny_lm_config(vocab_size: usize, num_layers: usize, no_rope: bool) -> LmConfig {
    LmConfig {
        hidden_size: 32,
        num_hidden_layers: num_layers,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        intermediate_size: 64,
        vocab_size,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: None,
        bos_token_id: 1,
        eos_token_id: 2,
        max_position_embeddings: 256,
        kv_channels: Some(8),
        use_mup: false,
        scale_emb: 1.0,
        dim_model_base: 32,
        scale_depth: 1.0,
        no_rope,
    }
}

pub const MINIMAL_VALID_CONFIG_JSON: &str = r#"{
    "lm_config": {
        "hidden_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "intermediate_size": 1536,
        "vocab_size": 1024
    },
    "encoder_config": {
        "hidden_dim": 256,
        "ffn_dim": 512,
        "num_heads": 4,
        "num_layers": 2
    },
    "dit_config": {
        "hidden_dim": 256,
        "ffn_dim": 512,
        "num_heads": 4,
        "num_layers": 2
    },
    "audio_vae_config": {}
}"#;

pub const TINY_VOXCPM2_CONFIG_JSON: &str = r#"{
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

pub const TINY_WORDLEVEL_TOKENIZER_JSON: &str = r#"{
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
        "vocab": { "<unk>": 0, "hello": 5, "world": 6, "tensa": 7 },
        "unk_token": "<unk>"
    }
}"#;

/// Materialize a complete tiny synthetic VoxCPM2 checkpoint (`config.json`, `tokenizer.json`,
/// `model.safetensors`) inside `model_dir` and return its parsed config and resolved file paths.
pub fn write_tiny_voxcpm2_checkpoint(
    model_dir: &Path,
) -> Result<(VoxCpmConfig, ResolvedModelFiles), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(model_dir)?;
    let cfg_path = model_dir.join("config.json");
    std::fs::write(&cfg_path, TINY_VOXCPM2_CONFIG_JSON)?;
    let cfg = VoxCpmConfig::from_file(&cfg_path)?;

    let tok_path = model_dir.join("tokenizer.json");
    std::fs::write(&tok_path, TINY_WORDLEVEL_TOKENIZER_JSON)?;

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
    let lin_specs: [(&str, usize, usize, bool, u64); 16] = [
        ("feat_encoder.in_proj", enc_h, feat_dim, true, 301),
        ("feat_decoder.estimator.in_proj", dit_h, feat_dim, true, 400),
        (
            "feat_decoder.estimator.cond_proj",
            dit_h,
            feat_dim,
            true,
            401,
        ),
        (
            "feat_decoder.estimator.out_proj",
            feat_dim,
            dit_h,
            true,
            402,
        ),
        (
            "feat_decoder.estimator.time_mlp.linear_1",
            dit_h,
            dit_h,
            true,
            403,
        ),
        (
            "feat_decoder.estimator.time_mlp.linear_2",
            dit_h,
            dit_h,
            true,
            404,
        ),
        (
            "feat_decoder.estimator.delta_time_mlp.linear_1",
            dit_h,
            dit_h,
            true,
            405,
        ),
        (
            "feat_decoder.estimator.delta_time_mlp.linear_2",
            dit_h,
            dit_h,
            true,
            406,
        ),
        (
            "fsq_layer.in_proj",
            cfg.scalar_quantization_latent_dim,
            lm_h,
            true,
            500,
        ),
        (
            "fsq_layer.out_proj",
            lm_h,
            cfg.scalar_quantization_latent_dim,
            true,
            502,
        ),
        ("enc_to_lm_proj", lm_h, enc_h, true, 510),
        ("lm_to_dit_proj", dit_h, lm_h, true, 512),
        ("res_to_dit_proj", dit_h, lm_h, true, 514),
        ("fusion_concat_proj", lm_h, lm_h * 2, true, 516),
        ("stop_proj", lm_h, lm_h, true, 518),
        ("stop_head", 2, lm_h, false, 520),
    ];
    for (prefix, out_f, in_f, bias, seed) in lin_specs {
        add_linear_bf16(&mut st, prefix, out_f, in_f, bias, seed);
    }
    add_minicpm_weights(
        &mut st,
        "feat_encoder.encoder",
        &cfg.loc_enc_lm_config(),
        310,
    );
    add_minicpm_weights(
        &mut st,
        "feat_decoder.estimator.decoder",
        &cfg.loc_dit_lm_config(),
        410,
    );
    add_tiny_vae_weights(&mut st, "audio_vae", 600);
    st.write(&weights_path)?;

    let resolved = ResolvedModelFiles {
        model_dir: model_dir.to_path_buf(),
        config_path: cfg_path,
        tokenizer_path: tok_path,
        weight_files: vec![weights_path],
    };
    Ok((cfg, resolved))
}

/// Write a LoRA adapter safetensors file from `(layer_prefix, rank, in_f, out_f, scale, seed)`
/// tuples.
pub fn write_lora_safetensors(
    path: &Path,
    adapters: &[(&str, usize, usize, usize, f32, u64)],
) -> std::io::Result<()> {
    let mut st = StBuilder::new();
    for &(prefix, rank, in_f, out_f, scale, seed) in adapters {
        st.add_bf16(
            format!("{prefix}.lora_A.weight"),
            vec![rank, in_f],
            &to_bf16(&det_f32(rank * in_f, scale, seed)),
        );
        st.add_bf16(
            format!("{prefix}.lora_B.weight"),
            vec![out_f, rank],
            &to_bf16(&det_f32(out_f * rank, scale, seed + 1)),
        );
    }
    st.write(path)
}

/// Standard tiny synthetic `SynthesisRequest` for fast deterministic E2E tests.
pub fn tiny_synthesis_req(seed: u64, min_tokens: usize, max_tokens: usize) -> SynthesisRequest {
    SynthesisRequest::builder()
        .text("hello world")
        .inference_timesteps(2)
        .min_tokens(min_tokens)
        .max_tokens(max_tokens)
        .stream_chunk_patches(1)
        .retry_badcase(false)
        .seed(seed)
        .build()
}
