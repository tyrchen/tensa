//! Shared synthetic SafeTensors, GGUF, tokenizer, and stub checkpoint builders for
//! `tensa-server-builtins` integration tests.
#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::unwrap_used
)]

use std::{collections::BTreeMap, fs, path::Path};

use anyhow::Result;
use base64::Engine as _;
use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use serde_json::json;

/// Deterministic LCG matrix generator in `[-scale, +scale]`.
pub fn det_f32_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<f32> {
    let n = rows * cols;
    let mut out = Vec::with_capacity(n);
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for _ in 0..n {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0;
        out.push(bf16::from_f32(u * scale).to_f32());
    }
    out
}

/// Encodes FP32 values into little-endian BF16 bytes.
pub fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

/// Compact builder for synthetic SafeTensors checkpoints (BF16 and F32).
#[derive(Default)]
pub struct TensorBuilder {
    tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
}

impl TensorBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn put_raw(
        &mut self,
        name: impl Into<String>,
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) {
        self.tensors.insert(name.into(), (dtype, shape, bytes));
    }

    pub fn put_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        self.put_raw(name, Dtype::BF16, shape, f32_to_bf16_bytes(vals));
    }

    pub fn put_bf16_ones(&mut self, name: impl Into<String>, len: usize) {
        self.put_bf16(name, vec![len], &vec![1.0_f32; len]);
    }

    pub fn put_bf16_zeros(&mut self, name: impl Into<String>, len: usize) {
        self.put_bf16(name, vec![len], &vec![0.0_f32; len]);
    }

    pub fn put_bf16_det(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        seed: u64,
        scale: f32,
    ) {
        let n: usize = shape.iter().product();
        let vals = det_f32_matrix(1, n, seed, scale);
        self.put_bf16(name, shape, &vals);
    }

    pub fn put_norm_bf16_det(&mut self, name: impl Into<String>, dim: usize, seed: u64) {
        let vals: Vec<f32> = det_f32_matrix(1, dim, seed, 0.05)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        self.put_bf16(name, vec![dim], &vals);
    }

    pub fn put_linear_bf16(
        &mut self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        seed: u64,
        scale: f32,
        bias_scale: Option<f32>,
    ) {
        self.put_bf16_det(
            format!("{prefix}.weight"),
            vec![out_dim, in_dim],
            seed,
            scale,
        );
        if let Some(bs) = bias_scale {
            self.put_bf16_det(format!("{prefix}.bias"), vec![out_dim], seed + 10_000, bs);
        }
    }

    pub fn put_linear_const_bf16(
        &mut self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        val: f32,
        with_bias: bool,
    ) {
        self.put_bf16(
            format!("{prefix}.weight"),
            vec![out_dim, in_dim],
            &vec![val; out_dim * in_dim],
        );
        if with_bias {
            self.put_bf16_zeros(format!("{prefix}.bias"), out_dim);
        }
    }

    pub fn put_swiglu_bf16(&mut self, prefix: &str, dim: usize, mid: usize, seed: u64, scale: f32) {
        self.put_linear_bf16(&format!("{prefix}.gate_proj"), mid, dim, seed, scale, None);
        self.put_linear_bf16(
            &format!("{prefix}.up_proj"),
            mid,
            dim,
            seed + 1,
            scale,
            None,
        );
        self.put_linear_bf16(
            &format!("{prefix}.down_proj"),
            dim,
            mid,
            seed + 2,
            scale,
            None,
        );
    }

    pub fn put_f32_det(
        &mut self,
        seed: &mut u64,
        name: impl Into<String>,
        shape: Vec<usize>,
        scale: f32,
        bias_one: bool,
    ) {
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(n * 4);
        for _ in 0..n {
            *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((*seed >> 40) as f32) / ((1_u32 << 24) as f32);
            let v = (u * 2.0 - 1.0) * scale + if bias_one { 1.0 } else { 0.0 };
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.put_raw(name, Dtype::F32, shape, bytes);
    }

    pub fn put_f32_wb(
        &mut self,
        seed: &mut u64,
        prefix: &str,
        w_shape: Vec<usize>,
        w_scale: f32,
        w_bias_one: bool,
        b_scale: f32,
    ) {
        let out_c = w_shape[0];
        self.put_f32_det(
            seed,
            format!("{prefix}.weight"),
            w_shape,
            w_scale,
            w_bias_one,
        );
        self.put_f32_det(seed, format!("{prefix}.bias"), vec![out_c], b_scale, false);
    }

    pub fn write_to(&self, path: &Path) -> Result<()> {
        let views: Vec<(&str, TensorView<'_>)> = self
            .tensors
            .iter()
            .map(|(k, (dt, shape, bytes))| {
                (
                    k.as_str(),
                    TensorView::new(*dt, shape.clone(), bytes.as_slice()).expect("tensor view"),
                )
            })
            .collect();
        fs::write(path, safetensors::serialize(views, None)?)?;
        Ok(())
    }
}

/// Writes a synthetic WordLevel `tokenizer.json` with `vocab_size` tokens and `<|eos|>` at
/// `vocab_size - 1`.
pub fn write_wordlevel_tokenizer(
    dir: &Path,
    vocab_size: usize,
    fixed_tokens: &[(&str, usize)],
    unk_token: &str,
) -> Result<()> {
    let mut vocab = serde_json::Map::new();
    let mut max_fixed = 0_usize;
    for &(tok, id) in fixed_tokens {
        vocab.insert(tok.to_owned(), json!(id));
        max_fixed = max_fixed.max(id + 1);
    }
    for id in max_fixed..vocab_size.saturating_sub(1) {
        vocab.insert(format!("tok{id}"), json!(id));
    }
    vocab.insert("<|eos|>".to_owned(), json!(vocab_size - 1));

    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [{
            "id": vocab_size - 1,
            "content": "<|eos|>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": unk_token
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tok_json)?,
    )?;
    Ok(())
}

/// Writes a minimal valid GGUF v3 header containing only `general.architecture = arch`.
pub fn build_minimal_gguf(arch: &str) -> Vec<u8> {
    let push_str = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&0_u64.to_le_bytes());
    out.extend_from_slice(&1_u64.to_le_bytes());
    push_str(&mut out, "general.architecture");
    out.extend_from_slice(&8_u32.to_le_bytes());
    push_str(&mut out, arch);
    out.resize(out.len().div_ceil(32) * 32, 0);
    out
}

/// Creates a stub Hugging Face checkpoint directory (`config.json`, `tokenizer.json`,
/// `model.safetensors`) for offline plugin detection tests.
pub fn write_stub_hf_checkpoint(dir: &Path, config_json: &str) -> Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join("config.json"), config_json)?;
    fs::write(dir.join("tokenizer.json"), "{}")?;
    fs::write(dir.join("model.safetensors"), b"stub")?;
    Ok(())
}

/// Decodes a base64-encoded PNG string into an RGB image.
pub fn decode_b64_png_rgb(b64: &str) -> image::RgbImage {
    let png = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .expect("decode base64");
    image::load_from_memory(&png).expect("valid png").to_rgb8()
}
