//! Lazy GPU-backed `ByT5-small` / `Glyph-SDXL-v2` byte-level glyph text encoder
//! (`clade:DES-578` §5).
//!
//! ByT5 stays completely unloaded (zero disk reads, zero VRAM) until a prompt contains quoted
//! text (`"..."` or `“...”`). Supports explicit VRAM eviction via [`LazyByT5GlyphEncoder::evict`].
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use serde::Deserialize;
use tensa_core::SafetensorsRepo;

use crate::{
    core::{
        chunking::extract_glyph_texts,
        error::{MovieRollError, Result},
    },
    gpu::{BufferSlice, GpuLinear, MovieRollGpu, SharedBuffer},
};

/// ByT5 special token IDs (`PAD = 0`, `EOS = 1`, `UNK = 2`, UTF-8 byte `b` -> `b + 3`).
pub const BYT5_EOS_TOKEN_ID: u32 = 1;
const BYT5_BYTE_OFFSET: u32 = 3;
/// Maximum byte-token sequence length encoded by ByT5-small (`256`).
pub const BYT5_MAX_LEN: usize = 256;

/// Subset of HuggingFace `T5Config` / `ByT5` `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct ByT5Config {
    /// Model hidden width (`1472` for `byt5-small`).
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    /// FFN inner width (`3584` for `byt5-small`).
    #[serde(default = "default_d_ff")]
    pub d_ff: usize,
    /// Per-head attention width (`64` for `byt5-small`).
    #[serde(default = "default_d_kv")]
    pub d_kv: usize,
    /// Attention head count (`6` for `byt5-small`).
    #[serde(default = "default_num_heads")]
    pub num_heads: usize,
    /// Encoder layer count (`12` for `byt5-small`).
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    /// Relative attention bucket count (`32`).
    #[serde(default = "default_rel_buckets")]
    pub relative_attention_num_buckets: usize,
    /// Relative attention max distance (`128`).
    #[serde(default = "default_rel_max_dist")]
    pub relative_attention_max_distance: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_eps")]
    pub layer_norm_epsilon: f32,
    /// Byte vocabulary size (`384`).
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
}

const fn default_d_model() -> usize {
    1472
}
const fn default_d_ff() -> usize {
    3584
}
const fn default_d_kv() -> usize {
    64
}
const fn default_num_heads() -> usize {
    6
}
const fn default_num_layers() -> usize {
    12
}
const fn default_rel_buckets() -> usize {
    32
}
const fn default_rel_max_dist() -> usize {
    128
}
const fn default_eps() -> f32 {
    1e-6
}
const fn default_vocab_size() -> usize {
    384
}

impl Default for ByT5Config {
    fn default() -> Self {
        Self {
            d_model: default_d_model(),
            d_ff: default_d_ff(),
            d_kv: default_d_kv(),
            num_heads: default_num_heads(),
            num_layers: default_num_layers(),
            relative_attention_num_buckets: default_rel_buckets(),
            relative_attention_max_distance: default_rel_max_dist(),
            layer_norm_epsilon: default_eps(),
            vocab_size: default_vocab_size(),
        }
    }
}

impl ByT5Config {
    /// Loads `config.json` from `path`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on I/O or JSON error.
    #[allow(clippy::disallowed_methods)]
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|source| MovieRollError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let cfg: Self = serde_json::from_str(&raw)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates ByT5 architecture parameters against GPU kernel limits.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] on invalid dimensions or bucket parameters.
    pub fn validate(&self) -> Result<()> {
        if self.d_model == 0
            || self.d_ff == 0
            || self.num_heads == 0
            || self.num_layers == 0
            || self.vocab_size == 0
        {
            return Err(MovieRollError::InvalidConfig(
                "ByT5Config dimensions must all be positive".to_owned(),
            ));
        }
        if self.d_kv == 0 || self.d_kv > 128 {
            return Err(MovieRollError::InvalidConfig(format!(
                "ByT5Config d_kv ({}) must be in 1..=128",
                self.d_kv
            )));
        }
        if self.relative_attention_num_buckets < 4
            || self.relative_attention_max_distance <= self.relative_attention_num_buckets / 4
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "ByT5Config invalid relative attention buckets ({}) / max_distance ({})",
                self.relative_attention_num_buckets, self.relative_attention_max_distance
            )));
        }
        Ok(())
    }
}

/// Encodes a UTF-8 string into ByT5 byte token IDs (`byte + 3`, terminated by `EOS = 1`).
#[must_use]
pub fn encode_byt5_bytes(text: &str, max_len: usize) -> Vec<u32> {
    let cap = max_len.max(1);
    let mut ids = Vec::with_capacity(text.len().min(cap - 1) + 1);
    for &b in text.as_bytes().iter().take(cap - 1) {
        ids.push(u32::from(b) + BYT5_BYTE_OFFSET);
    }
    ids.push(BYT5_EOS_TOKEN_ID);
    ids
}

/// Computes T5 bidirectional relative position bucket index (`key_pos - query_pos`).
#[must_use]
pub fn t5_relative_position_bucket(
    relative_position: i32,
    num_buckets: usize,
    max_distance: usize,
) -> usize {
    let half = num_buckets / 2;
    let (base, dist) = if relative_position > 0 {
        (half, relative_position as usize)
    } else {
        (0, relative_position.unsigned_abs() as usize)
    };
    let max_exact = half / 2;
    if dist < max_exact {
        return base + dist;
    }
    let log_ratio = ((dist as f64) / (max_exact as f64)).ln()
        / ((max_distance as f64) / (max_exact as f64)).ln();
    let bucket = max_exact + (log_ratio * ((half - max_exact) as f64)) as usize;
    base + bucket.min(half.saturating_sub(1))
}

/// Builds `[num_heads, seq_len, seq_len]` relative position bias from `[num_buckets, num_heads]`.
#[must_use]
pub fn build_t5_rel_pos_bias(
    weight: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_buckets: usize,
    max_distance: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; num_heads * seq_len * seq_len];
    for qi in 0..seq_len {
        for ki in 0..seq_len {
            let bucket =
                t5_relative_position_bucket(ki as i32 - qi as i32, num_buckets, max_distance);
            let row = bucket * num_heads;
            for h in 0..num_heads {
                if let (Some(&w), Some(slot)) = (
                    weight.get(row + h),
                    out.get_mut((h * seq_len + qi) * seq_len + ki),
                ) {
                    *slot = w;
                }
            }
        }
    }
    out
}

#[derive(Debug)]
struct ByT5Block {
    attn_norm: SharedBuffer,
    q: GpuLinear,
    k: GpuLinear,
    v: GpuLinear,
    o: GpuLinear,
    rel_bias_weight: Option<Vec<f32>>,
    ffn_norm: SharedBuffer,
    wi_0: GpuLinear,
    wi_1: GpuLinear,
    wo: GpuLinear,
}

#[derive(Debug)]
struct LoadedByT5 {
    embed: SharedBuffer,
    blocks: Vec<ByT5Block>,
    final_norm: SharedBuffer,
}

impl LoadedByT5 {
    fn load(gpu: &MovieRollGpu, model_dir: &Path, cfg: &ByT5Config) -> Result<Self> {
        let repo = SafetensorsRepo::open(model_dir)?;
        let embed_key = ["shared.weight", "encoder.embed_tokens.weight"]
            .into_iter()
            .find(|k| repo.contains(k))
            .ok_or_else(|| {
                MovieRollError::Weight(format!(
                    "missing ByT5 token embedding in {}",
                    model_dir.display()
                ))
            })?;
        let embed = gpu.load_bf16_tensor(&repo, embed_key)?;
        let d = cfg.d_model;
        let inner = cfg.num_heads * cfg.d_kv;
        let d_ff = cfg.d_ff;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("encoder.block.{i}");
            let sa = format!("{p}.layer.0.SelfAttention");
            let ff = format!("{p}.layer.1.DenseReluDense");
            let bias_key = format!("{sa}.relative_attention_bias.weight");
            let rel_bias_weight = if repo.contains(&bias_key) {
                Some(repo.load_f32_vec(&bias_key)?)
            } else {
                None
            };
            blocks.push(ByT5Block {
                attn_norm: gpu
                    .load_bf16_tensor(&repo, &format!("{p}.layer.0.layer_norm.weight"))?,
                q: gpu.load_gpu_linear_from_repo(&repo, &format!("{sa}.q"), inner, d, false)?,
                k: gpu.load_gpu_linear_from_repo(&repo, &format!("{sa}.k"), inner, d, false)?,
                v: gpu.load_gpu_linear_from_repo(&repo, &format!("{sa}.v"), inner, d, false)?,
                o: gpu.load_gpu_linear_from_repo(&repo, &format!("{sa}.o"), d, inner, false)?,
                rel_bias_weight,
                ffn_norm: gpu.load_bf16_tensor(&repo, &format!("{p}.layer.1.layer_norm.weight"))?,
                wi_0: gpu.load_gpu_linear_from_repo(
                    &repo,
                    &format!("{ff}.wi_0"),
                    d_ff,
                    d,
                    false,
                )?,
                wi_1: gpu.load_gpu_linear_from_repo(
                    &repo,
                    &format!("{ff}.wi_1"),
                    d_ff,
                    d,
                    false,
                )?,
                wo: gpu.load_gpu_linear_from_repo(&repo, &format!("{ff}.wo"), d, d_ff, false)?,
            });
        }
        let final_norm = gpu.load_bf16_tensor(&repo, "encoder.final_layer_norm.weight")?;
        Ok(Self {
            embed,
            blocks,
            final_norm,
        })
    }

    fn forward(&self, gpu: &MovieRollGpu, cfg: &ByT5Config, token_ids: &[u32]) -> Result<Vec<f32>> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Ok(Vec::new());
        }
        let d = cfg.d_model;
        let inner = cfg.num_heads * cfg.d_kv;
        let d_ff = cfg.d_ff;

        let ids_buf = gpu.buffer_from_slice(token_ids)?;
        let hidden = gpu.alloc_buffer(seq_len * d * 2)?;
        let norm_buf = gpu.alloc_buffer(seq_len * d * 2)?;
        let q_buf = gpu.alloc_buffer(seq_len * inner * 2)?;
        let k_buf = gpu.alloc_buffer(seq_len * inner * 2)?;
        let v_buf = gpu.alloc_buffer(seq_len * inner * 2)?;
        let attn_out = gpu.alloc_buffer(seq_len * inner * 2)?;
        let proj_out = gpu.alloc_buffer(seq_len * d * 2)?;
        let gate_buf = gpu.alloc_buffer(seq_len * d_ff * 2)?;
        let up_buf = gpu.alloc_buffer(seq_len * d_ff * 2)?;

        // Pre-upload relative position bias tables (block 0 shared unless a layer overrides it).
        let default_bias_buf =
            if let Some(w0) = self.blocks.first().and_then(|b| b.rel_bias_weight.as_ref()) {
                let tbl = build_t5_rel_pos_bias(
                    w0,
                    seq_len,
                    cfg.num_heads,
                    cfg.relative_attention_num_buckets,
                    cfg.relative_attention_max_distance,
                );
                gpu.buffer_from_slice(&tbl)?
            } else {
                gpu.alloc_zeroed_buffer(cfg.num_heads * seq_len * seq_len * 4)?
            };
        let mut layer_bias_bufs: Vec<Option<SharedBuffer>> = Vec::with_capacity(self.blocks.len());
        for (i, blk) in self.blocks.iter().enumerate() {
            if i > 0
                && let Some(ref w) = blk.rel_bias_weight
            {
                let tbl = build_t5_rel_pos_bias(
                    w,
                    seq_len,
                    cfg.num_heads,
                    cfg.relative_attention_num_buckets,
                    cfg.relative_attention_max_distance,
                );
                layer_bias_bufs.push(Some(gpu.buffer_from_slice(&tbl)?));
            } else {
                layer_bias_bufs.push(None);
            }
        }

        let batch = gpu.begin_batch()?;
        gpu.embed_lookup_bf16(
            &batch,
            BufferSlice::whole(&ids_buf),
            &self.embed,
            BufferSlice::whole(&hidden),
            seq_len,
            d,
            cfg.vocab_size,
        )?;

        for (i, blk) in self.blocks.iter().enumerate() {
            gpu.rmsnorm_bf16(
                &batch,
                BufferSlice::whole(&hidden),
                &blk.attn_norm,
                BufferSlice::whole(&norm_buf),
                seq_len,
                d,
                cfg.layer_norm_epsilon,
            )?;
            blk.q.forward(
                gpu,
                &batch,
                BufferSlice::whole(&norm_buf),
                BufferSlice::whole(&q_buf),
                seq_len,
            )?;
            blk.k.forward(
                gpu,
                &batch,
                BufferSlice::whole(&norm_buf),
                BufferSlice::whole(&k_buf),
                seq_len,
            )?;
            blk.v.forward(
                gpu,
                &batch,
                BufferSlice::whole(&norm_buf),
                BufferSlice::whole(&v_buf),
                seq_len,
            )?;
            let bias_ref = layer_bias_bufs
                .get(i)
                .and_then(Option::as_ref)
                .unwrap_or(&default_bias_buf);
            // Standard T5/ByT5 attention uses unscaled dot products (`scale = 1.0`) + rel bias.
            gpu.sdpa_bias_bf16(
                &batch,
                BufferSlice::whole(&q_buf),
                BufferSlice::whole(&k_buf),
                BufferSlice::whole(&v_buf),
                BufferSlice::whole(bias_ref),
                BufferSlice::whole(&attn_out),
                seq_len,
                seq_len,
                cfg.num_heads,
                cfg.d_kv,
                1.0,
            )?;
            blk.o.forward(
                gpu,
                &batch,
                BufferSlice::whole(&attn_out),
                BufferSlice::whole(&proj_out),
                seq_len,
            )?;
            gpu.add_bf16(
                &batch,
                BufferSlice::whole(&hidden),
                BufferSlice::whole(&proj_out),
                BufferSlice::whole(&hidden),
                seq_len * d,
            )?;

            gpu.rmsnorm_bf16(
                &batch,
                BufferSlice::whole(&hidden),
                &blk.ffn_norm,
                BufferSlice::whole(&norm_buf),
                seq_len,
                d,
                cfg.layer_norm_epsilon,
            )?;
            blk.wi_0.forward(
                gpu,
                &batch,
                BufferSlice::whole(&norm_buf),
                BufferSlice::whole(&gate_buf),
                seq_len,
            )?;
            blk.wi_1.forward(
                gpu,
                &batch,
                BufferSlice::whole(&norm_buf),
                BufferSlice::whole(&up_buf),
                seq_len,
            )?;
            gpu.geglu_bf16(
                &batch,
                BufferSlice::whole(&gate_buf),
                BufferSlice::whole(&up_buf),
                BufferSlice::whole(&gate_buf),
                seq_len * d_ff,
            )?;
            blk.wo.forward(
                gpu,
                &batch,
                BufferSlice::whole(&gate_buf),
                BufferSlice::whole(&proj_out),
                seq_len,
            )?;
            gpu.add_bf16(
                &batch,
                BufferSlice::whole(&hidden),
                BufferSlice::whole(&proj_out),
                BufferSlice::whole(&hidden),
                seq_len * d,
            )?;
        }

        gpu.rmsnorm_bf16(
            &batch,
            BufferSlice::whole(&hidden),
            &self.final_norm,
            BufferSlice::whole(&norm_buf),
            seq_len,
            d,
            cfg.layer_norm_epsilon,
        )?;
        batch.commit_and_wait()?;
        gpu.read_bf16_as_f32(&norm_buf, seq_len * d)
    }
}

/// Lazy GPU-backed `ByT5-small` glyph encoder: stays completely unloaded until a prompt quotes
/// text (`"..."` or `“...”`).
pub struct LazyByT5GlyphEncoder {
    gpu: Arc<MovieRollGpu>,
    model_dir: PathBuf,
    cfg: ByT5Config,
    max_len: usize,
    loaded: Mutex<Option<LoadedByT5>>,
}

impl std::fmt::Debug for LazyByT5GlyphEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyByT5GlyphEncoder")
            .field("model_dir", &self.model_dir)
            .field("d_model", &self.cfg.d_model)
            .field("loaded", &self.is_loaded())
            .finish_non_exhaustive()
    }
}

impl LazyByT5GlyphEncoder {
    /// Parses `config.json` (or falls back to standard `byt5-small` defaults) without loading
    /// weights onto GPU yet.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] if `config.json` exists but is malformed.
    pub fn new(gpu: Arc<MovieRollGpu>, model_dir: &Path, max_len: usize) -> Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let cfg = if cfg_path.is_file() {
            ByT5Config::from_file(&cfg_path)?
        } else {
            ByT5Config::default()
        };
        cfg.validate()?;
        Ok(Self {
            gpu,
            model_dir: model_dir.to_path_buf(),
            cfg,
            max_len: max_len.max(1),
            loaded: Mutex::new(None),
        })
    }

    /// Returns `true` if ByT5 weights have been lazily loaded onto GPU.
    #[must_use]
    pub fn is_loaded(&self) -> bool {
        self.loaded.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    /// Releases GPU-resident ByT5 weights.
    pub fn evict(&self) {
        use tensa_core::Backend as _;
        self.gpu.shared_backend().with_autoreleasepool(|| {
            if let Ok(mut guard) = self.loaded.lock() {
                *guard = None;
            }
        });
    }

    /// Encodes quoted glyph substrings in `prompt`. Returns `(Vec::new(), 0, Vec::new())` with
    /// zero GPU work or disk I/O when `prompt` contains no quotes.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] if lazy loading or GPU inference fails.
    pub fn encode_prompt_glyphs(&self, prompt: &str) -> Result<(Vec<f32>, usize, Vec<String>)> {
        let quotes = extract_glyph_texts(prompt);
        if quotes.is_empty() {
            return Ok((Vec::new(), 0, Vec::new()));
        }
        let joined = quotes.join(" ");
        let ids = encode_byt5_bytes(&joined, self.max_len);
        let mut guard = self
            .loaded
            .lock()
            .map_err(|_| MovieRollError::Invariant("LazyByT5GlyphEncoder poisoned".to_owned()))?;
        if guard.is_none() {
            *guard = Some(LoadedByT5::load(&self.gpu, &self.model_dir, &self.cfg)?);
        }
        let model = guard
            .as_ref()
            .ok_or_else(|| MovieRollError::Invariant("ByT5 model missing".to_owned()))?;
        let states = model.forward(&self.gpu, &self.cfg, &ids)?;
        Ok((states, ids.len(), quotes))
    }
}
