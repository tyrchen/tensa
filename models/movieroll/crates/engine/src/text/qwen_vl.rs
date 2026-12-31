//! Production `Qwen2.5-VL-7B-Instruct` language-model text encoder running on [`MovieRollGpu`]
//! (`clade:DES-578` §5).
//!
//! Supports both sharded (`model.safetensors.index.json`) and single-file checkpoints via
//! `tensa_core::SafetensorsRepo`, auto-detects `model.language_model.*` vs `model.*` prefixes,
//! applies `VIDEO_SYSTEM_PROMPT` chat-template `crop_start` slicing, and supports on-demand
//! VRAM eviction (`evict()`) for low-VRAM staged execution.
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use serde::Deserialize;
use tensa_core::SafetensorsRepo;
use tokenizers::Tokenizer;

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{BufferSlice, GpuLinear, MovieRollGpu, SharedBuffer},
    text::render_video_prompt_template,
};

/// Default hidden-state skip count matching upstream MovieRoll / HunyuanVideo-1.5 (`skip = 2` ->
/// `hidden_states[-3]`, or final normed state when `skip == 0`).
pub const DEFAULT_QWEN_HIDDEN_STATE_SKIP: usize = 2;

/// Subset of HuggingFace `Qwen2.5-VL` `config.json` needed by the text backbone.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen25VlConfig {
    /// Hidden width (`3584` for `Qwen2.5-VL-7B-Instruct`).
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate size (`18944` for 7B).
    pub intermediate_size: usize,
    /// Transformer layer depth (`28` for 7B).
    pub num_hidden_layers: usize,
    /// Query attention head count (`28` for 7B).
    pub num_attention_heads: usize,
    /// Key/value attention head count (`4` for 7B).
    pub num_key_value_heads: usize,
    /// Vocabulary size (`152064` for 7B).
    pub vocab_size: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency (`1_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

const fn default_rms_norm_eps() -> f32 {
    1e-6
}

const fn default_rope_theta() -> f32 {
    1_000_000.0
}

impl Qwen25VlConfig {
    /// Loads `config.json`, unwrapping `text_config` when present (multimodal Qwen2.5-VL JSON).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on I/O, JSON parse, or invalid dimension error.
    #[allow(clippy::disallowed_methods)]
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|source| MovieRollError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut val: serde_json::Value = serde_json::from_str(&raw)?;
        let cfg_val = if let Some(text_obj) = val.get("text_config").and_then(|v| v.as_object()) {
            let mut merged = val.as_object().cloned().unwrap_or_default();
            merged.remove("text_config");
            for (k, v) in text_obj {
                merged.insert(k.clone(), v.clone());
            }
            serde_json::Value::Object(merged)
        } else {
            val.take()
        };
        let cfg: Self = serde_json::from_value(cfg_val)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates head divisibility and non-zero architecture parameters.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] on inconsistent geometry.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.vocab_size == 0
        {
            return Err(MovieRollError::InvalidConfig(
                "Qwen25VlConfig dimensions must all be positive".to_owned(),
            ));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(MovieRollError::InvalidConfig(format!(
                "hidden_size ({}) not divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "num_attention_heads ({}) not divisible by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.head_dim() == 0 || self.head_dim() > 128 {
            return Err(MovieRollError::InvalidConfig(format!(
                "Qwen25VlConfig head_dim ({}) must be in 1..=128",
                self.head_dim()
            )));
        }
        Ok(())
    }

    /// Per-head attention width (`hidden_size / num_attention_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

#[derive(Debug)]
struct Qwen2Layer {
    input_layernorm: SharedBuffer,
    q_proj: GpuLinear,
    k_proj: GpuLinear,
    v_proj: GpuLinear,
    o_proj: GpuLinear,
    post_attention_layernorm: SharedBuffer,
    gate_proj: GpuLinear,
    up_proj: GpuLinear,
    down_proj: GpuLinear,
}

#[derive(Debug)]
struct LoadedQwen25Vl {
    embed_tokens: SharedBuffer,
    layers: Vec<Qwen2Layer>,
    final_norm: SharedBuffer,
}

impl LoadedQwen25Vl {
    fn load(gpu: &MovieRollGpu, model_dir: &Path, cfg: &Qwen25VlConfig) -> Result<Self> {
        let repo = SafetensorsRepo::open(model_dir)?;
        let prefix = if repo.contains("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else if repo.contains("model.embed_tokens.weight") {
            "model."
        } else if repo.contains("language_model.model.embed_tokens.weight") {
            "language_model.model."
        } else {
            return Err(MovieRollError::Weight(format!(
                "could not locate Qwen2.5-VL `embed_tokens.weight` in {}",
                model_dir.display()
            )));
        };

        let embed_tokens = gpu.load_bf16_tensor(&repo, &format!("{prefix}embed_tokens.weight"))?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim();

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}layers.{i}");
            layers.push(Qwen2Layer {
                input_layernorm: gpu
                    .load_bf16_tensor(&repo, &format!("{lp}.input_layernorm.weight"))?,
                q_proj: gpu.load_gpu_linear_from_repo(
                    &repo,
                    &format!("{lp}.self_attn.q_proj"),
                    h,
                    h,
                    false,
                )?,
                k_proj: gpu.load_gpu_linear_from_repo(
                    &repo,
                    &format!("{lp}.self_attn.k_proj"),
                    kv_dim,
                    h,
                    false,
                )?,
                v_proj: gpu.load_gpu_linear_from_repo(
                    &repo,
                    &format!("{lp}.self_attn.v_proj"),
                    kv_dim,
                    h,
                    false,
                )?,
                o_proj: gpu.load_gpu_linear_from_repo(
                    &repo,
                    &format!("{lp}.self_attn.o_proj"),
                    h,
                    h,
                    false,
                )?,
                post_attention_layernorm: gpu
                    .load_bf16_tensor(&repo, &format!("{lp}.post_attention_layernorm.weight"))?,
                gate_proj: gpu.load_gpu_linear_from_repo(
                    &repo,
                    &format!("{lp}.mlp.gate_proj"),
                    inter,
                    h,
                    false,
                )?,
                up_proj: gpu.load_gpu_linear_from_repo(
                    &repo,
                    &format!("{lp}.mlp.up_proj"),
                    inter,
                    h,
                    false,
                )?,
                down_proj: gpu.load_gpu_linear_from_repo(
                    &repo,
                    &format!("{lp}.mlp.down_proj"),
                    h,
                    inter,
                    false,
                )?,
            });
        }
        let final_norm = gpu.load_bf16_tensor(&repo, &format!("{prefix}norm.weight"))?;
        Ok(Self {
            embed_tokens,
            layers,
            final_norm,
        })
    }

    fn forward_hidden(
        &self,
        gpu: &MovieRollGpu,
        cfg: &Qwen25VlConfig,
        token_ids: &[u32],
        skip_layer: usize,
    ) -> Result<Vec<f32>> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Ok(Vec::new());
        }
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim();
        let kv_dim = kv_heads * head_dim;

        let ids_buf = gpu.buffer_from_slice(token_ids)?;
        let hidden = gpu.alloc_buffer(seq_len * h * 2)?;
        let norm_buf = gpu.alloc_buffer(seq_len * h * 2)?;
        let q_buf = gpu.alloc_buffer(seq_len * h * 2)?;
        let k_buf = gpu.alloc_buffer(seq_len * kv_dim * 2)?;
        let v_buf = gpu.alloc_buffer(seq_len * kv_dim * 2)?;
        let attn_out = gpu.alloc_buffer(seq_len * h * 2)?;
        let proj_out = gpu.alloc_buffer(seq_len * h * 2)?;
        let gate_buf = gpu.alloc_buffer(seq_len * inter * 2)?;
        let up_buf = gpu.alloc_buffer(seq_len * inter * 2)?;

        let effective_skip = skip_layer.min(self.layers.len().saturating_sub(1));
        let stop_layer = self.layers.len() - effective_skip;

        let batch = gpu.begin_batch()?;
        gpu.embed_lookup_bf16(
            &batch,
            BufferSlice::whole(&ids_buf),
            &self.embed_tokens,
            BufferSlice::whole(&hidden),
            seq_len,
            h,
            cfg.vocab_size,
        )?;

        let total_h = seq_len * h;
        let total_inter = seq_len * inter;
        for layer in self.layers.iter().take(stop_layer) {
            gpu.rmsnorm_bf16(
                &batch,
                BufferSlice::whole(&hidden),
                &layer.input_layernorm,
                BufferSlice::whole(&norm_buf),
                seq_len,
                h,
                cfg.rms_norm_eps,
            )?;
            layer.q_proj.forward(
                gpu,
                &batch,
                BufferSlice::whole(&norm_buf),
                BufferSlice::whole(&q_buf),
                seq_len,
            )?;
            layer.k_proj.forward(
                gpu,
                &batch,
                BufferSlice::whole(&norm_buf),
                BufferSlice::whole(&k_buf),
                seq_len,
            )?;
            layer.v_proj.forward(
                gpu,
                &batch,
                BufferSlice::whole(&norm_buf),
                BufferSlice::whole(&v_buf),
                seq_len,
            )?;
            gpu.rope_1d_qwen_bf16(
                &batch,
                BufferSlice::whole(&q_buf),
                seq_len,
                q_heads,
                head_dim,
                cfg.rope_theta,
            )?;
            gpu.rope_1d_qwen_bf16(
                &batch,
                BufferSlice::whole(&k_buf),
                seq_len,
                kv_heads,
                head_dim,
                cfg.rope_theta,
            )?;
            gpu.causal_gqa_bf16(
                &batch,
                BufferSlice::whole(&q_buf),
                BufferSlice::whole(&k_buf),
                BufferSlice::whole(&v_buf),
                BufferSlice::whole(&attn_out),
                seq_len,
                q_heads,
                kv_heads,
                head_dim,
            )?;
            layer.o_proj.forward(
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
                total_h,
            )?;

            gpu.rmsnorm_bf16(
                &batch,
                BufferSlice::whole(&hidden),
                &layer.post_attention_layernorm,
                BufferSlice::whole(&norm_buf),
                seq_len,
                h,
                cfg.rms_norm_eps,
            )?;
            layer.gate_proj.forward(
                gpu,
                &batch,
                BufferSlice::whole(&norm_buf),
                BufferSlice::whole(&gate_buf),
                seq_len,
            )?;
            layer.up_proj.forward(
                gpu,
                &batch,
                BufferSlice::whole(&norm_buf),
                BufferSlice::whole(&up_buf),
                seq_len,
            )?;
            gpu.swiglu_bf16(
                &batch,
                BufferSlice::whole(&gate_buf),
                BufferSlice::whole(&up_buf),
                BufferSlice::whole(&gate_buf),
                total_inter,
            )?;
            layer.down_proj.forward(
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
                total_h,
            )?;
        }

        let out_buf = if effective_skip == 0 {
            gpu.rmsnorm_bf16(
                &batch,
                BufferSlice::whole(&hidden),
                &self.final_norm,
                BufferSlice::whole(&norm_buf),
                seq_len,
                h,
                cfg.rms_norm_eps,
            )?;
            &norm_buf
        } else {
            &hidden
        };
        batch.commit_and_wait()?;
        gpu.read_bf16_as_f32(out_buf, seq_len * h)
    }
}

/// GPU-backed `Qwen2.5-VL-7B` text encoder with on-demand reload and explicit VRAM eviction.
pub struct Qwen25VlTextEncoder {
    gpu: Arc<MovieRollGpu>,
    model_dir: PathBuf,
    cfg: Qwen25VlConfig,
    tokenizer: Tokenizer,
    hidden_state_skip_layer: usize,
    weights: RwLock<Option<LoadedQwen25Vl>>,
}

impl std::fmt::Debug for Qwen25VlTextEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen25VlTextEncoder")
            .field("model_dir", &self.model_dir)
            .field("hidden_size", &self.cfg.hidden_size)
            .field("layers", &self.cfg.num_hidden_layers)
            .field("loaded", &self.is_loaded())
            .finish_non_exhaustive()
    }
}

impl Qwen25VlTextEncoder {
    /// Opens `model_dir` (`config.json`, `tokenizer.json`, safetensors), optionally deferring
    /// weight upload until first encode when `eager_load == false`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] if `config.json`, `tokenizer.json`, or weights are invalid.
    pub fn open(
        gpu: Arc<MovieRollGpu>,
        model_dir: &Path,
        hidden_state_skip_layer: usize,
        eager_load: bool,
    ) -> Result<Self> {
        let cfg = Qwen25VlConfig::from_file(&model_dir.join("config.json"))?;
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            MovieRollError::Weight(format!(
                "failed to load Qwen2.5-VL tokenizer {}: {e}",
                tok_path.display()
            ))
        })?;
        let loaded = if eager_load {
            Some(LoadedQwen25Vl::load(&gpu, model_dir, &cfg)?)
        } else {
            None
        };
        Ok(Self {
            gpu,
            model_dir: model_dir.to_path_buf(),
            cfg,
            tokenizer,
            hidden_state_skip_layer,
            weights: RwLock::new(loaded),
        })
    }

    /// Output hidden dimension (`3584` for `Qwen2.5-VL-7B-Instruct`).
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    /// Returns `true` while weights are currently resident on GPU.
    #[must_use]
    pub fn is_loaded(&self) -> bool {
        self.weights.read().map(|g| g.is_some()).unwrap_or(false)
    }

    /// Releases GPU-resident Qwen2.5-VL weights to reclaim ~14 GB VRAM for DiT / VAE execution.
    pub fn evict(&self) {
        use tensa_core::Backend as _;
        self.gpu.shared_backend().with_autoreleasepool(|| {
            if let Ok(mut guard) = self.weights.write() {
                *guard = None;
            }
        });
    }

    /// Tokenizes `user_prompt` with the upstream video prompt template, runs GPU prefill, and
    /// crops away the system prompt prefix (`crop_start`), returning `(states, valid_len)`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on tokenization, reload, or GPU execution failure.
    pub fn encode(&self, user_prompt: &str, max_len: usize) -> Result<(Vec<f32>, usize)> {
        let (full, prefix) = render_video_prompt_template(user_prompt);
        let full_enc = self
            .tokenizer
            .encode(full, false)
            .map_err(|e| MovieRollError::Weight(format!("Qwen2.5-VL encode failed: {e}")))?;
        let prefix_enc = self
            .tokenizer
            .encode(prefix, false)
            .map_err(|e| MovieRollError::Weight(format!("Qwen2.5-VL prefix encode failed: {e}")))?;

        let mut ids: Vec<u32> = full_enc.get_ids().to_vec();
        let crop_start = prefix_enc.get_ids().len().min(ids.len().saturating_sub(1));
        let hard_cap = crop_start.saturating_add(max_len.max(1));
        if ids.len() > hard_cap {
            ids.truncate(hard_cap);
        }
        if ids.is_empty() {
            ids.push(0);
        }

        // Ensure weights are loaded on GPU (supports seamless reload after `evict()`).
        {
            let read_guard = self.weights.read().map_err(|_| {
                MovieRollError::Invariant("Qwen25VlTextEncoder RwLock poisoned".to_owned())
            })?;
            if read_guard.is_none() {
                drop(read_guard);
                let mut write_guard = self.weights.write().map_err(|_| {
                    MovieRollError::Invariant("Qwen25VlTextEncoder RwLock poisoned".to_owned())
                })?;
                if write_guard.is_none() {
                    *write_guard =
                        Some(LoadedQwen25Vl::load(&self.gpu, &self.model_dir, &self.cfg)?);
                }
            }
        }

        let guard = self.weights.read().map_err(|_| {
            MovieRollError::Invariant("Qwen25VlTextEncoder RwLock poisoned".to_owned())
        })?;
        let loaded = guard.as_ref().ok_or_else(|| {
            MovieRollError::Invariant("Qwen25VlTextEncoder missing loaded weights".to_owned())
        })?;
        let all_hidden =
            loaded.forward_hidden(&self.gpu, &self.cfg, &ids, self.hidden_state_skip_layer)?;
        let h = self.cfg.hidden_size;
        let total_tokens = ids.len();
        let valid_len = total_tokens.saturating_sub(crop_start).max(1);
        let start_elem = (total_tokens - valid_len) * h;
        let cropped = all_hidden
            .get(start_elem..(start_elem + valid_len * h))
            .ok_or_else(|| {
                MovieRollError::Invariant("Qwen2.5-VL crop slice out of bounds".to_owned())
            })?
            .to_vec();
        Ok((cropped, valid_len))
    }
}
