//! Lightweight zero-trainer inference engine for dense Causal LMs (`qwen2`, `qwen3`, `llama`,
//! `mistral`) with hot-swappable HuggingFace PEFT LoRA adapters, Context Cartridge soft-prefix
//! injection, and streaming token generation.
//!
//! Unlike [`crate::CausalLoraTrainer`] + [`crate::CausalSampler`], [`CausalLmInferenceEngine`]
//! allocates **zero** FP32 master weights, **zero** optimizer states, and **zero** backward
//! activation checkpoints — enabling direct deployment of trained PEFT LoRA adapters and Context
//! Cartridges on BF16, Q8, or Q4 base weights inside `tensa serve` and `tensa chat`.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path, sync::Arc};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors};
use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::SdpaFwdParams;

use crate::{
    config::CausalLmConfig,
    data::ChatMessage,
    error::{LmTrainError, Result},
    lora::{RopeCache, SplitMix64},
    model::{CausalLmModel, decode_bf16_bytes},
    sampler::{GeneratedRollout, SamplingParams, sample_from_logits_f64},
};

const MAX_ADAPTER_FILE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_CARTRIDGE_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// Metadata describing a hot-registered PEFT LoRA adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdapterInfo {
    /// Registered adapter identifier.
    pub name: String,
    /// LoRA rank `r`.
    pub rank: usize,
    /// LoRA alpha.
    pub alpha: f32,
    /// Number of loaded `(lora_A, lora_B)` projection matrices.
    pub num_projections: usize,
    /// GPU memory consumed by BF16 LoRA tensors in bytes.
    pub memory_bytes: usize,
}

/// Metadata describing a hot-registered Context Cartridge soft prefix.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CartridgeInfo {
    /// Registered cartridge identifier.
    pub name: String,
    /// Number of soft prefix embedding slots `K`.
    pub num_slots: usize,
    /// Model hidden dimension `D`.
    pub hidden_size: usize,
    /// GPU memory consumed by the `[K, D]` BF16 prefix in bytes.
    pub memory_bytes: usize,
}

struct ReadonlyLoraProj<B: Backend> {
    a: B::Buffer,
    b: B::Buffer,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
}

#[derive(Default)]
struct ReadonlyLayerLora<B: Backend> {
    q: Option<ReadonlyLoraProj<B>>,
    k: Option<ReadonlyLoraProj<B>>,
    v: Option<ReadonlyLoraProj<B>>,
    o: Option<ReadonlyLoraProj<B>>,
    gate: Option<ReadonlyLoraProj<B>>,
    up: Option<ReadonlyLoraProj<B>>,
    down: Option<ReadonlyLoraProj<B>>,
}

struct LoadedPeftAdapter<B: Backend> {
    info: AdapterInfo,
    scale: f32,
    max_rank: usize,
    layers: Vec<ReadonlyLayerLora<B>>,
}

struct LoadedCartridge<B: Backend> {
    info: CartridgeInfo,
    /// `[K, D]` BF16 soft-prefix embedding buffer resident on GPU.
    prefix_buf: B::Buffer,
}

/// Validates an adapter or cartridge registry name (`1..=64` ASCII `[a-zA-Z0-9._-]`).
///
/// # Errors
///
/// Returns [`LmTrainError::InvalidInput`] if the name violates length or charset constraints.
pub fn validate_registry_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 64 {
        return Err(LmTrainError::InvalidInput(format!(
            "name `{name}` must be 1..=64 bytes"
        )));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(LmTrainError::InvalidInput(format!(
            "name `{name}` must contain only [a-zA-Z0-9._-]"
        )));
    }
    Ok(())
}

/// Lightweight GPU inference engine for dense Causal LMs supporting hot-swappable PEFT LoRA
/// adapters (across BF16/Q8/Q4 bases) and Context Cartridge soft-prefix injection.
pub struct CausalLmInferenceEngine<B: Backend> {
    model: Arc<CausalLmModel<B>>,
    rope: RopeCache<B>,
    max_seq: usize,
    lora_mid_cap: usize,
    k_caches: Vec<B::Buffer>,
    v_caches: Vec<B::Buffer>,
    h_a: B::Buffer,
    h_b: B::Buffer,
    x_norm: B::Buffer,
    q_raw: B::Buffer,
    q_normed: B::Buffer,
    q_rot: B::Buffer,
    k_raw: B::Buffer,
    k_normed: B::Buffer,
    k_rot: B::Buffer,
    v_tmp: B::Buffer,
    attn_out: B::Buffer,
    lse_tmp: B::Buffer,
    o_out: B::Buffer,
    h_mid: B::Buffer,
    mlp_norm: B::Buffer,
    gate: B::Buffer,
    up: B::Buffer,
    mlp_act: B::Buffer,
    down_out: B::Buffer,
    lora_mid: B::Buffer,
    lora_delta: B::Buffer,
    last_hidden: B::Buffer,
    logits_host: B::Buffer,
    adapters: BTreeMap<String, LoadedPeftAdapter<B>>,
    cartridges: BTreeMap<String, LoadedCartridge<B>>,
}

impl<B: Backend> std::fmt::Debug for CausalLmInferenceEngine<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalLmInferenceEngine")
            .field("model_type", &self.model.config.model_type)
            .field("max_seq", &self.max_seq)
            .field("adapters", &self.adapters.keys().collect::<Vec<_>>())
            .field("cartridges", &self.cartridges.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CausalLmInferenceEngine<B> {
    /// Creates a new inference engine wrapping a loaded [`CausalLmModel`] with initial KV-cache
    /// capacity `initial_max_seq` (auto-grows transparently for longer prompts).
    ///
    /// # Errors
    ///
    /// Propagates GPU buffer allocation errors.
    pub fn new(model: Arc<CausalLmModel<B>>, initial_max_seq: usize) -> Result<Self> {
        let cap = initial_max_seq.max(64);
        let dev = model.dev.as_ref();
        let cfg = &model.config;
        let rope = RopeCache::build(dev, cfg, cap)?;
        let (k_caches, v_caches) = Self::alloc_kv_caches(dev, cfg, cap)?;
        let bufs = Self::alloc_scratch(dev, cfg, cap)?;
        let lora_mid_cap = cap * 64;
        let lora_mid = dev.alloc_buffer((lora_mid_cap * 2).max(256), Placement::Device)?;
        let max_proj_out = cfg.hidden_size.max(cfg.q_dim()).max(cfg.intermediate_size);
        let lora_delta = dev.alloc_buffer(cap * max_proj_out * 2, Placement::Device)?;
        Ok(Self {
            model,
            rope,
            max_seq: cap,
            lora_mid_cap,
            k_caches,
            v_caches,
            h_a: bufs.0,
            h_b: bufs.1,
            x_norm: bufs.2,
            q_raw: bufs.3,
            q_normed: bufs.4,
            q_rot: bufs.5,
            k_raw: bufs.6,
            k_normed: bufs.7,
            k_rot: bufs.8,
            v_tmp: bufs.9,
            attn_out: bufs.10,
            lse_tmp: bufs.11,
            o_out: bufs.12,
            h_mid: bufs.13,
            mlp_norm: bufs.14,
            gate: bufs.15,
            up: bufs.16,
            mlp_act: bufs.17,
            down_out: bufs.18,
            lora_mid,
            lora_delta,
            last_hidden: bufs.19,
            logits_host: bufs.20,
            adapters: BTreeMap::new(),
            cartridges: BTreeMap::new(),
        })
    }

    /// Reference to the underlying [`CausalLmModel`].
    #[must_use]
    pub fn model(&self) -> &Arc<CausalLmModel<B>> {
        &self.model
    }

    /// Lists all registered PEFT LoRA adapters.
    #[must_use]
    pub fn list_adapters(&self) -> Vec<AdapterInfo> {
        self.adapters.values().map(|a| a.info.clone()).collect()
    }

    /// Lists all registered Context Cartridges.
    #[must_use]
    pub fn list_cartridges(&self) -> Vec<CartridgeInfo> {
        self.cartridges.values().map(|c| c.info.clone()).collect()
    }

    /// Hot-registers a standard HuggingFace PEFT LoRA adapter directory under `name` (validating
    /// `adapter_config.json` and optional `manifest.json` BLAKE3 checksum).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid name, missing files, checksum mismatch, or shape error.
    #[allow(clippy::disallowed_methods, clippy::too_many_lines)]
    pub fn register_adapter(&mut self, name: &str, adapter_dir: &Path) -> Result<AdapterInfo> {
        validate_registry_name(name)?;
        let cfg_text = std::fs::read_to_string(adapter_dir.join("adapter_config.json"))?;
        let cfg_val: serde_json::Value = serde_json::from_str(&cfg_text)?;
        let rank_u64 = cfg_val
            .get("r")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                LmTrainError::Config("adapter_config.json missing positive integer `r`".to_owned())
            })?;
        let rank = usize::try_from(rank_u64)
            .map_err(|_| LmTrainError::Config(format!("adapter rank overflow: {rank_u64}")))?;
        if rank == 0 || rank > 4096 {
            return Err(LmTrainError::Config(format!(
                "adapter_config.json `r` must be in 1..=4096, got {rank}"
            )));
        }
        #[allow(clippy::cast_possible_truncation)]
        let alpha = cfg_val
            .get("lora_alpha")
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| {
                LmTrainError::Config("adapter_config.json missing numeric `lora_alpha`".to_owned())
            })?;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "adapter_config.json `lora_alpha` must be finite and > 0, got {alpha}"
            )));
        }
        #[allow(clippy::cast_precision_loss)]
        let scale = alpha / (rank as f32);

        let st_path = adapter_dir.join("adapter_model.safetensors");
        let st_meta = std::fs::metadata(&st_path)?;
        if !st_meta.is_file() || st_meta.len() > MAX_ADAPTER_FILE_BYTES {
            return Err(LmTrainError::Weight {
                name: "adapter_model.safetensors".to_owned(),
                reason: "adapter file missing or exceeds 2 GiB safety limit".to_owned(),
            });
        }
        let st_bytes = std::fs::read(&st_path)?;
        let manifest_path = adapter_dir.join("manifest.json");
        if manifest_path.is_file() {
            let m_text = std::fs::read_to_string(&manifest_path)?;
            let m_val: serde_json::Value = serde_json::from_str(&m_text)?;
            if let Some(expected) = m_val.get("adapter_blake3").and_then(|v| v.as_str()) {
                let actual = blake3::hash(&st_bytes).to_hex().to_string();
                if actual != expected {
                    return Err(LmTrainError::Weight {
                        name: "adapter_model.safetensors".to_owned(),
                        reason: format!(
                            "BLAKE3 checksum mismatch: expected {expected}, got {actual}"
                        ),
                    });
                }
            }
        }
        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| LmTrainError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;

        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut num_projections = 0_usize;
        let mut memory_bytes = 0_usize;

        let load_proj = |layer: usize,
                         sub: &str,
                         out_dim: usize,
                         in_dim: usize,
                         num_proj: &mut usize,
                         mem: &mut usize|
         -> Result<Option<ReadonlyLoraProj<B>>> {
            let prefixes = [
                format!("base_model.model.model.layers.{layer}.{sub}"),
                format!("model.layers.{layer}.{sub}"),
                format!("layers.{layer}.{sub}"),
            ];
            for p in prefixes {
                let a_name = format!("{p}.lora_A.weight");
                let b_name = format!("{p}.lora_B.weight");
                if st.tensor(&a_name).is_ok() && st.tensor(&b_name).is_ok() {
                    let a_bytes = decode_bf16_bytes(&st, &a_name, &[rank, in_dim])?;
                    let b_bytes = decode_bf16_bytes(&st, &b_name, &[out_dim, rank])?;
                    let a = dev.device_buffer_from_slice(&a_bytes)?;
                    let b = dev.device_buffer_from_slice(&b_bytes)?;
                    *num_proj += 1;
                    *mem += a_bytes.len() + b_bytes.len();
                    return Ok(Some(ReadonlyLoraProj {
                        a,
                        b,
                        rank,
                        in_dim,
                        out_dim,
                    }));
                }
            }
            Ok(None)
        };

        for l in 0..cfg.num_hidden_layers {
            layers.push(ReadonlyLayerLora {
                q: load_proj(
                    l,
                    "self_attn.q_proj",
                    q_dim,
                    d,
                    &mut num_projections,
                    &mut memory_bytes,
                )?,
                k: load_proj(
                    l,
                    "self_attn.k_proj",
                    kv_dim,
                    d,
                    &mut num_projections,
                    &mut memory_bytes,
                )?,
                v: load_proj(
                    l,
                    "self_attn.v_proj",
                    kv_dim,
                    d,
                    &mut num_projections,
                    &mut memory_bytes,
                )?,
                o: load_proj(
                    l,
                    "self_attn.o_proj",
                    d,
                    q_dim,
                    &mut num_projections,
                    &mut memory_bytes,
                )?,
                gate: load_proj(
                    l,
                    "mlp.gate_proj",
                    inter,
                    d,
                    &mut num_projections,
                    &mut memory_bytes,
                )?,
                up: load_proj(
                    l,
                    "mlp.up_proj",
                    inter,
                    d,
                    &mut num_projections,
                    &mut memory_bytes,
                )?,
                down: load_proj(
                    l,
                    "mlp.down_proj",
                    d,
                    inter,
                    &mut num_projections,
                    &mut memory_bytes,
                )?,
            });
        }

        if num_projections == 0 {
            return Err(LmTrainError::Weight {
                name: "adapter_model.safetensors".to_owned(),
                reason: "adapter did not match any layer projection in this model".to_owned(),
            });
        }

        let info = AdapterInfo {
            name: name.to_owned(),
            rank,
            alpha,
            num_projections,
            memory_bytes,
        };
        self.adapters.insert(
            name.to_owned(),
            LoadedPeftAdapter {
                info: info.clone(),
                scale,
                max_rank: rank,
                layers,
            },
        );
        Ok(info)
    }

    /// Unregisters a previously loaded PEFT LoRA adapter, immediately freeing its GPU buffers.
    pub fn remove_adapter(&mut self, name: &str) -> bool {
        self.adapters.remove(name).is_some()
    }

    /// Hot-registers a trained Context Cartridge (`cartridge_config.json` +
    /// `cartridge.safetensors`) under `name`, validating its BLAKE3 checksum and hidden width.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid name, missing files, checksum mismatch, or shape error.
    #[allow(clippy::disallowed_methods)]
    pub fn register_cartridge(
        &mut self,
        name: &str,
        cartridge_dir: &Path,
    ) -> Result<CartridgeInfo> {
        validate_registry_name(name)?;
        let cfg_text = std::fs::read_to_string(cartridge_dir.join("cartridge_config.json"))?;
        let meta: serde_json::Value = serde_json::from_str(&cfg_text)?;
        let st_path = cartridge_dir.join("cartridge.safetensors");
        let st_meta = std::fs::metadata(&st_path)?;
        if !st_meta.is_file() || st_meta.len() > MAX_CARTRIDGE_FILE_BYTES {
            return Err(LmTrainError::Weight {
                name: "cartridge.safetensors".to_owned(),
                reason: "cartridge file missing or exceeds 256 MiB safety limit".to_owned(),
            });
        }
        let st_bytes = std::fs::read(&st_path)?;
        if let Some(expected) = meta.get("weightsBlake3").and_then(|v| v.as_str()) {
            let actual = blake3::hash(&st_bytes).to_hex().to_string();
            if actual != expected {
                return Err(LmTrainError::Weight {
                    name: "cartridge.safetensors".to_owned(),
                    reason: format!("BLAKE3 checksum mismatch: expected {expected}, got {actual}"),
                });
            }
        }
        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| LmTrainError::Weight {
            name: "cartridge.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let t = st
            .tensor("prefix_embeddings")
            .map_err(|e| LmTrainError::Weight {
                name: "prefix_embeddings".to_owned(),
                reason: e.to_string(),
            })?;
        let d = self.model.config.hidden_size;
        if t.dtype() != StDtype::BF16 || t.shape().len() != 2 || t.shape()[1] != d {
            return Err(LmTrainError::Weight {
                name: "prefix_embeddings".to_owned(),
                reason: format!(
                    "expected BF16 [K, {d}] cartridge tensor, got {:?} {:?}",
                    t.dtype(),
                    t.shape()
                ),
            });
        }
        let num_slots = t.shape()[0];
        if num_slots == 0 || num_slots > 4096 {
            return Err(LmTrainError::Weight {
                name: "prefix_embeddings".to_owned(),
                reason: format!("cartridge num_slots must be in 1..=4096, got {num_slots}"),
            });
        }
        let prefix_buf = self.model.dev.device_buffer_from_slice(t.data())?;
        let info = CartridgeInfo {
            name: name.to_owned(),
            num_slots,
            hidden_size: d,
            memory_bytes: t.data().len(),
        };
        self.cartridges.insert(
            name.to_owned(),
            LoadedCartridge {
                info: info.clone(),
                prefix_buf,
            },
        );
        Ok(info)
    }

    /// Unregisters a previously loaded Context Cartridge.
    pub fn remove_cartridge(&mut self, name: &str) -> bool {
        self.cartridges.remove(name).is_some()
    }

    /// Encodes a chat conversation into prompt token IDs using the checkpoint's native Jinja
    /// `chat_template` (or ChatML fallback when no template is shipped).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on empty message lists, template errors, or tokenizer failure.
    pub fn encode_chat_prompt(&self, messages: &[ChatMessage]) -> Result<Vec<u32>> {
        self.model
            .chat_template()
            .encode_generation_prompt(self.model.tokenizer(), messages)
    }

    /// Generates a completion autoregressively with optional named PEFT LoRA adapter and optional
    /// named Context Cartridge soft prefix, invoking `on_token(token_id, delta_text)` after every
    /// decoded token (return `false` to cancel generation early).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on unknown adapter/cartridge names, empty prompts, or GPU errors.
    pub fn generate_stream<F>(
        &mut self,
        prompt_ids: &[u32],
        params: &SamplingParams,
        adapter_name: Option<&str>,
        cartridge_name: Option<&str>,
        seed: u64,
        mut on_token: F,
    ) -> Result<GeneratedRollout>
    where
        F: FnMut(u32, &str) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "prompt_ids must not be empty".to_owned(),
            ));
        }
        if params.max_new_tokens == 0 {
            return Err(LmTrainError::InvalidInput(
                "max_new_tokens must be >= 1".to_owned(),
            ));
        }
        if let Some(a) = adapter_name
            && !self.adapters.contains_key(a)
        {
            return Err(LmTrainError::InvalidInput(format!(
                "unknown PEFT adapter `{a}`"
            )));
        }
        let cartridge_slots = if let Some(c) = cartridge_name {
            let entry = self
                .cartridges
                .get(c)
                .ok_or_else(|| LmTrainError::InvalidInput(format!("unknown cartridge `{c}`")))?;
            entry.info.num_slots
        } else {
            0
        };

        let prefill_len = cartridge_slots + prompt_ids.len();
        let total_cap = prefill_len + params.max_new_tokens;
        let max_rank = adapter_name
            .and_then(|a| self.adapters.get(a))
            .map_or(0, |a| a.max_rank);

        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        self.rope.ensure_capacity(dev, cfg, total_cap)?;
        self.ensure_capacity(total_cap, prefill_len * max_rank)?;

        let mut rng = SplitMix64::new(seed);
        let mut logits = self.run_step(prompt_ids, 0, adapter_name, cartridge_name)?;

        let mut completion_ids = Vec::with_capacity(params.max_new_tokens);
        let mut sampling_logprobs = Vec::with_capacity(params.max_new_tokens);
        let mut entropies = Vec::with_capacity(params.max_new_tokens);
        let mut finished_eos = false;
        let mut decoded_prev = String::new();

        for (cur_pos, step_idx) in (prefill_len..).zip(0..params.max_new_tokens) {
            let tok = sample_from_logits_f64(&logits, params, &mut rng)?;
            completion_ids.push(tok.token_id);
            sampling_logprobs.push(tok.logprob);
            entropies.push(tok.entropy);

            if params.stop_token_ids.contains(&tok.token_id) {
                finished_eos = true;
                break;
            }

            // Incrementally decode UTF-8 text cleanly without splitting multi-byte sequences.
            let decoded_now = self
                .model
                .tokenizer()
                .decode(&completion_ids, true)
                .unwrap_or_default();
            let delta = decoded_now
                .strip_prefix(&decoded_prev)
                .unwrap_or(&decoded_now);
            let keep_going = on_token(tok.token_id, delta);
            decoded_prev = decoded_now;
            if !keep_going {
                break;
            }
            if step_idx + 1 == params.max_new_tokens {
                break;
            }
            logits = self.run_step(&[tok.token_id], cur_pos, adapter_name, None)?;
        }

        Ok(GeneratedRollout {
            prompt_ids: prompt_ids.to_vec(),
            completion_ids,
            sampling_logprobs,
            entropies,
            finished_eos,
        })
    }

    fn ensure_capacity(&mut self, needed_seq: usize, needed_lora_mid: usize) -> Result<()> {
        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        if needed_seq > self.max_seq {
            let new_cap = needed_seq.next_power_of_two().max(self.max_seq * 2);
            let (kc, vc) = Self::alloc_kv_caches(dev, cfg, new_cap)?;
            let bufs = Self::alloc_scratch(dev, cfg, new_cap)?;
            let max_proj_out = cfg.hidden_size.max(cfg.q_dim()).max(cfg.intermediate_size);
            self.lora_delta = dev.alloc_buffer(new_cap * max_proj_out * 2, Placement::Device)?;
            self.k_caches = kc;
            self.v_caches = vc;
            self.h_a = bufs.0;
            self.h_b = bufs.1;
            self.x_norm = bufs.2;
            self.q_raw = bufs.3;
            self.q_normed = bufs.4;
            self.q_rot = bufs.5;
            self.k_raw = bufs.6;
            self.k_normed = bufs.7;
            self.k_rot = bufs.8;
            self.v_tmp = bufs.9;
            self.attn_out = bufs.10;
            self.lse_tmp = bufs.11;
            self.o_out = bufs.12;
            self.h_mid = bufs.13;
            self.mlp_norm = bufs.14;
            self.gate = bufs.15;
            self.up = bufs.16;
            self.mlp_act = bufs.17;
            self.down_out = bufs.18;
            self.last_hidden = bufs.19;
            self.logits_host = bufs.20;
            self.max_seq = new_cap;
        }
        if needed_lora_mid > self.lora_mid_cap {
            let new_cap = needed_lora_mid.next_power_of_two().max(64);
            self.lora_mid = dev.alloc_buffer(new_cap * 2, Placement::Device)?;
            self.lora_mid_cap = new_cap;
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn alloc_kv_caches(
        dev: &B,
        cfg: &CausalLmConfig,
        max_seq: usize,
    ) -> Result<(Vec<B::Buffer>, Vec<B::Buffer>)> {
        let bytes = max_seq * cfg.kv_dim() * 2;
        let mut kc = Vec::with_capacity(cfg.num_hidden_layers);
        let mut vc = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            kc.push(dev.alloc_buffer(bytes, Placement::Device)?);
            vc.push(dev.alloc_buffer(bytes, Placement::Device)?);
        }
        Ok((kc, vc))
    }

    #[allow(clippy::type_complexity)]
    fn alloc_scratch(
        dev: &B,
        cfg: &CausalLmConfig,
        max_seq: usize,
    ) -> Result<(
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
        B::Buffer,
    )> {
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let n_heads = cfg.num_attention_heads;
        Ok((
            dev.alloc_buffer(max_seq * d * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * d * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * d * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * q_dim * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * q_dim * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * q_dim * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * kv_dim * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * kv_dim * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * kv_dim * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * kv_dim * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * q_dim * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * n_heads * 4, Placement::Device)?,
            dev.alloc_buffer(max_seq * d * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * d * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * d * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * inter * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * inter * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * inter * 2, Placement::Device)?,
            dev.alloc_buffer(max_seq * d * 2, Placement::Device)?,
            dev.alloc_buffer(d * 2, Placement::Device)?,
            dev.alloc_buffer(cfg.vocab_size * 2, Placement::Host)?,
        ))
    }

    fn encode_lora_add(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        proj: &ReadonlyLoraProj<B>,
        y: B::View<'_>,
        s: usize,
        scale: f32,
    ) -> Result<()> {
        let ops = &self.model.ops;
        let is_cuda = self.model.is_cuda;
        let dummy = self.model.dummy_bias.view();
        ops.bf16_gemm_nt(
            batch,
            x,
            proj.a.view(),
            None,
            B::reborrow(dummy),
            self.lora_mid.view(),
            s,
            proj.rank,
            proj.in_dim,
            is_cuda,
        )?;
        batch.barrier()?;
        ops.bf16_gemm_nt(
            batch,
            self.lora_mid.view(),
            proj.b.view(),
            None,
            dummy,
            self.lora_delta.view(),
            s,
            proj.out_dim,
            proj.rank,
            is_cuda,
        )?;
        batch.barrier()?;
        ops.add_scaled_bf16(
            batch,
            B::reborrow(y),
            self.lora_delta.view(),
            y,
            scale,
            s * proj.out_dim,
        )?;
        batch.barrier()?;
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    fn run_step(
        &self,
        tokens: &[u32],
        pos_offset: usize,
        adapter_name: Option<&str>,
        cartridge_name: Option<&str>,
    ) -> Result<Vec<f32>> {
        let adapter = adapter_name.and_then(|n| self.adapters.get(n));
        let cartridge = cartridge_name.and_then(|n| self.cartridges.get(n));
        let k_slots = cartridge.map_or(0, |c| c.info.num_slots);
        let s_tok = tokens.len();
        let s = k_slots + s_tok;
        let kv_len = pos_offset + s;

        let dev = self.model.dev.as_ref();
        let ops = &self.model.ops;
        let cfg = &self.model.config;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let is_cuda = self.model.is_cuda;
        let dummy = self.model.dummy_bias.view();

        let ids_i32: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
        let pos_ids: Vec<u32> = (pos_offset..(pos_offset + s)).map(|p| p as u32).collect();
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;

        let mut batch = dev.begin_batch()?;

        if let Some(cart) = cartridge {
            // Copy soft prefix embeddings [0..K, D] into `h_a[0..K, D]`.
            ops.copy_rows_bf16(
                &mut batch,
                cart.prefix_buf.view(),
                self.h_a.view(),
                k_slots,
                d,
                0,
                0,
            )?;
            // Lookup token embeddings into `h_a[K..K+s_tok, D]`.
            let tok_dst = self.h_a.slice(k_slots * d * 2, s_tok * d * 2)?;
            ops.embed_lookup_bf16(
                &mut batch,
                ids_buf.view(),
                self.model.embed_tokens.view(),
                tok_dst,
                s_tok,
                d,
                cfg.vocab_size,
                1.0,
            )?;
        } else {
            ops.embed_lookup_bf16(
                &mut batch,
                ids_buf.view(),
                self.model.embed_tokens.view(),
                self.h_a.view(),
                s_tok,
                d,
                cfg.vocab_size,
                1.0,
            )?;
        }
        batch.barrier()?;

        let mut use_a_as_in = true;
        for (l, layer) in self.model.layers.iter().enumerate() {
            let layer_lora = adapter.and_then(|a| a.layers.get(l));
            let scale = adapter.map_or(0.0, |a| a.scale);

            let (h_in, h_out) = if use_a_as_in {
                (self.h_a.view(), self.h_b.view())
            } else {
                (self.h_b.view(), self.h_a.view())
            };

            ops.rmsnorm_bf16(
                &mut batch,
                B::reborrow(h_in),
                layer.input_layernorm.view(),
                self.x_norm.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;

            layer.q_proj.forward(
                ops,
                &mut batch,
                self.x_norm.view(),
                layer.q_bias.as_ref().map(DeviceBuffer::view),
                B::reborrow(dummy),
                self.q_raw.view(),
                s,
                q_dim,
                d,
                is_cuda,
            )?;
            layer.k_proj.forward(
                ops,
                &mut batch,
                self.x_norm.view(),
                layer.k_bias.as_ref().map(DeviceBuffer::view),
                B::reborrow(dummy),
                self.k_raw.view(),
                s,
                kv_dim,
                d,
                is_cuda,
            )?;
            layer.v_proj.forward(
                ops,
                &mut batch,
                self.x_norm.view(),
                layer.v_bias.as_ref().map(DeviceBuffer::view),
                B::reborrow(dummy),
                self.v_tmp.view(),
                s,
                kv_dim,
                d,
                is_cuda,
            )?;
            batch.barrier()?;

            if let Some(ll) = layer_lora {
                if let Some(ref lp) = ll.q {
                    self.encode_lora_add(
                        &mut batch,
                        self.x_norm.view(),
                        lp,
                        self.q_raw.view(),
                        s,
                        scale,
                    )?;
                }
                if let Some(ref lp) = ll.k {
                    self.encode_lora_add(
                        &mut batch,
                        self.x_norm.view(),
                        lp,
                        self.k_raw.view(),
                        s,
                        scale,
                    )?;
                }
                if let Some(ref lp) = ll.v {
                    self.encode_lora_add(
                        &mut batch,
                        self.x_norm.view(),
                        lp,
                        self.v_tmp.view(),
                        s,
                        scale,
                    )?;
                }
            }

            let q_for_rope = if let Some(ref qn) = layer.q_norm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    self.q_raw.view(),
                    qn.view(),
                    self.q_normed.view(),
                    s * cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )?;
                self.q_normed.view()
            } else {
                self.q_raw.view()
            };
            let k_for_rope = if let Some(ref kn) = layer.k_norm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    self.k_raw.view(),
                    kn.view(),
                    self.k_normed.view(),
                    s * cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )?;
                self.k_normed.view()
            } else {
                self.k_raw.view()
            };
            if layer.q_norm.is_some() || layer.k_norm.is_some() {
                batch.barrier()?;
            }

            ops.rope_fwd_bf16(
                &mut batch,
                q_for_rope,
                pos_buf.view(),
                self.rope.cos.view(),
                self.rope.sin.view(),
                self.q_rot.view(),
                s,
                cfg.num_attention_heads,
                cfg.head_dim,
            )?;
            ops.rope_fwd_bf16(
                &mut batch,
                k_for_rope,
                pos_buf.view(),
                self.rope.cos.view(),
                self.rope.sin.view(),
                self.k_rot.view(),
                s,
                cfg.num_key_value_heads,
                cfg.head_dim,
            )?;
            batch.barrier()?;

            ops.copy_rows_bf16(
                &mut batch,
                self.k_rot.view(),
                self.k_caches[l].view(),
                s,
                kv_dim,
                0,
                pos_offset,
            )?;
            ops.copy_rows_bf16(
                &mut batch,
                self.v_tmp.view(),
                self.v_caches[l].view(),
                s,
                kv_dim,
                0,
                pos_offset,
            )?;
            batch.barrier()?;

            let sdpa_p = SdpaFwdParams {
                q_len: s as u32,
                kv_len: kv_len as u32,
                n_heads: cfg.num_attention_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                q_pos_offset: pos_offset as u32,
                scale: cfg.attn_scale(),
                _pad: 0,
            };
            ops.sdpa_fwd_causal_bf16(
                &mut batch,
                self.q_rot.view(),
                self.k_caches[l].view(),
                self.v_caches[l].view(),
                self.attn_out.view(),
                self.lse_tmp.view(),
                &sdpa_p,
            )?;
            batch.barrier()?;

            layer.o_proj.forward(
                ops,
                &mut batch,
                self.attn_out.view(),
                None,
                B::reborrow(dummy),
                self.o_out.view(),
                s,
                d,
                q_dim,
                is_cuda,
            )?;
            batch.barrier()?;
            if let Some(ll) = layer_lora
                && let Some(ref lp) = ll.o
            {
                self.encode_lora_add(
                    &mut batch,
                    self.attn_out.view(),
                    lp,
                    self.o_out.view(),
                    s,
                    scale,
                )?;
            }
            let o_post = if let Some(ref post_attn) = layer.post_attention_subnorm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    self.o_out.view(),
                    post_attn.view(),
                    self.mlp_norm.view(),
                    s,
                    d,
                    cfg.rms_norm_eps,
                )?;
                batch.barrier()?;
                self.mlp_norm.view()
            } else {
                self.o_out.view()
            };
            ops.add_scaled_bf16(&mut batch, h_in, o_post, self.h_mid.view(), 1.0, s * d)?;
            batch.barrier()?;

            ops.rmsnorm_bf16(
                &mut batch,
                self.h_mid.view(),
                layer.post_attention_layernorm.view(),
                self.mlp_norm.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;

            layer.gate_proj.forward(
                ops,
                &mut batch,
                self.mlp_norm.view(),
                None,
                B::reborrow(dummy),
                self.gate.view(),
                s,
                inter,
                d,
                is_cuda,
            )?;
            layer.up_proj.forward(
                ops,
                &mut batch,
                self.mlp_norm.view(),
                None,
                B::reborrow(dummy),
                self.up.view(),
                s,
                inter,
                d,
                is_cuda,
            )?;
            batch.barrier()?;
            if let Some(ll) = layer_lora {
                if let Some(ref lp) = ll.gate {
                    self.encode_lora_add(
                        &mut batch,
                        self.mlp_norm.view(),
                        lp,
                        self.gate.view(),
                        s,
                        scale,
                    )?;
                }
                if let Some(ref lp) = ll.up {
                    self.encode_lora_add(
                        &mut batch,
                        self.mlp_norm.view(),
                        lp,
                        self.up.view(),
                        s,
                        scale,
                    )?;
                }
            }
            if cfg.use_geglu() {
                ops.geglu_bf16(
                    &mut batch,
                    self.gate.view(),
                    self.up.view(),
                    self.mlp_act.view(),
                    s * inter,
                )?;
            } else {
                ops.swiglu_bf16(
                    &mut batch,
                    self.gate.view(),
                    self.up.view(),
                    self.mlp_act.view(),
                    s * inter,
                )?;
            }
            batch.barrier()?;

            layer.down_proj.forward(
                ops,
                &mut batch,
                self.mlp_act.view(),
                None,
                B::reborrow(dummy),
                self.down_out.view(),
                s,
                d,
                inter,
                is_cuda,
            )?;
            batch.barrier()?;
            if let Some(ll) = layer_lora
                && let Some(ref lp) = ll.down
            {
                self.encode_lora_add(
                    &mut batch,
                    self.mlp_act.view(),
                    lp,
                    self.down_out.view(),
                    s,
                    scale,
                )?;
            }
            let down_post = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    self.down_out.view(),
                    post_ffn.view(),
                    self.x_norm.view(),
                    s,
                    d,
                    cfg.rms_norm_eps,
                )?;
                batch.barrier()?;
                self.x_norm.view()
            } else {
                self.down_out.view()
            };
            ops.add_scaled_bf16(&mut batch, self.h_mid.view(), down_post, h_out, 1.0, s * d)?;
            batch.barrier()?;
            use_a_as_in = !use_a_as_in;
        }

        let final_buf = if use_a_as_in { &self.h_a } else { &self.h_b };
        let last_row = final_buf.slice((s - 1) * d * 2, d * 2)?;
        ops.rmsnorm_bf16(
            &mut batch,
            last_row,
            self.model.final_norm.view(),
            self.last_hidden.view(),
            1,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.bf16_gemm_nt(
            &mut batch,
            self.last_hidden.view(),
            self.model.lm_head_weight().view(),
            None,
            dummy,
            self.logits_host.view(),
            1,
            cfg.vocab_size,
            d,
            is_cuda,
        )?;
        batch.commit_and_wait()?;

        let bytes = &self.logits_host.as_bytes()?[..cfg.vocab_size * 2];
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_validate_adapter_and_cartridge_names() {
        assert!(validate_registry_name("sft-v1.0_test").is_ok());
        assert!(validate_registry_name("").is_err());
        assert!(validate_registry_name("../escape").is_err());
        assert!(validate_registry_name("a/b").is_err());
        assert!(validate_registry_name(&"x".repeat(65)).is_err());
    }
}
