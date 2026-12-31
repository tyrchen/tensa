//! Native Metal 4 NAX / CUDA SM80+ Gemma 4 Strands Decider v2 inference engine (`clade:RFC-135`).
//!
//! Supports E2B, E4B, 12B, and 31B dense checkpoints (text + `vision_tower` images) with:
//! - Shared `tensa-ops` dense BF16 GEMM/GEMV (Metal 4 NAX multi-tile/Split-K & CUDA 146 TFLOPS TC)
//! - Load-time fused `qkv_proj` + fused `qkv_norm_rope_split` and fused `gate_up_proj` +
//!   `geglu_split`
//! - Full Per-Layer Embeddings (PLE) + KV-Sharing + Double-Wide MLP
//! - GQA-shared tiled `prefix_bidir` attention + tiled FlashAttention-2 Vision Tower SDPA
//! - Zero-copy multi-question shared-prefix KV caching + exact last-token slicing ahead of
//!   KV-shared layers
//! - Pre-cached GPU RoPE tables and monotonically-grown GPU scratch workspace (zero per-request
//!   large allocations in steady state)

mod batched;
mod cache;
mod forward;
mod layers;

use std::{
    path::Path,
    sync::{Arc, Mutex},
};

use cache::{RuntimeScratch, StateKvCache, TextScratch};
use half::bf16;
use tensa_core::{Backend, DeviceBuffer, QuantWeight, SafetensorsRepo};
pub use tensa_gemma4_backbone::{
    AttnProj, BaseQuantMode, Gemma4Layer as DeciderLayer, LayerPleWeights, LinearWeight, RopeCache,
};
use tensa_gemma4_backbone::{detect_text_prefix, load_bf16_buf, load_bf16_vec};
use tensa_model_kit::ModelWeightLoader;
use tokenizers::Tokenizer;

use crate::{
    codes::MAX_CODES,
    config::StrandsDeciderConfig,
    error::{Result, StrandsDeciderError},
    kernels::{Gemma4DeciderKernels, StrandsDeciderBackend},
    vision::VisionTower,
};

const INITIAL_ROPE_CACHE_POS: usize = 4096;
/// Default GPU VRAM budget for the cross-request state prefix KV cache (256 MiB).
const DEFAULT_STATE_KV_CACHE_BYTES: usize = 256 * 1024 * 1024;
/// Maximum number of cached state prefix KV entries kept in LRU order.
const DEFAULT_STATE_KV_CACHE_MAX_ENTRIES: usize = 32;

pub(crate) struct PleWeights<B: Backend> {
    pub(crate) embed_tokens_per_layer: B::Buffer,
    pub(crate) per_layer_model_projection: B::Buffer,
    pub(crate) per_layer_projection_norm: B::Buffer,
}

/// GPU-resident Gemma 4 Strands Decider v2 model (`E2B` / `E4B` / `12B` / `31B`, text + vision).
pub struct StrandsDeciderModel<B: Backend> {
    pub(crate) dev: Arc<B>,
    pub(crate) config: StrandsDeciderConfig,
    pub(crate) kernels: Gemma4DeciderKernels<B>,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) embed_tokens: B::Buffer,
    pub(crate) ple: Option<PleWeights<B>>,
    pub(crate) vision: Option<VisionTower<B>>,
    pub(crate) layers: Vec<DeciderLayer<B>>,
    pub(crate) final_norm: B::Buffer,
    pub(crate) readout_weight: Vec<bf16>,
    pub(crate) memory_bytes: usize,
    _residency: B::Residency,
    scratch: Mutex<RuntimeScratch<B>>,
}

impl<B: Backend> std::fmt::Debug for StrandsDeciderModel<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrandsDeciderModel")
            .field("layers", &self.layers.len())
            .field("hidden_size", &self.config.text.hidden_size)
            .field("has_vision", &self.vision.is_some())
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: StrandsDeciderBackend> StrandsDeciderModel<B> {
    /// Loads a Strands Decider v2 checkpoint directory onto `dev` in native BF16 precision.
    ///
    /// Automatically loads `vision_tower` + `embed_vision` when present, fuses `qkv_proj` and
    /// `gate_up_proj` weights on load, and skips unused `audio_tower.*` and redundant `k_proj` /
    /// `v_proj` / `k_norm` tensors on KV-shared layers (`l >= first_kv_shared_layer`).
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] if config, tokenizer, weights, or GPU kernels fail to load.
    pub fn load(dev: Arc<B>, model_dir: &Path) -> Result<Self> {
        Self::load_with_quant(dev, model_dir, BaseQuantMode::Bf16)
    }

    /// Loads a Strands Decider v2 checkpoint directory onto `dev` with configurable base linear
    /// quantization (`BaseQuantMode::Bf16`, `Q8`, or `Q4`, `clade:RES-233`, P1 QLoRA).
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] if config, tokenizer, weights, or GPU kernels fail to load.
    #[allow(clippy::disallowed_methods, clippy::too_many_lines)]
    pub fn load_with_quant(
        dev: Arc<B>,
        model_dir: &Path,
        quant_mode: BaseQuantMode,
    ) -> Result<Self> {
        let config = StrandsDeciderConfig::load_from_dir(model_dir)?;
        let kernels = Gemma4DeciderKernels::load(dev.as_ref())?;
        let loader = ModelWeightLoader::open(Arc::clone(&dev), model_dir)?;
        let repo = loader.repo();

        let mut tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| StrandsDeciderError::Tokenizer(e.to_string()))?;
        tokenizer.set_encode_special_tokens(true);

        let readout_repo = SafetensorsRepo::open_file(&model_dir.join("readout.safetensors"))?;
        let readout_weight = load_bf16_vec(&readout_repo, "weight")?;
        let expected_readout = MAX_CODES * config.text.hidden_size;
        if readout_weight.len() != expected_readout {
            return Err(StrandsDeciderError::Weight {
                name: "readout.safetensors:weight".to_owned(),
                reason: format!(
                    "expected {expected_readout} BF16 elements ([{MAX_CODES}, {}]), got {}",
                    config.text.hidden_size,
                    readout_weight.len()
                ),
            });
        }

        let pfx = detect_text_prefix(repo);
        let tc = &config.text;
        let d = tc.hidden_size;
        let ple_dim = tc.hidden_size_per_layer_input;
        let embed_tokens =
            loader.load_bf16(&format!("{pfx}.embed_tokens.weight"), &[tc.vocab_size, d])?;
        let ple: Option<PleWeights<B>> = if ple_dim > 0 {
            Some(PleWeights {
                embed_tokens_per_layer: loader.load_bf16(
                    &format!("{pfx}.embed_tokens_per_layer.weight"),
                    &[
                        tc.vocab_size_per_layer_input,
                        tc.num_hidden_layers * ple_dim,
                    ],
                )?,
                per_layer_model_projection: loader.load_bf16(
                    &format!("{pfx}.per_layer_model_projection.weight"),
                    &[tc.num_hidden_layers * ple_dim, d],
                )?,
                per_layer_projection_norm: loader.load_norm_bf16(
                    &format!("{pfx}.per_layer_projection_norm.weight"),
                    ple_dim,
                    false,
                )?,
            })
        } else {
            None
        };

        let vision = if let Some(vcfg) = &config.vision
            && (loader.contains("model.vision_tower.patch_embedder.input_proj.weight")
                || loader.contains("vision_tower.patch_embedder.input_proj.weight"))
        {
            Some(VisionTower::load(dev.as_ref(), repo, vcfg, d)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let lp = format!("{pfx}.layers.{l}");
            let attn_type = tc.layer_types[l];
            let (head_dim, kv_heads, k_eq_v) = tc.layer_attn_dims(l);
            let inter_dim = tc.layer_intermediate_size(l);
            let is_shared = tc.is_kv_shared_layer(l);
            let stores_shared_kv = tc.stores_shared_kv(l);

            let input_layernorm =
                loader.load_norm_bf16(&format!("{lp}.input_layernorm.weight"), d, false)?;
            let q_norm =
                loader.load_norm_bf16(&format!("{lp}.self_attn.q_norm.weight"), head_dim, false)?;

            let attn_proj = if is_shared {
                AttnProj::SharedQOnly {
                    q_proj: load_linear_weight(
                        dev.as_ref(),
                        repo,
                        &format!("{lp}.self_attn.q_proj.weight"),
                        quant_mode,
                    )?,
                }
            } else {
                let q_name = format!("{lp}.self_attn.q_proj.weight");
                let k_name = format!("{lp}.self_attn.k_proj.weight");
                let v_name = format!("{lp}.self_attn.v_proj.weight");
                let qkv_proj = if k_eq_v {
                    load_concat_linear_weight(dev.as_ref(), repo, &[&q_name, &k_name], quant_mode)?
                } else {
                    load_concat_linear_weight(
                        dev.as_ref(),
                        repo,
                        &[&q_name, &k_name, &v_name],
                        quant_mode,
                    )?
                };
                let k_norm = loader.load_norm_bf16(
                    &format!("{lp}.self_attn.k_norm.weight"),
                    head_dim,
                    false,
                )?;
                AttnProj::FusedQkv {
                    qkv_proj,
                    k_norm,
                    k_eq_v,
                }
            };

            let o_proj = load_linear_weight(
                dev.as_ref(),
                repo,
                &format!("{lp}.self_attn.o_proj.weight"),
                quant_mode,
            )?;
            let post_attention_layernorm = loader.load_norm_bf16(
                &format!("{lp}.post_attention_layernorm.weight"),
                d,
                false,
            )?;
            let pre_feedforward_layernorm = loader.load_norm_bf16(
                &format!("{lp}.pre_feedforward_layernorm.weight"),
                d,
                false,
            )?;
            let gate_up_proj = load_concat_linear_weight(
                dev.as_ref(),
                repo,
                &[
                    &format!("{lp}.mlp.gate_proj.weight"),
                    &format!("{lp}.mlp.up_proj.weight"),
                ],
                quant_mode,
            )?;
            let down_proj = load_linear_weight(
                dev.as_ref(),
                repo,
                &format!("{lp}.mlp.down_proj.weight"),
                quant_mode,
            )?;
            let post_feedforward_layernorm = loader.load_norm_bf16(
                &format!("{lp}.post_feedforward_layernorm.weight"),
                d,
                false,
            )?;

            let layer_ple = if ple_dim > 0 {
                Some(LayerPleWeights {
                    input_gate: load_linear_weight(
                        dev.as_ref(),
                        repo,
                        &format!("{lp}.per_layer_input_gate.weight"),
                        quant_mode,
                    )?,
                    projection: load_linear_weight(
                        dev.as_ref(),
                        repo,
                        &format!("{lp}.per_layer_projection.weight"),
                        quant_mode,
                    )?,
                    post_norm: loader.load_norm_bf16(
                        &format!("{lp}.post_per_layer_input_norm.weight"),
                        d,
                        false,
                    )?,
                })
            } else {
                None
            };

            let sname = format!("{lp}.layer_scalar");
            let layer_scalar = if loader.contains(&sname) {
                repo.load_f32_scalar(&sname)?
            } else {
                1.0
            };

            layers.push(DeciderLayer {
                attn_type,
                head_dim,
                kv_heads,
                inter_dim,
                stores_shared_kv,
                input_layernorm,
                attn_proj,
                q_norm,
                o_proj,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                gate_up_proj,
                down_proj,
                post_feedforward_layernorm,
                ple: layer_ple,
                layer_scalar,
            });
        }

        let final_norm = loader.load_norm_bf16(&format!("{pfx}.norm.weight"), d, false)?;

        let mut memory_bytes =
            embed_tokens.len_bytes() + final_norm.len_bytes() + readout_weight.len() * 2;
        if let Some(p) = &ple {
            memory_bytes += p.embed_tokens_per_layer.len_bytes()
                + p.per_layer_model_projection.len_bytes()
                + p.per_layer_projection_norm.len_bytes();
        }
        if let Some(v) = &vision {
            memory_bytes += v.memory_bytes();
        }
        for layer in &layers {
            memory_bytes += layer.memory_bytes();
        }

        let rope = RopeCache::build(dev.as_ref(), tc, INITIAL_ROPE_CACHE_POS)?;
        let text = TextScratch::allocate(dev.as_ref(), tc, vision.is_some(), 512, 32)?;

        // Wire & prefetch 100% of weights into GPU VRAM (CUDA `cuMemPrefetchAsync` / Metal
        // `MTLResidencySet`) so kernels stream at full VRAM bandwidth instead of PCIe faults!
        let mut weight_bufs: Vec<&B::Buffer> = Vec::with_capacity(512);
        weight_bufs.push(&embed_tokens);
        weight_bufs.push(&final_norm);
        weight_bufs.push(&rope.sl_cos);
        weight_bufs.push(&rope.sl_sin);
        weight_bufs.push(&rope.fl_cos);
        weight_bufs.push(&rope.fl_sin);
        if let Some(p) = &ple {
            weight_bufs.push(&p.embed_tokens_per_layer);
            weight_bufs.push(&p.per_layer_model_projection);
            weight_bufs.push(&p.per_layer_projection_norm);
        }
        if let Some(v) = &vision {
            v.collect_weight_buffers(&mut weight_bufs);
        }
        for layer in &layers {
            layer.collect_buffers(&mut weight_bufs);
        }
        let residency = dev.wire_buffers(&weight_bufs)?;
        let scratch = Mutex::new(RuntimeScratch {
            rope,
            text,
            vision: None,
            state_kv: StateKvCache::new(
                DEFAULT_STATE_KV_CACHE_BYTES,
                DEFAULT_STATE_KV_CACHE_MAX_ENTRIES,
            ),
        });

        let pad_tok = tc.pad_token_id;
        let model = Self {
            dev,
            config,
            kernels,
            tokenizer,
            embed_tokens,
            ple,
            vision,
            layers,
            final_norm,
            readout_weight,
            memory_bytes,
            _residency: residency,
            scratch,
        };
        // Touch every layer's GPU weight pages and warm Metal/CUDA pipeline caches during load so
        // the very first user request avoids a cold GPU page-fault spike.
        let _ = model.forward_single(&[pad_tok], &[], &[pad_tok], false);
        Ok(model)
    }

    /// Returns the underlying GPU backend device.
    #[must_use]
    pub const fn device(&self) -> &Arc<B> {
        &self.dev
    }

    /// Returns the loaded checkpoint configuration.
    #[must_use]
    pub const fn config(&self) -> &StrandsDeciderConfig {
        &self.config
    }

    /// Total GPU memory occupied by transformer linear projection weights across all layers.
    #[must_use]
    pub fn linear_memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(DeciderLayer::linear_memory_bytes)
            .sum()
    }

    /// Constructs a synthetic in-memory model for unit and golden-gradient tests.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_synthetic_parts(
        dev: Arc<B>,
        config: StrandsDeciderConfig,
        tokenizer: Tokenizer,
        embed_tokens: B::Buffer,
        ple: Option<PleWeights<B>>,
        layers: Vec<DeciderLayer<B>>,
        final_norm: B::Buffer,
        readout_weight: Vec<bf16>,
    ) -> Result<Self> {
        let kernels = Gemma4DeciderKernels::load(dev.as_ref())?;
        let tc = &config.text;
        let rope = RopeCache::build(dev.as_ref(), tc, 128)?;
        let text = TextScratch::allocate(dev.as_ref(), tc, false, 64, 4)?;
        let mut memory_bytes =
            embed_tokens.len_bytes() + final_norm.len_bytes() + readout_weight.len() * 2;
        for layer in &layers {
            memory_bytes += layer.memory_bytes();
        }
        let residency = dev.wire_buffers(&[])?;
        let scratch = Mutex::new(RuntimeScratch {
            rope,
            text,
            vision: None,
            state_kv: StateKvCache::new(0, 0),
        });
        Ok(Self {
            dev,
            config,
            kernels,
            tokenizer,
            embed_tokens,
            ple,
            vision: None,
            layers,
            final_norm,
            readout_weight,
            memory_bytes,
            _residency: residency,
            scratch,
        })
    }

    /// Returns the loaded tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Returns whether this loaded checkpoint supports image inputs (`vision_tower` resident).
    #[must_use]
    pub const fn supports_images(&self) -> bool {
        self.vision.is_some()
    }

    /// Resident GPU + readout memory footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Clears all entries from the cross-request state prefix KV cache, freeing their GPU buffers.
    pub fn clear_state_kv_cache(&self) {
        if let Ok(mut rt) = self.scratch.lock() {
            rt.state_kv.clear();
        }
    }

    /// Returns `(cached_entries, cached_bytes)` currently held in the cross-request state prefix
    /// KV cache.
    #[must_use]
    pub fn state_kv_cache_stats(&self) -> (usize, usize) {
        self.scratch.lock().map_or((0, 0), |rt| {
            (rt.state_kv.entries.len(), rt.state_kv.total_bytes)
        })
    }
}

fn read_bf16_matrix_bytes(repo: &SafetensorsRepo, name: &str) -> Result<(usize, usize, Vec<u8>)> {
    let meta = repo.meta(name).ok_or_else(|| StrandsDeciderError::Weight {
        name: name.to_owned(),
        reason: "tensor not found".to_owned(),
    })?;
    if meta.shape.len() != 2 {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("expected 2D matrix weight, got shape {:?}", meta.shape),
        });
    }
    let vals = load_bf16_vec(repo, name)?;
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok((meta.shape[0], meta.shape[1], bytes))
}

fn load_linear_weight<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    quant_mode: BaseQuantMode,
) -> Result<LinearWeight<B>> {
    match quant_mode {
        BaseQuantMode::Bf16 => Ok(LinearWeight::Bf16(load_bf16_buf(dev, repo, name)?)),
        BaseQuantMode::Q8 { group_size } | BaseQuantMode::Q4 { group_size } => {
            let bits = if matches!(quant_mode, BaseQuantMode::Q4 { .. }) {
                4
            } else {
                8
            };
            let (out_dim, in_dim, bytes) = read_bf16_matrix_bytes(repo, name)?;
            if in_dim.is_multiple_of(group_size as usize) {
                Ok(LinearWeight::Quant(QuantWeight::from_bf16_bytes(
                    dev, &bytes, out_dim, in_dim, bits, group_size,
                )?))
            } else {
                Ok(LinearWeight::Bf16(dev.device_buffer_from_slice(&bytes)?))
            }
        }
    }
}

fn load_concat_linear_weight<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    names: &[&str],
    quant_mode: BaseQuantMode,
) -> Result<LinearWeight<B>> {
    let mut total_out = 0_usize;
    let mut in_dim = 0_usize;
    let mut combined = Vec::new();
    for &name in names {
        let (o, i, bytes) = read_bf16_matrix_bytes(repo, name)?;
        if in_dim == 0 {
            in_dim = i;
        } else if i != in_dim {
            return Err(StrandsDeciderError::Weight {
                name: name.to_owned(),
                reason: format!("mismatched concat in_dim ({i} != {in_dim})"),
            });
        }
        total_out += o;
        combined.extend_from_slice(&bytes);
    }
    match quant_mode {
        BaseQuantMode::Bf16 => Ok(LinearWeight::Bf16(dev.buffer_from_slice(&combined)?)),
        BaseQuantMode::Q8 { group_size } | BaseQuantMode::Q4 { group_size } => {
            let bits = if matches!(quant_mode, BaseQuantMode::Q4 { .. }) {
                4
            } else {
                8
            };
            if in_dim.is_multiple_of(group_size as usize) {
                Ok(LinearWeight::Quant(QuantWeight::from_bf16_bytes(
                    dev, &combined, total_out, in_dim, bits, group_size,
                )?))
            } else {
                Ok(LinearWeight::Bf16(dev.device_buffer_from_slice(&combined)?))
            }
        }
    }
}
