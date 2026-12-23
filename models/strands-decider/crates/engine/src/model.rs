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

use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, QuantWeight, SafetensorsRepo};
use tokenizers::Tokenizer;

use crate::{
    codes::MAX_CODES,
    config::{Gemma4DeciderTextConfig, LayerAttentionType, StrandsDeciderConfig},
    error::{Result, StrandsDeciderError},
    head_train::{QuestionFeatures, TrainedHead},
    kernels::{Gemma4DeciderKernels, StrandsDeciderBackend},
    params::{PrefixBidirSdpaParams, QkvNormRopeSplitParams, SharedPrefixSdpaParams},
    prompt::{RenderedRequest, render_request},
    readout::{code_probabilities, format_answer, readout_logits_bf16},
    request::{DecideRequest, DecideResponse, DecideUsage, OrderedMap},
    vision::{PreparedImage, VisionScratch, VisionTower},
};

const INITIAL_ROPE_CACHE_POS: usize = 4096;
/// Default GPU VRAM budget for the cross-request state prefix KV cache (256 MiB).
const DEFAULT_STATE_KV_CACHE_BYTES: usize = 256 * 1024 * 1024;
/// Maximum number of cached state prefix KV entries kept in LRU order.
const DEFAULT_STATE_KV_CACHE_MAX_ENTRIES: usize = 32;

/// Storage precision for frozen base transformer linear weights (`clade:RES-233`, P1 QLoRA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BaseQuantMode {
    /// Native BF16 dense weights (default).
    #[default]
    Bf16,
    /// MLX-compatible affine 8-bit quantized linear projections (~2× linear VRAM reduction).
    Q8 {
        /// Group size along the input dimension (`32`, `64`, or `128`).
        group_size: u32,
    },
    /// MLX-compatible affine 4-bit quantized linear projections (~3.5× linear VRAM reduction).
    Q4 {
        /// Group size along the input dimension (`32`, `64`, or `128`).
        group_size: u32,
    },
}

pub(crate) enum LinearWeight<B: Backend> {
    Bf16(B::Buffer),
    Quant(QuantWeight<B>),
}

impl<B: Backend> LinearWeight<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16(b) => b.len_bytes(),
            Self::Quant(q) => q.memory_bytes(),
        }
    }

    fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        match self {
            Self::Bf16(b) => out.push(b),
            Self::Quant(q) => {
                out.push(&q.w_q);
                out.push(&q.scales);
                out.push(&q.biases);
            }
        }
    }
}

pub(crate) struct PleWeights<B: Backend> {
    pub(crate) embed_tokens_per_layer: B::Buffer,
    pub(crate) per_layer_model_projection: B::Buffer,
    pub(crate) per_layer_projection_norm: B::Buffer,
}

pub(crate) struct LayerPleWeights<B: Backend> {
    pub(crate) input_gate: LinearWeight<B>,
    pub(crate) projection: LinearWeight<B>,
    pub(crate) post_norm: B::Buffer,
}

pub(crate) enum AttnProj<B: Backend> {
    /// Non-KV-shared layer: fused `[q_proj; k_proj (; v_proj)]` weight + `k_norm`.
    FusedQkv {
        qkv_proj: LinearWeight<B>,
        k_norm: B::Buffer,
        k_eq_v: bool,
    },
    /// KV-shared layer (`l >= first_kv_shared_layer`): Q projection only.
    SharedQOnly { q_proj: LinearWeight<B> },
}

pub(crate) struct DeciderLayer<B: Backend> {
    pub(crate) attn_type: LayerAttentionType,
    pub(crate) head_dim: usize,
    pub(crate) kv_heads: usize,
    pub(crate) inter_dim: usize,
    pub(crate) stores_shared_kv: bool,
    pub(crate) input_layernorm: B::Buffer,
    pub(crate) attn_proj: AttnProj<B>,
    pub(crate) q_norm: B::Buffer,
    pub(crate) o_proj: LinearWeight<B>,
    pub(crate) post_attention_layernorm: B::Buffer,
    pub(crate) pre_feedforward_layernorm: B::Buffer,
    /// Load-time fused `[gate_proj; up_proj]` (`[2 * inter_dim, hidden_size]`).
    pub(crate) gate_up_proj: LinearWeight<B>,
    pub(crate) down_proj: LinearWeight<B>,
    pub(crate) post_feedforward_layernorm: B::Buffer,
    pub(crate) ple: Option<LayerPleWeights<B>>,
    pub(crate) layer_scalar: f32,
}

impl<B: Backend> DeciderLayer<B> {
    fn linear_memory_bytes(&self) -> usize {
        let proj_bytes = match &self.attn_proj {
            AttnProj::FusedQkv { qkv_proj, .. } => qkv_proj.memory_bytes(),
            AttnProj::SharedQOnly { q_proj } => q_proj.memory_bytes(),
        };
        let mut total = proj_bytes
            + self.o_proj.memory_bytes()
            + self.gate_up_proj.memory_bytes()
            + self.down_proj.memory_bytes();
        if let Some(ple) = &self.ple {
            total += ple.input_gate.memory_bytes() + ple.projection.memory_bytes();
        }
        total
    }

    fn memory_bytes(&self) -> usize {
        let k_norm_bytes = match &self.attn_proj {
            AttnProj::FusedQkv { k_norm, .. } => k_norm.len_bytes(),
            AttnProj::SharedQOnly { .. } => 0,
        };
        let ple_norm_bytes = self.ple.as_ref().map_or(0, |p| p.post_norm.len_bytes());
        self.linear_memory_bytes()
            + self.input_layernorm.len_bytes()
            + k_norm_bytes
            + self.q_norm.len_bytes()
            + self.post_attention_layernorm.len_bytes()
            + self.pre_feedforward_layernorm.len_bytes()
            + self.post_feedforward_layernorm.len_bytes()
            + ple_norm_bytes
    }

    fn collect_weight_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        out.push(&self.input_layernorm);
        match &self.attn_proj {
            AttnProj::FusedQkv {
                qkv_proj, k_norm, ..
            } => {
                qkv_proj.collect_buffers(out);
                out.push(k_norm);
            }
            AttnProj::SharedQOnly { q_proj } => q_proj.collect_buffers(out),
        }
        out.push(&self.q_norm);
        self.o_proj.collect_buffers(out);
        out.push(&self.post_attention_layernorm);
        out.push(&self.pre_feedforward_layernorm);
        self.gate_up_proj.collect_buffers(out);
        self.down_proj.collect_buffers(out);
        out.push(&self.post_feedforward_layernorm);
        if let Some(ple) = &self.ple {
            ple.input_gate.collect_buffers(out);
            ple.projection.collect_buffers(out);
            out.push(&ple.post_norm);
        }
    }
}

pub(crate) struct RopeCache<B: Backend> {
    pub(crate) max_pos: usize,
    pub(crate) sl_cos: B::Buffer,
    pub(crate) sl_sin: B::Buffer,
    pub(crate) fl_cos: B::Buffer,
    pub(crate) fl_sin: B::Buffer,
}

impl<B: Backend> RopeCache<B> {
    pub(crate) fn build(dev: &B, tc: &Gemma4DeciderTextConfig, max_pos: usize) -> Result<Self> {
        let (sl_cos, sl_sin) = Gemma4DeciderTextConfig::build_rope_tables(
            max_pos,
            tc.head_dim,
            &tc.rope_parameters.sliding_attention,
        );
        let (fl_cos, fl_sin) = Gemma4DeciderTextConfig::build_rope_tables(
            max_pos,
            tc.global_head_dim,
            &tc.rope_parameters.full_attention,
        );
        Ok(Self {
            max_pos,
            sl_cos: dev.buffer_from_slice(&sl_cos)?,
            sl_sin: dev.buffer_from_slice(&sl_sin)?,
            fl_cos: dev.buffer_from_slice(&fl_cos)?,
            fl_sin: dev.buffer_from_slice(&fl_sin)?,
        })
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        needed_pos: usize,
    ) -> Result<()> {
        if needed_pos > self.max_pos {
            let next = needed_pos.next_power_of_two().max(self.max_pos * 2);
            *self = Self::build(dev, tc, next)?;
        }
        Ok(())
    }
}

/// Monotonically-grown GPU activation scratchpad for zero-allocation steady-state inference.
struct TextScratch<B: Backend> {
    cap_seq: usize,
    cap_q: usize,
    // Primary working buffers
    hidden: B::Buffer,
    hidden_sliced: B::Buffer,
    norm: B::Buffer,
    qkv: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    o_out: B::Buffer,
    gate_up: B::Buffer,
    ff_mid: B::Buffer,
    // Shared KV buffers (for sliding & full layers)
    shared_sl_k: B::Buffer,
    shared_sl_v: B::Buffer,
    shared_fl_k: B::Buffer,
    shared_fl_v: B::Buffer,
    // Optional PLE scratch buffers
    ple_tok: Option<B::Buffer>,
    ple_ctx: Option<B::Buffer>,
    ple_layer_major: Option<B::Buffer>,
    ple_sliced: Option<B::Buffer>,
    ple_gate: Option<B::Buffer>,
    // Vision -> text embedding scatter staging buffer (`[max_soft_tokens, D]`)
    vision_embeds: Option<B::Buffer>,
    // Reusable host-visible readout buffer (`[cap_q, D]`)
    out_host: B::Buffer,
}

impl<B: Backend> TextScratch<B> {
    fn allocate(
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        has_vision: bool,
        cap_seq: usize,
        cap_q: usize,
    ) -> Result<Self> {
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let n_heads = tc.num_attention_heads;
        let max_q_dim = (n_heads * tc.head_dim).max(n_heads * tc.global_head_dim);
        let fl_kv_h = tc
            .num_global_key_value_heads
            .unwrap_or(tc.num_key_value_heads);
        let max_kv_heads = tc.num_key_value_heads.max(fl_kv_h);
        let max_kv_dim = (max_kv_heads * tc.head_dim).max(max_kv_heads * tc.global_head_dim);
        let max_qkv_dim = (n_heads * tc.head_dim + 2 * tc.num_key_value_heads * tc.head_dim)
            .max(n_heads * tc.global_head_dim + 2 * fl_kv_h * tc.global_head_dim);

        let max_inter_non_shared = (0..first_shared.max(1))
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let max_inter_shared = (first_shared..num_layers)
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let mlp_elems = (cap_seq * max_inter_non_shared).max(cap_q * max_inter_shared);

        let (ple_tok, ple_ctx, ple_layer_major, ple_sliced, ple_gate) = if ple_dim > 0 {
            let ple_total = cap_seq * num_layers * ple_dim;
            (
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(num_layers * cap_q * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_seq * ple_dim * 2, Placement::Device)?),
            )
        } else {
            (None, None, None, None, None)
        };

        let vision_embeds = if has_vision {
            // 280 soft tokens max per image (reserve up to 512 for safety).
            Some(dev.alloc_buffer(512 * d * 2, Placement::Device)?)
        } else {
            None
        };

        Ok(Self {
            cap_seq,
            cap_q,
            hidden: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            hidden_sliced: dev.alloc_buffer(cap_q * d * 2, Placement::Device)?,
            norm: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            qkv: dev.alloc_buffer(cap_seq * max_qkv_dim * 2, Placement::Device)?,
            q: dev.alloc_buffer(cap_seq * max_q_dim * 2, Placement::Device)?,
            k: dev.alloc_buffer(cap_seq * max_kv_dim * 2, Placement::Device)?,
            v: dev.alloc_buffer(cap_seq * max_kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(cap_seq * max_q_dim * 2, Placement::Device)?,
            o_out: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            gate_up: dev.alloc_buffer(mlp_elems * 2 * 2, Placement::Device)?,
            ff_mid: dev.alloc_buffer(mlp_elems * 2, Placement::Device)?,
            shared_sl_k: dev.alloc_buffer(
                cap_seq * tc.num_key_value_heads * tc.head_dim * 2,
                Placement::Device,
            )?,
            shared_sl_v: dev.alloc_buffer(
                cap_seq * tc.num_key_value_heads * tc.head_dim * 2,
                Placement::Device,
            )?,
            shared_fl_k: dev.alloc_buffer(
                cap_seq * fl_kv_h * tc.global_head_dim * 2,
                Placement::Device,
            )?,
            shared_fl_v: dev.alloc_buffer(
                cap_seq * fl_kv_h * tc.global_head_dim * 2,
                Placement::Device,
            )?,
            ple_tok,
            ple_ctx,
            ple_layer_major,
            ple_sliced,
            ple_gate,
            vision_embeds,
            out_host: dev.alloc_buffer(cap_q * d * 2, Placement::Host)?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        has_vision: bool,
        need_seq: usize,
        need_q: usize,
    ) -> Result<()> {
        if need_seq <= self.cap_seq && need_q <= self.cap_q {
            return Ok(());
        }
        let next_seq = need_seq.max(self.cap_seq).next_power_of_two().max(512);
        let next_q = need_q.max(self.cap_q).next_power_of_two().max(32);
        *self = Self::allocate(dev, tc, has_vision, next_seq, next_q)?;
        Ok(())
    }
}

/// Collision-resistant key identifying an exact tokenized state + prepared image batch.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct StateCacheKey {
    digest: [u8; 32],
    state_len: usize,
    num_images: usize,
}

impl StateCacheKey {
    fn compute(state_ids: &[u32], images: &[PreparedImage]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"strands-decider-state-kv-v1");
        h.update(&(state_ids.len() as u64).to_le_bytes());
        for &id in state_ids {
            h.update(&id.to_le_bytes());
        }
        h.update(&(images.len() as u64).to_le_bytes());
        for im in images {
            h.update(&(im.span_start as u64).to_le_bytes());
            h.update(&(im.num_soft_tokens as u64).to_le_bytes());
            h.update(&(im.patch_w as u64).to_le_bytes());
            h.update(&(im.patch_h as u64).to_le_bytes());
            h.update(&(im.patches_bf16.len() as u64).to_le_bytes());
            for &v in &im.patches_bf16 {
                h.update(&v.to_bits().to_le_bytes());
            }
        }
        Self {
            digest: *h.finalize().as_bytes(),
            state_len: state_ids.len(),
            num_images: images.len(),
        }
    }
}

/// GPU-resident state prefix KV snapshot across layers `0..first_kv_shared_layer`.
struct CachedStateKv<Buf> {
    k: Vec<Buf>,
    v: Vec<Buf>,
    sl_state_src: usize,
    fl_state_src: usize,
    bytes: usize,
    last_used: u64,
}

impl<Buf> CachedStateKv<Buf> {
    fn estimate_bytes(tc: &Gemma4DeciderTextConfig, state_len: usize) -> usize {
        if state_len == 0 {
            return 0;
        }
        let first_shared = tc.first_kv_shared_layer();
        (0..first_shared)
            .map(|l| {
                let (hd, kvh, _) = tc.layer_attn_dims(l);
                state_len
                    .saturating_mul(kvh)
                    .saturating_mul(hd)
                    .saturating_mul(4)
            })
            .fold(0_usize, usize::saturating_add)
    }

    fn allocate<B: Backend<Buffer = Buf>>(
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        state_len: usize,
    ) -> Result<Self> {
        let first_shared = tc.first_kv_shared_layer();
        let mut k = Vec::with_capacity(first_shared);
        let mut v = Vec::with_capacity(first_shared);
        let mut sl_state_src = 0_usize;
        let mut fl_state_src = 0_usize;
        let mut bytes = 0_usize;
        for l in 0..first_shared {
            if tc.stores_shared_kv(l) {
                match tc.layer_types[l] {
                    LayerAttentionType::SlidingAttention => sl_state_src = l,
                    LayerAttentionType::FullAttention => fl_state_src = l,
                }
            }
            let (hd, kvh, _) = tc.layer_attn_dims(l);
            let buf_bytes = (state_len * kvh * hd * 2).max(64);
            k.push(dev.alloc_buffer(buf_bytes, Placement::Device)?);
            v.push(dev.alloc_buffer(buf_bytes, Placement::Device)?);
            bytes = bytes.saturating_add(buf_bytes * 2);
        }
        Ok(Self {
            k,
            v,
            sl_state_src,
            fl_state_src,
            bytes,
            last_used: 0,
        })
    }
}

/// Bounded LRU cache of GPU-resident state prefix KV tensors.
struct StateKvCache<Buf> {
    entries: HashMap<StateCacheKey, CachedStateKv<Buf>>,
    total_bytes: usize,
    max_bytes: usize,
    max_entries: usize,
    clock: u64,
}

impl<Buf> StateKvCache<Buf> {
    fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            max_bytes,
            max_entries,
            clock: 0,
        }
    }

    const fn can_cache(&self, entry_bytes: usize) -> bool {
        entry_bytes > 0 && entry_bytes <= self.max_bytes && self.max_entries > 0
    }

    fn get(&mut self, key: &StateCacheKey) -> Option<&CachedStateKv<Buf>> {
        if !self.entries.contains_key(key) {
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.last_used = tick;
        }
        self.entries.get(key)
    }

    fn insert(&mut self, key: StateCacheKey, mut entry: CachedStateKv<Buf>) {
        if !self.can_cache(entry.bytes) {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while (self.total_bytes.saturating_add(entry.bytes) > self.max_bytes
            || self.entries.len() >= self.max_entries)
            && let Some(victim_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
        {
            if let Some(victim) = self.entries.remove(&victim_key) {
                self.total_bytes = self.total_bytes.saturating_sub(victim.bytes);
            }
        }
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        self.total_bytes = self.total_bytes.saturating_add(entry.bytes);
        self.entries.insert(key, entry);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }
}

struct RuntimeScratch<B: Backend> {
    rope: RopeCache<B>,
    text: TextScratch<B>,
    vision: Option<VisionScratch<B>>,
    state_kv: StateKvCache<B::Buffer>,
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
        let repo = SafetensorsRepo::open(model_dir)?;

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

        let pfx = if repo.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else if repo.contains("language_model.model.embed_tokens.weight") {
            "language_model.model"
        } else {
            "model"
        };

        let tc = &config.text;
        let embed_tokens =
            load_bf16_buf(dev.as_ref(), &repo, &format!("{pfx}.embed_tokens.weight"))?;
        let ple: Option<PleWeights<B>> = if tc.hidden_size_per_layer_input > 0 {
            Some(PleWeights {
                embed_tokens_per_layer: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{pfx}.embed_tokens_per_layer.weight"),
                )?,
                per_layer_model_projection: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{pfx}.per_layer_model_projection.weight"),
                )?,
                per_layer_projection_norm: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{pfx}.per_layer_projection_norm.weight"),
                )?,
            })
        } else {
            None
        };

        let vision = if let Some(vcfg) = &config.vision
            && (repo.contains("model.vision_tower.patch_embedder.input_proj.weight")
                || repo.contains("vision_tower.patch_embedder.input_proj.weight"))
        {
            Some(VisionTower::load(
                dev.as_ref(),
                &repo,
                vcfg,
                tc.hidden_size,
            )?)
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
                load_bf16_buf(dev.as_ref(), &repo, &format!("{lp}.input_layernorm.weight"))?;
            let q_norm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.self_attn.q_norm.weight"),
            )?;

            let attn_proj = if is_shared {
                AttnProj::SharedQOnly {
                    q_proj: load_linear_weight(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.self_attn.q_proj.weight"),
                        quant_mode,
                    )?,
                }
            } else {
                let q_name = format!("{lp}.self_attn.q_proj.weight");
                let k_name = format!("{lp}.self_attn.k_proj.weight");
                let v_name = format!("{lp}.self_attn.v_proj.weight");
                let qkv_proj = if k_eq_v {
                    load_concat_linear_weight(dev.as_ref(), &repo, &[&q_name, &k_name], quant_mode)?
                } else {
                    load_concat_linear_weight(
                        dev.as_ref(),
                        &repo,
                        &[&q_name, &k_name, &v_name],
                        quant_mode,
                    )?
                };
                let k_norm = load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.self_attn.k_norm.weight"),
                )?;
                AttnProj::FusedQkv {
                    qkv_proj,
                    k_norm,
                    k_eq_v,
                }
            };

            let o_proj = load_linear_weight(
                dev.as_ref(),
                &repo,
                &format!("{lp}.self_attn.o_proj.weight"),
                quant_mode,
            )?;
            let post_attention_layernorm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.post_attention_layernorm.weight"),
            )?;
            let pre_feedforward_layernorm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.pre_feedforward_layernorm.weight"),
            )?;
            let gate_up_proj = load_concat_linear_weight(
                dev.as_ref(),
                &repo,
                &[
                    &format!("{lp}.mlp.gate_proj.weight"),
                    &format!("{lp}.mlp.up_proj.weight"),
                ],
                quant_mode,
            )?;
            let down_proj = load_linear_weight(
                dev.as_ref(),
                &repo,
                &format!("{lp}.mlp.down_proj.weight"),
                quant_mode,
            )?;
            let post_feedforward_layernorm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.post_feedforward_layernorm.weight"),
            )?;

            let layer_ple = if tc.hidden_size_per_layer_input > 0 {
                Some(LayerPleWeights {
                    input_gate: load_linear_weight(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.per_layer_input_gate.weight"),
                        quant_mode,
                    )?,
                    projection: load_linear_weight(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.per_layer_projection.weight"),
                        quant_mode,
                    )?,
                    post_norm: load_bf16_buf(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.post_per_layer_input_norm.weight"),
                    )?,
                })
            } else {
                None
            };

            let layer_scalar = {
                let sname = format!("{lp}.layer_scalar");
                if repo.contains(&sname) {
                    let vals = load_bf16_vec(&repo, &sname)?;
                    vals.first().map_or(1.0, |v| v.to_f32())
                } else {
                    1.0
                }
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

        let final_norm = load_bf16_buf(dev.as_ref(), &repo, &format!("{pfx}.norm.weight"))?;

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
            layer.collect_weight_buffers(&mut weight_bufs);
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

    /// Evaluates a System-One [`DecideRequest`] end-to-end and returns calibrated probabilities,
    /// answers, confidences, and latency metrics.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on invalid request, missing vision tower for image inputs,
    /// context overflow, or GPU execution error.
    pub fn decide(&self, request: &DecideRequest, model_id: &str) -> Result<DecideResponse> {
        let t0 = Instant::now();
        let rendered = render_request(
            request,
            &self.tokenizer,
            self.config.decision.max_length_validated,
        )?;
        let (final_hidden, state_cache_hit) = self.forward_rendered(&rendered)?;
        let d = self.config.text.hidden_size;

        let mut answers = OrderedMap::new();
        for (idx, q) in rendered.questions.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let raw_logits = readout_logits_bf16(&self.readout_weight, row, d);
            let probs = code_probabilities(
                &raw_logits[..q.options.len()],
                self.config.decision.final_logit_softcapping,
                self.config.decision.temperature,
            );
            let answer = format_answer(q, &probs);
            answers.push(q.name.clone(), answer);
        }

        let state_tokens = rendered.state_ids.len();
        let question_tokens: usize = rendered
            .questions
            .iter()
            .map(|q| q.question_ids.len())
            .sum();
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(DecideResponse {
            model: model_id.to_owned(),
            answers,
            usage: DecideUsage {
                state_tokens,
                question_tokens,
                total_tokens: state_tokens + question_tokens,
                latency_ms,
                state_cache_hit,
            },
        })
    }

    /// Extracts frozen-backbone answer-token features `(h, capped_logits)` for every question in
    /// `request` using one shared-prefix forward pass (`clade:DES-466`, Phase 0).
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on invalid request, missing vision tower, context overflow,
    /// or GPU execution failure.
    pub fn extract_features(&self, request: &DecideRequest) -> Result<Vec<QuestionFeatures>> {
        let rendered = render_request(
            request,
            &self.tokenizer,
            self.config.decision.max_length_validated,
        )?;
        let (final_hidden, _) = self.forward_rendered(&rendered)?;
        let d = self.config.text.hidden_size;
        let softcap = self.config.decision.final_logit_softcapping;
        let base_t = self.config.decision.temperature;

        let mut features = Vec::with_capacity(rendered.questions.len());
        for (idx, q) in rendered.questions.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let raw_logits = readout_logits_bf16(&self.readout_weight, row, d);
            let capped_logits: Vec<f32> = raw_logits[..q.options.len()]
                .iter()
                .map(|&z| (z / softcap).tanh() * softcap)
                .collect();
            let hidden: Vec<f32> = row.iter().map(|v| v.to_f32()).collect();
            features.push(QuestionFeatures {
                name: q.name.clone(),
                kind: q.kind,
                options: q.options.clone(),
                hidden,
                capped_logits,
                base_temperature: base_t,
            });
        }
        Ok(features)
    }

    /// Runs a structured decision request, applying any matching per-question [`TrainedHead`]
    /// overrides while falling back to zero-shot readout for questions without a head.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on invalid request, mismatched head dimensions, or GPU
    /// execution failure.
    pub fn decide_with_heads(
        &self,
        request: &DecideRequest,
        model_id: &str,
        heads: &HashMap<String, TrainedHead>,
    ) -> Result<DecideResponse> {
        let t0 = Instant::now();
        let rendered = render_request(
            request,
            &self.tokenizer,
            self.config.decision.max_length_validated,
        )?;
        let (final_hidden, state_cache_hit) = self.forward_rendered(&rendered)?;
        let d = self.config.text.hidden_size;
        let softcap = self.config.decision.final_logit_softcapping;

        let mut answers = OrderedMap::new();
        for (idx, q) in rendered.questions.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let raw_logits = readout_logits_bf16(&self.readout_weight, row, d);
            let probs = if let Some(head) = heads.get(&q.name) {
                let capped: Vec<f32> = raw_logits[..q.options.len()]
                    .iter()
                    .map(|&z| (z / softcap).tanh() * softcap)
                    .collect();
                let hidden: Vec<f32> = row.iter().map(|v| v.to_f32()).collect();
                head.predict_probs(&hidden, &capped)?
            } else {
                code_probabilities(
                    &raw_logits[..q.options.len()],
                    softcap,
                    self.config.decision.temperature,
                )
            };
            answers.push(q.name.clone(), format_answer(q, &probs));
        }

        let state_tokens = rendered.state_ids.len();
        let question_tokens: usize = rendered
            .questions
            .iter()
            .map(|q| q.question_ids.len())
            .sum();
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(DecideResponse {
            model: model_id.to_owned(),
            answers,
            usage: DecideUsage {
                state_tokens,
                question_tokens,
                total_tokens: state_tokens + question_tokens,
                latency_ms,
                state_cache_hit,
            },
        })
    }

    /// Low-level probability forward over pre-tokenized `state_ids` + `question_ids` slices
    /// (optional `images`), returning one calibrated probability vector per question.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors or invalid input errors.
    pub fn forward_token_ids(
        &self,
        state_ids: &[u32],
        question_ids: &[&[u32]],
        option_counts: &[usize],
    ) -> Result<Vec<Vec<f64>>> {
        self.forward_token_ids_with_images(state_ids, &[], question_ids, option_counts)
    }

    /// Low-level probability forward supporting both pre-tokenized IDs and prepared images.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors or invalid input errors.
    pub fn forward_token_ids_with_images(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        question_ids: &[&[u32]],
        option_counts: &[usize],
    ) -> Result<Vec<Vec<f64>>> {
        let (final_hidden, _) = self.forward_with_cache(state_ids, images, question_ids)?;
        let d = self.config.text.hidden_size;
        let mut out = Vec::with_capacity(question_ids.len());
        for (idx, &n_opts) in option_counts.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let raw_logits = readout_logits_bf16(&self.readout_weight, row, d);
            out.push(code_probabilities(
                &raw_logits[..n_opts],
                self.config.decision.final_logit_softcapping,
                self.config.decision.temperature,
            ));
        }
        Ok(out)
    }

    fn forward_rendered(&self, rendered: &RenderedRequest) -> Result<(Vec<bf16>, bool)> {
        let q_slices: Vec<&[u32]> = rendered
            .questions
            .iter()
            .map(|q| q.question_ids.as_slice())
            .collect();
        self.forward_with_cache(&rendered.state_ids, &rendered.images, &q_slices)
    }

    fn forward_with_cache(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        questions: &[&[u32]],
    ) -> Result<(Vec<bf16>, bool)> {
        if !images.is_empty() && self.vision.is_none() {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        }

        let cache_key = StateCacheKey::compute(state_ids, images);
        if let Some(hidden) =
            self.try_forward_from_cached_state(&cache_key, state_ids.len(), questions)?
        {
            return Ok((hidden, true));
        }

        let hidden = if questions.len() == 1 {
            self.forward_single(state_ids, images, questions[0], true)?
        } else {
            self.forward_shared_prefix(state_ids, images, questions, true)?
        };
        Ok((hidden, false))
    }

    /// Encodes `images` via `vision_tower` + `embed_vision` and scatters them into `hidden` at
    /// each image's `[span_start .. span_start + num_soft_tokens]` inside the active `batch`.
    #[allow(clippy::too_many_arguments)]
    fn encode_and_scatter_images(
        &self,
        batch: &mut B::Batch,
        vision_scratch: &VisionScratch<B>,
        vision_embeds: B::View<'_>,
        hidden: B::View<'_>,
        images: &[PreparedImage],
        patch_bufs: &[B::Buffer],
    ) -> Result<()> {
        let Some(vision) = &self.vision else {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        };
        let d = self.config.text.hidden_size as u32;
        for (img, pbuf) in images.iter().zip(patch_bufs) {
            vision.encode_image(
                &self.kernels,
                batch,
                vision_scratch,
                pbuf.view(),
                img.patch_w,
                img.patch_h,
                B::reborrow(vision_embeds),
            )?;
            self.kernels.scatter_rows(
                batch,
                B::reborrow(vision_embeds),
                B::reborrow(hidden),
                img.num_soft_tokens as u32,
                d,
                img.span_start as u32,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }

    /// Fast path when the state prefix KV (`0..first_shared`) is already cached on GPU:
    /// skips Vision Tower encoding and ALL state tokens, running ONLY the `total_q` question
    /// tokens across `0..first_shared` (attending directly over cached `K_state/V_state` with zero
    /// copy) and `num_q` last tokens across `first_shared..num_layers`.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    fn try_forward_from_cached_state(
        &self,
        cache_key: &StateCacheKey,
        s_state: usize,
        questions: &[&[u32]],
    ) -> Result<Option<Vec<bf16>>> {
        let num_q = questions.len();
        let total_q: usize = questions.iter().map(|q| q.len()).sum();
        if num_q == 0 || total_q == 0 {
            return Ok(None);
        }

        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;

        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        if !rt.state_kv.entries.contains_key(cache_key) {
            return Ok(None);
        }

        let mut q_all_ids = Vec::with_capacity(total_q);
        let mut q_pos_ids = Vec::with_capacity(total_q);
        let mut q_owner = Vec::with_capacity(total_q);
        let mut q_starts = Vec::with_capacity(num_q);
        let mut q_lens = Vec::with_capacity(num_q);
        let mut last_row_indices = Vec::with_capacity(num_q);
        let mut last_pos_ids = Vec::with_capacity(num_q);
        let mut last_owner = Vec::with_capacity(num_q);
        let mut max_q_len = 0_usize;

        for (r, q) in questions.iter().enumerate() {
            let start = q_all_ids.len();
            let qlen = q.len();
            max_q_len = max_q_len.max(qlen);
            q_starts.push(start as u32);
            q_lens.push(qlen as u32);
            q_all_ids.extend_from_slice(q);
            for offset in 0..qlen {
                q_pos_ids.push((s_state + offset) as u32);
                q_owner.push(r as u32);
            }
            last_row_indices.push((start + qlen - 1) as u32);
            last_pos_ids.push((s_state + qlen - 1) as u32);
            last_owner.push(r as u32);
        }

        let max_pos = s_state + max_q_len;
        let dev = self.dev.as_ref();
        let q_ids_buf = dev.device_buffer_from_slice(&q_all_ids)?;
        let q_pos_buf = dev.device_buffer_from_slice(&q_pos_ids)?;
        let q_owner_buf = dev.device_buffer_from_slice(&q_owner)?;
        let q_starts_buf = dev.device_buffer_from_slice(&q_starts)?;
        let q_lens_buf = dev.device_buffer_from_slice(&q_lens)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_row_indices)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos_ids)?;
        let last_owner_buf = dev.device_buffer_from_slice(&last_owner)?;

        rt.rope.ensure_capacity(dev, tc, max_pos)?;
        rt.text
            .ensure_capacity(dev, tc, self.vision.is_some(), total_q, num_q)?;

        let RuntimeScratch {
            rope,
            text: ts,
            state_kv,
            ..
        } = &mut *rt;
        let Some(cached) = state_kv.get(cache_key) else {
            return Ok(None);
        };

        let mut batch = dev.begin_batch()?;

        self.kernels.embed_gather_scaled(
            &mut batch,
            q_ids_buf.view(),
            self.embed_tokens.view(),
            ts.hidden.view(),
            total_q as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.kernels.embed_gather_scaled(
                &mut batch,
                q_ids_buf.view(),
                ple_w.embed_tokens_per_layer.view(),
                tok_ple.view(),
                total_q as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            batch.barrier()?;
            self.kernels.linear_bf16(
                &mut batch,
                ts.hidden.view(),
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                total_q as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_q as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
        }
        batch.barrier()?;

        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let (kq_dst, vq_dst) = if layer.stores_shared_kv {
                match layer.attn_type {
                    LayerAttentionType::SlidingAttention => {
                        (ts.shared_sl_k.view(), ts.shared_sl_v.view())
                    }
                    LayerAttentionType::FullAttention => {
                        (ts.shared_fl_k.view(), ts.shared_fl_v.view())
                    }
                }
            } else {
                (ts.k.view(), ts.v.view())
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * total_q * ple_dim * 2, total_q * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_non_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                cached.k[l].view(),
                cached.v[l].view(),
                kq_dst,
                vq_dst,
                None,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                q_pos_buf.view(),
                q_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                s_state as u32,
                total_q as u32,
            )?;
        }

        // Exact last-token slice (`total_q -> Q`) + KV-shared layers (`first_shared..num_layers`)
        self.kernels.gather_rows(
            &mut batch,
            ts.hidden.view(),
            last_row_buf.view(),
            ts.hidden_sliced.view(),
            num_q as u32,
            d as u32,
            1,
            (total_q * d) as u32,
            (num_q * d) as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            self.kernels.gather_rows(
                &mut batch,
                layer_ple.view(),
                last_row_buf.view(),
                sliced_ple.view(),
                num_q as u32,
                ple_dim as u32,
                num_layers as u32,
                (total_q * ple_dim) as u32,
                (num_q * ple_dim) as u32,
            )?;
        }
        batch.barrier()?;

        for (l, layer) in self.layers.iter().enumerate().skip(first_shared) {
            let (cos_v, sin_v, ks_src, vs_src, kq_src, vq_src) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (
                    rope.sl_cos.view(),
                    rope.sl_sin.view(),
                    cached.k[cached.sl_state_src].view(),
                    cached.v[cached.sl_state_src].view(),
                    ts.shared_sl_k.view(),
                    ts.shared_sl_v.view(),
                ),
                LayerAttentionType::FullAttention => (
                    rope.fl_cos.view(),
                    rope.fl_sin.view(),
                    cached.k[cached.fl_state_src].view(),
                    cached.v[cached.fl_state_src].view(),
                    ts.shared_fl_k.view(),
                    ts.shared_fl_v.view(),
                ),
            };
            let ple_view = match (ts.ple_sliced.as_ref(), ts.ple_gate.as_ref()) {
                (Some(sliced_ple), Some(ple_gate)) => Some((
                    sliced_ple.slice(l * num_q * ple_dim * 2, num_q * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden_sliced.view(),
                ts.norm.view(),
                ts.q.view(),
                ks_src,
                vs_src,
                kq_src,
                vq_src,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                last_pos_buf.view(),
                last_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                s_state as u32,
                num_q as u32,
            )?;
        }

        self.kernels.rmsnorm(
            &mut batch,
            ts.hidden_sliced.view(),
            Some(self.final_norm.view()),
            ts.out_host.view(),
            num_q as u32,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        let bytes = &ts.out_host.as_bytes()?[..num_q * d * 2];
        Ok(Some(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b))
                .collect(),
        ))
    }

    /// Single-question fast path: one `StateSplit` pass over layers `0..first_kv_shared`, then
    /// exact slice to `S = 1` (last token only!) across all `num_kv_shared_layers` layers.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn forward_single(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        question_ids: &[u32],
        store_state_kv: bool,
    ) -> Result<Vec<bf16>> {
        if !images.is_empty() && self.vision.is_none() {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        }

        let s_state = state_ids.len();
        let total_s = s_state + question_ids.len();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let img_tok = self.config.image_token_id;
        let pad_tok = tc.pad_token_id;

        // Replace `<|image|>` placeholders with `pad_token_id` for text & PLE embedding tables
        // (matching `Gemma4Model.forward` lines 2375-2390).
        let mut llm_ids = Vec::with_capacity(total_s);
        for &id in state_ids {
            llm_ids.push(if !images.is_empty() && id == img_tok {
                pad_tok
            } else {
                id
            });
        }
        llm_ids.extend_from_slice(question_ids);
        let pos_all: Vec<u32> = (0..total_s as u32).collect();
        let last_pos = [(total_s - 1) as u32];

        let dev = self.dev.as_ref();
        let ids_buf = dev.device_buffer_from_slice(&llm_ids)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_all)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_pos)?;
        let patch_bufs: Vec<B::Buffer> = images
            .iter()
            .map(|im| dev.device_buffer_from_slice(&im.patches_bf16))
            .collect::<std::result::Result<_, _>>()?;

        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        rt.rope.ensure_capacity(dev, tc, total_s)?;
        rt.text
            .ensure_capacity(dev, tc, self.vision.is_some(), total_s, 1)?;
        if !images.is_empty()
            && let Some(vis) = &self.vision
        {
            let max_p = images
                .iter()
                .map(|im| im.patch_w * im.patch_h)
                .max()
                .unwrap_or(2520);
            match rt.vision.as_mut() {
                Some(vs) => vs.ensure_capacity(dev, vis.config(), max_p)?,
                None => {
                    rt.vision = Some(VisionScratch::allocate(dev, vis.config(), max_p.max(2520))?)
                }
            }
        }

        let RuntimeScratch {
            rope,
            text: ts,
            vision: vis_scratch,
            state_kv,
        } = &mut *rt;

        let pending_cache = if store_state_kv
            && s_state > 0
            && state_kv.can_cache(CachedStateKv::<B::Buffer>::estimate_bytes(tc, s_state))
        {
            Some((
                StateCacheKey::compute(state_ids, images),
                CachedStateKv::allocate(dev, tc, s_state)?,
            ))
        } else {
            None
        };

        let mut batch = dev.begin_batch()?;

        // 1. Text token embeddings + optional Vision Tower scatter
        self.kernels.embed_gather_scaled(
            &mut batch,
            ids_buf.view(),
            self.embed_tokens.view(),
            ts.hidden.view(),
            total_s as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        batch.barrier()?;

        if !images.is_empty()
            && let (Some(vs), Some(vemb)) = (vis_scratch.as_ref(), ts.vision_embeds.as_ref())
        {
            self.encode_and_scatter_images(
                &mut batch,
                vs,
                vemb.view(),
                ts.hidden.view(),
                images,
                &patch_bufs,
            )?;
        }

        // 2. Per-Layer Embeddings (computed AFTER vision embeddings are scattered into `hidden`)
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.kernels.embed_gather_scaled(
                &mut batch,
                ids_buf.view(),
                ple_w.embed_tokens_per_layer.view(),
                tok_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            self.kernels.linear_bf16(
                &mut batch,
                ts.hidden.view(),
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_s as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
            batch.barrier()?;
        }

        // 3. Non-KV-shared layers (`0..first_shared`) on full `[total_s]` sequence with
        //    `StateSplit`
        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let (k_dst, v_dst) = if layer.stores_shared_kv {
                match layer.attn_type {
                    LayerAttentionType::SlidingAttention => {
                        (ts.shared_sl_k.view(), ts.shared_sl_v.view())
                    }
                    LayerAttentionType::FullAttention => {
                        (ts.shared_fl_k.view(), ts.shared_fl_v.view())
                    }
                }
            } else {
                (ts.k.view(), ts.v.view())
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * total_s * ple_dim * 2, total_s * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            let cache_dst = pending_cache
                .as_ref()
                .map(|(_, c)| (c.k[l].view(), c.v[l].view(), s_state as u32));
            self.encode_non_shared_layer_single(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                k_dst,
                v_dst,
                cache_dst,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                pos_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                total_s as u32,
                s_state as u32,
            )?;
        }

        // 4. Exact last-token slice before KV-shared layers
        self.kernels.gather_rows(
            &mut batch,
            ts.hidden.view(),
            last_row_buf.view(),
            ts.hidden_sliced.view(),
            1,
            d as u32,
            1,
            (total_s * d) as u32,
            d as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            self.kernels.gather_rows(
                &mut batch,
                layer_ple.view(),
                last_row_buf.view(),
                sliced_ple.view(),
                1,
                ple_dim as u32,
                num_layers as u32,
                (total_s * ple_dim) as u32,
                ple_dim as u32,
            )?;
        }
        batch.barrier()?;

        // 5. KV-shared layers (`first_shared..num_layers`) on `S = 1` ONLY!
        for (l, layer) in self.layers.iter().enumerate().skip(first_shared) {
            let (cos_v, sin_v, k_src, v_src) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (
                    rope.sl_cos.view(),
                    rope.sl_sin.view(),
                    ts.shared_sl_k.view(),
                    ts.shared_sl_v.view(),
                ),
                LayerAttentionType::FullAttention => (
                    rope.fl_cos.view(),
                    rope.fl_sin.view(),
                    ts.shared_fl_k.view(),
                    ts.shared_fl_v.view(),
                ),
            };
            let ple_view = match (ts.ple_sliced.as_ref(), ts.ple_gate.as_ref()) {
                (Some(sliced_ple), Some(ple_gate)) => Some((
                    sliced_ple.slice(l * ple_dim * 2, ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_shared_layer_single(
                &mut batch,
                layer,
                ts.hidden_sliced.view(),
                ts.norm.view(),
                ts.q.view(),
                k_src,
                v_src,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                last_row_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                total_s as u32,
            )?;
        }

        // 6. Final RMSNorm directly into host-visible `out_host`
        self.kernels.rmsnorm(
            &mut batch,
            ts.hidden_sliced.view(),
            Some(self.final_norm.view()),
            ts.out_host.view(),
            1,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        if let Some((key, entry)) = pending_cache {
            state_kv.insert(key, entry);
        }

        let bytes = &ts.out_host.as_bytes()?[..d * 2];
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect())
    }

    /// Multi-question single-pass fused shared-prefix fast path:
    /// 1. Fused pass (`0..first_shared`): packs `[state || q0 || q1 || ...]` into `total_s` tokens
    ///    and evaluates all linear projections (`qkv`, `o`, `gate_up`, `down`, PLE) ONCE per layer
    ///    while `shared_prefix_sdpa` isolates state tokens (`owner = 0` -> state-only bidir) and
    ///    each question (`owner = r + 1` -> shared state + own question tokens) with zero state KV
    ///    copy and no separate state pass.
    /// 2. Exact last-token slice (`total_s -> Q` rows) before `first_shared`.
    /// 3. Batched KV-shared layers (`first_shared..num_layers`) on ONLY `Q` rows!
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    fn forward_shared_prefix(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        questions: &[&[u32]],
        store_state_kv: bool,
    ) -> Result<Vec<bf16>> {
        if !images.is_empty() && self.vision.is_none() {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        }

        let s_state = state_ids.len();
        let num_q = questions.len();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let img_tok = self.config.image_token_id;
        let pad_tok = tc.pad_token_id;

        let total_q: usize = questions.iter().map(|q| q.len()).sum();
        let total_s = s_state + total_q;

        let mut all_ids = Vec::with_capacity(total_s);
        let mut all_pos_ids = Vec::with_capacity(total_s);
        let mut all_owner = Vec::with_capacity(total_s);
        // Owner 0 represents state tokens (`q_lens[0] == 0` -> attends only to `[0..s_state)`).
        // Owners `1..=num_q` represent each question (`[start_r .. start_r + qlen)`).
        let mut q_starts = Vec::with_capacity(num_q + 1);
        let mut q_lens = Vec::with_capacity(num_q + 1);
        q_starts.push(0_u32);
        q_lens.push(0_u32);

        for (pos, &id) in state_ids.iter().enumerate() {
            all_ids.push(if !images.is_empty() && id == img_tok {
                pad_tok
            } else {
                id
            });
            all_pos_ids.push(pos as u32);
            all_owner.push(0_u32);
        }

        let mut last_row_indices = Vec::with_capacity(num_q);
        let mut last_pos_ids = Vec::with_capacity(num_q);
        let mut last_owner = Vec::with_capacity(num_q);
        let mut max_q_len = 0_usize;

        for (r, q) in questions.iter().enumerate() {
            let start = all_ids.len();
            let qlen = q.len();
            let owner = (r + 1) as u32;
            max_q_len = max_q_len.max(qlen);
            q_starts.push(start as u32);
            q_lens.push(qlen as u32);
            all_ids.extend_from_slice(q);
            for offset in 0..qlen {
                all_pos_ids.push((s_state + offset) as u32);
                all_owner.push(owner);
            }
            last_row_indices.push((start + qlen - 1) as u32);
            last_pos_ids.push((s_state + qlen - 1) as u32);
            last_owner.push(owner);
        }

        let max_pos = s_state + max_q_len;

        let dev = self.dev.as_ref();
        let all_ids_buf = dev.device_buffer_from_slice(&all_ids)?;
        let all_pos_buf = dev.device_buffer_from_slice(&all_pos_ids)?;
        let all_owner_buf = dev.device_buffer_from_slice(&all_owner)?;
        let q_starts_buf = dev.device_buffer_from_slice(&q_starts)?;
        let q_lens_buf = dev.device_buffer_from_slice(&q_lens)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_row_indices)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos_ids)?;
        let last_owner_buf = dev.device_buffer_from_slice(&last_owner)?;
        let patch_bufs: Vec<B::Buffer> = images
            .iter()
            .map(|im| dev.device_buffer_from_slice(&im.patches_bf16))
            .collect::<std::result::Result<_, _>>()?;

        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        rt.rope.ensure_capacity(dev, tc, max_pos)?;
        rt.text
            .ensure_capacity(dev, tc, self.vision.is_some(), total_s, num_q)?;
        if !images.is_empty()
            && let Some(vis) = &self.vision
        {
            let max_p = images
                .iter()
                .map(|im| im.patch_w * im.patch_h)
                .max()
                .unwrap_or(2520);
            match rt.vision.as_mut() {
                Some(vs) => vs.ensure_capacity(dev, vis.config(), max_p)?,
                None => {
                    rt.vision = Some(VisionScratch::allocate(dev, vis.config(), max_p.max(2520))?)
                }
            }
        }

        let RuntimeScratch {
            rope,
            text: ts,
            vision: vis_scratch,
            state_kv,
        } = &mut *rt;

        let pending_cache = if store_state_kv
            && s_state > 0
            && state_kv.can_cache(CachedStateKv::<B::Buffer>::estimate_bytes(tc, s_state))
        {
            Some((
                StateCacheKey::compute(state_ids, images),
                CachedStateKv::allocate(dev, tc, s_state)?,
            ))
        } else {
            None
        };

        let mut batch = dev.begin_batch()?;

        // ===================================================================
        // PASS 1: Fused Shared State + Batched Questions (`0..first_shared`)
        // ===================================================================
        self.kernels.embed_gather_scaled(
            &mut batch,
            all_ids_buf.view(),
            self.embed_tokens.view(),
            ts.hidden.view(),
            total_s as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        batch.barrier()?;

        if !images.is_empty()
            && let (Some(vs), Some(vemb)) = (vis_scratch.as_ref(), ts.vision_embeds.as_ref())
        {
            self.encode_and_scatter_images(
                &mut batch,
                vs,
                vemb.view(),
                ts.hidden.view(),
                images,
                &patch_bufs,
            )?;
        }

        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.kernels.embed_gather_scaled(
                &mut batch,
                all_ids_buf.view(),
                ple_w.embed_tokens_per_layer.view(),
                tok_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            self.kernels.linear_bf16(
                &mut batch,
                ts.hidden.view(),
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_s as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
            batch.barrier()?;
        }

        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let (kv_k, kv_v) = if layer.stores_shared_kv {
                match layer.attn_type {
                    LayerAttentionType::SlidingAttention => (&ts.shared_sl_k, &ts.shared_sl_v),
                    LayerAttentionType::FullAttention => (&ts.shared_fl_k, &ts.shared_fl_v),
                }
            } else {
                (&ts.k, &ts.v)
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * total_s * ple_dim * 2, total_s * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            let cache_dst = pending_cache
                .as_ref()
                .map(|(_, c)| (c.k[l].view(), c.v[l].view(), s_state as u32));
            self.encode_non_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                kv_k.view(),
                kv_v.view(),
                kv_k.view(),
                kv_v.view(),
                cache_dst,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                all_pos_buf.view(),
                all_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                s_state as u32,
                total_s as u32,
            )?;
        }

        // ===================================================================
        // PASS 2: Exact Last-Token Slice (`total_s -> Q`) + KV-Shared Layers
        // ===================================================================
        self.kernels.gather_rows(
            &mut batch,
            ts.hidden.view(),
            last_row_buf.view(),
            ts.hidden_sliced.view(),
            num_q as u32,
            d as u32,
            1,
            (total_s * d) as u32,
            (num_q * d) as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            self.kernels.gather_rows(
                &mut batch,
                layer_ple.view(),
                last_row_buf.view(),
                sliced_ple.view(),
                num_q as u32,
                ple_dim as u32,
                num_layers as u32,
                (total_s * ple_dim) as u32,
                (num_q * ple_dim) as u32,
            )?;
        }
        batch.barrier()?;

        for (l, layer) in self.layers.iter().enumerate().skip(first_shared) {
            let (cos_v, sin_v, kv_k, kv_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (
                    rope.sl_cos.view(),
                    rope.sl_sin.view(),
                    &ts.shared_sl_k,
                    &ts.shared_sl_v,
                ),
                LayerAttentionType::FullAttention => (
                    rope.fl_cos.view(),
                    rope.fl_sin.view(),
                    &ts.shared_fl_k,
                    &ts.shared_fl_v,
                ),
            };
            let ple_view = match (ts.ple_sliced.as_ref(), ts.ple_gate.as_ref()) {
                (Some(sliced_ple), Some(ple_gate)) => Some((
                    sliced_ple.slice(l * num_q * ple_dim * 2, num_q * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden_sliced.view(),
                ts.norm.view(),
                ts.q.view(),
                kv_k.view(),
                kv_v.view(),
                kv_k.view(),
                kv_v.view(),
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                last_pos_buf.view(),
                last_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                s_state as u32,
                num_q as u32,
            )?;
        }

        // Final RMSNorm directly into host-visible `out_host` (`[num_q, D]`)
        self.kernels.rmsnorm(
            &mut batch,
            ts.hidden_sliced.view(),
            Some(self.final_norm.view()),
            ts.out_host.view(),
            num_q as u32,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        if let Some((key, entry)) = pending_cache {
            state_kv.insert(key, entry);
        }

        let bytes = &ts.out_host.as_bytes()?[..num_q * d * 2];
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect())
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_non_shared_layer_single(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        qkv_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_dst: B::View<'_>,
        v_dst: B::View<'_>,
        cache_kv_dst: Option<(B::View<'_>, B::View<'_>, u32)>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
        split: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let eps = tc.rms_norm_eps;

        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(StrandsDeciderError::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let qkv_dim = (n_heads + if *k_eq_v { kv_heads } else { 2 * kv_heads }) * hd;

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            seq_len,
            d,
            eps,
        )?;
        batch.barrier()?;

        self.kernels.linear_weight_fwd(
            batch,
            B::reborrow(norm_buf),
            qkv_proj,
            B::reborrow(qkv_buf),
            seq_len,
            qkv_dim,
            d,
        )?;
        batch.barrier()?;

        self.kernels.qkv_norm_rope_split(
            batch,
            qkv_buf,
            layer.q_norm.view(),
            k_norm.view(),
            pos_ids,
            cos_tbl,
            sin_tbl,
            B::reborrow(q_buf),
            B::reborrow(k_dst),
            B::reborrow(v_dst),
            QkvNormRopeSplitParams {
                s: seq_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        if let Some((ck_dst, cv_dst, n_state_rows)) = cache_kv_dst {
            let width = kv_heads * hd;
            self.kernels
                .scatter_rows(batch, B::reborrow(k_dst), ck_dst, n_state_rows, width, 0)?;
            self.kernels
                .scatter_rows(batch, B::reborrow(v_dst), cv_dst, n_state_rows, width, 0)?;
        }

        self.kernels.prefix_bidir_sdpa(
            batch,
            q_buf,
            k_dst,
            v_dst,
            B::reborrow(attn_out),
            PrefixBidirSdpaParams {
                q_len: seq_len,
                kv_len: seq_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                split,
                scale: 1.0,
                _pad: 0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, seq_len,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_shared_layer_single(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_src: B::View<'_>,
        v_src: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        last_pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        kv_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let q_dim = n_heads * hd;
        let eps = tc.rms_norm_eps;

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            1,
            d,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.linear_weight_fwd(
            batch,
            B::reborrow(norm_buf),
            q_proj,
            B::reborrow(q_buf),
            1,
            q_dim,
            d,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(q_buf),
            Some(layer.q_norm.view()),
            B::reborrow(q_buf),
            n_heads,
            hd,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.rope_half(
            batch,
            B::reborrow(q_buf),
            last_pos_ids,
            cos_tbl,
            sin_tbl,
            1,
            n_heads,
            hd,
        )?;
        batch.barrier()?;

        self.kernels.prefix_bidir_sdpa(
            batch,
            q_buf,
            k_src,
            v_src,
            B::reborrow(attn_out),
            PrefixBidirSdpaParams {
                q_len: 1,
                kv_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                split: 0,
                scale: 1.0,
                _pad: 0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, 1,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_non_shared_layer_batched(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        qkv_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        kq_dst: B::View<'_>,
        vq_dst: B::View<'_>,
        cache_kv_dst: Option<(B::View<'_>, B::View<'_>, u32)>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        q_pos_ids: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        state_len: u32,
        total_q: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let eps = tc.rms_norm_eps;

        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(StrandsDeciderError::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let qkv_dim = (n_heads + if *k_eq_v { kv_heads } else { 2 * kv_heads }) * hd;

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            total_q,
            d,
            eps,
        )?;
        batch.barrier()?;

        self.kernels.linear_weight_fwd(
            batch,
            B::reborrow(norm_buf),
            qkv_proj,
            B::reborrow(qkv_buf),
            total_q,
            qkv_dim,
            d,
        )?;
        batch.barrier()?;

        self.kernels.qkv_norm_rope_split(
            batch,
            qkv_buf,
            layer.q_norm.view(),
            k_norm.view(),
            q_pos_ids,
            cos_tbl,
            sin_tbl,
            B::reborrow(q_buf),
            B::reborrow(kq_dst),
            B::reborrow(vq_dst),
            QkvNormRopeSplitParams {
                s: total_q,
                n_heads,
                kv_heads,
                head_dim: hd,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        if let Some((ck_dst, cv_dst, n_state_rows)) = cache_kv_dst {
            let width = kv_heads * hd;
            self.kernels.scatter_rows(
                batch,
                B::reborrow(kq_dst),
                ck_dst,
                n_state_rows,
                width,
                0,
            )?;
            self.kernels.scatter_rows(
                batch,
                B::reborrow(vq_dst),
                cv_dst,
                n_state_rows,
                width,
                0,
            )?;
        }

        self.kernels.shared_prefix_sdpa(
            batch,
            q_buf,
            k_state,
            v_state,
            kq_dst,
            vq_dst,
            q_owner,
            q_starts,
            q_lens,
            B::reborrow(attn_out),
            SharedPrefixSdpaParams {
                total_q_tokens: total_q,
                state_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                scale: 1.0,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, total_q,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_shared_layer_batched(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        k_q: B::View<'_>,
        v_q: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        last_pos_ids: B::View<'_>,
        last_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        state_len: u32,
        num_q: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let q_dim = n_heads * hd;
        let eps = tc.rms_norm_eps;

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            num_q,
            d,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.linear_weight_fwd(
            batch,
            B::reborrow(norm_buf),
            q_proj,
            B::reborrow(q_buf),
            num_q,
            q_dim,
            d,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(q_buf),
            Some(layer.q_norm.view()),
            B::reborrow(q_buf),
            num_q * n_heads,
            hd,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.rope_half(
            batch,
            B::reborrow(q_buf),
            last_pos_ids,
            cos_tbl,
            sin_tbl,
            num_q,
            n_heads,
            hd,
        )?;
        batch.barrier()?;

        self.kernels.shared_prefix_sdpa(
            batch,
            q_buf,
            k_state,
            v_state,
            k_q,
            v_q,
            last_owner,
            q_starts,
            q_lens,
            B::reborrow(attn_out),
            SharedPrefixSdpaParams {
                total_q_tokens: num_q,
                state_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                scale: 1.0,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, num_q,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_post_attn_ffn_ple(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let q_dim = (tc.num_attention_heads * layer.head_dim) as u32;
        let inter = layer.inter_dim as u32;
        let ple_dim = tc.hidden_size_per_layer_input as u32;
        let eps = tc.rms_norm_eps;
        let total_d = seq_len * d;

        // Post-attention projection + post_attn_layernorm + fused residual_add + pre_ff_layernorm
        self.kernels.linear_weight_fwd(
            batch,
            attn_out,
            &layer.o_proj,
            B::reborrow(o_out),
            seq_len,
            d,
            q_dim,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(o_out),
            Some(layer.post_attention_layernorm.view()),
            B::reborrow(o_out),
            seq_len,
            d,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.residual_add_rmsnorm(
            batch,
            B::reborrow(hidden),
            B::reborrow(o_out),
            layer.pre_feedforward_layernorm.view(),
            B::reborrow(norm_buf),
            seq_len,
            d,
            eps,
            1.0,
        )?;
        batch.barrier()?;

        // Fused gate+up projection -> split GeGLU -> down projection -> post_ff_layernorm
        self.kernels.linear_weight_fwd(
            batch,
            norm_buf,
            &layer.gate_up_proj,
            B::reborrow(gate_up),
            seq_len,
            inter * 2,
            d,
        )?;
        batch.barrier()?;
        self.kernels
            .geglu_split(batch, gate_up, B::reborrow(ff_mid), seq_len, inter)?;
        batch.barrier()?;
        self.kernels.linear_weight_fwd(
            batch,
            ff_mid,
            &layer.down_proj,
            B::reborrow(o_out),
            seq_len,
            d,
            inter,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(o_out),
            Some(layer.post_feedforward_layernorm.view()),
            B::reborrow(o_out),
            seq_len,
            d,
            eps,
        )?;
        batch.barrier()?;

        if let (Some(lple), Some((ple_in, ple_gate))) = (&layer.ple, ple_view) {
            self.kernels.residual_add_scaled(
                batch,
                B::reborrow(hidden),
                B::reborrow(o_out),
                total_d,
                1.0,
            )?;
            batch.barrier()?;

            self.kernels.linear_weight_fwd(
                batch,
                B::reborrow(hidden),
                &lple.input_gate,
                B::reborrow(ple_gate),
                seq_len,
                ple_dim,
                d,
            )?;
            batch.barrier()?;
            self.kernels.geglu_mul(
                batch,
                B::reborrow(ple_gate),
                ple_in,
                B::reborrow(ple_gate),
                seq_len * ple_dim,
            )?;
            batch.barrier()?;
            self.kernels.linear_weight_fwd(
                batch,
                ple_gate,
                &lple.projection,
                B::reborrow(o_out),
                seq_len,
                d,
                ple_dim,
            )?;
            batch.barrier()?;
            self.kernels.rmsnorm(
                batch,
                B::reborrow(o_out),
                Some(lple.post_norm.view()),
                B::reborrow(o_out),
                seq_len,
                d,
                eps,
            )?;
            batch.barrier()?;
            self.kernels
                .residual_add_scaled(batch, hidden, o_out, total_d, layer.layer_scalar)?;
        } else {
            self.kernels
                .residual_add_scaled(batch, hidden, o_out, total_d, layer.layer_scalar)?;
        }
        batch.barrier()?;
        Ok(())
    }
}

fn read_bf16_matrix_bytes(repo: &SafetensorsRepo, name: &str) -> Result<(usize, usize, Vec<u8>)> {
    let (meta, raw) = repo.read_vec(name)?;
    if meta.shape.len() != 2 {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("expected 2D matrix weight, got shape {:?}", meta.shape),
        });
    }
    let (out_dim, in_dim) = (meta.shape[0], meta.shape[1]);
    let bytes = match meta.dtype {
        StDtype::BF16 => raw,
        StDtype::F32 => {
            let mut out = Vec::with_capacity(out_dim * in_dim * 2);
            for &b in raw.as_chunks::<4>().0 {
                out.extend_from_slice(
                    &bf16::from_f32(f32::from_le_bytes(b))
                        .to_bits()
                        .to_le_bytes(),
                );
            }
            out
        }
        other => {
            return Err(StrandsDeciderError::Weight {
                name: name.to_owned(),
                reason: format!("unsupported tensor dtype {other:?} (expected BF16 or F32)"),
            });
        }
    };
    Ok((out_dim, in_dim, bytes))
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
    match quant_mode {
        BaseQuantMode::Bf16 => Ok(LinearWeight::Bf16(load_concat_bf16_buf(dev, repo, names)?)),
        BaseQuantMode::Q8 { group_size } | BaseQuantMode::Q4 { group_size } => {
            let bits = if matches!(quant_mode, BaseQuantMode::Q4 { .. }) {
                4
            } else {
                8
            };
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

fn load_bf16_buf<B: Backend>(dev: &B, repo: &SafetensorsRepo, name: &str) -> Result<B::Buffer> {
    let meta = repo.meta(name).ok_or_else(|| StrandsDeciderError::Weight {
        name: name.to_owned(),
        reason: "tensor not found".to_owned(),
    })?;
    match meta.dtype {
        StDtype::BF16 => Ok(repo.load_buffer(dev, name)?.1),
        StDtype::F32 => {
            let (_, raw) = repo.read_vec(name)?;
            let out: Vec<u16> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| bf16::from_f32(f32::from_le_bytes(b)).to_bits())
                .collect();
            Ok(dev.buffer_from_slice(&out)?)
        }
        other => Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported tensor dtype {other:?} (expected BF16 or F32)"),
        }),
    }
}

/// Concatenates multiple row-major BF16/F32 weight matrices along axis 0 into a single contiguous
/// GPU buffer at load time (zero extra VRAM; enables fused QKV & Gate+Up GEMM dispatches).
fn load_concat_bf16_buf<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    names: &[&str],
) -> Result<B::Buffer> {
    let mut total_bytes = 0_usize;
    for &name in names {
        let meta = repo.meta(name).ok_or_else(|| StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: "tensor not found".to_owned(),
        })?;
        let elems: usize = meta.shape.iter().product();
        total_bytes += elems * 2;
    }
    let mut combined = Vec::with_capacity(total_bytes);
    for &name in names {
        let (meta, raw) = repo.read_vec(name)?;
        match meta.dtype {
            StDtype::BF16 => combined.extend_from_slice(&raw),
            StDtype::F32 => {
                for &b in raw.as_chunks::<4>().0 {
                    let bits = bf16::from_f32(f32::from_le_bytes(b))
                        .to_bits()
                        .to_le_bytes();
                    combined.extend_from_slice(&bits);
                }
            }
            other => {
                return Err(StrandsDeciderError::Weight {
                    name: name.to_owned(),
                    reason: format!("unsupported tensor dtype {other:?} (expected BF16 or F32)"),
                });
            }
        }
    }
    Ok(dev.buffer_from_slice(&combined)?)
}

fn load_bf16_vec(repo: &SafetensorsRepo, name: &str) -> Result<Vec<bf16>> {
    let (meta, raw) = repo.read_vec(name)?;
    match meta.dtype {
        StDtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect()),
        StDtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| bf16::from_f32(f32::from_le_bytes(b)))
            .collect()),
        other => Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported tensor dtype {other:?} (expected BF16 or F32)"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::{CachedStateKv, StateCacheKey, StateKvCache};
    use crate::vision::PreparedImage;

    fn dummy_entry(bytes: usize) -> CachedStateKv<()> {
        CachedStateKv {
            k: Vec::new(),
            v: Vec::new(),
            sl_state_src: 0,
            fl_state_src: 0,
            bytes,
            last_used: 0,
        }
    }

    #[test]
    fn test_should_distinguish_state_cache_keys_by_tokens_and_images() {
        let k1 = StateCacheKey::compute(&[1, 2, 3], &[]);
        let k1_dup = StateCacheKey::compute(&[1, 2, 3], &[]);
        let k2 = StateCacheKey::compute(&[1, 2, 4], &[]);
        assert_eq!(k1, k1_dup);
        assert_ne!(k1, k2);

        let img_a = PreparedImage {
            patches_bf16: vec![bf16::from_f32(0.5); 4],
            patch_w: 2,
            patch_h: 2,
            num_soft_tokens: 1,
            span_start: 1,
        };
        let mut img_b = img_a.clone();
        img_b.patches_bf16[3] = bf16::from_f32(-0.5);
        assert_ne!(
            StateCacheKey::compute(&[1, 2, 3], std::slice::from_ref(&img_a)),
            StateCacheKey::compute(&[1, 2, 3], std::slice::from_ref(&img_b))
        );
        assert_ne!(
            StateCacheKey::compute(&[1, 2, 3], std::slice::from_ref(&img_a)),
            StateCacheKey::compute(&[1, 2, 3], &[])
        );
    }

    #[test]
    fn test_should_evict_lru_entries_within_byte_and_count_budgets() {
        let mut cache = StateKvCache::<()>::new(200, 2);
        let ka = StateCacheKey::compute(&[1], &[]);
        let kb = StateCacheKey::compute(&[2], &[]);
        let kc = StateCacheKey::compute(&[3], &[]);
        let k_big = StateCacheKey::compute(&[4], &[]);

        // Oversized entry is rejected cleanly without disturbing existing entries.
        cache.insert(k_big.clone(), dummy_entry(500));
        assert_eq!(cache.entries.len(), 0);
        assert_eq!(cache.total_bytes, 0);

        cache.insert(ka.clone(), dummy_entry(80));
        cache.insert(kb.clone(), dummy_entry(80));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.total_bytes, 160);

        // Touch `ka` so `kb` becomes the LRU victim.
        assert!(cache.get(&ka).is_some());

        // Inserting `kc` exceeds both byte (160 + 80 > 200) and count (max 2) limits -> evicts
        // `kb`.
        cache.insert(kc.clone(), dummy_entry(80));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.total_bytes, 160);
        assert!(cache.get(&ka).is_some());
        assert!(cache.get(&kb).is_none());
        assert!(cache.get(&kc).is_some());

        cache.clear();
        assert_eq!(cache.entries.len(), 0);
        assert_eq!(cache.total_bytes, 0);
    }
}
