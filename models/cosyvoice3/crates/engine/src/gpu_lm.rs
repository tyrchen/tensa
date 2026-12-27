//! GPU-resident `CosyVoice3LM` (Qwen2.5-0.5B) on `CosyGpuRuntime<B>` (`clade:DES-526`,
//! `clade:REV-64` Phase 6).
//!
//! Keeps all 24 Qwen2 layers (packed Q4/Q8 or BF16 fused QKV, O, Gate, Up, Down) and the
//! `llm_decoder` speech head resident in GPU VRAM. When `head_dim` is a multiple of 64 (the
//! production Qwen2.5-0.5B geometry `head_dim = 64`), all 24 layers + final RMSNorm + `llm_decoder`
//! execute inside a **single GPU command buffer** with GPU-resident BF16 KV pools and zero
//! per-layer CPU synchronization.
#![forbid(unsafe_code)]

use std::{
    any::Any,
    fmt,
    sync::{Arc, Mutex},
};

use tensa_core::{
    ARENA_ALIGN, Backend, CommandList as _, DeviceBuffer as _, Placement, ScratchArena,
};
use tensa_ops::{InferCausalAttnParams, InferNormParams, InferQkRopeParams, InferSwiGluParams};

use crate::{
    config::{CosyVoice3Config, LlmConfig},
    error::{CosyVoice3Error, Result},
    gpu::{CosyGpuRuntime, GpuKvState, GpuLinear},
    lm::LmKvCache,
    weights::WeightStore,
};

/// Default pre-allocated GPU KV pool capacity per layer (covers prompt + 2500 speech tokens).
const GPU_KV_MAX_SEQ: usize = 4_096;

struct GpuQwen2Layer<B: Backend> {
    input_ln_w: B::Buffer,
    qkv_proj: GpuLinear<B>,
    o_proj: GpuLinear<B>,
    post_ln_w: B::Buffer,
    gate_up_proj: GpuLinear<B>,
    down_proj: GpuLinear<B>,
}

struct GpuLmKvPool<B: Backend> {
    k_pools: Vec<B::Buffer>,
    v_pools: Vec<B::Buffer>,
    max_seq: usize,
    seq_len: usize,
}

impl<B: Backend> fmt::Debug for GpuLmKvPool<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuLmKvPool")
            .field("layers", &self.k_pools.len())
            .field("max_seq", &self.max_seq)
            .field("seq_len", &self.seq_len)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GpuKvState for GpuLmKvPool<B> {
    fn reset(&mut self) {
        self.seq_len = 0;
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// GPU-resident Qwen2.5-0.5B semantic LM + speech projection head.
pub struct GpuCosyVoice3Lm<B: Backend> {
    gpu: Arc<CosyGpuRuntime<B>>,
    cfg: LlmConfig,
    layers: Vec<GpuQwen2Layer<B>>,
    final_norm_w: B::Buffer,
    llm_decoder: GpuLinear<B>,
    initial_kv_cap: usize,
    scratch: Mutex<Option<ScratchArena<B>>>,
}

impl<B: Backend> fmt::Debug for GpuCosyVoice3Lm<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuCosyVoice3Lm")
            .field("layers", &self.layers.len())
            .field("hidden", &self.cfg.qwen2.hidden_size)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GpuCosyVoice3Lm<B> {
    /// Uploads Qwen2.5-0.5B backbone layers and `llm_decoder` directly into GPU VRAM, keeping
    /// MLX Q4/Q8 weights packed without host dequantization.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on missing tensors, shape mismatch, or device upload failure.
    pub fn from_weights(
        gpu: Arc<CosyGpuRuntime<B>>,
        store: &WeightStore,
        root_cfg: &CosyVoice3Config,
    ) -> Result<Self> {
        let cfg = &root_cfg.llm;
        let q = &cfg.qwen2;
        let d = q.hidden_size;
        let inter = q.intermediate_size;
        let hd = d / q.num_attention_heads;
        let kv_dim = q.num_key_value_heads * hd;
        let speech_rows = cfg.speech_token_size + cfg.extended_vocab_size;

        let decoder_prefix = if store.contains("llm.llm_decoder.weight") {
            "llm.llm_decoder"
        } else {
            "llm_decoder"
        };
        let dec_raw = store.get_linear_raw(decoder_prefix, speech_rows, d, root_cfg)?;
        let dec_bias_key = format!("{decoder_prefix}.bias");
        let dec_bias = if store.contains(&dec_bias_key) {
            Some(load_1d(store, &dec_bias_key, speech_rows)?)
        } else {
            None
        };
        let llm_decoder = GpuLinear::upload(&gpu, dec_raw, speech_rows, d, dec_bias.as_deref())?;

        let final_norm_w = gpu.upload_bf16_from_f32(&load_1d_any(
            store,
            &["qwen2.model.norm.weight", "llm.model.model.norm.weight"],
            d,
        )?)?;

        let mut layers = Vec::with_capacity(q.num_hidden_layers);
        for i in 0..q.num_hidden_layers {
            let pfx = if store.contains(&format!("qwen2.model.layers.{i}.input_layernorm.weight")) {
                format!("qwen2.model.layers.{i}")
            } else {
                format!("llm.model.model.layers.{i}")
            };
            let input_ln_w = gpu.upload_bf16_from_f32(&load_1d(
                store,
                &format!("{pfx}.input_layernorm.weight"),
                d,
            )?)?;
            let q_raw = store.get_linear_raw(&format!("{pfx}.self_attn.q_proj"), d, d, root_cfg)?;
            let k_raw =
                store.get_linear_raw(&format!("{pfx}.self_attn.k_proj"), kv_dim, d, root_cfg)?;
            let v_raw =
                store.get_linear_raw(&format!("{pfx}.self_attn.v_proj"), kv_dim, d, root_cfg)?;
            let mut qkv_b = Vec::with_capacity(d + 2 * kv_dim);
            qkv_b.extend_from_slice(&load_1d(store, &format!("{pfx}.self_attn.q_proj.bias"), d)?);
            qkv_b.extend_from_slice(&load_1d(
                store,
                &format!("{pfx}.self_attn.k_proj.bias"),
                kv_dim,
            )?);
            qkv_b.extend_from_slice(&load_1d(
                store,
                &format!("{pfx}.self_attn.v_proj.bias"),
                kv_dim,
            )?);
            let qkv_proj = GpuLinear::upload_fused_triple(
                &gpu,
                (q_raw, d),
                (k_raw, kv_dim),
                (v_raw, kv_dim),
                d,
                Some(&qkv_b),
            )?;

            let o_raw = store.get_linear_raw(&format!("{pfx}.self_attn.o_proj"), d, d, root_cfg)?;
            let o_proj = GpuLinear::upload(&gpu, o_raw, d, d, None)?;
            let post_ln_w = gpu.upload_bf16_from_f32(&load_1d(
                store,
                &format!("{pfx}.post_attention_layernorm.weight"),
                d,
            )?)?;
            let gate_raw =
                store.get_linear_raw(&format!("{pfx}.mlp.gate_proj"), inter, d, root_cfg)?;
            let up_raw = store.get_linear_raw(&format!("{pfx}.mlp.up_proj"), inter, d, root_cfg)?;
            let gate_up_proj =
                GpuLinear::upload_fused_pair(&gpu, (gate_raw, inter), (up_raw, inter), d, None)?;
            let down_raw =
                store.get_linear_raw(&format!("{pfx}.mlp.down_proj"), d, inter, root_cfg)?;
            let down_proj = GpuLinear::upload(&gpu, down_raw, d, inter, None)?;

            layers.push(GpuQwen2Layer {
                input_ln_w,
                qkv_proj,
                o_proj,
                post_ln_w,
                gate_up_proj,
                down_proj,
            });
        }

        Ok(Self {
            gpu,
            cfg: cfg.clone(),
            layers,
            final_norm_w,
            llm_decoder,
            initial_kv_cap: GPU_KV_MAX_SEQ,
            scratch: Mutex::new(None),
        })
    }

    /// Appends all GPU weight buffers owned by this LM into `out` for `ResidencySet` wiring.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        out.push(&self.final_norm_w);
        self.llm_decoder.collect_buffers(out);
        for layer in &self.layers {
            out.push(&layer.input_ln_w);
            layer.qkv_proj.collect_buffers(out);
            layer.o_proj.collect_buffers(out);
            out.push(&layer.post_ln_w);
            layer.gate_up_proj.collect_buffers(out);
            layer.down_proj.collect_buffers(out);
        }
    }

    /// Overrides the initial GPU KV pool sequence capacity (the pool grows transparently on GPU
    /// up to `qwen2.max_position_embeddings` when a session exceeds this initial capacity).
    #[must_use]
    pub fn with_initial_kv_capacity(mut self, capacity: usize) -> Self {
        self.initial_kv_cap = capacity.max(1);
        self
    }

    /// Projects a hidden state `[hidden_size]` through the GPU-resident `llm_decoder`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on dimension mismatch or GPU dispatch failure.
    pub fn project_logits(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        let d = self.cfg.qwen2.hidden_size;
        if hidden.len() != d {
            return Err(CosyVoice3Error::validation(
                "hidden",
                format!("expected len {d}, got {}", hidden.len()),
            ));
        }
        self.llm_decoder.forward_f32(&self.gpu, hidden, 1)
    }

    /// Runs Qwen2.5-0.5B prefill/decode on GPU and returns `(last_hidden, speech_logits)`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on invalid sequence lengths or backend dispatch failure.
    pub fn forward_and_logits(
        &self,
        kv: &mut LmKvCache,
        embeds: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let q = &self.cfg.qwen2;
        let d = q.hidden_size;
        if embeds.is_empty() || !embeds.len().is_multiple_of(d) {
            return Err(CosyVoice3Error::validation(
                "embeds",
                format!("expected non-empty multiple of {d}, got {}", embeds.len()),
            ));
        }
        let m = embeds.len() / d;
        let hd = d / q.num_attention_heads;
        let hard_max_seq = q.max_position_embeddings.max(1);
        let required_seq = kv
            .seq_len
            .checked_add(m)
            .ok_or_else(|| CosyVoice3Error::validation("embeds", "KV sequence length overflow"))?;
        if required_seq > hard_max_seq {
            return Err(CosyVoice3Error::validation(
                "embeds",
                format!(
                    "KV sequence length {required_seq} exceeds max_position_embeddings \
                     ({hard_max_seq})"
                ),
            ));
        }

        // Dispatch strictly on static head geometry so a live session never switches between
        // GPU-resident KV pools and CPU `kv.layers`.
        if hd >= 64 && hd.is_multiple_of(64) {
            self.forward_single_batch_gpu(kv, embeds, m, required_seq, hard_max_seq)
        } else {
            self.forward_small_head_dim_gpu(kv, embeds, m)
        }
    }

    /// Full single-command-buffer GPU path (`head_dim % 64 == 0`, e.g. production Qwen2.5-0.5B).
    fn forward_single_batch_gpu(
        &self,
        kv: &mut LmKvCache,
        embeds: &[f32],
        m: usize,
        required_seq: usize,
        hard_max_seq: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let q = &self.cfg.qwen2;
        let d = q.hidden_size;
        let inter = q.intermediate_size;
        let n_heads = q.num_attention_heads;
        let n_kv = q.num_key_value_heads;
        let hd = d / n_heads;
        let kv_dim = n_kv * hd;
        let qkv_dim = d + 2 * kv_dim;
        let speech_rows = self.cfg.speech_token_size + self.cfg.extended_vocab_size;

        let start_pos = kv.seq_len;
        let pool = self.ensure_gpu_kv_pool(kv, required_seq, hard_max_seq, kv_dim)?;

        let x_buf = self.gpu.upload_bf16_from_f32(embeds)?;
        let need_arena = align_up(m * d * 2)
            + align_up(m * qkv_dim * 2)
            + align_up(m * d * 2)
            + align_up(m * d * 2)
            + align_up(m * 2 * inter * 2)
            + align_up(m * inter * 2)
            + ARENA_ALIGN * 4;
        let mut guard = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let needs_alloc = guard
            .as_ref()
            .is_none_or(|a| a.capacity_bytes() < need_arena);
        if needs_alloc {
            *guard = Some(ScratchArena::new(
                self.gpu.backend().as_ref(),
                need_arena,
                Placement::Device,
            )?);
        }
        let arena = guard
            .as_mut()
            .ok_or_else(|| CosyVoice3Error::Audio("LM ScratchArena unavailable".to_owned()))?;
        arena.reset();
        let norm_slot = arena.reserve(m * d * 2)?;
        let qkv_slot = arena.reserve(m * qkv_dim * 2)?;
        let q_slot = arena.reserve(m * d * 2)?;
        let attn_slot = arena.reserve(m * d * 2)?;
        let gate_up_slot = arena.reserve(m * 2 * inter * 2)?;
        let act_slot = arena.reserve(m * inter * 2)?;
        let last_norm_buf = self.gpu.alloc_host_bf16(d)?;
        let logits_buf = self.gpu.alloc_host_bf16(speech_rows)?;

        let positions: Vec<u32> = (start_pos..start_pos + m).map(|p| p as u32).collect();
        let pos_buf = self.gpu.upload_u32(&positions)?;
        #[allow(clippy::cast_precision_loss)]
        let attn_scale = 1.0_f32 / (hd as f32).sqrt();

        let mut batch = self.gpu.backend().begin_batch()?;
        for (li, layer) in self.layers.iter().enumerate() {
            self.gpu.infer().rms_norm(
                &mut batch,
                x_buf.view(),
                layer.input_ln_w.view(),
                arena.view(norm_slot)?,
                InferNormParams {
                    m: m as u32,
                    d: d as u32,
                    eps: q.rms_norm_eps,
                },
            )?;
            layer.qkv_proj.encode_bf16(
                &self.gpu,
                &mut batch,
                arena.view(norm_slot)?,
                arena.view(qkv_slot)?,
                m,
                false,
                false,
            )?;
            self.gpu.infer().qk_norm_rope_scatter_kv(
                &mut batch,
                arena.view(qkv_slot)?,
                self.gpu.zero_view(),
                self.gpu.zero_view(),
                pos_buf.view(),
                pos_buf.view(),
                arena.view(q_slot)?,
                pool.k_pools[li].view(),
                pool.v_pools[li].view(),
                InferQkRopeParams {
                    m: m as u32,
                    n_heads: n_heads as u32,
                    n_kv: n_kv as u32,
                    head_dim: hd as u32,
                    eps: q.rms_norm_eps,
                    rope_theta: q.rope_theta,
                    has_qk_norm: 0,
                },
            )?;
            self.gpu.infer().causal_gqa_attn(
                &mut batch,
                arena.view(q_slot)?,
                pool.k_pools[li].view(),
                pool.v_pools[li].view(),
                arena.view(attn_slot)?,
                InferCausalAttnParams {
                    m: m as u32,
                    start_pos: start_pos as u32,
                    n_heads: n_heads as u32,
                    n_kv: n_kv as u32,
                    head_dim: hd as u32,
                    scale: attn_scale,
                },
            )?;
            layer.o_proj.encode_bf16(
                &self.gpu,
                &mut batch,
                arena.view(attn_slot)?,
                x_buf.view(),
                m,
                false,
                true,
            )?;

            self.gpu.infer().rms_norm(
                &mut batch,
                x_buf.view(),
                layer.post_ln_w.view(),
                arena.view(norm_slot)?,
                InferNormParams {
                    m: m as u32,
                    d: d as u32,
                    eps: q.rms_norm_eps,
                },
            )?;
            layer.gate_up_proj.encode_bf16(
                &self.gpu,
                &mut batch,
                arena.view(norm_slot)?,
                arena.view(gate_up_slot)?,
                m,
                false,
                false,
            )?;
            self.gpu.infer().swiglu_split(
                &mut batch,
                arena.view(gate_up_slot)?,
                arena.view(act_slot)?,
                InferSwiGluParams {
                    m: m as u32,
                    inter: inter as u32,
                },
            )?;
            layer.down_proj.encode_bf16(
                &self.gpu,
                &mut batch,
                arena.view(act_slot)?,
                x_buf.view(),
                m,
                false,
                true,
            )?;
        }

        let last_row = x_buf.slice((m - 1) * d * 2, d * 2)?;
        self.gpu.infer().rms_norm(
            &mut batch,
            last_row,
            self.final_norm_w.view(),
            last_norm_buf.view(),
            InferNormParams {
                m: 1,
                d: d as u32,
                eps: q.rms_norm_eps,
            },
        )?;
        self.llm_decoder.encode_bf16(
            &self.gpu,
            &mut batch,
            last_norm_buf.view(),
            logits_buf.view(),
            1,
            false,
            false,
        )?;
        batch.commit_and_wait()?;

        pool.seq_len = start_pos + m;
        kv.seq_len = start_pos + m;

        let hidden = self.gpu.read_bf16_as_f32(&last_norm_buf, d)?;
        let logits = self.gpu.read_bf16_as_f32(&logits_buf, speech_rows)?;
        Ok((hidden, logits))
    }

    /// GPU-accelerated fallback for tiny synthetic configs where `head_dim < 64` (cannot invoke
    /// `qk_norm_rope_scatter_kv` whose kernel requires `head_dim % 64 == 0`).
    fn forward_small_head_dim_gpu(
        &self,
        kv: &mut LmKvCache,
        embeds: &[f32],
        m: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let q = &self.cfg.qwen2;
        let d = q.hidden_size;
        let inter = q.intermediate_size;
        let n_heads = q.num_attention_heads;
        let n_kv = q.num_key_value_heads;
        let hd = d / n_heads;
        let kv_dim = n_kv * hd;
        let qkv_dim = d + 2 * kv_dim;
        let speech_rows = self.cfg.speech_token_size + self.cfg.extended_vocab_size;
        let start_pos = kv.seq_len;
        let gqa_ratio = n_heads / n_kv;
        #[allow(clippy::cast_precision_loss)]
        let attn_scale = 1.0_f32 / (hd as f32).sqrt();

        let mut x_buf = self.gpu.upload_bf16_from_f32(embeds)?;
        let norm_buf = self.gpu.alloc_device_bf16(m * d)?;
        let qkv_buf = self.gpu.alloc_host_bf16(m * qkv_dim)?;
        let gate_up_buf = self.gpu.alloc_device_bf16(m * 2 * inter)?;
        let act_buf = self.gpu.alloc_device_bf16(m * inter)?;

        for (li, layer) in self.layers.iter().enumerate() {
            let mut b1 = self.gpu.backend().begin_batch()?;
            self.gpu.infer().rms_norm(
                &mut b1,
                x_buf.view(),
                layer.input_ln_w.view(),
                norm_buf.view(),
                InferNormParams {
                    m: m as u32,
                    d: d as u32,
                    eps: q.rms_norm_eps,
                },
            )?;
            layer.qkv_proj.encode_bf16(
                &self.gpu,
                &mut b1,
                norm_buf.view(),
                qkv_buf.view(),
                m,
                false,
                false,
            )?;
            b1.commit_and_wait()?;

            let qkv_host = self.gpu.read_bf16_as_f32(&qkv_buf, m * qkv_dim)?;
            let mut q_mat = vec![0.0_f32; m * d];
            let mut k_mat = vec![0.0_f32; m * kv_dim];
            let mut v_mat = vec![0.0_f32; m * kv_dim];
            for row in 0..m {
                let src = &qkv_host[row * qkv_dim..(row + 1) * qkv_dim];
                q_mat[row * d..(row + 1) * d].copy_from_slice(&src[..d]);
                k_mat[row * kv_dim..(row + 1) * kv_dim].copy_from_slice(&src[d..d + kv_dim]);
                v_mat[row * kv_dim..(row + 1) * kv_dim].copy_from_slice(&src[d + kv_dim..]);
            }
            apply_rope_neox(&mut q_mat, m, n_heads, hd, start_pos, q.rope_theta);
            apply_rope_neox(&mut k_mat, m, n_kv, hd, start_pos, q.rope_theta);

            let layer_kv = &mut kv.layers[li];
            layer_kv.k.extend_from_slice(&k_mat);
            layer_kv.v.extend_from_slice(&v_mat);
            let total_kv = start_pos + m;

            let mut attn_out = vec![0.0_f32; m * d];
            for ti in 0..m {
                let attend_end = start_pos + ti + 1;
                for h in 0..n_heads {
                    let kvh = h / gqa_ratio;
                    let q_slice = &q_mat[ti * d + h * hd..ti * d + (h + 1) * hd];
                    let mut scores = Vec::with_capacity(attend_end);
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..attend_end.min(total_kv) {
                        let k_slice =
                            &layer_kv.k[s * kv_dim + kvh * hd..s * kv_dim + (kvh + 1) * hd];
                        let mut dot = 0.0_f32;
                        for (&qv, &kvv) in q_slice.iter().zip(k_slice) {
                            dot = qv.mul_add(kvv, dot);
                        }
                        let sc = dot * attn_scale;
                        max_s = max_s.max(sc);
                        scores.push(sc);
                    }
                    let mut sum_e = 0.0_f32;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                    let dst = &mut attn_out[ti * d + h * hd..ti * d + (h + 1) * hd];
                    for (s, &w) in scores.iter().enumerate() {
                        let p = w * inv;
                        let v_slice =
                            &layer_kv.v[s * kv_dim + kvh * hd..s * kv_dim + (kvh + 1) * hd];
                        for (o, &vv) in dst.iter_mut().zip(v_slice) {
                            *o = p.mul_add(vv, *o);
                        }
                    }
                }
            }

            let attn_buf = self.gpu.upload_bf16_from_f32(&attn_out)?;
            let mut b2 = self.gpu.backend().begin_batch()?;
            layer.o_proj.encode_bf16(
                &self.gpu,
                &mut b2,
                attn_buf.view(),
                x_buf.view(),
                m,
                false,
                true,
            )?;
            self.gpu.infer().rms_norm(
                &mut b2,
                x_buf.view(),
                layer.post_ln_w.view(),
                norm_buf.view(),
                InferNormParams {
                    m: m as u32,
                    d: d as u32,
                    eps: q.rms_norm_eps,
                },
            )?;
            layer.gate_up_proj.encode_bf16(
                &self.gpu,
                &mut b2,
                norm_buf.view(),
                gate_up_buf.view(),
                m,
                false,
                false,
            )?;
            self.gpu.infer().swiglu_split(
                &mut b2,
                gate_up_buf.view(),
                act_buf.view(),
                InferSwiGluParams {
                    m: m as u32,
                    inter: inter as u32,
                },
            )?;
            layer.down_proj.encode_bf16(
                &self.gpu,
                &mut b2,
                act_buf.view(),
                x_buf.view(),
                m,
                false,
                true,
            )?;
            b2.commit_and_wait()?;
        }

        let last_norm_buf = self.gpu.alloc_host_bf16(d)?;
        let logits_buf = self.gpu.alloc_host_bf16(speech_rows)?;
        let last_row = x_buf.slice((m - 1) * d * 2, d * 2)?;
        let mut bf = self.gpu.backend().begin_batch()?;
        self.gpu.infer().rms_norm(
            &mut bf,
            last_row,
            self.final_norm_w.view(),
            last_norm_buf.view(),
            InferNormParams {
                m: 1,
                d: d as u32,
                eps: q.rms_norm_eps,
            },
        )?;
        self.llm_decoder.encode_bf16(
            &self.gpu,
            &mut bf,
            last_norm_buf.view(),
            logits_buf.view(),
            1,
            false,
            false,
        )?;
        bf.commit_and_wait()?;
        let _ = &mut x_buf;
        kv.seq_len = start_pos + m;

        let hidden = self.gpu.read_bf16_as_f32(&last_norm_buf, d)?;
        let logits = self.gpu.read_bf16_as_f32(&logits_buf, speech_rows)?;
        Ok((hidden, logits))
    }

    fn ensure_gpu_kv_pool<'a>(
        &self,
        kv: &'a mut LmKvCache,
        required_seq: usize,
        hard_max_seq: usize,
        kv_dim: usize,
    ) -> Result<&'a mut GpuLmKvPool<B>> {
        let needs_init = kv
            .gpu_kv_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<GpuLmKvPool<B>>())
            .is_none();
        if needs_init {
            let cap = self.initial_kv_cap.min(hard_max_seq).max(required_seq);
            let mut k_pools = Vec::with_capacity(self.layers.len());
            let mut v_pools = Vec::with_capacity(self.layers.len());
            for _ in 0..self.layers.len() {
                k_pools.push(self.gpu.alloc_device_bf16(cap * kv_dim)?);
                v_pools.push(self.gpu.alloc_device_bf16(cap * kv_dim)?);
            }
            kv.set_gpu_kv(Box::new(GpuLmKvPool::<B> {
                k_pools,
                v_pools,
                max_seq: cap,
                seq_len: kv.seq_len,
            }));
        }

        let pool = kv
            .gpu_kv_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<GpuLmKvPool<B>>())
            .ok_or_else(|| CosyVoice3Error::Audio("failed to initialize GPU KV pool".to_owned()))?;

        if pool.max_seq < required_seq {
            let new_cap = pool
                .max_seq
                .saturating_mul(2)
                .max(required_seq)
                .min(hard_max_seq);
            let mut new_k_pools = Vec::with_capacity(self.layers.len());
            let mut new_v_pools = Vec::with_capacity(self.layers.len());
            for _ in 0..self.layers.len() {
                new_k_pools.push(self.gpu.alloc_device_bf16(new_cap * kv_dim)?);
                new_v_pools.push(self.gpu.alloc_device_bf16(new_cap * kv_dim)?);
            }
            if pool.seq_len > 0 {
                let used_elems = pool
                    .seq_len
                    .checked_mul(kv_dim)
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| {
                        CosyVoice3Error::validation("embeds", "GPU KV pool element count overflow")
                    })?;
                let mut batch = self.gpu.backend().begin_batch()?;
                for li in 0..self.layers.len() {
                    self.gpu.infer().copy(
                        &mut batch,
                        pool.k_pools[li].view(),
                        new_k_pools[li].view(),
                        used_elems,
                    )?;
                    self.gpu.infer().copy(
                        &mut batch,
                        pool.v_pools[li].view(),
                        new_v_pools[li].view(),
                        used_elems,
                    )?;
                }
                batch.commit_and_wait()?;
            }
            pool.k_pools = new_k_pools;
            pool.v_pools = new_v_pools;
            pool.max_seq = new_cap;
        }
        Ok(pool)
    }
}

const fn align_up(bytes: usize) -> usize {
    let mask = ARENA_ALIGN - 1;
    let clamped = if bytes < 16 { 16 } else { bytes };
    clamped.saturating_add(mask) & !mask
}

#[allow(clippy::cast_precision_loss)]
fn apply_rope_neox(
    x: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    start_pos: usize,
    theta: f32,
) {
    let half = head_dim / 2;
    let stride = n_heads * head_dim;
    for t in 0..seq_len {
        let pos = (start_pos + t) as f32;
        for h in 0..n_heads {
            let base = t * stride + h * head_dim;
            for i in 0..half {
                let freq = 1.0_f32 / theta.powf((2 * i) as f32 / (head_dim as f32));
                let (sin, cos) = (pos * freq).sin_cos();
                let x0 = x[base + i];
                let x1 = x[base + i + half];
                x[base + i] = x0 * cos - x1 * sin;
                x[base + i + half] = x1 * cos + x0 * sin;
            }
        }
    }
}

fn load_1d(store: &WeightStore, key: &str, len: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [len] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{len}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

fn load_1d_any(store: &WeightStore, keys: &[&str], len: usize) -> Result<Vec<f32>> {
    for &k in keys {
        if store.contains(k) {
            return load_1d(store, k, len);
        }
    }
    Err(CosyVoice3Error::weight(
        keys.join(" | "),
        "missing 1D tensor",
    ))
}
