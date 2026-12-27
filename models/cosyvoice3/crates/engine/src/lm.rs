//! `CosyVoice3LM`: Qwen2.5-0.5B autoregressive semantic language model with 6561+200 speech
//! vocabulary, explicit per-session KV cache, and Repetition-Aware Sampling (`ras_sampling`)
//! (`clade:DES-526` §3.1, §8).
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};

use rand::{SeedableRng as _, rngs::StdRng};

use crate::{
    config::{CosyVoice3Config, LlmConfig, Qwen2Config, SamplingConfig},
    error::{CosyVoice3Error, Result},
    gpu::{GpuEngineOps, GpuKvState},
    weights::WeightStore,
};

/// Hard ceiling on generated speech tokens per utterance (~100 s @ 25 Hz) to prevent runaway loops.
pub const HARD_MAX_SPEECH_TOKENS: usize = 2_500;

/// Official Fun-CosyVoice 3.0 FSQ silent/breath token IDs filtered when repeating consecutively
/// (`cosyvoice/cli/model.py::CosyVoice3Model.tts`).
pub const SILENT_SPEECH_TOKENS: &[u32] = &[1, 2, 28, 29, 55, 248, 494, 2241, 2242, 2322, 2323];

/// Maximum consecutive silent tokens kept before suppressing dead pauses (matches upstream `5`).
pub const MAX_CONSECUTIVE_SILENT_TOKENS: usize = 5;

/// Returns `true` if `token` is one of CosyVoice3's FSQ silent/breath token IDs.
#[must_use]
pub fn is_silent_speech_token(token: u32) -> bool {
    SILENT_SPEECH_TOKENS.contains(&token)
}

/// Computes `(min_len, max_len)` speech-token bounds capped safely by [`HARD_MAX_SPEECH_TOKENS`]
/// so oversized text inputs (`> 1,250` tokens at default `min_token_text_ratio = 2.0`) or
/// non-finite ratios can never invert `clamp` bounds and panic.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub(crate) fn compute_speech_token_bounds(
    text_token_len: usize,
    sampling: &SamplingConfig,
) -> (usize, usize) {
    let hard_max_f = HARD_MAX_SPEECH_TOKENS as f32;
    let raw_min = (text_token_len as f32) * sampling.min_token_text_ratio;
    let min_len = if raw_min.is_finite() {
        raw_min.clamp(0.0, hard_max_f) as usize
    } else {
        0
    };
    let raw_max = (text_token_len.max(1) as f32) * sampling.max_token_text_ratio;
    let max_unclamped = if raw_max.is_finite() {
        raw_max.ceil().clamp(1.0, hard_max_f) as usize
    } else {
        HARD_MAX_SPEECH_TOKENS
    };
    let lower = min_len.clamp(1, HARD_MAX_SPEECH_TOKENS);
    let max_len = max_unclamped.clamp(lower, HARD_MAX_SPEECH_TOKENS);
    (min_len, max_len)
}

/// Per-layer key/value cache for autoregressive Qwen2 decoding.
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    /// Cached keys `[seq_len, n_kv_heads * head_dim]`.
    pub k: Vec<f32>,
    /// Cached values `[seq_len, n_kv_heads * head_dim]`.
    pub v: Vec<f32>,
}

/// Complete multi-layer KV cache owned by one synthesis session (strictly isolated per request).
#[derive(Debug)]
pub struct LmKvCache {
    /// Per-layer CPU KV storage (used by CPU reference path and tiny `head_dim < 64` tests).
    pub layers: Vec<LayerKvCache>,
    /// Current cached sequence length in tokens.
    pub seq_len: usize,
    kv_dim: usize,
    gpu_kv: Option<Box<dyn GpuKvState>>,
}

impl LmKvCache {
    /// Allocates an empty KV cache matching `qwen2`.
    #[must_use]
    pub fn new(qwen2: &Qwen2Config) -> Self {
        let head_dim = qwen2.hidden_size / qwen2.num_attention_heads;
        let kv_dim = qwen2.num_key_value_heads * head_dim;
        let layers = (0..qwen2.num_hidden_layers)
            .map(|_| LayerKvCache {
                k: Vec::new(),
                v: Vec::new(),
            })
            .collect();
        Self {
            layers,
            seq_len: 0,
            kv_dim,
            gpu_kv: None,
        }
    }

    /// Resets KV state cleanly between sessions so zero context leaks across requests.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        for layer in &mut self.layers {
            layer.k.clear();
            layer.v.clear();
        }
        if let Some(gpu) = &mut self.gpu_kv {
            gpu.reset();
        }
    }

    /// Borrows the opaque GPU KV pool mutably (if initialized).
    pub fn gpu_kv_mut(&mut self) -> Option<&mut (dyn GpuKvState + 'static)> {
        self.gpu_kv.as_deref_mut()
    }

    /// Attaches an opaque device-resident GPU KV pool owned by this session cache.
    pub fn set_gpu_kv(&mut self, state: Box<dyn GpuKvState>) {
        self.gpu_kv = Some(state);
    }

    /// Returns the KV feature width (`num_key_value_heads * head_dim`).
    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.kv_dim
    }
}

#[derive(Debug, Clone)]
struct Qwen2Layer {
    input_ln_w: Vec<f32>,
    q_w: Vec<f32>,
    q_b: Vec<f32>,
    k_w: Vec<f32>,
    k_b: Vec<f32>,
    v_w: Vec<f32>,
    v_b: Vec<f32>,
    o_w: Vec<f32>,
    post_ln_w: Vec<f32>,
    gate_w: Vec<f32>,
    up_w: Vec<f32>,
    down_w: Vec<f32>,
}

/// Outcome of a single autoregressive speech token generation call.
#[derive(Debug, Clone)]
pub struct LmGenerationOutput {
    /// Generated discrete FSQ speech tokens in `0..speech_token_size`.
    pub speech_tokens: Vec<u32>,
    /// `true` if stopped by hard max-length circuit breaker instead of EOS.
    pub truncated: bool,
}

/// Complete `CosyVoice3LM` (Qwen2.5-0.5B backbone + speech embedding + speech LM head).
#[derive(Debug, Clone)]
pub struct CosyVoice3Lm {
    cfg: LlmConfig,
    embed_tokens: Vec<f32>,     // [vocab_size, hidden_size]
    speech_embedding: Vec<f32>, // [speech_vocab + ext, hidden_size]
    llm_decoder: Vec<f32>,      // [speech_vocab + ext, hidden_size]
    layers: Vec<Qwen2Layer>,
    final_norm_w: Vec<f32>,
}

impl CosyVoice3Lm {
    /// Loads only the text & speech embedding tables on host when the 24 Qwen2 layers and
    /// `llm_decoder` live in GPU VRAM (eliminates duplicate CPU layer weight residency).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] if embedding tensors are missing or malformed.
    pub fn from_embeddings_only(store: &WeightStore, root_cfg: &CosyVoice3Config) -> Result<Self> {
        let cfg = &root_cfg.llm;
        let q = &cfg.qwen2;
        let d = q.hidden_size;
        let speech_rows = cfg.speech_token_size + cfg.extended_vocab_size;
        let embed_tokens = load_2d_any(
            store,
            &[
                "qwen2.model.embed_tokens.weight",
                "llm.model.model.embed_tokens.weight",
            ],
            q.vocab_size,
            d,
        )?;
        let speech_embedding = load_2d_any(
            store,
            &["llm.speech_embedding.weight", "speech_embedding.weight"],
            speech_rows,
            d,
        )?;
        Ok(Self {
            cfg: cfg.clone(),
            embed_tokens,
            speech_embedding,
            llm_decoder: Vec::new(),
            layers: Vec::new(),
            final_norm_w: Vec::new(),
        })
    }

    /// Loads `CosyVoice3LM` weights from a [`WeightStore`].
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] if any required tensor is missing or shape-mismatched.
    pub fn from_weights(store: &WeightStore, root_cfg: &CosyVoice3Config) -> Result<Self> {
        let cfg = &root_cfg.llm;
        let q = &cfg.qwen2;
        let d = q.hidden_size;
        let inter = q.intermediate_size;
        let hd = d / q.num_attention_heads;
        let kv_dim = q.num_key_value_heads * hd;
        let speech_rows = cfg.speech_token_size + cfg.extended_vocab_size;

        let embed_tokens = load_2d_any(
            store,
            &[
                "qwen2.model.embed_tokens.weight",
                "llm.model.model.embed_tokens.weight",
            ],
            q.vocab_size,
            d,
        )?;
        let speech_embedding = load_2d_any(
            store,
            &["llm.speech_embedding.weight", "speech_embedding.weight"],
            speech_rows,
            d,
        )?;
        let llm_decoder = load_2d_any(
            store,
            &["llm.llm_decoder.weight", "llm_decoder.weight"],
            speech_rows,
            d,
        )?;
        let final_norm_w = load_1d_any(
            store,
            &["qwen2.model.norm.weight", "llm.model.model.norm.weight"],
            d,
        )?;

        let mut layers = Vec::with_capacity(q.num_hidden_layers);
        for i in 0..q.num_hidden_layers {
            let pfx = if store.contains(&format!("qwen2.model.layers.{i}.input_layernorm.weight")) {
                format!("qwen2.model.layers.{i}")
            } else {
                format!("llm.model.model.layers.{i}")
            };
            layers.push(Qwen2Layer {
                input_ln_w: load_1d_checked(store, &format!("{pfx}.input_layernorm.weight"), d)?,
                q_w: store.get_linear_f32(&format!("{pfx}.self_attn.q_proj"), d, d, root_cfg)?,
                q_b: load_1d_checked(store, &format!("{pfx}.self_attn.q_proj.bias"), d)?,
                k_w: store.get_linear_f32(
                    &format!("{pfx}.self_attn.k_proj"),
                    kv_dim,
                    d,
                    root_cfg,
                )?,
                k_b: load_1d_checked(store, &format!("{pfx}.self_attn.k_proj.bias"), kv_dim)?,
                v_w: store.get_linear_f32(
                    &format!("{pfx}.self_attn.v_proj"),
                    kv_dim,
                    d,
                    root_cfg,
                )?,
                v_b: load_1d_checked(store, &format!("{pfx}.self_attn.v_proj.bias"), kv_dim)?,
                o_w: store.get_linear_f32(&format!("{pfx}.self_attn.o_proj"), d, d, root_cfg)?,
                post_ln_w: load_1d_checked(
                    store,
                    &format!("{pfx}.post_attention_layernorm.weight"),
                    d,
                )?,
                gate_w: store.get_linear_f32(
                    &format!("{pfx}.mlp.gate_proj"),
                    inter,
                    d,
                    root_cfg,
                )?,
                up_w: store.get_linear_f32(&format!("{pfx}.mlp.up_proj"), inter, d, root_cfg)?,
                down_w: store.get_linear_f32(
                    &format!("{pfx}.mlp.down_proj"),
                    d,
                    inter,
                    root_cfg,
                )?,
            });
        }

        Ok(Self {
            cfg: cfg.clone(),
            embed_tokens,
            speech_embedding,
            llm_decoder,
            layers,
            final_norm_w,
        })
    }

    /// Borrows the LM configuration.
    #[must_use]
    pub const fn config(&self) -> &LlmConfig {
        &self.cfg
    }

    /// Looks up a text token embedding vector of length `hidden_size`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] if `token_id >= vocab_size`.
    pub fn text_embed(&self, token_id: u32) -> Result<&[f32]> {
        let d = self.cfg.qwen2.hidden_size;
        let idx = token_id as usize;
        if idx >= self.cfg.qwen2.vocab_size {
            return Err(CosyVoice3Error::validation(
                "text_token_id",
                format!(
                    "token {token_id} out of vocab range {}",
                    self.cfg.qwen2.vocab_size
                ),
            ));
        }
        Ok(&self.embed_tokens[idx * d..(idx + 1) * d])
    }

    /// Looks up a speech/control token embedding vector of length `hidden_size`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] if `speech_id >= speech_token_size +
    /// extended_vocab`.
    pub fn speech_embed(&self, speech_id: u32) -> Result<&[f32]> {
        let d = self.cfg.qwen2.hidden_size;
        let total = self.cfg.speech_token_size + self.cfg.extended_vocab_size;
        let idx = speech_id as usize;
        if idx >= total {
            return Err(CosyVoice3Error::validation(
                "speech_token_id",
                format!("speech token {speech_id} out of range {total}"),
            ));
        }
        Ok(&self.speech_embedding[idx * d..(idx + 1) * d])
    }

    /// Runs `seq_len` embedding vectors `[seq_len, hidden_size]` through all Qwen2 layers,
    /// appending to `kv`, and returns the final hidden vector `[hidden_size]` of the last token.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] if `embeds` is empty or misaligned.
    pub fn forward_embeddings(&self, kv: &mut LmKvCache, embeds: &[f32]) -> Result<Vec<f32>> {
        let d = self.cfg.qwen2.hidden_size;
        if embeds.is_empty() || !embeds.len().is_multiple_of(d) {
            return Err(CosyVoice3Error::validation(
                "lm_embeds",
                format!(
                    "embeds len {} must be positive multiple of {d}",
                    embeds.len()
                ),
            ));
        }
        let seq_len = embeds.len() / d;
        let start_pos = kv.seq_len;
        let mut hidden = embeds.to_vec();
        let n_heads = self.cfg.qwen2.num_attention_heads;
        let n_kv = self.cfg.qwen2.num_key_value_heads;
        let hd = d / n_heads;
        let kv_dim = n_kv * hd;
        let inter = self.cfg.qwen2.intermediate_size;
        let gqa_ratio = n_heads / n_kv;
        let scale = 1.0_f32 / (hd as f32).sqrt();

        for (li, layer) in self.layers.iter().enumerate() {
            let normed = rms_norm(
                &hidden,
                &layer.input_ln_w,
                seq_len,
                d,
                self.cfg.qwen2.rms_norm_eps,
            );
            let mut q = linear(&normed, &layer.q_w, Some(&layer.q_b), seq_len, d, d);
            let mut k = linear(&normed, &layer.k_w, Some(&layer.k_b), seq_len, d, kv_dim);
            let v = linear(&normed, &layer.v_w, Some(&layer.v_b), seq_len, d, kv_dim);

            apply_rope_offset(
                &mut q,
                seq_len,
                n_heads,
                hd,
                start_pos,
                self.cfg.qwen2.rope_theta,
            );
            apply_rope_offset(
                &mut k,
                seq_len,
                n_kv,
                hd,
                start_pos,
                self.cfg.qwen2.rope_theta,
            );

            let lkv = &mut kv.layers[li];
            lkv.k.extend_from_slice(&k);
            lkv.v.extend_from_slice(&v);
            let total_k = start_pos + seq_len;

            // Causal GQA attention
            let mut attn_out = vec![0.0_f32; seq_len * d];
            for ti in 0..seq_len {
                let q_pos = start_pos + ti;
                let max_k = (q_pos + 1).min(total_k);
                let mut scores = vec![0.0_f32; max_k];
                for h in 0..n_heads {
                    let kvh = h / gqa_ratio;
                    let q_off = ti * d + h * hd;
                    let mut max_s = f32::NEG_INFINITY;
                    for (kj, slot) in scores.iter_mut().enumerate().take(max_k) {
                        let k_off = kj * kv_dim + kvh * hd;
                        let mut dot = 0.0_f32;
                        for di in 0..hd {
                            dot = q[q_off + di].mul_add(lkv.k[k_off + di], dot);
                        }
                        let s = dot * scale;
                        max_s = max_s.max(s);
                        *slot = s;
                    }
                    let mut sum_e = 0.0_f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_e += *s;
                    }
                    let inv = 1.0_f32 / sum_e.max(1e-12);
                    for di in 0..hd {
                        let mut acc = 0.0_f32;
                        for (kj, &sc) in scores.iter().enumerate().take(max_k) {
                            let v_off = kj * kv_dim + kvh * hd;
                            acc = (sc * inv).mul_add(lkv.v[v_off + di], acc);
                        }
                        attn_out[q_off + di] = acc;
                    }
                }
            }

            let o_proj = linear(&attn_out, &layer.o_w, None, seq_len, d, d);
            for (h_slot, &o_val) in hidden.iter_mut().zip(&o_proj) {
                *h_slot += o_val;
            }

            let post = rms_norm(
                &hidden,
                &layer.post_ln_w,
                seq_len,
                d,
                self.cfg.qwen2.rms_norm_eps,
            );
            let gate = linear(&post, &layer.gate_w, None, seq_len, d, inter);
            let up = linear(&post, &layer.up_w, None, seq_len, d, inter);
            let mut swiglu = vec![0.0_f32; seq_len * inter];
            for i in 0..swiglu.len() {
                let g = gate[i];
                let silu = g / (1.0_f32 + (-g).exp());
                swiglu[i] = silu * up[i];
            }
            let down = linear(&swiglu, &layer.down_w, None, seq_len, inter, d);
            for (h_slot, &dv) in hidden.iter_mut().zip(&down) {
                *h_slot += dv;
            }
        }

        kv.seq_len += seq_len;
        let last = &hidden[(seq_len - 1) * d..seq_len * d];
        Ok(rms_norm(
            last,
            &self.final_norm_w,
            1,
            d,
            self.cfg.qwen2.rms_norm_eps,
        ))
    }

    /// Projects the final normalized hidden vector `[hidden_size]` to speech logits
    /// `[speech_token_size + extended_vocab_size]`.
    #[must_use]
    pub fn project_speech_logits(&self, last_hidden: &[f32]) -> Vec<f32> {
        let d = self.cfg.qwen2.hidden_size;
        let rows = self.cfg.speech_token_size + self.cfg.extended_vocab_size;
        linear(last_hidden, &self.llm_decoder, None, 1, d, rows)
    }

    /// Runs non-streaming autoregressive decoding (`[sos, text_emb, task_id, prompt_speech_emb]`).
    ///
    /// Offline autoregressive decoding backed by an optional GPU accelerator (`None` runs the CPU
    /// reference layers).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] if `<|endofprompt|>` (`151646`) is missing from
    /// `prompt_text_ids`/`text_ids`, or [`CosyVoice3Error::Cancelled`] if `cancel` is triggered.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_offline_with_gpu(
        &self,
        gpu: Option<&dyn GpuEngineOps>,
        prompt_text_ids: &[u32],
        text_ids: &[u32],
        prompt_speech_tokens: &[u32],
        sampling: &SamplingConfig,
        seed: u64,
        cancel: &AtomicBool,
    ) -> Result<LmGenerationOutput> {
        let eop = self.cfg.endofprompt_token_id;
        if !prompt_text_ids.contains(&eop) && !text_ids.contains(&eop) {
            return Err(CosyVoice3Error::validation(
                "prompt_text_ids",
                format!("<|endofprompt|> ({eop}) must be present in CosyVoice3 text prompt"),
            ));
        }

        let d = self.cfg.qwen2.hidden_size;
        let prefill_len = 2 + prompt_text_ids.len() + text_ids.len() + prompt_speech_tokens.len();
        let mut lm_input = Vec::with_capacity(prefill_len * d);
        lm_input.extend_from_slice(self.speech_embed(self.cfg.sos_token_id)?);
        for &tid in prompt_text_ids.iter().chain(text_ids.iter()) {
            lm_input.extend_from_slice(self.text_embed(tid)?);
        }
        lm_input.extend_from_slice(self.speech_embed(self.cfg.task_id_token_id)?);
        for &sid in prompt_speech_tokens {
            lm_input.extend_from_slice(self.speech_embed(sid)?);
        }

        let (min_len, max_len) = compute_speech_token_bounds(text_ids.len(), sampling);

        let mut kv = LmKvCache::new(&self.cfg.qwen2);
        let mut rng = StdRng::seed_from_u64(seed);
        let mut out_tokens = Vec::new();
        let mut next_input = lm_input;
        let mut truncated = true;
        let mut consecutive_silent = 0usize;

        for step in 0..max_len {
            if cancel.load(Ordering::Acquire) {
                kv.reset();
                return Err(CosyVoice3Error::Cancelled);
            }
            let mut logits = if let Some(gpu_ops) = gpu {
                let (_, l) = gpu_ops.lm_forward_and_logits(&mut kv, &next_input)?;
                l
            } else {
                let h = self.forward_embeddings(&mut kv, &next_input)?;
                self.project_speech_logits(&h)
            };
            let token = ras_sampling(
                &mut logits,
                &out_tokens,
                sampling,
                self.cfg.speech_token_size as u32,
                step < min_len,
                &mut rng,
            );
            if token >= self.cfg.speech_token_size as u32 {
                truncated = false;
                break;
            }
            next_input = self.speech_embed(token)?.to_vec();
            if is_silent_speech_token(token) {
                consecutive_silent += 1;
                if consecutive_silent > MAX_CONSECUTIVE_SILENT_TOKENS {
                    continue;
                }
            } else {
                consecutive_silent = 0;
            }
            out_tokens.push(token);
        }
        kv.reset();
        Ok(LmGenerationOutput {
            speech_tokens: out_tokens,
            truncated,
        })
    }

    /// Runs offline autoregressive decoding on CPU reference layers.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on invalid prompt boundaries or cancellation.
    pub fn generate_offline(
        &self,
        prompt_text_ids: &[u32],
        text_ids: &[u32],
        prompt_speech_tokens: &[u32],
        sampling: &SamplingConfig,
        seed: u64,
        cancel: &AtomicBool,
    ) -> Result<LmGenerationOutput> {
        self.generate_offline_with_gpu(
            None,
            prompt_text_ids,
            text_ids,
            prompt_speech_tokens,
            sampling,
            seed,
            cancel,
        )
    }
}

/// Official Repetition-Aware Sampling (`cosyvoice/utils/common.py::ras_sampling`).
///
/// Selects from top-p / top-k nucleus; if the selected token appears at least `win_size * tau_r`
/// times in the trailing `win_size` tokens, masks it and falls back to full multinomial sampling.
pub fn ras_sampling<R: rand::Rng + ?Sized>(
    logits: &mut [f32],
    decoded_tokens: &[u32],
    cfg: &SamplingConfig,
    speech_vocab: u32,
    ignore_eos: bool,
    rng: &mut R,
) -> u32 {
    if ignore_eos {
        for slot in logits.iter_mut().skip(speech_vocab as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
    let candidate = nucleus_sample(logits, cfg.top_p, cfg.top_k, rng);
    let win = cfg.win_size.max(1);
    let tail = if decoded_tokens.len() > win {
        &decoded_tokens[decoded_tokens.len() - win..]
    } else {
        decoded_tokens
    };
    let reps = tail.iter().filter(|&&t| t == candidate).count();
    #[allow(clippy::cast_precision_loss)]
    if (reps as f32) >= (win as f32) * cfg.tau_r {
        if let Some(slot) = logits.get_mut(candidate as usize) {
            *slot = f32::NEG_INFINITY;
        }
        return random_softmax_sample(logits, rng);
    }
    candidate
}

fn nucleus_sample<R: rand::Rng + ?Sized>(
    logits: &[f32],
    top_p: f32,
    top_k: usize,
    rng: &mut R,
) -> u32 {
    let probs = softmax(logits);
    let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

    let k_limit = top_k.max(1).min(indexed.len());
    let mut cum = 0.0_f32;
    let mut keep = Vec::with_capacity(k_limit);
    for (idx, p) in indexed.into_iter().take(k_limit) {
        keep.push((idx, p));
        cum += p;
        if cum >= top_p {
            break;
        }
    }
    sample_weighted(&keep, rng)
}

fn random_softmax_sample<R: rand::Rng + ?Sized>(logits: &[f32], rng: &mut R) -> u32 {
    let probs = softmax(logits);
    let pairs: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    sample_weighted(&pairs, rng)
}

fn sample_weighted<R: rand::Rng + ?Sized>(items: &[(usize, f32)], rng: &mut R) -> u32 {
    let total: f32 = items.iter().map(|&(_, p)| p.max(0.0)).sum();
    if total <= 0.0 || !total.is_finite() {
        return items.first().map_or(0, |&(i, _)| i as u32);
    }
    let mut target = rng.random::<f32>() * total;
    for &(idx, p) in items {
        let wp = p.max(0.0);
        if target <= wp {
            return idx as u32;
        }
        target -= wp;
    }
    items.last().map_or(0, |&(i, _)| i as u32)
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return vec![0.0; logits.len()];
    }
    let mut out: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = out.iter().sum();
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in &mut out {
            *p *= inv;
        }
    }
    out
}

fn rms_norm(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        #[allow(clippy::cast_precision_loss)]
        let mean_sq: f32 = src.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv = 1.0_f32 / (mean_sq + eps).sqrt();
        for i in 0..dim {
            dst[i] = src[i] * inv * w[i];
        }
    }
    out
}

fn linear(x: &[f32], w: &[f32], b: Option<&[f32]>, rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let dst = &mut out[r * n..(r + 1) * n];
        for o in 0..n {
            let mut acc = b.map_or(0.0_f32, |bias| bias[o]);
            let wr = &w[o * k..(o + 1) * k];
            for (&xv, &wv) in xr.iter().zip(wr.iter()) {
                acc = xv.mul_add(wv, acc);
            }
            dst[o] = acc;
        }
    }
    out
}

#[allow(clippy::cast_precision_loss)]
fn apply_rope_offset(
    x: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    hd: usize,
    start_pos: usize,
    theta: f32,
) {
    let half = hd / 2;
    let total_d = n_heads * hd;
    for t in 0..seq_len {
        let pos = (start_pos + t) as f32;
        for h in 0..n_heads {
            let base = t * total_d + h * hd;
            for i in 0..half {
                let freq = 1.0_f32 / theta.powf((2 * i) as f32 / (hd as f32));
                let (sin, cos) = (pos * freq).sin_cos();
                let x0 = x[base + i];
                let x1 = x[base + half + i];
                x[base + i] = x0 * cos - x1 * sin;
                x[base + half + i] = x1 * cos + x0 * sin;
            }
        }
    }
}

fn load_1d_checked(store: &WeightStore, key: &str, len: usize) -> Result<Vec<f32>> {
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
            return load_1d_checked(store, k, len);
        }
    }
    Err(CosyVoice3Error::weight(
        keys.join(" | "),
        "missing 1D tensor",
    ))
}

fn load_2d_any(store: &WeightStore, keys: &[&str], rows: usize, cols: usize) -> Result<Vec<f32>> {
    for &k in keys {
        if store.contains(k) {
            let t = store.get_f32(k)?;
            if t.shape != [rows, cols] {
                return Err(CosyVoice3Error::weight(
                    k,
                    format!("expected [{rows}, {cols}], got {:?}", t.shape),
                ));
            }
            return Ok(t.data);
        }
    }
    Err(CosyVoice3Error::weight(
        keys.join(" | "),
        "missing 2D tensor",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_speech_token_bounds_never_panics_on_oversized_or_non_finite_inputs() {
        let default_sampling = SamplingConfig::default();

        // > 1,250 tokens makes raw min_len > HARD_MAX_SPEECH_TOKENS (2,500) at ratio 2.0.
        for tokens in [0usize, 1, 50, 1_250, 1_251, 2_000, 10_000, usize::MAX] {
            let (min_len, max_len) = compute_speech_token_bounds(tokens, &default_sampling);
            assert!(min_len <= HARD_MAX_SPEECH_TOKENS);
            assert!((1..=HARD_MAX_SPEECH_TOKENS).contains(&max_len));
            assert!(min_len <= max_len);
        }
        assert_eq!(
            compute_speech_token_bounds(1_500, &default_sampling),
            (HARD_MAX_SPEECH_TOKENS, HARD_MAX_SPEECH_TOKENS)
        );

        let inverted = SamplingConfig {
            min_token_text_ratio: 50.0,
            max_token_text_ratio: 1.0,
            ..SamplingConfig::default()
        };
        let (min_inv, max_inv) = compute_speech_token_bounds(100, &inverted);
        assert_eq!(
            (min_inv, max_inv),
            (HARD_MAX_SPEECH_TOKENS, HARD_MAX_SPEECH_TOKENS)
        );

        let non_finite = SamplingConfig {
            min_token_text_ratio: f32::INFINITY,
            max_token_text_ratio: f32::NAN,
            ..SamplingConfig::default()
        };
        let (min_nf, max_nf) = compute_speech_token_bounds(100, &non_finite);
        assert_eq!((min_nf, max_nf), (0, HARD_MAX_SPEECH_TOKENS));
    }
}
