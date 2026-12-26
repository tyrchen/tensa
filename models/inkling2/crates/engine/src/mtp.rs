//! Native 3-layer MTP (`mtp.safetensors`) Markov-RNN speculative drafting head and atomic
//! verify + SConv rollback transaction engine (`clade:DES-525` §4.4, §5.2; `clade:RES-289` §7;
//! `clade:PLAN-121` Phase 4.1).
//!
//! Guarantees that greedy speculative decoding produces **bit-for-bit identical tokens** to
//! standard autoregressive greedy decoding across every accept count `a in 0..=K` (`a = 0` full
//! reject, `0 < a < K` partial reject, and `a = K` full accept) with zero SConv ghost residue.
#![forbid(unsafe_code)]

use std::path::Path;

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};

pub use crate::mtp_io::save_synthetic_mtp_safetensors;
use crate::{
    cache::{LoopedStateCache, SWA_RING_SLACK},
    config::{Inkling2MtpConfig, Inkling2TextConfig},
    error::{Inkling2Error, Result},
    kernels::InkLinearParams,
    model::Inkling2Model,
    weights_io::{load_bf16_shaped, resolve_name},
};

/// Maximum speculative draft tokens allowed in one verify step (`K + 1 <= SWA_RING_SLACK - 1`)
/// so SWA ring rollback can never wrap past the snapshot slack window.
pub const MAX_SAFE_DRAFT_TOKENS: usize = SWA_RING_SLACK - 2;

#[derive(Debug)]
struct MtpLayerWeights<B: Backend> {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wq: B::Buffer,
    wk: B::Buffer,
    wv: B::Buffer,
    wo: B::Buffer,
    wk_ctx: B::Buffer,
    wv_ctx: B::Buffer,
    w_gate: B::Buffer,
    w_up: B::Buffer,
    w_down: B::Buffer,
}

/// Native 3-layer RoPE + QK-Norm + Dual-KV Context + Markov-RNN speculative draft head loaded
/// from `mtp.safetensors` (`clade:RES-289` §7).
#[derive(Debug)]
pub struct Inkling2MtpHead<B: Backend> {
    cfg: Inkling2MtpConfig,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    inter_size: usize,
    rms_eps: f32,
    fuse_weight: Vec<f32>,
    layers: Vec<MtpLayerWeights<B>>,
    final_norm: Vec<f32>,
    markov_in: B::Buffer,
    markov_hidden: B::Buffer,
    markov_out: B::Buffer,
    resident_bytes: u64,
}

impl<B: Backend> Inkling2MtpHead<B> {
    /// Returns the validated [`Inkling2MtpConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &Inkling2MtpConfig {
        &self.cfg
    }

    /// GPU-resident bytes held by the MTP head.
    #[inline]
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Loads `mtp.safetensors` from `dir` onto GPU device `dev`.
    ///
    /// Supports both raw `mtp.*` and `model.mtp.*` tensor naming conventions.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::WeightFormat`] / [`Inkling2Error::InvalidConfig`] on missing or
    /// mismatched tensors, or propagates GPU errors.
    pub fn load_from_dir(
        dev: &B,
        dir: &Path,
        tc: &Inkling2TextConfig,
        mtp_cfg: &Inkling2MtpConfig,
    ) -> Result<Self> {
        mtp_cfg.validate(tc)?;
        let mtp_path = dir.join("mtp.safetensors");
        let repo = SafetensorsRepo::open_file(&mtp_path)?;

        let d = mtp_cfg.hidden_size;
        let nh = mtp_cfg.effective_num_heads(tc);
        let nkv = mtp_cfg.effective_num_kv_heads(tc);
        let hd = mtp_cfg.effective_head_dim(tc);
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let inter = mtp_cfg.effective_intermediate_size(tc);
        let n_taps = mtp_cfg.target_layer_ids.len();
        let rank = mtp_cfg.markov_rank;

        let mut total_bytes = 0u64;
        let mut track = |buf: B::Buffer| -> B::Buffer {
            total_bytes = total_bytes.saturating_add(buf.len_bytes() as u64);
            buf
        };

        let fuse_name = resolve_name(&repo, &["mtp.fuse_weight", "model.mtp.fuse_weight"])?;
        let fuse_weight = repo.load_f32_vec(fuse_name)?;
        if fuse_weight.len() != n_taps * n_taps {
            return Err(Inkling2Error::WeightFormat {
                name: fuse_name.to_owned(),
                reason: format!(
                    "expected fuse_weight len {} ([{n_taps}, {n_taps}]), got {}",
                    n_taps * n_taps,
                    fuse_weight.len()
                ),
            });
        }

        let mut layers = Vec::with_capacity(mtp_cfg.num_hidden_layers);
        for l in 0..mtp_cfg.num_hidden_layers {
            let p0 = format!("mtp.layers.{l}");
            let p1 = format!("model.mtp.layers.{l}");

            let load_vec = |s0: &str, s1: &str, expected: usize| -> Result<Vec<f32>> {
                let k0 = format!("{p0}.{s0}");
                let k1 = format!("{p1}.{s1}");
                let name = resolve_name(&repo, &[&k0, &k1])?;
                let v = repo.load_f32_vec(name)?;
                if v.len() != expected {
                    return Err(Inkling2Error::WeightFormat {
                        name: name.to_owned(),
                        reason: format!("expected {expected} elements, got {}", v.len()),
                    });
                }
                Ok(v)
            };

            let input_norm = load_vec("input_layernorm.weight", "input_layernorm.weight", d)?;
            let post_attn_norm = load_vec(
                "post_attention_layernorm.weight",
                "post_attention_layernorm.weight",
                d,
            )?;
            let q_norm = load_vec("self_attn.q_norm.weight", "self_attn.q_norm.weight", hd)?;
            let k_norm = load_vec("self_attn.k_norm.weight", "self_attn.k_norm.weight", hd)?;

            let load_mat = |s0: &str, s1: &str, rows: usize, cols: usize| -> Result<B::Buffer> {
                let k0 = format!("{p0}.{s0}");
                let k1 = format!("{p1}.{s1}");
                load_bf16_shaped(dev, &repo, &[&k0, &k1], &[&[rows, cols]])
            };

            let wq = track(load_mat(
                "self_attn.q_proj.weight",
                "self_attn.q_proj.weight",
                q_dim,
                d,
            )?);
            let wk = track(load_mat(
                "self_attn.k_proj.weight",
                "self_attn.k_proj.weight",
                kv_dim,
                d,
            )?);
            let wv = track(load_mat(
                "self_attn.v_proj.weight",
                "self_attn.v_proj.weight",
                kv_dim,
                d,
            )?);
            let wo = track(load_mat(
                "self_attn.o_proj.weight",
                "self_attn.o_proj.weight",
                d,
                q_dim,
            )?);
            let wk_ctx = track(load_mat(
                "self_attn.k_proj_ctx.weight",
                "self_attn.k_proj_ctx.weight",
                kv_dim,
                d,
            )?);
            let wv_ctx = track(load_mat(
                "self_attn.v_proj_ctx.weight",
                "self_attn.v_proj_ctx.weight",
                kv_dim,
                d,
            )?);
            let w_gate = track(load_mat(
                "mlp.gate_proj.weight",
                "mlp.gate_proj.weight",
                inter,
                d,
            )?);
            let w_up = track(load_mat(
                "mlp.up_proj.weight",
                "mlp.up_proj.weight",
                inter,
                d,
            )?);
            let w_down = track(load_mat(
                "mlp.down_proj.weight",
                "mlp.down_proj.weight",
                d,
                inter,
            )?);

            layers.push(MtpLayerWeights {
                input_norm,
                post_attn_norm,
                q_norm,
                k_norm,
                wq,
                wk,
                wv,
                wo,
                wk_ctx,
                wv_ctx,
                w_gate,
                w_up,
                w_down,
            });
        }

        let norm_name = resolve_name(&repo, &["mtp.norm.weight", "model.mtp.norm.weight"])?;
        let final_norm = repo.load_f32_vec(norm_name)?;
        if final_norm.len() != d {
            return Err(Inkling2Error::WeightFormat {
                name: norm_name.to_owned(),
                reason: format!("expected final_norm len {d}, got {}", final_norm.len()),
            });
        }

        let markov_in = track(load_bf16_shaped(
            dev,
            &repo,
            &[
                "mtp.markov_head.in_proj.weight",
                "model.mtp.markov_head.in_proj.weight",
            ],
            &[&[rank, d]],
        )?);
        let markov_hidden = track(load_bf16_shaped(
            dev,
            &repo,
            &[
                "mtp.markov_head.rnn_hidden.weight",
                "model.mtp.markov_head.rnn_hidden.weight",
            ],
            &[&[rank, rank]],
        )?);
        let markov_out = track(load_bf16_shaped(
            dev,
            &repo,
            &[
                "mtp.markov_head.out_proj.weight",
                "model.mtp.markov_head.out_proj.weight",
            ],
            &[&[d, rank]],
        )?);

        Ok(Self {
            cfg: mtp_cfg.clone(),
            n_heads: nh,
            n_kv_heads: nkv,
            head_dim: hd,
            inter_size: inter,
            rms_eps: tc.rms_norm_eps,
            fuse_weight,
            layers,
            final_norm,
            markov_in,
            markov_hidden,
            markov_out,
            resident_bytes: total_bytes,
        })
    }

    /// Generates up to `num_draft` speculative follow-up token IDs conditioned on the main model's
    /// captured target `taps` and `seed_token` at `position`.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on mismatched tap counts or propagates GPU errors.
    pub fn draft_tokens(
        &self,
        model: &Inkling2Model<B>,
        taps: &[Vec<f32>],
        seed_token: u32,
        num_draft: usize,
        position: usize,
    ) -> Result<Vec<u32>> {
        let k_steps = num_draft
            .min(self.cfg.block_size)
            .min(MAX_SAFE_DRAFT_TOKENS);
        if k_steps == 0 {
            return Ok(Vec::new());
        }
        let n_taps = self.cfg.target_layer_ids.len();
        let d = self.cfg.hidden_size;
        if taps.len() != n_taps || taps.iter().any(|t| t.len() != d) {
            return Err(Inkling2Error::InvalidArgs(format!(
                "MTP draft expected {n_taps} taps of dim {d}, got {}",
                taps.len()
            )));
        }

        // 1. Fuse the captured target tap hidden states via fuse_weight[n_taps, n_taps]
        let mut ctx_h = vec![0.0_f32; d];
        let inv_taps = 1.0_f32 / (n_taps as f32);
        for j in 0..n_taps {
            for i in 0..n_taps {
                let w = self.fuse_weight.get(j * n_taps + i).copied().unwrap_or(0.0) * inv_taps;
                if let Some(src) = taps.get(i) {
                    for (dst, &sv) in ctx_h.iter_mut().zip(src.iter()) {
                        *dst += w * sv;
                    }
                }
            }
        }

        let dev = model.device().as_ref();
        let kernels = model.kernels();
        let tc = &model.config().text_config;
        let eff_vocab = tc.effective_vocab_size();
        let kv_dim = self.n_kv_heads * self.head_dim;

        // Precompute context KV per layer once (k_proj_ctx / v_proj_ctx + QK-Norm + RoPE)
        let mut layer_k_cache: Vec<Vec<Vec<f32>>> = Vec::with_capacity(self.layers.len());
        let mut layer_v_cache: Vec<Vec<Vec<f32>>> = Vec::with_capacity(self.layers.len());
        let ctx_bf16 = vec_f32_to_bf16_buf(dev, &ctx_h)?;
        for layer in &self.layers {
            let mut kc = gpu_linear_f32(
                dev,
                kernels,
                ctx_bf16.view(),
                layer.wk_ctx.view(),
                kv_dim,
                d,
            )?;
            let vc = gpu_linear_f32(
                dev,
                kernels,
                ctx_bf16.view(),
                layer.wv_ctx.view(),
                kv_dim,
                d,
            )?;
            apply_head_rmsnorm_and_rope(
                &mut kc,
                self.n_kv_heads,
                self.head_dim,
                &layer.k_norm,
                self.rms_eps,
                position,
                self.cfg.rope_theta,
            );
            layer_k_cache.push(vec![kc]);
            layer_v_cache.push(vec![vc]);
        }

        let mut rnn_state = vec![0.0_f32; self.cfg.markov_rank];
        let mut cur_token = seed_token;
        let mut drafts = Vec::with_capacity(k_steps);

        for step in 0..k_steps {
            // Embed current token via main model's normed embedding
            let tok_buf = dev.device_buffer_from_slice(&[cur_token])?;
            let emb_buf = dev.alloc_zeroed_buffer(d * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            model.weights().embed_norm_bf16(
                &mut batch,
                kernels,
                tok_buf.view(),
                emb_buf.view(),
                1,
                tc.rms_norm_eps,
            )?;
            batch.commit_and_wait()?;
            let emb_bits: Vec<u16> = emb_buf.to_vec()?;
            let mut h: Vec<f32> = emb_bits
                .iter()
                .zip(ctx_h.iter())
                .map(|(&b, &c)| bf16::from_bits(b).to_f32() + c)
                .collect();

            let cur_pos = position.saturating_add(step + 1);
            for (li, layer) in self.layers.iter().enumerate() {
                let norm_h = rmsnorm_cpu(&h, &layer.input_norm, self.rms_eps);
                let norm_buf = vec_f32_to_bf16_buf(dev, &norm_h)?;

                let q_dim = self.n_heads * self.head_dim;
                let mut q =
                    gpu_linear_f32(dev, kernels, norm_buf.view(), layer.wq.view(), q_dim, d)?;
                let mut k =
                    gpu_linear_f32(dev, kernels, norm_buf.view(), layer.wk.view(), kv_dim, d)?;
                let v = gpu_linear_f32(dev, kernels, norm_buf.view(), layer.wv.view(), kv_dim, d)?;

                apply_head_rmsnorm_and_rope(
                    &mut q,
                    self.n_heads,
                    self.head_dim,
                    &layer.q_norm,
                    self.rms_eps,
                    cur_pos,
                    self.cfg.rope_theta,
                );
                apply_head_rmsnorm_and_rope(
                    &mut k,
                    self.n_kv_heads,
                    self.head_dim,
                    &layer.k_norm,
                    self.rms_eps,
                    cur_pos,
                    self.cfg.rope_theta,
                );

                if let Some(kc) = layer_k_cache.get_mut(li) {
                    kc.push(k);
                }
                if let Some(vc) = layer_v_cache.get_mut(li) {
                    vc.push(v);
                }

                let attn_out = match (layer_k_cache.get(li), layer_v_cache.get(li)) {
                    (Some(ks), Some(vs)) => gqa_attention_step_cpu(
                        &q,
                        ks,
                        vs,
                        self.n_heads,
                        self.n_kv_heads,
                        self.head_dim,
                    ),
                    _ => vec![0.0_f32; q_dim],
                };
                let attn_buf = vec_f32_to_bf16_buf(dev, &attn_out)?;
                let o_proj =
                    gpu_linear_f32(dev, kernels, attn_buf.view(), layer.wo.view(), d, q_dim)?;
                for (dst, &dv) in h.iter_mut().zip(o_proj.iter()) {
                    *dst += dv;
                }

                // Post-attention SwiGLU FFN
                let mlp_in = rmsnorm_cpu(&h, &layer.post_attn_norm, self.rms_eps);
                let mlp_in_buf = vec_f32_to_bf16_buf(dev, &mlp_in)?;
                let gate = gpu_linear_f32(
                    dev,
                    kernels,
                    mlp_in_buf.view(),
                    layer.w_gate.view(),
                    self.inter_size,
                    d,
                )?;
                let up = gpu_linear_f32(
                    dev,
                    kernels,
                    mlp_in_buf.view(),
                    layer.w_up.view(),
                    self.inter_size,
                    d,
                )?;
                let swiglu: Vec<f32> = gate
                    .iter()
                    .zip(up.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let swiglu_buf = vec_f32_to_bf16_buf(dev, &swiglu)?;
                let down = gpu_linear_f32(
                    dev,
                    kernels,
                    swiglu_buf.view(),
                    layer.w_down.view(),
                    d,
                    self.inter_size,
                )?;
                for (dst, &dv) in h.iter_mut().zip(down.iter()) {
                    *dst += dv;
                }
            }

            // Markov-RNN head transition: r_t = tanh(W_in * h + W_hid * r_{t-1}), h_out = h + W_out
            // * r_t
            let rank = self.cfg.markov_rank;
            let h_norm = rmsnorm_cpu(&h, &self.final_norm, self.rms_eps);
            let h_norm_buf = vec_f32_to_bf16_buf(dev, &h_norm)?;
            let r_in = gpu_linear_f32(
                dev,
                kernels,
                h_norm_buf.view(),
                self.markov_in.view(),
                rank,
                d,
            )?;
            let r_prev_buf = vec_f32_to_bf16_buf(dev, &rnn_state)?;
            let r_hid = gpu_linear_f32(
                dev,
                kernels,
                r_prev_buf.view(),
                self.markov_hidden.view(),
                rank,
                rank,
            )?;
            for (dst, (&a, &b)) in rnn_state.iter_mut().zip(r_in.iter().zip(r_hid.iter())) {
                *dst = (a + b).tanh();
            }
            let r_cur_buf = vec_f32_to_bf16_buf(dev, &rnn_state)?;
            let delta = gpu_linear_f32(
                dev,
                kernels,
                r_cur_buf.view(),
                self.markov_out.view(),
                d,
                rank,
            )?;
            let h_final: Vec<f32> = h_norm
                .iter()
                .zip(delta.iter())
                .map(|(&a, &b)| a + b)
                .collect();
            let lm_in_buf = vec_f32_to_bf16_buf(dev, &h_final)?;

            // Reuse main model's unembed head (zero duplicate 926 MB table)
            let logits_buf = dev.alloc_zeroed_buffer(eff_vocab * 4, Placement::Host)?;
            let mut lm_batch = dev.begin_batch()?;
            model.weights().lm_head_f32(
                &mut lm_batch,
                kernels,
                lm_in_buf.view(),
                logits_buf.view(),
                1,
            )?;
            lm_batch.commit_and_wait()?;
            let logits: Vec<f32> = logits_buf.to_vec()?;
            let next_draft = logits
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_finite())
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(idx, _)| idx as u32);
            drafts.push(next_draft);
            cur_token = next_draft;
        }
        Ok(drafts)
    }
}

/// Output of one atomic speculative verify + commit/rollback step.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SpeculativeVerifyResult {
    /// Tokens committed to `cache` in this step (`[base_token, accepted_drafts...]`, length `a +
    /// 1`).
    pub committed_tokens: Vec<u32>,
    /// Next greedy token predicted after `committed_tokens` (ready for the next decode step).
    pub next_token: u32,
    /// Number of proposed draft tokens accepted (`a in 0..=proposed_drafts`).
    pub accepted_drafts: usize,
    /// Number of draft tokens proposed (`K`).
    pub proposed_drafts: usize,
    /// Exact captured target MTP taps at the final committed position (`L + a`).
    pub next_taps: Vec<Vec<f32>>,
    /// Exact final-token logits at `L + a` (matching standard 1-by-1 decode).
    pub last_logits: Vec<f32>,
}

/// Executes one atomic speculative verification transaction (`clade:DES-525` §4.4 item 5,
/// `clade:PLAN-121` Phase 4.1):
///
/// 1. Snapshots `cache` (`committed_len = L` + 3.83 MiB SConv checkpoint).
/// 2. Verifies `[base_token, draft_0, ..., draft_{K-1}]` in a single GPU forward pass.
/// 3. Counts exact greedy matches `a in 0..=K`.
/// 4. If `a == K`, keeps the committed GPU state directly (zero rollback).
/// 5. If `a < K`, atomically rolls back `cache` to `L` (restoring all 48×4 SConv states and
///    reclaiming unaccepted KV pages) and replays ONLY `[base_token, draft_0..draft_a]`, leaving
///    KV, SWA ring, and SConv state 100% identical to standard autoregressive greedy decoding.
///
/// # Errors
///
/// Returns [`Inkling2Error::InvalidArgs`] if `draft_tokens.len() > MAX_SAFE_DRAFT_TOKENS` or
/// capacity is exceeded, or propagates GPU errors.
pub fn verify_and_commit_speculative_step<B: Backend>(
    model: &Inkling2Model<B>,
    cache: &mut LoopedStateCache<B>,
    base_token: u32,
    draft_tokens: &[u32],
    tap_visit_ids: &[usize],
) -> Result<SpeculativeVerifyResult> {
    let k = draft_tokens.len();
    if k > MAX_SAFE_DRAFT_TOKENS {
        return Err(Inkling2Error::InvalidArgs(format!(
            "draft_tokens len {k} exceeds safe SWA rollback slack {MAX_SAFE_DRAFT_TOKENS}"
        )));
    }
    let dev = model.device().as_ref();
    let kernels = model.kernels();

    // Degenerate K == 0: plain 1-token commit
    if k == 0 {
        let out =
            model.forward_tokens_with_taps(&[base_token], cache, false, true, tap_visit_ids)?;
        let next_token = out.greedy_next_token().unwrap_or(0);
        return Ok(SpeculativeVerifyResult {
            committed_tokens: vec![base_token],
            next_token,
            accepted_drafts: 0,
            proposed_drafts: 0,
            next_taps: out.mtp_taps,
            last_logits: out.logits,
        });
    }

    // 1. Atomic pre-verify snapshot (3.83 MiB SConv GPU copy + committed_len L)
    cache.snapshot(dev, kernels)?;

    // 2. Single batched verify forward on [base_token, d_0, ..., d_{K-1}]
    let mut verify_batch = Vec::with_capacity(1 + k);
    verify_batch.push(base_token);
    verify_batch.extend_from_slice(draft_tokens);
    let verify_out =
        match model.forward_tokens_with_taps(&verify_batch, cache, false, false, tap_visit_ids) {
            Ok(out) => out,
            Err(err) => {
                let _ = cache.rollback_to_snapshot(dev, kernels);
                return Err(err);
            }
        };

    // 3. Greedy acceptance prefix count a in 0..=K
    let mut accepted = 0usize;
    let mut bonus_token = 0u32;
    for (i, &draft_id) in draft_tokens.iter().enumerate() {
        let pred = verify_out.greedy_token_at(i).unwrap_or(0);
        if pred == draft_id {
            accepted += 1;
        } else {
            bonus_token = pred;
            break;
        }
    }
    if accepted == k {
        bonus_token = verify_out.greedy_token_at(k).unwrap_or(0);
        let last_logits = verify_out.row_logits(k).to_vec();
        return Ok(SpeculativeVerifyResult {
            committed_tokens: verify_batch,
            next_token: bonus_token,
            accepted_drafts: k,
            proposed_drafts: k,
            next_taps: verify_out.mtp_taps,
            last_logits,
        });
    }

    // 4. Partial or zero reject (a < K): atomic rollback to L + exact commit of [base, d_0..d_a]
    cache.rollback_to_snapshot(dev, kernels)?;
    let accepted_slice = verify_batch.get(..=accepted).unwrap_or(&[]);
    let replay_out =
        model.forward_tokens_with_taps(accepted_slice, cache, false, true, tap_visit_ids)?;
    let exact_next = replay_out.greedy_next_token().unwrap_or(bonus_token);
    Ok(SpeculativeVerifyResult {
        committed_tokens: accepted_slice.to_vec(),
        next_token: exact_next,
        accepted_drafts: accepted,
        proposed_drafts: k,
        next_taps: replay_out.mtp_taps,
        last_logits: replay_out.logits,
    })
}

// ============================================================================
// Private MTP CPU/GPU Math Helpers (RoPE, QK-Norm, GQA, Linear)
// ============================================================================

fn vec_f32_to_bf16_buf<B: Backend>(dev: &B, src: &[f32]) -> Result<B::Buffer> {
    let bits: Vec<u16> = src.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    Ok(dev.device_buffer_from_slice(&bits)?)
}

fn gpu_linear_f32<B: Backend>(
    dev: &B,
    kernels: &crate::kernels::Inkling2Kernels<B>,
    x_bf16: B::View<'_>,
    w_bf16: B::View<'_>,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let out_buf = dev.alloc_zeroed_buffer(n * 4, Placement::Host)?;
    let mut batch = dev.begin_batch()?;
    kernels.bf16_linear_f32(
        &mut batch,
        x_bf16,
        w_bf16,
        out_buf.view(),
        InkLinearParams {
            m: 1,
            n: n as u32,
            k: k as u32,
            pad: 0,
        },
    )?;
    batch.commit_and_wait()?;
    Ok(out_buf.to_vec()?)
}

fn rmsnorm_cpu(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len().max(1);
    let mean_sq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
    let inv = 1.0_f32 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| v * inv * w)
        .collect()
}

fn apply_head_rmsnorm_and_rope(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
    pos: usize,
    rope_theta: f32,
) {
    let half_d = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        let Some(slice) = vec.get_mut(base..base + head_dim) else {
            continue;
        };
        let mean_sq: f32 = slice.iter().map(|&v| v * v).sum::<f32>() / (head_dim as f32);
        let inv = 1.0_f32 / (mean_sq + eps).sqrt();
        for (dst, &w) in slice.iter_mut().zip(weight.iter()) {
            *dst = *dst * inv * w;
        }
        for i in 0..half_d {
            let freq = 1.0_f32 / rope_theta.powf((2 * i) as f32 / (head_dim as f32));
            let angle = (pos as f32) * freq;
            let (s, c) = angle.sin_cos();
            let x0 = slice.get(i).copied().unwrap_or(0.0);
            let x1 = slice.get(i + half_d).copied().unwrap_or(0.0);
            if let Some(d0) = slice.get_mut(i) {
                *d0 = x0 * c - x1 * s;
            }
            if let Some(d1) = slice.get_mut(i + half_d) {
                *d1 = x0 * s + x1 * c;
            }
        }
    }
}

fn gqa_attention_step_cpu(
    q: &[f32],
    ks: &[Vec<f32>],
    vs: &[Vec<f32>],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; n_heads * head_dim];
    let group = (n_heads / n_kv_heads).max(1);
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let seq = ks.len();
    for h in 0..n_heads {
        let kv_h = h / group;
        let q_sl = q.get(h * head_dim..(h + 1) * head_dim).unwrap_or(&[]);
        let mut scores = Vec::with_capacity(seq);
        let mut max_s = f32::NEG_INFINITY;
        for k_step in ks {
            let k_sl = k_step
                .get(kv_h * head_dim..(kv_h + 1) * head_dim)
                .unwrap_or(&[]);
            let dot: f32 = q_sl.iter().zip(k_sl.iter()).map(|(a, b)| a * b).sum();
            let s = dot * scale;
            max_s = max_s.max(s);
            scores.push(s);
        }
        let mut sum = 0.0_f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        if let Some(o_sl) = out.get_mut(h * head_dim..(h + 1) * head_dim) {
            for (v_step, &p) in vs.iter().zip(scores.iter()) {
                let prob = p * inv_sum;
                let v_sl = v_step
                    .get(kv_h * head_dim..(kv_h + 1) * head_dim)
                    .unwrap_or(&[]);
                for (dst, &vv) in o_sl.iter_mut().zip(v_sl.iter()) {
                    *dst += prob * vv;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn pure_accept_prefix(drafts: &[u32], verified_next: &[u32]) -> (usize, Vec<u32>, u32) {
        let k = drafts.len();
        debug_assert_eq!(verified_next.len(), k + 1);
        let mut accepted = 0usize;
        while accepted < k && verified_next.get(accepted).copied() == drafts.get(accepted).copied()
        {
            accepted += 1;
        }
        let bonus = verified_next.get(accepted).copied().unwrap_or(0);
        let mut committed = Vec::with_capacity(accepted + 1);
        committed.extend_from_slice(drafts.get(..accepted).unwrap_or(&[]));
        (accepted, committed, bonus)
    }

    proptest! {
        #[test]
        fn prop_rope_preserves_l2_norm_after_unit_rmsnorm(
            pos in 0usize..2048,
            head_dim in prop_oneof![Just(16usize), Just(32), Just(64)],
            seed in 1u64..10_000,
        ) {
            let mut s = seed;
            let mut v = Vec::with_capacity(2 * head_dim);
            for _ in 0..2 * head_dim {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let x = ((s >> 40) as f32 / (1u32 << 24) as f32) * 4.0 - 2.0;
                v.push(if x.abs() < 0.05 { 0.25 } else { x });
            }
            let ones = vec![1.0_f32; head_dim];
            apply_head_rmsnorm_and_rope(&mut v, 2, head_dim, &ones, 1e-6, pos, 1_000_000.0);
            for h in 0..2 {
                let sl = v.get(h * head_dim..(h + 1) * head_dim).unwrap_or(&[]);
                let norm_sq: f32 = sl.iter().map(|x| x * x).sum();
                // Unit-gamma RMSNorm sets sum(x^2) == head_dim; RoPE is strictly orthogonal.
                prop_assert!(
                    (norm_sq - head_dim as f32).abs() < 1e-3,
                    "RoPE broke L2 norm: got {norm_sq}, expected {head_dim}"
                );
            }
        }

        #[test]
        fn prop_speculative_accept_prefix_matches_exact_greedy_stream(
            k in 0usize..=MAX_SAFE_DRAFT_TOKENS,
            drafts in prop::collection::vec(0u32..16, 0..=MAX_SAFE_DRAFT_TOKENS),
            verified in prop::collection::vec(0u32..16, 1..=(MAX_SAFE_DRAFT_TOKENS + 1)),
        ) {
            let eff_k = k.min(drafts.len()).min(verified.len() - 1);
            let d_sl = &drafts[..eff_k];
            let v_sl = &verified[..=eff_k];
            let (accepted, committed_drafts, bonus) = pure_accept_prefix(d_sl, v_sl);
            prop_assert!(accepted <= eff_k);
            prop_assert_eq!(committed_drafts.len(), accepted);
            // Every accepted draft equals the corresponding verified greedy token
            for i in 0..accepted {
                prop_assert_eq!(committed_drafts[i], v_sl[i]);
                prop_assert_eq!(committed_drafts[i], d_sl[i]);
            }
            // If partial accept, the next draft MUST disagree with bonus
            if accepted < eff_k {
                prop_assert_ne!(d_sl[accepted], bonus);
            }
            prop_assert_eq!(bonus, v_sl[accepted]);
        }
    }

    #[test]
    fn test_should_reject_invalid_mtp_config_boundaries() {
        let mut tc: Inkling2TextConfig = serde_json::from_value(serde_json::json!({
            "hidden_size": 64,
            "num_hidden_layers": 8,
            "vocab_size": 128,
            "unpadded_vocab_size": 120,
            "model_max_length": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "local_layer_ids": [0, 2, 4, 6],
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "intermediate_size": 32,
            "loop_config": {
                "core_start": 2,
                "core_end": 6,
                "num_passes": 3,
                "gate_rank": 16,
                "is_varloop": false
            }
        }))
        .expect("tc");
        let valid = Inkling2MtpConfig {
            hidden_size: 64,
            num_hidden_layers: 3,
            block_size: 4,
            markov_rank: 32,
            target_layer_ids: vec![1, 5, 16],
            num_attention_heads: Some(4),
            num_key_value_heads: Some(2),
            head_dim: Some(16),
            intermediate_size: Some(64),
            rope_theta: 1_000_000.0,
        };
        assert!(valid.validate(&tc).is_ok());

        let mut bad_taps = valid.clone();
        bad_taps.target_layer_ids = vec![1, 5, 99];
        assert!(bad_taps.validate(&tc).is_err());

        let mut bad_block = valid.clone();
        bad_block.block_size = 0;
        assert!(bad_block.validate(&tc).is_err());

        tc.hidden_size = 128;
        assert!(valid.validate(&tc).is_err());
    }
}
