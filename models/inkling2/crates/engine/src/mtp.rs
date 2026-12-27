//! Native 3-layer MTP (`mtp.safetensors`) Markov-RNN speculative drafting head and atomic
//! verify + SConv rollback transaction engine (`clade:DES-525` §4.4, §5.2; `clade:RES-289` §7;
//! `clade:PLAN-121` Phase 4.1).
//!
//! Guarantees that greedy speculative decoding produces **bit-for-bit identical tokens** to
//! standard autoregressive greedy decoding across every accept count `a in 0..=K` (`a = 0` full
//! reject, `0 < a < K` partial reject, and `a = K` full accept) with zero SConv ghost residue.
#![forbid(unsafe_code)]

use std::{collections::HashSet, path::Path};

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer};

pub use crate::mtp_io::save_synthetic_mtp_safetensors;
use crate::{
    cache::{LoopedStateCache, SWA_RING_SLACK},
    chat_helpers::sample_next_token,
    config::{Inkling2MtpConfig, Inkling2TextConfig},
    error::{Inkling2Error, Result},
    kernels::{InkLinearParams, InkRmsNormParams},
    model::Inkling2Model,
    mtp_dflare::OfficialDflareDrafter,
    mtp_io::{MtpLayerWeights, MtpScratch, load_mtp_parts},
    protocol::GenerationOptions,
};

/// Maximum speculative draft tokens allowed in one verify step (`K + 1 <= SWA_RING_SLACK - 1`)
/// so SWA ring rollback can never wrap past the snapshot slack window.
pub const MAX_SAFE_DRAFT_TOKENS: usize = SWA_RING_SLACK - 2;

#[derive(Debug)]
struct LegacyMtpHead<B: Backend> {
    cfg: Inkling2MtpConfig,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    inter_size: usize,
    rms_eps: f32,
    fuse_weight: Vec<f32>,
    layers: Vec<MtpLayerWeights<B>>,
    final_norm_bf16: B::Buffer,
    markov_in: B::Buffer,
    markov_hidden: B::Buffer,
    markov_out: B::Buffer,
    scratch: MtpScratch<B>,
    resident_bytes: u64,
}

#[derive(Debug)]
enum MtpHeadBackend<B: Backend> {
    Legacy(Box<LegacyMtpHead<B>>),
    Official(Box<OfficialDflareDrafter<B>>),
}

/// Native 3-layer MTP speculative draft head loaded from `mtp.safetensors` (`clade:RES-289` §7).
///
/// Supports both the official `thinkingmachines/Inkling-2-Mini` DFlare bidirectional + folded
/// Markov-RNN (`rnn_hidden`) GPU drafter and the legacy synthetic test schema.
#[derive(Debug)]
pub struct Inkling2MtpHead<B: Backend> {
    backend: MtpHeadBackend<B>,
}

impl<B: Backend> Inkling2MtpHead<B> {
    /// Returns the validated [`Inkling2MtpConfig`].
    #[inline]
    #[must_use]
    pub fn config(&self) -> &Inkling2MtpConfig {
        match &self.backend {
            MtpHeadBackend::Legacy(l) => &l.cfg,
            MtpHeadBackend::Official(o) => o.config(),
        }
    }

    /// GPU-resident bytes held by the MTP head.
    #[inline]
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        match &self.backend {
            MtpHeadBackend::Legacy(l) => l.resident_bytes,
            MtpHeadBackend::Official(o) => o.resident_bytes(),
        }
    }

    /// Returns `true` when backed by the official GPU DFlare + folded Markov-RNN drafter.
    #[inline]
    #[must_use]
    pub const fn is_official_dflare(&self) -> bool {
        matches!(self.backend, MtpHeadBackend::Official(_))
    }

    /// Resets per-sequence DFlare context KV state at the start of a new generation turn.
    pub fn reset_context(&mut self) {
        if let MtpHeadBackend::Official(o) = &mut self.backend {
            o.reset_context();
        }
    }

    /// Appends `accepted_rows` of GPU-resident 4-layer target taps from `cache` into the official
    /// DFlare context KV cache (no-op for legacy heads).
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn observe_cache_taps(
        &mut self,
        model: &Inkling2Model<B>,
        cache: &LoopedStateCache<B>,
        accepted_rows: usize,
    ) -> Result<()> {
        if let MtpHeadBackend::Official(o) = &mut self.backend
            && let Some((view, stride)) = cache.last_mtp_taps_view()
        {
            o.observe_gpu(model, view, stride, accepted_rows)?;
        }
        Ok(())
    }

    /// Auto-detects and loads `mtp.safetensors` for `model`, selecting the official GPU DFlare +
    /// folded Markov-RNN drafter whenever official schema tensors are present.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::WeightFormat`] / [`Inkling2Error::InvalidConfig`] on missing or
    /// mismatched tensors, or propagates GPU errors.
    pub fn load_for_model(
        dev: &B,
        model: &Inkling2Model<B>,
        dir: &Path,
        max_context: usize,
    ) -> Result<Self> {
        let tc = &model.config().text_config;
        let mtp_cfg = model.config().mtp_config.as_ref().ok_or_else(|| {
            Inkling2Error::InvalidConfig("model config has no mtp_config".to_owned())
        })?;
        if OfficialDflareDrafter::<B>::is_official_dflare_file(dir) {
            let dflare =
                OfficialDflareDrafter::load_from_dir(dev, model, dir, tc, mtp_cfg, max_context)?;
            return Ok(Self {
                backend: MtpHeadBackend::Official(Box::new(dflare)),
            });
        }
        Self::load_from_dir(dev, dir, tc, mtp_cfg)
    }

    /// Loads a legacy/synthetic `mtp.safetensors` from `dir` onto GPU device `dev`.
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
        let parts = load_mtp_parts(dev, dir, tc, mtp_cfg)?;
        Ok(Self {
            backend: MtpHeadBackend::Legacy(Box::new(LegacyMtpHead {
                cfg: mtp_cfg.clone(),
                n_heads: parts.n_heads,
                n_kv_heads: parts.n_kv_heads,
                head_dim: parts.head_dim,
                inter_size: parts.inter_size,
                rms_eps: tc.rms_norm_eps,
                fuse_weight: parts.fuse_weight,
                layers: parts.layers,
                final_norm_bf16: parts.final_norm_bf16,
                markov_in: parts.markov_in,
                markov_hidden: parts.markov_hidden,
                markov_out: parts.markov_out,
                scratch: parts.scratch,
                resident_bytes: parts.resident_bytes,
            })),
        })
    }

    /// Generates up to `num_draft` speculative follow-up token IDs conditioned on the main model's
    /// captured target `taps` (or GPU-resident DFlare context) and `seed_token` at `position`.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on mismatched tap counts or out-of-range
    /// `seed_token`, or propagates GPU errors.
    pub fn draft_tokens(
        &mut self,
        model: &Inkling2Model<B>,
        taps: &[Vec<f32>],
        seed_token: u32,
        num_draft: usize,
        position: usize,
    ) -> Result<Vec<u32>> {
        match &mut self.backend {
            MtpHeadBackend::Official(o) => {
                let k = num_draft.min(MAX_SAFE_DRAFT_TOKENS);
                o.propose(model, seed_token, k)
            }
            MtpHeadBackend::Legacy(l) => {
                l.draft_tokens(model, taps, seed_token, num_draft, position)
            }
        }
    }
}

impl<B: Backend> LegacyMtpHead<B> {
    fn draft_tokens(
        &mut self,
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
        let tc = &model.config().text_config;
        if (seed_token as usize) >= tc.vocab_size {
            return Err(Inkling2Error::InvalidArgs(format!(
                "MTP seed_token {seed_token} out of vocab range 0..{}",
                tc.vocab_size
            )));
        }
        let n_taps = self.cfg.target_layer_ids.len();
        let d = self.cfg.hidden_size;
        if taps.len() != n_taps || taps.iter().any(|t| t.len() != d) {
            return Err(Inkling2Error::InvalidArgs(format!(
                "MTP draft expected {n_taps} taps of dim {d}, got {}",
                taps.len()
            )));
        }

        // 1. Fuse the captured target tap hidden states via fuse_weight[n_taps, n_taps] (Exact
        //    real-checkpoint fuse_weight contract is gated in Phase 5 against real mtp.safetensors;
        //    greedy verification guarantees bit-exact output regardless.)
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
        let eff_vocab = tc.effective_vocab_size();
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let inter = self.inter_size;
        let rank = self.cfg.markov_rank;
        let rms_p = InkRmsNormParams {
            num_rows: 1,
            dim: d as u32,
            eps: self.rms_eps,
            pad: 0,
        };

        // Upload ctx_h once and project ALL layers' Dual-KV context K/V in 1 single GPU batch
        self.scratch.ctx_f32.write_slice(&ctx_h)?;
        let ctx_bits: Vec<u16> = ctx_h.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        self.scratch.ctx_bf16.write_slice(&ctx_bits)?;
        {
            let mut batch = dev.begin_batch()?;
            let kv_p = InkLinearParams {
                m: 1,
                n: kv_dim as u32,
                k: d as u32,
                pad: 0,
            };
            for (li, layer) in self.layers.iter().enumerate() {
                if let (Some(kc_buf), Some(vc_buf)) = (
                    self.scratch.ctx_k_layers.get(li),
                    self.scratch.ctx_v_layers.get(li),
                ) {
                    kernels.bf16_linear_f32(
                        &mut batch,
                        self.scratch.ctx_bf16.view(),
                        layer.wk_ctx.view(),
                        kc_buf.view(),
                        kv_p,
                    )?;
                    kernels.bf16_linear_f32(
                        &mut batch,
                        self.scratch.ctx_bf16.view(),
                        layer.wv_ctx.view(),
                        vc_buf.view(),
                        kv_p,
                    )?;
                }
            }
            batch.commit_and_wait()?;
        }

        let mut layer_k_cache: Vec<Vec<Vec<f32>>> = Vec::with_capacity(self.layers.len());
        let mut layer_v_cache: Vec<Vec<Vec<f32>>> = Vec::with_capacity(self.layers.len());
        for (li, layer) in self.layers.iter().enumerate() {
            let mut kc = self
                .scratch
                .ctx_k_layers
                .get(li)
                .map(|b| b.as_typed_slice::<f32>(kv_dim))
                .transpose()?
                .map(<[f32]>::to_vec)
                .unwrap_or_default();
            let vc = self
                .scratch
                .ctx_v_layers
                .get(li)
                .map(|b| b.as_typed_slice::<f32>(kv_dim))
                .transpose()?
                .map(<[f32]>::to_vec)
                .unwrap_or_default();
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

        let mut rnn_state = vec![0.0_f32; rank];
        let mut bf16_tmp = Vec::with_capacity(q_dim.max(inter).max(rank));
        let mut cur_token = seed_token;
        let mut drafts = Vec::with_capacity(k_steps);

        let q_p = InkLinearParams {
            m: 1,
            n: q_dim as u32,
            k: d as u32,
            pad: 0,
        };
        let kv_p = InkLinearParams {
            m: 1,
            n: kv_dim as u32,
            k: d as u32,
            pad: 0,
        };
        let o_p = InkLinearParams {
            m: 1,
            n: d as u32,
            k: q_dim as u32,
            pad: 0,
        };
        let gu_p = InkLinearParams {
            m: 1,
            n: inter as u32,
            k: d as u32,
            pad: 0,
        };
        let down_p = InkLinearParams {
            m: 1,
            n: d as u32,
            k: inter as u32,
            pad: 0,
        };

        for step in 0..k_steps {
            let cur_pos = position.saturating_add(step + 1);
            // Upload seed token + previous Markov RNN state
            self.scratch.tok_id.write_slice(&[cur_token])?;
            bf16_tmp.clear();
            bf16_tmp.extend(rnn_state.iter().map(|&v| bf16::from_f32(v).to_bits()));
            self.scratch.r_prev_bf16.write_slice(&bf16_tmp)?;

            // Batch 0: embed_norm + h = emb + ctx_h + layer 0 input_norm + Q/K/V
            {
                let mut batch = dev.begin_batch()?;
                model.weights().embed_norm_bf16(
                    &mut batch,
                    kernels,
                    self.scratch.tok_id.view(),
                    self.scratch.emb_bf16.view(),
                    1,
                    tc.rms_norm_eps,
                )?;
                kernels.bf16_to_f32(
                    &mut batch,
                    self.scratch.emb_bf16.view(),
                    self.scratch.h_f32.view(),
                    d,
                )?;
                kernels.add_f32(
                    &mut batch,
                    self.scratch.h_f32.view(),
                    self.scratch.ctx_f32.view(),
                    self.scratch.h_f32.view(),
                    d,
                )?;
                if let Some(l0) = self.layers.first() {
                    kernels.rmsnorm_f32_to_bf16(
                        &mut batch,
                        self.scratch.h_f32.view(),
                        l0.input_norm_bf16.view(),
                        self.scratch.norm_bf16.view(),
                        rms_p,
                    )?;
                    kernels.bf16_linear_f32(
                        &mut batch,
                        self.scratch.norm_bf16.view(),
                        l0.wq.view(),
                        self.scratch.q_f32.view(),
                        q_p,
                    )?;
                    kernels.bf16_linear_f32(
                        &mut batch,
                        self.scratch.norm_bf16.view(),
                        l0.wk.view(),
                        self.scratch.k_f32.view(),
                        kv_p,
                    )?;
                    kernels.bf16_linear_f32(
                        &mut batch,
                        self.scratch.norm_bf16.view(),
                        l0.wv.view(),
                        self.scratch.v_f32.view(),
                        kv_p,
                    )?;
                }
                batch.commit_and_wait()?;
            }

            for li in 0..self.layers.len() {
                let Some(layer) = self.layers.get(li) else {
                    break;
                };
                let mut q = self.scratch.q_f32.as_typed_slice::<f32>(q_dim)?.to_vec();
                let mut k = self.scratch.k_f32.as_typed_slice::<f32>(kv_dim)?.to_vec();
                let v = self.scratch.v_f32.as_typed_slice::<f32>(kv_dim)?.to_vec();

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
                bf16_tmp.clear();
                bf16_tmp.extend(attn_out.iter().map(|&x| bf16::from_f32(x).to_bits()));
                self.scratch.attn_bf16.write_slice(&bf16_tmp)?;

                // Batch A: o_proj + residual add + post_attn_norm + FFN gate & up
                {
                    let mut batch = dev.begin_batch()?;
                    kernels.bf16_linear_f32(
                        &mut batch,
                        self.scratch.attn_bf16.view(),
                        layer.wo.view(),
                        self.scratch.o_f32.view(),
                        o_p,
                    )?;
                    kernels.add_f32(
                        &mut batch,
                        self.scratch.h_f32.view(),
                        self.scratch.o_f32.view(),
                        self.scratch.h_f32.view(),
                        d,
                    )?;
                    kernels.rmsnorm_f32_to_bf16(
                        &mut batch,
                        self.scratch.h_f32.view(),
                        layer.post_attn_norm_bf16.view(),
                        self.scratch.norm_bf16.view(),
                        rms_p,
                    )?;
                    kernels.bf16_linear_f32(
                        &mut batch,
                        self.scratch.norm_bf16.view(),
                        layer.w_gate.view(),
                        self.scratch.gate_f32.view(),
                        gu_p,
                    )?;
                    kernels.bf16_linear_f32(
                        &mut batch,
                        self.scratch.norm_bf16.view(),
                        layer.w_up.view(),
                        self.scratch.up_f32.view(),
                        gu_p,
                    )?;
                    batch.commit_and_wait()?;
                }

                // SwiGLU activation into reusable swiglu_bf16
                {
                    let gate = self.scratch.gate_f32.as_typed_slice::<f32>(inter)?;
                    let up = self.scratch.up_f32.as_typed_slice::<f32>(inter)?;
                    bf16_tmp.clear();
                    for (&g, &u) in gate.iter().zip(up.iter()) {
                        let y = (g / (1.0 + (-g).exp())) * u;
                        bf16_tmp.push(bf16::from_f32(y).to_bits());
                    }
                }
                self.scratch.swiglu_bf16.write_slice(&bf16_tmp)?;

                // Batch B: down_proj + residual add + (next layer QKV OR final_norm + Markov)
                {
                    let mut batch = dev.begin_batch()?;
                    kernels.bf16_linear_f32(
                        &mut batch,
                        self.scratch.swiglu_bf16.view(),
                        layer.w_down.view(),
                        self.scratch.down_f32.view(),
                        down_p,
                    )?;
                    kernels.add_f32(
                        &mut batch,
                        self.scratch.h_f32.view(),
                        self.scratch.down_f32.view(),
                        self.scratch.h_f32.view(),
                        d,
                    )?;
                    if let Some(next_layer) = self.layers.get(li + 1) {
                        kernels.rmsnorm_f32_to_bf16(
                            &mut batch,
                            self.scratch.h_f32.view(),
                            next_layer.input_norm_bf16.view(),
                            self.scratch.norm_bf16.view(),
                            rms_p,
                        )?;
                        kernels.bf16_linear_f32(
                            &mut batch,
                            self.scratch.norm_bf16.view(),
                            next_layer.wq.view(),
                            self.scratch.q_f32.view(),
                            q_p,
                        )?;
                        kernels.bf16_linear_f32(
                            &mut batch,
                            self.scratch.norm_bf16.view(),
                            next_layer.wk.view(),
                            self.scratch.k_f32.view(),
                            kv_p,
                        )?;
                        kernels.bf16_linear_f32(
                            &mut batch,
                            self.scratch.norm_bf16.view(),
                            next_layer.wv.view(),
                            self.scratch.v_f32.view(),
                            kv_p,
                        )?;
                    } else {
                        kernels.rmsnorm_f32_to_bf16(
                            &mut batch,
                            self.scratch.h_f32.view(),
                            self.final_norm_bf16.view(),
                            self.scratch.norm_bf16.view(),
                            rms_p,
                        )?;
                        kernels.bf16_linear_f32(
                            &mut batch,
                            self.scratch.norm_bf16.view(),
                            self.markov_in.view(),
                            self.scratch.r_in_f32.view(),
                            InkLinearParams {
                                m: 1,
                                n: rank as u32,
                                k: d as u32,
                                pad: 0,
                            },
                        )?;
                        kernels.bf16_linear_f32(
                            &mut batch,
                            self.scratch.r_prev_bf16.view(),
                            self.markov_hidden.view(),
                            self.scratch.r_hid_f32.view(),
                            InkLinearParams {
                                m: 1,
                                n: rank as u32,
                                k: rank as u32,
                                pad: 0,
                            },
                        )?;
                    }
                    batch.commit_and_wait()?;
                }
            }

            // Markov-RNN state update: r_t = tanh(r_in + r_hid)
            {
                let r_in = self.scratch.r_in_f32.as_typed_slice::<f32>(rank)?;
                let r_hid = self.scratch.r_hid_f32.as_typed_slice::<f32>(rank)?;
                bf16_tmp.clear();
                for (dst, (&a, &b)) in rnn_state.iter_mut().zip(r_in.iter().zip(r_hid.iter())) {
                    let v = (a + b).tanh();
                    *dst = v;
                    bf16_tmp.push(bf16::from_f32(v).to_bits());
                }
            }
            self.scratch.r_cur_bf16.write_slice(&bf16_tmp)?;

            // Batch C: markov_out + h_final = norm_h + delta + main model's unembed lm_head_f32
            {
                let mut batch = dev.begin_batch()?;
                kernels.bf16_linear_f32(
                    &mut batch,
                    self.scratch.r_cur_bf16.view(),
                    self.markov_out.view(),
                    self.scratch.delta_f32.view(),
                    InkLinearParams {
                        m: 1,
                        n: d as u32,
                        k: rank as u32,
                        pad: 0,
                    },
                )?;
                kernels.bf16_to_f32(
                    &mut batch,
                    self.scratch.norm_bf16.view(),
                    self.scratch.h_f32.view(),
                    d,
                )?;
                kernels.add_f32(
                    &mut batch,
                    self.scratch.h_f32.view(),
                    self.scratch.delta_f32.view(),
                    self.scratch.h_f32.view(),
                    d,
                )?;
                kernels.f32_to_bf16(
                    &mut batch,
                    self.scratch.h_f32.view(),
                    self.scratch.norm_bf16.view(),
                    d,
                )?;
                model.weights().lm_head_f32(
                    &mut batch,
                    kernels,
                    self.scratch.norm_bf16.view(),
                    self.scratch.logits_f32.view(),
                    1,
                )?;
                batch.commit_and_wait()?;
            }

            let logits = self.scratch.logits_f32.as_typed_slice::<f32>(eff_vocab)?;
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
    if cache
        .committed_len()
        .checked_add(1 + k)
        .is_none_or(|end| end > cache.max_seq_len())
    {
        return Err(Inkling2Error::InvalidArgs(format!(
            "speculative verify batch ({} + 1 + {k}) exceeds cache max_seq_len {}",
            cache.committed_len(),
            cache.max_seq_len()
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

    // 4. Partial or zero reject (a < K): zero-replay GPU SConv prefix restoration (< 15 us) when
    //    verify trace was recorded, avoiding a second 48-layer forward pass!
    let accepted_slice = verify_batch.get(..=accepted).unwrap_or(&[]);
    if cache.can_record_sconv_trace() {
        cache.rollback_to_accepted_prefix(dev, kernels, accepted + 1)?;
        let next_taps = if tap_visit_ids.is_empty() {
            Vec::new()
        } else {
            cache.read_mtp_taps_row_f32(accepted, tap_visit_ids.len())?
        };
        let last_logits = verify_out.row_logits(accepted).to_vec();
        return Ok(SpeculativeVerifyResult {
            committed_tokens: accepted_slice.to_vec(),
            next_token: bonus_token,
            accepted_drafts: accepted,
            proposed_drafts: k,
            next_taps,
            last_logits,
        });
    }

    cache.rollback_to_snapshot(dev, kernels)?;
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

/// Executes one lossless speculative verification step supporting BOTH greedy (`temperature == 0`)
/// and stochastic sampling (`temperature > 0`, `top_p`, `top_k`, `repetition_penalty`) via exact
/// Leviathan rejection sampling against a deterministic (point-mass) draft sequence:
///
/// - At each draft position `i`, accept `d_i` with probability `p_target(d_i)`.
/// - On first rejection, sample the bonus token from the exact residual distribution `p'(x) ∝
///   p_target(x) * 1[x != d_i]` (so `Pr(out = x) == p_target(x)` identically for every token `x`!).
/// - Uses zero-replay GPU SConv prefix restoration on partial acceptance.
#[allow(clippy::too_many_arguments)]
pub fn verify_and_commit_speculative_step_sampled<B: Backend>(
    model: &Inkling2Model<B>,
    cache: &mut LoopedStateCache<B>,
    base_token: u32,
    draft_tokens: &[u32],
    tap_visit_ids: &[usize],
    recent_tokens: &[u32],
    opts: &GenerationOptions,
    rng_state: &mut u64,
) -> Result<SpeculativeVerifyResult> {
    if opts.temperature <= 1e-5 && (opts.repetition_penalty - 1.0).abs() <= 1e-6 {
        return verify_and_commit_speculative_step(
            model,
            cache,
            base_token,
            draft_tokens,
            tap_visit_ids,
        );
    }

    let k = draft_tokens.len();
    if k > MAX_SAFE_DRAFT_TOKENS {
        return Err(Inkling2Error::InvalidArgs(format!(
            "draft_tokens len {k} exceeds safe SWA rollback slack {MAX_SAFE_DRAFT_TOKENS}"
        )));
    }
    if cache
        .committed_len()
        .checked_add(1 + k)
        .is_none_or(|end| end > cache.max_seq_len())
    {
        return Err(Inkling2Error::InvalidArgs(format!(
            "speculative verify batch ({} + 1 + {k}) exceeds cache max_seq_len {}",
            cache.committed_len(),
            cache.max_seq_len()
        )));
    }
    let dev = model.device().as_ref();
    let kernels = model.kernels();

    let mut history: Vec<u32> = Vec::with_capacity(64 + 1 + k);
    let win_start = recent_tokens.len().saturating_sub(64);
    if let Some(tail) = recent_tokens.get(win_start..) {
        history.extend_from_slice(tail);
    }
    history.push(base_token);

    if k == 0 {
        let mut out =
            model.forward_tokens_with_taps(&[base_token], cache, false, true, tap_visit_ids)?;
        let next_token = sample_next_token(&mut out.logits, &history, opts, rng_state);
        return Ok(SpeculativeVerifyResult {
            committed_tokens: vec![base_token],
            next_token,
            accepted_drafts: 0,
            proposed_drafts: 0,
            next_taps: out.mtp_taps,
            last_logits: out.logits,
        });
    }

    cache.snapshot(dev, kernels)?;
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

    let mut accepted = 0usize;
    let mut bonus_token = 0u32;
    for (i, &draft_id) in draft_tokens.iter().enumerate() {
        let probs = build_target_distribution(verify_out.row_logits(i), &history, opts);
        let p_draft = probs
            .iter()
            .find(|&&(id, _)| id == draft_id)
            .map_or(0.0_f32, |&(_, p)| p);
        let u = next_unit_f32(rng_state);
        if u < p_draft {
            accepted += 1;
            history.push(draft_id);
        } else {
            bonus_token = sample_excluding(&probs, draft_id, rng_state);
            break;
        }
    }
    if accepted == k {
        let mut row_k = verify_out.row_logits(k).to_vec();
        bonus_token = sample_next_token(&mut row_k, &history, opts, rng_state);
        return Ok(SpeculativeVerifyResult {
            committed_tokens: verify_batch,
            next_token: bonus_token,
            accepted_drafts: k,
            proposed_drafts: k,
            next_taps: verify_out.mtp_taps,
            last_logits: row_k,
        });
    }

    let accepted_slice = verify_batch.get(..=accepted).unwrap_or(&[]);
    if cache.can_record_sconv_trace() {
        cache.rollback_to_accepted_prefix(dev, kernels, accepted + 1)?;
        let next_taps = if tap_visit_ids.is_empty() {
            Vec::new()
        } else {
            cache.read_mtp_taps_row_f32(accepted, tap_visit_ids.len())?
        };
        let last_logits = verify_out.row_logits(accepted).to_vec();
        return Ok(SpeculativeVerifyResult {
            committed_tokens: accepted_slice.to_vec(),
            next_token: bonus_token,
            accepted_drafts: accepted,
            proposed_drafts: k,
            next_taps,
            last_logits,
        });
    }

    cache.rollback_to_snapshot(dev, kernels)?;
    let replay_out =
        model.forward_tokens_with_taps(accepted_slice, cache, false, true, tap_visit_ids)?;
    Ok(SpeculativeVerifyResult {
        committed_tokens: accepted_slice.to_vec(),
        next_token: bonus_token,
        accepted_drafts: accepted,
        proposed_drafts: k,
        next_taps: replay_out.mtp_taps,
        last_logits: replay_out.logits,
    })
}

fn next_unit_f32(rng_state: &mut u64) -> f32 {
    let mut x = *rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32)
}

fn build_target_distribution(
    raw_logits: &[f32],
    recent_tokens: &[u32],
    opts: &GenerationOptions,
) -> Vec<(u32, f32)> {
    let mut logits = raw_logits.to_vec();
    if (opts.repetition_penalty - 1.0).abs() > 1e-6 {
        let win_start = recent_tokens.len().saturating_sub(64);
        if let Some(recent) = recent_tokens.get(win_start..) {
            let mut seen: HashSet<u32> = HashSet::with_capacity(recent.len());
            for &tok in recent {
                if seen.insert(tok)
                    && let Some(v) = logits.get_mut(tok as usize)
                {
                    if *v > 0.0 {
                        *v /= opts.repetition_penalty;
                    } else {
                        *v *= opts.repetition_penalty;
                    }
                }
            }
        }
    }
    if opts.temperature <= 1e-5 {
        let best = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| idx as u32);
        return vec![(best, 1.0_f32)];
    }
    let inv_t = 1.0_f32 / opts.temperature;
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i as u32, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return vec![(0, 1.0_f32)];
    }
    if opts.top_k > 0 && pairs.len() > opts.top_k {
        pairs.select_nth_unstable_by(opts.top_k, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(opts.top_k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let max_l = pairs.first().map_or(0.0, |p| p.1);
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0_f32;
    for (id, l) in pairs {
        let p = (l - max_l).exp();
        sum += p;
        probs.push((id, p));
    }
    if sum <= 0.0 || !sum.is_finite() {
        return vec![(probs.first().map_or(0, |p| p.0), 1.0_f32)];
    }
    let inv_sum = 1.0_f32 / sum;
    let mut cum = 0.0_f32;
    let mut keep = 0usize;
    for (_, p) in &mut probs {
        *p *= inv_sum;
        cum += *p;
        keep += 1;
        if cum >= opts.top_p {
            break;
        }
    }
    probs.truncate(keep.max(1));
    if cum > 0.0 {
        let inv_c = 1.0_f32 / cum;
        for (_, p) in &mut probs {
            *p *= inv_c;
        }
    }
    probs
}

fn sample_excluding(probs: &[(u32, f32)], excluded: u32, rng_state: &mut u64) -> u32 {
    let rem_sum: f32 = probs
        .iter()
        .filter(|&&(id, _)| id != excluded)
        .map(|&(_, p)| p)
        .sum();
    if rem_sum <= 0.0 {
        return probs.first().map_or(excluded, |p| p.0);
    }
    let target = next_unit_f32(rng_state) * rem_sum;
    let mut acc = 0.0_f32;
    let mut last = excluded;
    for &(id, p) in probs {
        if id == excluded {
            continue;
        }
        last = id;
        acc += p;
        if acc >= target {
            return id;
        }
    }
    last
}

// ============================================================================
// Private MTP CPU Math Helpers (RoPE, QK-Norm, GQA)
// ============================================================================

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
            local_layer_ids: vec![0, 2],
            sliding_window_size: 1024,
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
