use std::sync::Arc;

use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, DeviceView, EmbedParams, HcNormParams, QuantWeight,
    Qwen4Backend, Qwen4Kernels, Qwen4QuantExt, SafetensorsRepo,
};

use super::types::DRAFT_SHORTLIST_VOCAB;
use crate::{
    core::DenseBits,
    engine::{
        cache::{LayerCache, Scratch},
        config::TextConfig,
        error::Result,
        model::{
            GatedResidual, Layer, LinearWeight, Mixer, Moe, MoeRoutedWeights, PendingInject, Qsa,
            encode_hc_block, encode_moe_block, encode_qsa_block, encode_qsa_block_nvme,
            encode_qsa_block_with_mrope, load_hc, load_moe, load_qsa, load_quant_linear,
        },
        vision::MultimodalQsaView,
        vocab::VocabProjectionMap,
    },
};

/// Embedded 1-layer Lightning MTP draft head + 3-bit `151,680` shortlist
/// `draft_lm_head`.
#[derive(Debug)]
pub struct MtpHead<B: Backend> {
    /// Full-vector RMSNorm (`[D]`) applied to token embeddings before `fc_embedding`.
    pub(crate) pre_fc_norm_embedding: B::Buffer,
    /// Full-vector RMSNorm (`[HC * D]`) applied to 4-stream hidden state before `fc_hidden`.
    pub(crate) pre_fc_norm_hidden: B::Buffer,
    /// Embedding linear projection `[D, D]`.
    pub(crate) fc_embedding: LinearWeight<B>,
    /// Per-stream hidden linear projection `[D, D]` (applied to `[S * HC, D]`).
    pub(crate) fc_hidden: LinearWeight<B>,
    /// Single QSA + 256-expert MoE + 4-stream HC decoder layer (`mtp.layers.0`).
    pub(crate) layer: Layer<B>,
    /// Final MTP Hyper-Connection mixer (`mtp.hyper_connection_mixer`).
    pub(crate) final_hc: GatedResidual<B>,
    /// 3-bit (Metal) or 4-bit Marlin (SM80+ CUDA) GPU-compressed shortlist `draft_lm_head`.
    pub(crate) draft_lm_head: LinearWeight<B>,
    /// Active shortlist row count (`min(151_680, vocab_size)`, or full `active_vocab` when
    /// `--vocab-filter zh-en` is enabled).
    pub(crate) shortlist_vocab: u32,
    /// Optional shared compact-to-original vocabulary map (`clade:DES-399`).
    pub(crate) vocab_map: Option<Arc<VocabProjectionMap<B>>>,
}

impl<B: Qwen4Backend> MtpHead<B> {
    /// Detects and loads embedded `mtp.*` draft-head weights from `repo`, building the 3-bit
    /// `draft_lm_head` on GPU from `lm_head` in ~20 ms.
    ///
    /// Returns `Ok(None)` cleanly if the checkpoint does not include an embedded MTP head.
    ///
    /// # Errors
    ///
    /// Propagates safetensors or GPU allocation/requantization errors.
    #[allow(clippy::too_many_arguments)]
    pub fn try_load(
        ctx: &B,
        kernels: &Qwen4Kernels<B>,
        repo: &SafetensorsRepo,
        tc: &TextConfig,
        lm_head: &QuantWeight<B>,
        fold_one: bool,
        dense_bits: DenseBits,
        vocab_map: Option<Arc<VocabProjectionMap<B>>>,
    ) -> Result<Option<Self>> {
        let pfx = if repo.meta("mtp.fc_embedding.weight").is_some() {
            "mtp."
        } else if repo.meta("model.mtp.fc_embedding.weight").is_some() {
            "model.mtp."
        } else {
            return Ok(None);
        };

        let d = tc.hidden_size;
        let pre_fc_norm_embedding = repo.load_bf16_norm_weight(
            ctx,
            &format!("{pfx}pre_fc_norm_embedding.weight"),
            fold_one,
        )?;
        let pre_fc_norm_hidden =
            repo.load_bf16_norm_weight(ctx, &format!("{pfx}pre_fc_norm_hidden.weight"), fold_one)?;
        let fc_embedding = load_quant_linear(ctx, repo, &format!("{pfx}fc_embedding"), d)?;
        let fc_hidden = load_quant_linear(ctx, repo, &format!("{pfx}fc_hidden"), d)?;

        let lp = format!("{pfx}layers.0");
        let attn_hc = load_hc(
            ctx,
            repo,
            &format!("{lp}.attn_hyper_connection"),
            tc,
            fold_one,
            true,
        )?;
        let qsa = load_qsa(ctx, repo, &format!("{lp}.self_attn"), tc, fold_one)?;
        let mlp_hc = load_hc(
            ctx,
            repo,
            &format!("{lp}.mlp_hyper_connection"),
            tc,
            fold_one,
            true,
        )?;
        let mlp = load_moe(ctx, repo, &format!("{lp}.mlp"), tc)?;

        let final_hc = load_hc(
            ctx,
            repo,
            &format!("{pfx}hyper_connection_mixer"),
            tc,
            fold_one,
            false,
        )?;

        Self::from_loaded_parts(
            ctx,
            kernels,
            tc,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            attn_hc,
            qsa,
            mlp_hc,
            mlp,
            final_hc,
            lm_head,
            dense_bits,
            vocab_map,
        )
        .map(Some)
    }

    /// Assembles an [`MtpHead`] from pre-loaded projection/layer weights (shared by both the
    /// SafeTensors loader and the GGUF `blk.{num_layers}.nextn.*` loader, `clade:DES-604`).
    ///
    /// # Errors
    ///
    /// Propagates GPU dense compression, shortlist `draft_lm_head` requantization, or Marlin
    /// repacking errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_loaded_parts(
        ctx: &B,
        kernels: &Qwen4Kernels<B>,
        tc: &TextConfig,
        pre_fc_norm_embedding: B::Buffer,
        pre_fc_norm_hidden: B::Buffer,
        mut fc_embedding: QuantWeight<B>,
        mut fc_hidden: QuantWeight<B>,
        mut attn_hc: GatedResidual<B>,
        mut qsa: Qsa<B>,
        mut mlp_hc: GatedResidual<B>,
        mut mlp: Moe<B>,
        mut final_hc: GatedResidual<B>,
        lm_head: &QuantWeight<B>,
        dense_bits: DenseBits,
        vocab_map: Option<Arc<VocabProjectionMap<B>>>,
    ) -> Result<Self> {
        // Lossless MTP draft-layer dense compression (`clade:DES-399`, batched in 1 B::Batch
        // via `clade:RFC-69`): the main model strictly verifies all drafted tokens, so compressing
        // MTP's dense projections matches `--dense-bits` with zero output drift.
        if let Some(dense_target) = dense_bits.target_bits() {
            let mut to_compress: Vec<&mut QuantWeight<B>> = Vec::with_capacity(12);
            to_compress.push(&mut fc_embedding);
            to_compress.push(&mut fc_hidden);
            for lw in [
                &mut attn_hc.down,
                &mut attn_hc.up,
                &mut qsa.in_proj,
                &mut qsa.o_proj,
                &mut mlp_hc.down,
                &mut mlp_hc.up,
                &mut mlp.shared_gate_up,
                &mut mlp.shared_down,
                &mut final_hc.down,
                &mut final_hc.up,
            ] {
                if let Some(raw) = lw.as_raw_mut() {
                    to_compress.push(raw);
                }
            }
            let _ =
                QuantWeight::compress_batch_in_place(ctx, kernels, &mut to_compress, dense_target)?;
        }

        // Build shortlist `draft_lm_head` on GPU ONLY for the active `shortlist_vocab` rows:
        // 4-bit Marlin on SM80+ CUDA (167 MiB -> ~0.10 ms + higher acceptance!) or 3-bit on Metal.
        let shortlist_vocab = if vocab_map.is_some() {
            lm_head.out_dim
        } else {
            DRAFT_SHORTLIST_VOCAB.min(lm_head.out_dim)
        };
        let draft_bits_target = if kernels.has_marlin() { 4 } else { 3 };
        let draft_lm_head_raw =
            lm_head.requantize_rows(ctx, kernels, draft_bits_target, shortlist_vocab)?;

        // Repack MTP dense + 256-expert MoE + 4-bit `draft_lm_head` into SM80+ Marlin tiles so
        // batched MTP drafting runs in ~0.45 ms!
        let (fc_embedding, fc_hidden, draft_lm_head) = if kernels.has_marlin() {
            let can_marlin = |q: &QuantWeight<B>| {
                matches!(q.bits, 4 | 6 | 8)
                    && matches!(q.group_size, 64 | 128)
                    && q.in_dim.is_multiple_of(64)
            };
            let mut batch = ctx.begin_batch()?;
            let new_fc_emb = if can_marlin(&fc_embedding) {
                Some(kernels.marlin_repack_linear(ctx, &mut batch, &fc_embedding)?)
            } else {
                None
            };
            let new_fc_hid = if can_marlin(&fc_hidden) {
                Some(kernels.marlin_repack_linear(ctx, &mut batch, &fc_hidden)?)
            } else {
                None
            };
            let new_draft_lm = if can_marlin(&draft_lm_head_raw) {
                Some(kernels.marlin_repack_linear(ctx, &mut batch, &draft_lm_head_raw)?)
            } else {
                None
            };
            let repack_hc_inline = |hc_w: &mut GatedResidual<B>,
                                    batch: &mut B::Batch|
             -> Result<(Option<_>, Option<_>)> {
                let d_m = match &hc_w.down {
                    LinearWeight::Raw(q) if can_marlin(q) => {
                        Some(kernels.marlin_repack_linear(ctx, batch, q)?)
                    }
                    _ => None,
                };
                let u_m = match &hc_w.up {
                    LinearWeight::Raw(q)
                        if can_marlin(q)
                            && tc.hc_count == 4
                            && tc.hidden_size.is_multiple_of(16)
                            && tc.hc_lowrank_dim.is_multiple_of(64) =>
                    {
                        Some(kernels.marlin_repack_linear(ctx, batch, q)?)
                    }
                    _ => None,
                };
                Ok((d_m, u_m))
            };
            let (ahc_d, ahc_u) = repack_hc_inline(&mut attn_hc, &mut batch)?;
            let (mhc_d, mhc_u) = repack_hc_inline(&mut mlp_hc, &mut batch)?;
            let (fhc_d, fhc_u) = repack_hc_inline(&mut final_hc, &mut batch)?;
            let new_qsa_in = match &qsa.in_proj {
                LinearWeight::Raw(q) if can_marlin(q) => {
                    Some(kernels.marlin_repack_linear(ctx, &mut batch, q)?)
                }
                _ => None,
            };
            let new_qsa_o = match &qsa.o_proj {
                LinearWeight::Raw(q) if can_marlin(q) => {
                    Some(kernels.marlin_repack_linear(ctx, &mut batch, q)?)
                }
                _ => None,
            };
            let new_sh_gu = match &mlp.shared_gate_up {
                LinearWeight::Raw(q)
                    if can_marlin(q)
                        && q.out_dim == tc.shared_expert_intermediate_size * 2
                        && tc.shared_expert_intermediate_size.is_multiple_of(8) =>
                {
                    let half_i = tc.shared_expert_intermediate_size;
                    let w_half = (half_i as usize) * (q.in_dim as usize) * (q.bits as usize) / 8;
                    let sb_half = (half_i as usize) * ((q.in_dim / q.group_size) as usize) * 2;
                    Some(kernels.marlin_repack_gate_up(
                        ctx,
                        &mut batch,
                        q.w_q.slice(0, w_half)?,
                        q.scales.slice(0, sb_half)?,
                        q.biases.slice(0, sb_half)?,
                        q.w_q.slice(w_half, w_half)?,
                        q.scales.slice(sb_half, sb_half)?,
                        q.biases.slice(sb_half, sb_half)?,
                        1,
                        half_i,
                        q.in_dim,
                        q.bits,
                        q.group_size,
                    )?)
                }
                _ => None,
            };
            let new_sh_down = match &mlp.shared_down {
                LinearWeight::Raw(q) if can_marlin(q) => {
                    Some(kernels.marlin_repack_linear(ctx, &mut batch, q)?)
                }
                _ => None,
            };
            let new_routed = match &mlp.routed {
                MoeRoutedWeights::Raw {
                    switch_gate_w,
                    switch_gate_s,
                    switch_gate_b,
                    switch_up_w,
                    switch_up_s,
                    switch_up_b,
                    switch_down_w,
                    switch_down_s,
                    switch_down_b,
                } if tc.hidden_size.is_multiple_of(64)
                    && tc.moe_intermediate_size.is_multiple_of(64) =>
                {
                    let gu = kernels.marlin_repack_gate_up(
                        ctx,
                        &mut batch,
                        switch_gate_w.view(),
                        switch_gate_s.view(),
                        switch_gate_b.view(),
                        switch_up_w.view(),
                        switch_up_s.view(),
                        switch_up_b.view(),
                        tc.num_experts,
                        tc.moe_intermediate_size,
                        tc.hidden_size,
                        4,
                        64,
                    )?;
                    let down = kernels.marlin_repack_3d(
                        ctx,
                        &mut batch,
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        tc.num_experts,
                        tc.hidden_size,
                        tc.moe_intermediate_size,
                        4,
                        64,
                    )?;
                    Some((gu, down))
                }
                _ => None,
            };
            batch.commit_and_wait()?;
            if let Some(m) = ahc_d {
                attn_hc.down = LinearWeight::Marlin(m);
            }
            if let Some(m) = ahc_u {
                attn_hc.up = LinearWeight::Marlin(m);
            }
            if let Some(m) = mhc_d {
                mlp_hc.down = LinearWeight::Marlin(m);
            }
            if let Some(m) = mhc_u {
                mlp_hc.up = LinearWeight::Marlin(m);
            }
            if let Some(m) = fhc_d {
                final_hc.down = LinearWeight::Marlin(m);
            }
            if let Some(m) = fhc_u {
                final_hc.up = LinearWeight::Marlin(m);
            }
            if let Some(m) = new_qsa_in {
                qsa.in_proj = LinearWeight::Marlin(m);
            }
            if let Some(m) = new_qsa_o {
                qsa.o_proj = LinearWeight::Marlin(m);
            }
            if let Some(m) = new_sh_gu {
                mlp.shared_gate_up = LinearWeight::Marlin(m);
            }
            if let Some(m) = new_sh_down {
                mlp.shared_down = LinearWeight::Marlin(m);
            }
            if let Some((gu, down)) = new_routed {
                mlp.routed = MoeRoutedWeights::Marlin { gu, down };
            }
            (
                new_fc_emb.map_or(LinearWeight::Raw(fc_embedding), LinearWeight::Marlin),
                new_fc_hid.map_or(LinearWeight::Raw(fc_hidden), LinearWeight::Marlin),
                new_draft_lm.map_or(LinearWeight::Raw(draft_lm_head_raw), LinearWeight::Marlin),
            )
        } else {
            (
                LinearWeight::Raw(fc_embedding),
                LinearWeight::Raw(fc_hidden),
                LinearWeight::Raw(draft_lm_head_raw),
            )
        };

        tracing::info!(
            shortlist_vocab,
            draft_bits = draft_lm_head.bits(),
            dense_bits = %dense_bits,
            vocab_filtered = vocab_map.is_some(),
            "loaded embedded Lightning MTP head + shortlist draft_lm_head"
        );

        Ok(Self {
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            layer: Layer {
                ple: None,
                attn_hc,
                mixer: Mixer::Qsa(qsa),
                mlp_hc,
                mlp,
            },
            final_hc,
            draft_lm_head,
            shortlist_vocab,
            vocab_map,
        })
    }
}

impl<B: Backend> MtpHead<B> {
    /// Collects all weight `B::Buffer` references for inclusion in the backend residency set.
    pub(crate) fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        fn push_qw<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, q: &'a QuantWeight<B>) {
            v.push(&q.w_q);
            v.push(&q.scales);
            v.push(&q.biases);
        }
        fn push_hc<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, h: &'a GatedResidual<B>) {
            v.push(&h.hc_norm);
            h.down.push_buffers(v);
            h.up.push_buffers(v);
        }
        out.push(&self.pre_fc_norm_embedding);
        out.push(&self.pre_fc_norm_hidden);
        self.fc_embedding.push_buffers(out);
        self.fc_hidden.push_buffers(out);
        push_hc(out, &self.layer.attn_hc);
        push_hc(out, &self.layer.mlp_hc);
        if let Mixer::Qsa(q) = &self.layer.mixer {
            q.in_proj.push_buffers(out);
            out.push(&q.q_norm);
            out.push(&q.k_norm);
            out.push(&q.idx_q_norm);
            out.push(&q.idx_k_norm);
            q.o_proj.push_buffers(out);
        }
        out.push(&self.layer.mlp.gate_w);
        self.layer.mlp.routed.push_buffers(out);
        self.layer.mlp.shared_gate_up.push_buffers(out);
        self.layer.mlp.shared_down.push_buffers(out);
        push_qw(out, &self.layer.mlp.shared_gate);
        push_hc(out, &self.final_hc);
        self.draft_lm_head.push_buffers(out);
    }

    /// Encodes one Lightning MTP step (`s` tokens) into `batch`:
    /// - If `out_draft_tok` is `None`: **prime mode** (advances `mtp_cache` only, skips `final_hc`
    ///   & `draft_lm_head`!).
    /// - If `out_draft_tok` is `Some(tok_buf)`: computes the final position's `h_last` (copied into
    ///   `out_h_last` if provided) AND drafts the next token as the argmax of the 3-bit `151,680`
    ///   shortlist `draft_lm_head`. Drafts are always the head's most likely token: the verify pass
    ///   keeps a draft only when the main model draws the same token, so the likeliest draft is the
    ///   one most often kept.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_step(
        &self,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_cache: &mut LayerCache<B>,
        scratch: &Scratch<B>,
        out_h_last: Option<B::View<'_>>,
        out_draft: Option<B::View<'_>>,
    ) -> Result<()> {
        self.encode_step_inner(
            None,
            batch,
            pipes,
            tc,
            embed,
            hidden_in,
            next_token_ids,
            s,
            mtp_cache,
            scratch,
            out_h_last,
            out_draft,
            None,
            0,
            (None, [0, 0, 0]),
            None,
        )
    }

    /// Like [`Self::encode_step`], additionally supporting on-demand NVMe cold-page paging on the
    /// 11th MTP QSA layer when `mtp_cache` is `LayerCache::QsaPagedQ4` with an attached cold store.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder, NVMe IO, or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_step_nvme(
        &self,
        ctx: &B,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_cache: &mut LayerCache<B>,
        scratch: &Scratch<B>,
        host_tok_idx_buf: &mut Option<B::Buffer>,
        q4_accum_buf: &mut Option<B::Buffer>,
        out_h_last: Option<B::View<'_>>,
        out_draft: Option<B::View<'_>>,
    ) -> Result<()> {
        self.encode_step_nvme_with_vocab(
            ctx,
            batch,
            pipes,
            tc,
            embed,
            hidden_in,
            next_token_ids,
            s,
            mtp_cache,
            scratch,
            host_tok_idx_buf,
            q4_accum_buf,
            out_h_last,
            out_draft,
            None,
        )
    }

    /// Like [`Self::encode_step_nvme`], additionally capping the active row-prefix of raw
    /// `draft_lm_head` to `draft_vocab_limit` (lossless adaptive BPE vocabulary tiering,
    /// `clade:RES-236` P1-6).
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder, NVMe IO, or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_step_nvme_with_vocab(
        &self,
        ctx: &B,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_cache: &mut LayerCache<B>,
        scratch: &Scratch<B>,
        host_tok_idx_buf: &mut Option<B::Buffer>,
        q4_accum_buf: &mut Option<B::Buffer>,
        out_h_last: Option<B::View<'_>>,
        out_draft: Option<B::View<'_>>,
        draft_vocab_limit: Option<u32>,
    ) -> Result<()> {
        self.encode_step_inner(
            Some((ctx, host_tok_idx_buf, q4_accum_buf)),
            batch,
            pipes,
            tc,
            embed,
            hidden_in,
            next_token_ids,
            s,
            mtp_cache,
            scratch,
            out_h_last,
            out_draft,
            draft_vocab_limit,
            0,
            (None, [0, 0, 0]),
            None,
        )
    }

    /// Multimodal-aware variant of [`Self::encode_step_nvme_with_vocab`] supporting both 3D
    /// Interleaved MRoPE prefill (`mm_qsa = Some(...)`) and decoupled 1D decode offset
    /// (`rope_delta != 0`, `clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder, NVMe IO, or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_step_nvme_with_mrope(
        &self,
        ctx: &B,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_cache: &mut LayerCache<B>,
        scratch: &Scratch<B>,
        host_tok_idx_buf: &mut Option<B::Buffer>,
        q4_accum_buf: &mut Option<B::Buffer>,
        out_h_last: Option<B::View<'_>>,
        out_draft: Option<B::View<'_>>,
        draft_vocab_limit: Option<u32>,
        rope_delta: i32,
        straddle_anchor: (Option<u32>, [i32; 3]),
        mm_qsa: Option<MultimodalQsaView<'_, B>>,
    ) -> Result<()> {
        self.encode_step_inner(
            Some((ctx, host_tok_idx_buf, q4_accum_buf)),
            batch,
            pipes,
            tc,
            embed,
            hidden_in,
            next_token_ids,
            s,
            mtp_cache,
            scratch,
            out_h_last,
            out_draft,
            draft_vocab_limit,
            rope_delta,
            straddle_anchor,
            mm_qsa,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn encode_step_inner(
        &self,
        nvme_ctx: Option<(&B, &mut Option<B::Buffer>, &mut Option<B::Buffer>)>,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_cache: &mut LayerCache<B>,
        scratch: &Scratch<B>,
        out_h_last: Option<B::View<'_>>,
        out_draft: Option<B::View<'_>>,
        draft_vocab_limit: Option<u32>,
        rope_delta: i32,
        straddle_anchor: (Option<u32>, [i32; 3]),
        mm_qsa: Option<MultimodalQsaView<'_, B>>,
    ) -> Result<()> {
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let a = &scratch.arena;

        let emb_v = a.view(scratch.mtp_emb)?;
        let emb_norm_v = a.view(scratch.mtp_emb_norm)?;
        let proj_emb_v = a.view(scratch.mtp_proj_emb)?;
        let hid_norm_v = a.view(scratch.mtp_hid_norm)?;
        let proj_hid_v = a.view(scratch.mtp_proj_hid)?;
        let mut h_view = a.view(scratch.h_stream)?;
        let mut h_alt_view = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let block_out_v = a.view(scratch.block_out)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let logits_v = a.view(scratch.logits)?;

        // 1+2. Concurrent MTP input branches (`clade:RFC-69`):
        //      Stage A: `[embed_tile || pre_fc_norm_hidden]`
        //      Stage B: `[pre_fc_norm_embedding || fc_hidden]`
        //      Stage C: `fc_embedding`
        pipes.embedding_tile(
            batch,
            next_token_ids,
            embed.w_q.view(),
            embed.scales.view(),
            embed.biases.view(),
            emb_v,
            EmbedParams {
                s,
                d,
                hc: 1,
                bits: embed.bits,
                g: embed.group_size,
            },
        )?;
        pipes.rms_norm_full(
            batch,
            hidden_in,
            self.pre_fc_norm_hidden.view(),
            hid_norm_v,
            s,
            hc * d,
            tc.rms_norm_eps,
        )?;
        batch.barrier()?;

        pipes.rms_norm_full(
            batch,
            emb_v,
            self.pre_fc_norm_embedding.view(),
            emb_norm_v,
            s,
            d,
            tc.rms_norm_eps,
        )?;
        self.fc_hidden
            .encode_matmul(pipes, batch, hid_norm_v, proj_hid_v, s * hc)?;
        batch.barrier()?;

        self.fc_embedding
            .encode_matmul(pipes, batch, emb_norm_v, proj_emb_v, s)?;
        batch.barrier()?;

        // 3. Broadcast add -> `h_stream[S, HC*D]`
        pipes.mtp_add_broadcast(batch, proj_emb_v, proj_hid_v, h_view, s, hc, d)?;
        batch.barrier()?;

        // 4. Single MTP DecoderLayer (`attn_hc` -> `QSA` -> `mlp_hc` -> `256-expert MoE`)
        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.attn_hc,
            h_view,
            h_alt_view,
            None,
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }
        if let Mixer::Qsa(qsa) = &self.layer.mixer {
            if mm_qsa.is_some() || rope_delta != 0 {
                encode_qsa_block_with_mrope(
                    batch,
                    pipes,
                    tc,
                    qsa,
                    mtp_cache,
                    scratch,
                    s,
                    rope_delta,
                    straddle_anchor,
                    mm_qsa,
                )?;
            } else if let Some((ctx, host_tok_idx_buf, q4_accum_buf)) = nvme_ctx {
                encode_qsa_block_nvme(
                    ctx,
                    batch,
                    pipes,
                    tc,
                    qsa,
                    mtp_cache,
                    scratch,
                    host_tok_idx_buf,
                    q4_accum_buf,
                    s,
                )?;
            } else {
                encode_qsa_block(batch, pipes, tc, qsa, mtp_cache, scratch, s)?;
            }
        }

        // Prime-only mode stops right after updating `mtp_cache` — skips 256-expert MoE + HC!
        let Some(draft_tok_out) = out_draft else {
            return Ok(());
        };

        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.mlp_hc,
            h_view,
            h_alt_view,
            Some(PendingInject::Bf16(block_out_v, inj_a_v)),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_b_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }
        let moe_f32 = encode_moe_block(batch, pipes, tc, &self.layer.mlp, scratch, s)?;

        // 5. Final MTP `hyper_connection_mixer` on the last position (`proj_s = 1`) -> updates
        //    `h_tail` with the deferred MLP residual AND computes `mixed_v[1, D]`!
        let moe_accum_v = a.view(scratch.moe_accum_f32)?;
        let (h_tail, h_alt_tail, pending_tail) = if s > 1 {
            let last = (s - 1) as usize;
            let inj_tail = inj_b_v.subslice(last * hc as usize * 2, hc as usize * 2)?;
            let pend = if moe_f32 {
                PendingInject::F32(
                    moe_accum_v.subslice(last * d as usize * 4, d as usize * 4)?,
                    inj_tail,
                )
            } else {
                PendingInject::Bf16(
                    block_out_v.subslice(last * d as usize * 2, d as usize * 2)?,
                    inj_tail,
                )
            };
            (
                h_view.subslice(last * (hc * d) as usize * 2, (hc * d) as usize * 2)?,
                h_alt_view.subslice(last * (hc * d) as usize * 2, (hc * d) as usize * 2)?,
                pend,
            )
        } else {
            let pend = if moe_f32 {
                PendingInject::F32(moe_accum_v, inj_b_v)
            } else {
                PendingInject::Bf16(block_out_v, inj_b_v)
            };
            (h_view, h_alt_view, pend)
        };
        let final_h_tail = encode_hc_block(
            batch,
            pipes,
            &self.final_hc,
            h_tail,
            h_alt_tail,
            Some(pending_tail),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            HcNormParams {
                s: 1,
                hc,
                d,
                eps: tc.rms_norm_eps,
            },
            lr,
        )?;
        // Concurrent: `[copy final_h_tail -> out_h_last || 3-bit shortlist draft_lm_head]`!
        if let Some(h_dst) = out_h_last {
            pipes.copy_bf16_slice(batch, final_h_tail, h_dst, 0, 0, hc * d)?;
        }

        // 6. Shortlist `draft_lm_head` + GPU argmax (emitting original IDs!)
        let c2o = self.vocab_map.as_ref().map(|m| m.compact_to_orig.view());
        let active_vocab = match (&self.draft_lm_head, c2o) {
            (LinearWeight::Raw(_), None) => draft_vocab_limit
                .map_or(self.shortlist_vocab, |limit| {
                    limit.clamp(1024, self.shortlist_vocab)
                }),
            _ => self.shortlist_vocab,
        };
        match &self.draft_lm_head {
            LinearWeight::Marlin(mw) => {
                pipes.qmm_marlin(batch, mixed_v, mw.as_view(), logits_v, 1)?;
            }
            LinearWeight::Raw(q) => {
                let shortlist_w = q.slice_rows_view(active_vocab)?;
                pipes.qmv_or_qmm(batch, mixed_v, shortlist_w, logits_v, 1)?;
            }
            LinearWeight::Mxfp(mx) => {
                pipes.mxfp_matmul(batch, mixed_v, mx.as_view(), logits_v, 1)?;
            }
        }
        batch.barrier()?;
        pipes.argmax_bf16_mapped(batch, logits_v, draft_tok_out, c2o, 1, active_vocab)?;
        batch.barrier()?;
        Ok(())
    }
}
