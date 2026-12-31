//! Shared-prefix batched multi-question forward pass and batched transformer layer encoders.

use half::bf16;
use tensa_core::{CommandList, DeviceBuffer};

use super::{
    AttnProj, DeciderLayer, StrandsDeciderModel,
    cache::{CachedStateKv, RuntimeScratch, StateCacheKey},
};
use crate::{
    config::LayerAttentionType,
    error::{Result, StrandsDeciderError},
    kernels::StrandsDeciderBackend,
    params::{QkvNormRopeSplitParams, SharedPrefixSdpaParams},
    vision::{PreparedImage, VisionScratch},
};

impl<B: StrandsDeciderBackend> StrandsDeciderModel<B> {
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
    pub(super) fn forward_shared_prefix(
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
    pub(super) fn encode_non_shared_layer_batched(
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
    pub(super) fn encode_shared_layer_batched(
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
}
