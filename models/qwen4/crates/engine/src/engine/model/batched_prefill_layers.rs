use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn encode_batched_prefill_layers<'a>(
        &self,
        batch: &mut B::Batch,
        prefill_scratch: &'a Scratch<B>,
        caches: &mut [&mut ModelCache<B>],
        ids_buf: &B::Buffer,
        lens: &[u32],
        offsets: &[usize],
        total_s: u32,
        gdn_descs_buf: Option<&B::Buffer>,
        gdn_desc_bytes: usize,
        mut h_view: B::View<'a>,
        mut h_alt_view: B::View<'a>,
    ) -> Result<(B::View<'a>, B::View<'a>, bool)> {
        let tc = &self.config.text_config;
        let b = caches.len();
        let b_u32 = b as u32;
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let down_dim = lr + hc;
        let d_bytes = (d as usize) * 2;
        let hc_d_bytes = (hc as usize) * d_bytes;
        let a = &prefill_scratch.arena;
        let normed_v = a.view(prefill_scratch.normed)?;
        let hc_down_v = a.view(prefill_scratch.hc_down)?;
        let hc_w_v = a.view(prefill_scratch.hc_w)?;
        let hc_up_v = a.view(prefill_scratch.hc_up)?;
        let mixed_v = a.view(prefill_scratch.mixed_in)?;
        let block_out_v = a.view(prefill_scratch.block_out)?;
        let moe_accum_v = a.view(prefill_scratch.moe_accum_f32)?;
        let inj_a_v = a.view(prefill_scratch.inject_a)?;
        let inj_b_v = a.view(prefill_scratch.inject_b)?;
        let in_proj_v = a.view(prefill_scratch.in_proj_all)?;
        let q_v = a.view(prefill_scratch.q_buf)?;
        let k_v = a.view(prefill_scratch.k_buf)?;
        let v_v = a.view(prefill_scratch.v_buf)?;
        let g_v = a.view(prefill_scratch.g_buf)?;
        let beta_v = a.view(prefill_scratch.beta_buf)?;
        let gdn_y_v = a.view(prefill_scratch.gdn_y)?;
        let attn_gated_v = a.view(prefill_scratch.attn_gated)?;
        let gdn_qk_row_bytes =
            (tc.linear_num_key_heads as usize) * (tc.linear_key_head_dim as usize) * 2;
        let gdn_v_row_bytes =
            (tc.linear_num_value_heads as usize) * (tc.linear_value_head_dim as usize) * 2;
        let gdn_hv_f32_bytes = (tc.linear_num_value_heads as usize) * 4;
        let qsa_q_row_bytes = (tc.num_attention_heads as usize) * (tc.head_dim as usize) * 2;
        let rotary_dim = tc.rotary_dim();
        let log_theta_inv = -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
        let qsa_scale = (tc.head_dim as f32).sqrt().recip();
        let idx_scale = (tc.indexer_head_dim as f32).sqrt().recip();
        let r_idx = tc.indexer_compress_ratio.max(1);
        let norm_p = HcNormParams {
            s: total_s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };

        let mut has_pending = false;
        let mut pending_is_f32 = false;
        let mut pending_inj = inj_a_v;

        for (li, layer) in self.layers.iter().enumerate() {
            if let Some(ref ple) = layer.ple {
                if has_pending {
                    let mix_p = HcMixParams {
                        s: total_s,
                        hc,
                        d,
                        lowrank: lr,
                        down_dim,
                        emit_inject: 0,
                    };
                    if pending_is_f32 {
                        self.pipes.hc_inject_add_f32(
                            batch,
                            h_view,
                            moe_accum_v,
                            pending_inj,
                            mix_p,
                        )?;
                    } else {
                        self.pipes
                            .hc_inject_add(batch, h_view, block_out_v, pending_inj, mix_p)?;
                    }
                    has_pending = false;
                    pending_is_f32 = false;
                }
                let ple_emb_v = a.view(prefill_scratch.ple_emb)?;
                let ple_key_v = a.view(prefill_scratch.ple_key)?;
                let ple_val_v = a.view(prefill_scratch.ple_val)?;
                let ple_gated_v = a.view(prefill_scratch.ple_gated)?;
                let ple_cin_v = a.view(prefill_scratch.ple_conv_in)?;
                match ple.table.active_ref() {
                    PleTableRef::Resident(ResidentPleBuffers {
                        mults,
                        head_sizes,
                        head_row_offs,
                        table_w,
                        table_s,
                        table_b,
                        ..
                    }) => {
                        for (pi, cache) in caches.iter().enumerate() {
                            let LayerCache::DeltaNet {
                                ple_ngram_tail: Some(ple_nt),
                                ple_active,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "missing PLE cache on packed prefill".to_owned(),
                                ));
                            };
                            let cur_p = *ple_active;
                            let nxt_p = 1 - cur_p;
                            let off = offsets[pi];
                            let len = lens[pi];
                            self.pipes.ple_hash_lookup(
                                batch,
                                ple_nt[cur_p].view(),
                                ids_buf.slice(off * 4, (len as usize) * 4)?,
                                mults.view(),
                                head_sizes.view(),
                                head_row_offs.view(),
                                table_w.view(),
                                table_s.view(),
                                table_b.view(),
                                ple_emb_v.subslice(off * d_bytes, (len as usize) * d_bytes)?,
                                ple_nt[nxt_p].view(),
                                PleHashParams {
                                    s: len,
                                    ngram_size: u32::try_from(tc.ngram_size).unwrap_or(3),
                                    heads_per_ngram: u32::try_from(tc.heads_per_ngram).unwrap_or(8),
                                    num_heads: ple.num_heads,
                                    head_dim: ple.head_dim,
                                    bits: ple.bits,
                                    group_size: ple.group_size,
                                    _pad0: 0,
                                    eos_token_id: i64::from(self.eos_token_id),
                                    weight_scale: 1.0,
                                    _pad1: 0,
                                },
                            )?;
                        }
                    }
                    PleTableRef::Disk(disk) => {
                        let d_elems = d as usize;
                        disk.encode_lookup_segments(
                            &*self.ctx,
                            batch,
                            &self.pipes,
                            total_s as usize,
                            i64::from(self.eos_token_id),
                            ple_emb_v,
                            false,
                            |dp, out, eos| {
                                for (pi, cache) in caches.iter_mut().enumerate() {
                                    let LayerCache::DeltaNet {
                                        ple_ngram_tail: Some(ple_nt),
                                        ple_active,
                                        ..
                                    } = &mut cache.layers[li]
                                    else {
                                        return Err(EngineError::InvalidInput(
                                            "missing PLE cache on packed prefill".to_owned(),
                                        ));
                                    };
                                    let cur_p = *ple_active;
                                    let [p0, p1] = ple_nt;
                                    let (nt_cur, nt_nxt) =
                                        if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                                    let off = offsets[pi];
                                    let len = lens[pi] as usize;
                                    dp.lookup_one_slot_into(
                                        nt_cur,
                                        nt_nxt,
                                        ids_buf.slice(off * 4, len * 4)?,
                                        len,
                                        eos,
                                        &mut out[off * d_elems..(off + len) * d_elems],
                                    )?;
                                }
                                Ok(())
                            },
                        )?;
                    }
                }
                batch.barrier()?;
                self.pipes.qmv_or_qmm(
                    batch,
                    ple_emb_v,
                    ple.key_proj.as_view(),
                    ple_key_v,
                    total_s,
                )?;
                self.pipes.qmv_or_qmm(
                    batch,
                    ple_emb_v,
                    ple.value_proj.as_view(),
                    ple_val_v,
                    total_s,
                )?;
                batch.barrier()?;
                self.pipes.ple_gate_norm(
                    batch,
                    ple_key_v,
                    ple_val_v,
                    h_view,
                    ple.norm_key.view(),
                    ple.norm_query.view(),
                    ple.norm_conv.view(),
                    ple_gated_v,
                    ple_cin_v,
                    PleGateParams {
                        s: total_s,
                        hc,
                        d,
                        conv_k: tc.ple_conv_kernel_size,
                        dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                        eps: tc.rms_norm_eps,
                    },
                )?;
                batch.barrier()?;
                for (pi, cache) in caches.iter_mut().enumerate() {
                    let LayerCache::DeltaNet {
                        ple_conv_state: Some(ple_cs),
                        ple_active,
                        ..
                    } = &mut cache.layers[li]
                    else {
                        return Err(EngineError::InvalidInput(
                            "missing PLE conv state on packed prefill".to_owned(),
                        ));
                    };
                    let cur_p = *ple_active;
                    let nxt_p = 1 - cur_p;
                    let off = offsets[pi];
                    let len = lens[pi];
                    self.pipes.ple_short_conv_add(
                        batch,
                        ple_cin_v.subslice(off * hc_d_bytes, (len as usize) * hc_d_bytes)?,
                        ple_gated_v.subslice(off * hc_d_bytes, (len as usize) * hc_d_bytes)?,
                        ple_cs[cur_p].view(),
                        ple.conv_w.view(),
                        ple_cs[nxt_p].view(),
                        h_view.subslice(off * hc_d_bytes, (len as usize) * hc_d_bytes)?,
                        PleGateParams {
                            s: len,
                            hc,
                            d,
                            conv_k: tc.ple_conv_kernel_size,
                            dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                            eps: tc.rms_norm_eps,
                        },
                    )?;
                    *ple_active = nxt_p;
                }
                batch.barrier()?;
            }

            let next_inj = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                batch,
                &self.pipes,
                &layer.attn_hc,
                h_view,
                h_alt_view,
                if has_pending {
                    Some(if pending_is_f32 {
                        PendingInject::F32(moe_accum_v, pending_inj)
                    } else {
                        PendingInject::Bf16(block_out_v, pending_inj)
                    })
                } else {
                    None
                },
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                next_inj,
                norm_p,
                lr,
            )?;
            if next_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            pending_inj = next_inj;

            match &layer.mixer {
                Mixer::Gdn(gdn) => {
                    let in_stride_bytes = (gdn.in_proj.out_dim() as usize) * 2;
                    gdn.encode_in_proj(&self.pipes, batch, mixed_v, in_proj_v, total_s)?;
                    batch.barrier()?;
                    if let Some(gdn_descs) = gdn_descs_buf {
                        // Mega-Fused Varlen Batched GDN Prefill (`clade:RFC-132`): replaces 2*B
                        // per-prompt launches + gdn_norm_gated with ONE launch (`grid=(1, HV, B)`),
                        // keeping 128x128 head state in registers across all prompt tokens and
                        // skipping initial state reads when `zero_init = 1`!
                        self.pipes.gdn_varlen_prefill_batched(
                            batch,
                            in_proj_v,
                            gdn_descs.slice(li * b * gdn_desc_bytes, b * gdn_desc_bytes)?,
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            gdn.norm_w.view(),
                            attn_gated_v,
                            GdnParams {
                                s: b_u32,
                                hk: tc.linear_num_key_heads,
                                hv: tc.linear_num_value_heads,
                                d: tc.linear_key_head_dim,
                                conv_k: tc.linear_conv_kernel_dim,
                                in_stride: gdn.in_proj.out_dim(),
                                z_off: gdn.splits[0],
                                b_off: gdn.splits[1],
                                a_off: gdn.splits[2],
                                use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                                eps: tc.rms_norm_eps,
                            },
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                        for cache in caches.iter_mut() {
                            if let LayerCache::DeltaNet { conv_active, .. } = &mut cache.layers[li]
                            {
                                *conv_active = 1 - *conv_active;
                            }
                        }
                        batch.barrier()?;
                    } else {
                        // Stage 1: concurrent per-prompt `gdn_pre_gbeta`
                        for (pi, cache) in caches.iter().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_state,
                                conv_active,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN cache on packed prefill".to_owned(),
                                ));
                            };
                            let cur_c = *conv_active;
                            let nxt_c = 1 - cur_c;
                            let off = offsets[pi];
                            let len = lens[pi];
                            let len_u = len as usize;
                            self.pipes.gdn_pre_gbeta(
                                batch,
                                in_proj_v
                                    .subslice(off * in_stride_bytes, len_u * in_stride_bytes)?,
                                conv_state[cur_c].view(),
                                conv_state[nxt_c].view(),
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                q_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                k_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                v_v.subslice(off * gdn_v_row_bytes, len_u * gdn_v_row_bytes)?,
                                g_v.subslice(off * gdn_hv_f32_bytes, len_u * gdn_hv_f32_bytes)?,
                                beta_v
                                    .subslice(off * gdn_hv_f32_bytes, len_u * gdn_hv_f32_bytes)?,
                                GdnParams {
                                    s: len,
                                    hk: tc.linear_num_key_heads,
                                    hv: tc.linear_num_value_heads,
                                    d: tc.linear_key_head_dim,
                                    conv_k: tc.linear_conv_kernel_dim,
                                    in_stride: gdn.in_proj.out_dim(),
                                    z_off: gdn.splits[0],
                                    b_off: gdn.splits[1],
                                    a_off: gdn.splits[2],
                                    use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                                    eps: tc.rms_norm_eps,
                                },
                            )?;
                        }
                        batch.barrier()?;
                        // Stage 2: concurrent per-prompt `gdn_step_only`
                        let multi_prompt = caches.len() > 1;
                        for (pi, cache) in caches.iter_mut().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_active,
                                recurrent_state,
                                ..
                            } = &mut cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN cache on packed prefill".to_owned(),
                                ));
                            };
                            *conv_active = 1 - *conv_active;
                            let off = offsets[pi];
                            let len = lens[pi];
                            let len_u = len as usize;
                            let gp = GdnParams {
                                s: len,
                                hk: tc.linear_num_key_heads,
                                hv: tc.linear_num_value_heads,
                                d: tc.linear_key_head_dim,
                                conv_k: tc.linear_conv_kernel_dim,
                                in_stride: gdn.in_proj.out_dim(),
                                z_off: gdn.splits[0],
                                b_off: gdn.splits[1],
                                a_off: gdn.splits[2],
                                use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                                eps: tc.rms_norm_eps,
                            };
                            if multi_prompt {
                                self.pipes.gdn_step_baseline_typed(
                                    batch,
                                    q_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                    k_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                    v_v.subslice(off * gdn_v_row_bytes, len_u * gdn_v_row_bytes)?,
                                    g_v.subslice(off * gdn_hv_f32_bytes, len_u * gdn_hv_f32_bytes)?,
                                    beta_v.subslice(
                                        off * gdn_hv_f32_bytes,
                                        len_u * gdn_hv_f32_bytes,
                                    )?,
                                    recurrent_state.view(),
                                    gdn_y_v
                                        .subslice(off * gdn_v_row_bytes, len_u * gdn_v_row_bytes)?,
                                    recurrent_state.view(),
                                    gp,
                                    self.gdn_state_dtype.storage_mode(),
                                )?;
                            } else {
                                self.pipes.gdn_step_only_typed(
                                    batch,
                                    q_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                    k_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                    v_v.subslice(off * gdn_v_row_bytes, len_u * gdn_v_row_bytes)?,
                                    g_v.subslice(off * gdn_hv_f32_bytes, len_u * gdn_hv_f32_bytes)?,
                                    beta_v.subslice(
                                        off * gdn_hv_f32_bytes,
                                        len_u * gdn_hv_f32_bytes,
                                    )?,
                                    recurrent_state.view(),
                                    gdn_y_v
                                        .subslice(off * gdn_v_row_bytes, len_u * gdn_v_row_bytes)?,
                                    recurrent_state.view(),
                                    gp,
                                    self.gdn_state_dtype.storage_mode(),
                                )?;
                            }
                        }
                        batch.barrier()?;
                        // Stage 3: packed stateless `gdn_norm_gated` (`S = total_s`)
                        self.pipes.gdn_norm_gated(
                            batch,
                            gdn_y_v,
                            in_proj_v,
                            gdn.norm_w.view(),
                            attn_gated_v,
                            GdnParams {
                                s: total_s,
                                hk: tc.linear_num_key_heads,
                                hv: tc.linear_num_value_heads,
                                d: tc.linear_key_head_dim,
                                conv_k: tc.linear_conv_kernel_dim,
                                in_stride: gdn.in_proj.out_dim(),
                                z_off: gdn.splits[0],
                                b_off: gdn.splits[1],
                                a_off: gdn.splits[2],
                                use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                                eps: tc.rms_norm_eps,
                            },
                        )?;
                        batch.barrier()?;
                    }
                    gdn.encode_out_proj(&self.pipes, batch, attn_gated_v, block_out_v, total_s)?;
                    batch.barrier()?;
                }
                Mixer::Qsa(qsa) => {
                    let in_stride_bytes = (qsa.in_proj.out_dim() as usize) * 2;
                    qsa.encode_in_proj(&self.pipes, batch, mixed_v, in_proj_v, total_s)?;
                    batch.barrier()?;
                    // Concurrent per-prompt QSA indexer update + QK RoPE KV write + dense SDPA
                    for (pi, cache) in caches.iter_mut().enumerate() {
                        let LayerCache::Qsa {
                            k_cache,
                            v_cache,
                            pending_k,
                            block_keys,
                            max_ctx,
                            offset,
                        } = &mut cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "mismatched QSA cache on packed prefill".to_owned(),
                            ));
                        };
                        let off = offsets[pi];
                        let len = lens[pi];
                        let len_u = len as usize;
                        let new_off = *offset + len;
                        let idx_p = IndexerParams {
                            s: len,
                            in_stride: qsa.in_proj.out_dim(),
                            idx_off: qsa.splits[2],
                            n_heads: tc.indexer_n_heads,
                            head_dim: tc.indexer_head_dim,
                            rotary_dim,
                            r: r_idx,
                            prev_offset: *offset,
                            n_blocks: new_off / r_idx,
                            block_topk: tc.indexer_budget / r_idx,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: idx_scale,
                        };
                        self.pipes.qsa_indexer_update(
                            batch,
                            in_proj_v.subslice(off * in_stride_bytes, len_u * in_stride_bytes)?,
                            qsa.idx_k_norm.view(),
                            pending_k.view(),
                            block_keys.view(),
                            idx_p,
                        )?;
                        self.pipes.qsa_dense_gated(
                            batch,
                            in_proj_v.subslice(off * in_stride_bytes, len_u * in_stride_bytes)?,
                            qsa.q_norm.view(),
                            qsa.k_norm.view(),
                            q_v.subslice(off * qsa_q_row_bytes, len_u * qsa_q_row_bytes)?,
                            k_cache.view(),
                            v_cache.view(),
                            attn_gated_v
                                .subslice(off * qsa_q_row_bytes, len_u * qsa_q_row_bytes)?,
                            QsaParams {
                                s: len,
                                hq: tc.num_attention_heads,
                                hk: tc.num_key_value_heads,
                                d: tc.head_dim,
                                in_stride: qsa.in_proj.out_dim(),
                                k_off: qsa.splits[0],
                                v_off: qsa.splits[1],
                                rotary_dim,
                                offset: *offset,
                                max_ctx: *max_ctx,
                                eps: tc.rms_norm_eps,
                                log_theta_inv,
                                scale: qsa_scale,
                            },
                        )?;
                        *offset = new_off;
                    }
                    batch.barrier()?;
                    qsa.encode_o_proj(&self.pipes, batch, attn_gated_v, block_out_v, total_s)?;
                    batch.barrier()?;
                }
            }

            let mlp_inj = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                batch,
                &self.pipes,
                &layer.mlp_hc,
                h_view,
                h_alt_view,
                Some(PendingInject::Bf16(block_out_v, pending_inj)),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                mlp_inj,
                norm_p,
                lr,
            )?;
            if next_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            pending_inj = mlp_inj;
            has_pending = true;
            pending_is_f32 =
                encode_moe_block(batch, &self.pipes, tc, &layer.mlp, prefill_scratch, total_s)?;
        }

        Ok((h_view, pending_inj, pending_is_f32))
    }
}
