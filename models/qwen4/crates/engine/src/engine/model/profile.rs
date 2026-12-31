use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Profiles one `S = 1` decode step broken down by operator family (ms) to pinpoint any
    /// remaining hardware bottleneck (`clade:DES-398`).
    ///
    /// # Errors
    ///
    /// Propagates GPU backend errors.
    pub fn profile_decode_breakdown(&self) -> Result<Vec<(&'static str, f64)>> {
        let tc = &self.config.text_config;
        let mut cache = self.new_cache(512)?;
        let scratch = self.new_scratch(1)?;
        let tok = self.ctx.buffer_from_slice(&[42_i32])?;
        let out_tok = self.ctx.alloc_buffer(4, Placement::Host)?;

        // Warm up 5 steps so all weights are resident in GPU page tables.
        for _ in 0..5 {
            let mut b = self.begin_decode_batch()?;
            self.encode_forward_and_argmax(
                &mut b,
                tok.view(),
                1,
                &mut cache,
                &scratch,
                out_tok.view(),
                true,
            )?;
            b.commit_and_wait()?;
        }

        let a = &scratch.arena;
        let h_v = a.view(scratch.h_stream)?;
        let h_alt_v = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let k_v = a.view(scratch.k_buf)?;
        let v_v = a.view(scratch.v_buf)?;
        let g_v = a.view(scratch.g_buf)?;
        let beta_v = a.view(scratch.beta_buf)?;
        let gdn_y_v = a.view(scratch.gdn_y)?;
        let attn_gated_v = a.view(scratch.attn_gated)?;
        let block_out_v = a.view(scratch.block_out)?;
        let logits_v = a.view(scratch.logits)?;

        let (d, hc, lr) = (tc.hidden_size, tc.hc_count, tc.hc_lowrank_dim);
        let norm_p = HcNormParams {
            s: 1,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let iters = 10_usize;

        let bench = |f: &mut dyn FnMut(&mut B::Batch) -> Result<()>| -> Result<f64> {
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut b = self.begin_decode_batch()?;
                f(&mut b)?;
                b.commit_and_wait()?;
            }
            Ok(t0.elapsed().as_secs_f64() * 1e3 / (iters as f64))
        };

        let ms_hc = bench(&mut |b| {
            let mut hc_cur = h_v;
            let mut hc_alt = h_alt_v;
            for layer in &self.layers {
                let n1 = encode_hc_block(
                    b,
                    &self.pipes,
                    &layer.attn_hc,
                    hc_cur,
                    hc_alt,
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
                if n1 == hc_alt {
                    std::mem::swap(&mut hc_cur, &mut hc_alt);
                }
                let n2 = encode_hc_block(
                    b,
                    &self.pipes,
                    &layer.mlp_hc,
                    hc_cur,
                    hc_alt,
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
                if n2 == hc_alt {
                    std::mem::swap(&mut hc_cur, &mut hc_alt);
                }
            }
            let _ = encode_hc_block(
                b,
                &self.pipes,
                &self.final_hc,
                hc_cur,
                hc_alt,
                Some(PendingInject::Bf16(block_out_v, inj_b_v)),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                inj_a_v,
                norm_p,
                lr,
            )?;
            Ok(())
        })?;

        let ms_gdn_proj = bench(&mut |b| {
            for layer in &self.layers {
                if let Mixer::Gdn(gdn) = &layer.mixer {
                    gdn.encode_in_proj(&self.pipes, b, mixed_v, in_proj_v, 1)?;
                    b.barrier()?;
                    gdn.encode_out_proj(&self.pipes, b, attn_gated_v, block_out_v, 1)?;
                    b.barrier()?;
                }
            }
            Ok(())
        })?;

        let ms_gdn_core = bench(&mut |b| {
            for (li, layer) in self.layers.iter().enumerate() {
                if let (
                    Mixer::Gdn(gdn),
                    LayerCache::DeltaNet {
                        conv_state,
                        recurrent_state,
                        ..
                    },
                ) = (&layer.mixer, &cache.layers[li])
                {
                    let prof_gdn_p = GdnParams {
                        s: 1,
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
                    if self.gdn_state_dtype.is_compact() {
                        self.pipes.gdn_pre_gbeta(
                            b,
                            in_proj_v,
                            conv_state[0].view(),
                            conv_state[1].view(),
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            q_v,
                            k_v,
                            v_v,
                            g_v,
                            beta_v,
                            prof_gdn_p,
                        )?;
                        b.barrier()?;
                        self.pipes.gdn_step_and_norm_gated_typed(
                            b,
                            q_v,
                            k_v,
                            v_v,
                            g_v,
                            beta_v,
                            recurrent_state.view(),
                            gdn_y_v,
                            recurrent_state.view(),
                            in_proj_v,
                            gdn.norm_w.view(),
                            attn_gated_v,
                            prof_gdn_p,
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                    } else {
                        self.pipes.gdn_core(
                            b,
                            in_proj_v,
                            conv_state[0].view(),
                            conv_state[1].view(),
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            gdn.norm_w.view(),
                            recurrent_state.view(),
                            recurrent_state.view(),
                            q_v,
                            k_v,
                            v_v,
                            g_v,
                            beta_v,
                            gdn_y_v,
                            attn_gated_v,
                            prof_gdn_p,
                        )?;
                    }
                    b.barrier()?;
                }
            }
            Ok(())
        })?;

        let ms_qsa = bench(&mut |b| {
            for (li, layer) in self.layers.iter().enumerate() {
                if let (
                    Mixer::Qsa(qsa),
                    LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        max_ctx,
                        offset,
                        ..
                    },
                ) = (&layer.mixer, &cache.layers[li])
                {
                    qsa.encode_in_proj(&self.pipes, b, mixed_v, in_proj_v, 1)?;
                    b.barrier()?;
                    let rotary_dim = tc.rotary_dim();
                    self.pipes.qsa_dense_gated(
                        b,
                        in_proj_v,
                        qsa.q_norm.view(),
                        qsa.k_norm.view(),
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        attn_gated_v,
                        QsaParams {
                            s: 1,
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
                            log_theta_inv: -2.0_f32 * tc.rope_parameters.rope_theta.log2()
                                / (rotary_dim as f32),
                            scale: (tc.head_dim as f32).sqrt().recip(),
                        },
                    )?;
                    b.barrier()?;
                    qsa.encode_o_proj(&self.pipes, b, attn_gated_v, block_out_v, 1)?;
                    b.barrier()?;
                }
            }
            Ok(())
        })?;

        let ms_moe = bench(&mut |b| {
            for layer in &self.layers {
                encode_moe_block(b, &self.pipes, tc, &layer.mlp, &scratch, 1)?;
            }
            Ok(())
        })?;

        let ms_lm = bench(&mut |b| {
            self.lm_head
                .encode_matmul(&self.pipes, b, mixed_v, logits_v, 1)?;
            b.barrier()?;
            self.pipes.argmax_bf16_mapped(
                b,
                logits_v,
                out_tok.view(),
                self.vocab_c2o(),
                1,
                self.active_vocab(),
            )?;
            b.barrier()?;
            Ok(())
        })?;

        let ms_full = bench(&mut |b| {
            self.encode_forward_and_argmax(
                b,
                tok.view(),
                1,
                &mut cache,
                &scratch,
                out_tok.view(),
                true,
            )
        })?;

        // Measure 20 consecutive steps with distinct token IDs (realistic PLE random-row access).
        let mut tbuf = self.ctx.alloc_buffer(4, Placement::Host)?;
        let t_rand = Instant::now();
        for step in 0..20_i32 {
            tbuf.write_slice(&[1000 + step * 997])?;
            let mut b = self.begin_decode_batch()?;
            self.encode_forward_and_argmax(
                &mut b,
                tbuf.view(),
                1,
                &mut cache,
                &scratch,
                out_tok.view(),
                true,
            )?;
            b.commit_and_wait()?;
        }
        let ms_full_rand = t_rand.elapsed().as_secs_f64() * 1e3 / 20.0;

        Ok(vec![
            ("81x HC", ms_hc),
            ("30x GDN proj", ms_gdn_proj),
            ("30x GDN core", ms_gdn_core),
            ("10x QSA", ms_qsa),
            ("40x MoE+shared", ms_moe),
            ("lm_head+argmax", ms_lm),
            ("FULL 1-step", ms_full),
            ("FULL rand-tok", ms_full_rand),
        ])
    }

    /// Profiles per-stage latency (`ms/step`) of a continuous-batching decode step at `B =
    /// caches.len()` using the live `caches` and `ws` right after real decode steps (so `mixed_in`
    /// carries genuine distinct or same-prompt activations and realistic MoE expert routing).
    ///
    /// # Errors
    ///
    /// Propagates GPU backend or invalid-input errors.
    #[allow(clippy::too_many_lines)]
    pub fn profile_batched_decode_breakdown(
        &self,
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<(&'static str, f64)>> {
        let b_usize = caches.len();
        let s = u32::try_from(b_usize).map_err(|_| {
            EngineError::InvalidInput(format!("batch size {b_usize} overflows u32"))
        })?;
        let tc = &self.config.text_config;
        let max_ctx_needed = caches.iter().map(|c| c.max_ctx).max().unwrap_or(ws.max_ctx);
        self.ensure_batched_workspace(ws, s, max_ctx_needed)?;
        let _ = self.fill_batched_slot_table_ring(ws, 0, caches)?;

        let a = &ws.scratch.arena;
        let h_v = a.view(ws.scratch.h_stream)?;
        let h_alt_v = a.view(ws.scratch.h_stream_alt)?;
        let normed_v = a.view(ws.scratch.normed)?;
        let hc_down_v = a.view(ws.scratch.hc_down)?;
        let hc_w_v = a.view(ws.scratch.hc_w)?;
        let hc_up_v = a.view(ws.scratch.hc_up)?;
        let mixed_v = a.view(ws.scratch.mixed_in)?;
        let inj_a_v = a.view(ws.scratch.inject_a)?;
        let in_proj_v = a.view(ws.scratch.in_proj_all)?;
        let q_v = a.view(ws.scratch.q_buf)?;
        let k_v = a.view(ws.scratch.k_buf)?;
        let v_v = a.view(ws.scratch.v_buf)?;
        let g_v = a.view(ws.scratch.g_buf)?;
        let beta_v = a.view(ws.scratch.beta_buf)?;
        let gdn_y_v = a.view(ws.scratch.gdn_y)?;
        let attn_gated_v = a.view(ws.scratch.attn_gated)?;
        let block_out_v = a.view(ws.scratch.block_out)?;
        let logits_v = a.view(ws.scratch.logits)?;
        let out_tok_v = ws.out_tok_buf.view();

        let (d, hc, lr) = (tc.hidden_size, tc.hc_count, tc.hc_lowrank_dim);
        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let iters = 10_usize;

        let bench = |f: &mut dyn FnMut(&mut B::Batch) -> Result<()>| -> Result<f64> {
            // 1 warmup + `iters` measured
            {
                let mut b = self.ctx.begin_concurrent_batch(false)?;
                f(&mut b)?;
                b.commit_and_wait()?;
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut b = self.ctx.begin_concurrent_batch(false)?;
                f(&mut b)?;
                b.commit_and_wait()?;
            }
            Ok(t0.elapsed().as_secs_f64() * 1e3 / (iters as f64))
        };

        let ms_hc = bench(&mut |b| {
            let mut hc_cur = h_v;
            let mut hc_alt = h_alt_v;
            for layer in &self.layers {
                let n1 = encode_hc_block(
                    b,
                    &self.pipes,
                    &layer.attn_hc,
                    hc_cur,
                    hc_alt,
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
                if n1 == hc_alt {
                    std::mem::swap(&mut hc_cur, &mut hc_alt);
                }
                let n2 = encode_hc_block(
                    b,
                    &self.pipes,
                    &layer.mlp_hc,
                    hc_cur,
                    hc_alt,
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
                if n2 == hc_alt {
                    std::mem::swap(&mut hc_cur, &mut hc_alt);
                }
            }
            let _ = encode_hc_block(
                b,
                &self.pipes,
                &self.final_hc,
                hc_cur,
                hc_alt,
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
            Ok(())
        })?;

        let ms_gdn_proj = bench(&mut |b| {
            for layer in &self.layers {
                if let Mixer::Gdn(gdn) = &layer.mixer {
                    gdn.encode_in_proj(&self.pipes, b, mixed_v, in_proj_v, s)?;
                    b.barrier()?;
                    gdn.encode_out_proj(&self.pipes, b, gdn_y_v, block_out_v, s)?;
                    b.barrier()?;
                }
            }
            Ok(())
        })?;

        let slot_table_v = ws.slot_table.as_ref().map(B::Buffer::view);
        let ms_gdn_core = bench(&mut |b| {
            if let Some(st_v) = slot_table_v {
                for (li, layer) in self.layers.iter().enumerate() {
                    if let Mixer::Gdn(gdn) = &layer.mixer {
                        let gdn_slots_v =
                            st_v.subslice(ws.layer_slot_offs[li], b_usize * GDN_SLOT_DESC_BYTES)?;
                        let gdn_p = GdnParams {
                            s,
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
                        if self.pipes.has_gdn_fused_step_batched()
                            && gdn_p.d == 128
                            && gdn_p.conv_k == 4
                        {
                            self.pipes.gdn_fused_step_batched(
                                b,
                                in_proj_v,
                                gdn_slots_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                gdn.norm_w.view(),
                                attn_gated_v,
                                gdn_p,
                                self.gdn_state_dtype.storage_mode(),
                            )?;
                            b.barrier()?;
                        } else {
                            self.pipes.gdn_pre_gbeta_batched(
                                b,
                                in_proj_v,
                                gdn_slots_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                q_v,
                                k_v,
                                v_v,
                                g_v,
                                beta_v,
                                gdn_p,
                            )?;
                            b.barrier()?;
                            if gdn_p.d == 128 {
                                self.pipes.gdn_step_norm_gated_batched_typed(
                                    b,
                                    q_v,
                                    k_v,
                                    v_v,
                                    g_v,
                                    beta_v,
                                    gdn_slots_v,
                                    in_proj_v,
                                    gdn.norm_w.view(),
                                    attn_gated_v,
                                    gdn_p,
                                    self.gdn_state_dtype.storage_mode(),
                                )?;
                                b.barrier()?;
                            } else {
                                self.pipes.gdn_step_batched(
                                    b,
                                    q_v,
                                    k_v,
                                    v_v,
                                    g_v,
                                    beta_v,
                                    gdn_slots_v,
                                    gdn_y_v,
                                    gdn_p,
                                )?;
                                b.barrier()?;
                                self.pipes.gdn_norm_gated(
                                    b,
                                    gdn_y_v,
                                    in_proj_v,
                                    gdn.norm_w.view(),
                                    attn_gated_v,
                                    gdn_p,
                                )?;
                                b.barrier()?;
                            }
                        }
                    }
                }
            }
            Ok(())
        })?;

        let ms_qsa = bench(&mut |b| {
            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_scale = (tc.head_dim as f32).sqrt().recip();
            for (li, layer) in self.layers.iter().enumerate() {
                if let Mixer::Qsa(qsa) = &layer.mixer {
                    qsa.encode_in_proj(&self.pipes, b, mixed_v, in_proj_v, s)?;
                    b.barrier()?;
                    if let Some(st_v) = slot_table_v {
                        let qsa_slots_v =
                            st_v.subslice(ws.layer_slot_offs[li], b_usize * QSA_SLOT_DESC_BYTES)?;
                        let qsa_p = QsaParams {
                            s,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim(),
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: 0,
                            max_ctx: 0,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: qsa_scale,
                        };
                        self.pipes.qsa_qk_rope_kv_batched(
                            b,
                            in_proj_v,
                            qsa.q_norm.view(),
                            qsa.k_norm.view(),
                            q_v,
                            qsa_slots_v,
                            qsa_p,
                        )?;
                        b.barrier()?;
                        self.pipes.qsa_dense_sdpa_gated_batched(
                            b,
                            q_v,
                            in_proj_v,
                            qsa_slots_v,
                            attn_gated_v,
                            qsa_p,
                        )?;
                        b.barrier()?;
                    }
                    qsa.encode_o_proj(&self.pipes, b, attn_gated_v, block_out_v, s)?;
                    b.barrier()?;
                }
            }
            Ok(())
        })?;

        // Re-populate `mixed_v` with realistic layer-0 activations from `h_v` before MoE profiling.
        let ms_moe_all = bench(&mut |b| {
            for layer in &self.layers {
                encode_moe_block(b, &self.pipes, tc, &layer.mlp, &ws.scratch, s)?;
            }
            Ok(())
        })?;

        let ms_moe_shared_router = bench(&mut |b| {
            let moe_logits_v = a.view(ws.scratch.moe_logits)?;
            let moe_idx_v = a.view(ws.scratch.moe_top_idx)?;
            let moe_w_v = a.view(ws.scratch.moe_top_w)?;
            let sh_gu_v = a.view(ws.scratch.shared_gu)?;
            let sh_act_v = a.view(ws.scratch.shared_act)?;
            let sh_out_v = a.view(ws.scratch.shared_out)?;
            let sh_gate_v = a.view(ws.scratch.shared_gate)?;
            let moe_p = MoeParams {
                s,
                d,
                i: tc.moe_intermediate_size,
                e: tc.num_experts,
                top_k: tc.num_experts_per_tok,
                g: 64,
            };
            for layer in &self.layers {
                let mlp = &layer.mlp;
                self.pipes.moe_router_topk(
                    b,
                    mixed_v,
                    mlp.gate_w.view(),
                    moe_logits_v,
                    moe_idx_v,
                    moe_w_v,
                    moe_p,
                )?;
                match &mlp.shared_gate_up {
                    LinearWeight::Marlin(mw) => {
                        self.pipes
                            .qmm_marlin_swiglu(b, mixed_v, mw.as_view(), sh_act_v, s)?;
                    }
                    LinearWeight::Raw(q) => {
                        self.pipes.qmv_or_qmm(b, mixed_v, q.as_view(), sh_gu_v, s)?;
                    }
                    LinearWeight::Mxfp(mx) => {
                        self.pipes
                            .mxfp_matmul(b, mixed_v, mx.as_view(), sh_gu_v, s)?;
                    }
                }
                self.pipes
                    .qmv_or_qmm(b, mixed_v, mlp.shared_gate.as_view(), sh_gate_v, s)?;
                b.barrier()?;
                if !matches!(mlp.shared_gate_up, LinearWeight::Marlin(_)) {
                    self.pipes.swiglu_split_last(
                        b,
                        sh_gu_v,
                        sh_act_v,
                        s,
                        tc.shared_expert_intermediate_size,
                    )?;
                    b.barrier()?;
                }
                mlp.encode_shared_down(&self.pipes, b, sh_act_v, sh_out_v, s)?;
                b.barrier()?;
            }
            Ok(())
        })?;

        let ms_lm = bench(&mut |b| {
            self.lm_head
                .encode_matmul(&self.pipes, b, mixed_v, logits_v, s)?;
            b.barrier()?;
            self.pipes.argmax_bf16_mapped(
                b,
                logits_v,
                out_tok_v,
                self.vocab_c2o(),
                s,
                self.active_vocab(),
            )?;
            b.barrier()?;
            Ok(())
        })?;

        Ok(vec![
            ("81x HC", ms_hc),
            ("30x GDN proj", ms_gdn_proj),
            ("30x GDN core", ms_gdn_core),
            ("10x QSA", ms_qsa),
            ("40x MoE total", ms_moe_all),
            ("  of which router+shared", ms_moe_shared_router),
            (
                "  of which routed MoE",
                (ms_moe_all - ms_moe_shared_router).max(0.0),
            ),
            ("lm_head+argmax", ms_lm),
        ])
    }
}
