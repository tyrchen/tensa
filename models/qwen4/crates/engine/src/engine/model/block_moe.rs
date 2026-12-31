use super::prelude::*;

/// Encodes one end-to-end fused 256-expert MoE + shared expert block (reused by both the 40 main
/// layers and the 1-layer Lightning MTP head).
///
/// Returns `Ok(true)` when the output resides in the L2-hot FP32 `scratch.moe_accum_f32` buffer
/// (SM80+ split-queue Marlin MoE `atomicAdd` path, zero `moe_combine_shared`!), or `Ok(false)`
/// when the output resides in BF16 `scratch.block_out`.
pub(crate) fn encode_moe_block<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    mlp: &Moe<B>,
    scratch: &Scratch<B>,
    s: u32,
) -> Result<bool> {
    let d = tc.hidden_size;
    let a = &scratch.arena;
    let mixed_v = a.view(scratch.mixed_in)?;
    let moe_logits_v = a.view(scratch.moe_logits)?;
    let moe_idx_v = a.view(scratch.moe_top_idx)?;
    let moe_w_v = a.view(scratch.moe_top_w)?;
    let moe_inter_v = a.view(scratch.moe_inter)?;
    let sh_gu_v = a.view(scratch.shared_gu)?;
    let sh_act_v = a.view(scratch.shared_act)?;
    let sh_out_v = a.view(scratch.shared_out)?;
    let sh_gate_v = a.view(scratch.shared_gate)?;
    let block_out_v = a.view(scratch.block_out)?;
    let moe_accum_v = a.view(scratch.moe_accum_f32)?;

    let moe_p = MoeParams {
        s,
        d,
        i: tc.moe_intermediate_size,
        e: tc.num_experts,
        top_k: tc.num_experts_per_tok,
        g: 64,
    };

    // Fast SM80+ Marlin MoE path with explicit dual-branch DAG overlap (`clade:RFC-129` M1):
    // - Branch 0 (Routed): router(+topk) -> [build_marlin_tasks] -> routed gate_up+SwiGLU
    // - Branch 1 (Shared): (shared_gate_up+SwiGLU || shared_gate) -> shared_down ->
    //   [seed_accum_f32]
    // - Join -> routed down (+ L2-hot FP32 atomicAdd or GEMV combine)
    // Branch 0 and Branch 1 touch disjoint scratch buffers and run concurrently inside CUDA Graph!
    if let MoeRoutedWeights::Marlin { gu, down } = &mlp.routed {
        let expert_offsets_v = a.view(scratch.moe_expert_offsets)?;
        let sorted_slots_v = a.view(scratch.moe_sorted_slots)?;
        let fuse_router_topk = pipes.can_fuse_moe_router_topk(moe_p);

        batch.parallel_branch_begin()?;

        // Branch 0 (Routed Expert path): router -> [topk] -> [build_tasks] -> routed gate_up
        if fuse_router_topk {
            pipes.moe_router_topk(
                batch,
                mixed_v,
                mlp.gate_w.view(),
                moe_logits_v,
                moe_idx_v,
                moe_w_v,
                moe_p,
            )?;
        } else {
            pipes.moe_router_mv(batch, mixed_v, mlp.gate_w.view(), moe_logits_v, moe_p)?;
            batch.barrier()?;
            pipes.moe_topk8(batch, moe_logits_v, moe_idx_v, moe_w_v, moe_p)?;
        }
        batch.barrier()?;
        if s <= 2 {
            pipes.moe_marlin_gemv_gate_up_swiglu_4b(
                batch,
                mixed_v,
                moe_idx_v,
                gu.as_view(),
                moe_inter_v,
                moe_p,
            )?;
        } else {
            pipes.moe_build_marlin_tasks(
                batch,
                moe_idx_v,
                expert_offsets_v,
                sorted_slots_v,
                moe_p,
            )?;
            batch.barrier()?;
            pipes.moe_marlin_gate_up_f32_4b(
                batch,
                mixed_v,
                sorted_slots_v,
                gu.as_view(),
                moe_inter_v,
                moe_p,
            )?;
        }

        // Branch 1 (Shared Expert path): overlaps completely with Branch 0!
        batch.parallel_branch_next()?;
        let sh_swiglu_fused = if mlp.lora_shared_gate_up.is_some() {
            mlp.encode_shared_gate_up(pipes, batch, mixed_v, sh_gu_v, s)?;
            false
        } else {
            match &mlp.shared_gate_up {
                LinearWeight::Marlin(mw) => {
                    pipes.qmm_marlin_swiglu(batch, mixed_v, mw.as_view(), sh_act_v, s)?;
                    true
                }
                LinearWeight::Raw(q) => {
                    pipes.qmv_or_qmm(batch, mixed_v, q.as_view(), sh_gu_v, s)?;
                    false
                }
                LinearWeight::Mxfp(mx) => {
                    pipes.mxfp_matmul(batch, mixed_v, mx.as_view(), sh_gu_v, s)?;
                    false
                }
            }
        };
        pipes.qmv_or_qmm(batch, mixed_v, mlp.shared_gate.as_view(), sh_gate_v, s)?;
        batch.barrier()?;
        if !sh_swiglu_fused {
            pipes.swiglu_split_last(
                batch,
                sh_gu_v,
                sh_act_v,
                s,
                tc.shared_expert_intermediate_size,
            )?;
            batch.barrier()?;
        }
        mlp.encode_shared_down(pipes, batch, sh_act_v, sh_out_v, s)?;
        if s > 2 && s < 16 {
            batch.barrier()?;
            pipes.moe_seed_accum_f32(batch, sh_out_v, sh_gate_v, moe_accum_v, moe_p)?;
        }

        batch.parallel_branch_join()?;

        if s <= 2 {
            pipes.moe_marlin_gemv_down_combine_4b(
                batch,
                moe_inter_v,
                moe_idx_v,
                moe_w_v,
                down.as_view(),
                sh_out_v,
                sh_gate_v,
                block_out_v,
                moe_p,
            )?;
            batch.barrier()?;
            return Ok(false);
        }

        if s >= 16 {
            // Unified single-kernel TC Marlin Down (`BN=128`) writing L2-hot BF16 `expert_out`
            // (zero global FP32 `atomicAdd`!) + vectorized `moe_combine_shared` (`clade:RFC-132`
            // P0).
            let expert_out_v = a.view(scratch.moe_expert_out)?;
            pipes.moe_marlin_down_and_combine_4b(
                batch,
                moe_inter_v,
                sorted_slots_v,
                moe_w_v,
                down.as_view(),
                sh_out_v,
                sh_gate_v,
                expert_out_v,
                block_out_v,
                moe_p,
            )?;
            batch.barrier()?;
            return Ok(false);
        }

        pipes.moe_marlin_down_f32_4b(
            batch,
            moe_inter_v,
            sorted_slots_v,
            moe_w_v,
            down.as_view(),
            moe_accum_v,
            moe_p,
        )?;
        batch.barrier()?;
        return Ok(true);
    }

    let is_mxfp4_routed = matches!(&mlp.routed, MoeRoutedWeights::Mxfp4 { .. });
    let is_raw3b_routed = matches!(&mlp.routed, MoeRoutedWeights::Raw3b { .. });
    let is_gguf_routed = matches!(&mlp.routed, MoeRoutedWeights::Gguf { .. });
    if matches!(&mlp.routed, MoeRoutedWeights::Paged { .. }) {
        return Err(EngineError::InvalidInput(
            "paged MoE layer requires encode_moe_block_paged (solo decode/prefill/MTP path)"
                .to_owned(),
        ));
    }

    let use_fused_shared = mlp.lora_shared_gate_up.is_none()
        && match &mlp.shared_gate_up {
            LinearWeight::Raw(q) => pipes.can_fuse_moe_shared_m(s, q.bits, mlp.shared_gate.bits),
            LinearWeight::Marlin(_) | LinearWeight::Mxfp(_) => false,
        };
    let fuse_router_topk = pipes.can_fuse_moe_router_topk(moe_p);
    let fuse_shared_down = !is_mxfp4_routed
        && !is_raw3b_routed
        && !is_gguf_routed
        && use_fused_shared
        && mlp.lora_shared_down.is_none()
        && match &mlp.shared_down {
            LinearWeight::Raw(q) => pipes.can_fuse_moe_shared_down(
                moe_p,
                tc.shared_expert_intermediate_size,
                q.bits,
                q.group_size,
            ),
            LinearWeight::Marlin(_) | LinearWeight::Mxfp(_) => false,
        };

    // Concurrent Stage 1: `[router(+topk) || shared_fused (or shared_gate_up || shared_gate)]`!
    if fuse_router_topk {
        pipes.moe_router_topk(
            batch,
            mixed_v,
            mlp.gate_w.view(),
            moe_logits_v,
            moe_idx_v,
            moe_w_v,
            moe_p,
        )?;
    } else {
        pipes.moe_router_mv(batch, mixed_v, mlp.gate_w.view(), moe_logits_v, moe_p)?;
    }
    if use_fused_shared && let LinearWeight::Raw(q) = &mlp.shared_gate_up {
        pipes.moe_shared_fused_m(
            batch,
            mixed_v,
            q.as_view(),
            mlp.shared_gate.as_view(),
            sh_act_v,
            sh_gate_v,
            s,
            d,
            tc.shared_expert_intermediate_size,
        )?;
    } else {
        mlp.encode_shared_gate_up(pipes, batch, mixed_v, sh_gu_v, s)?;
        pipes.qmv_or_qmm(batch, mixed_v, mlp.shared_gate.as_view(), sh_gate_v, s)?;
    }
    batch.barrier()?;

    let use_grouped_moe =
        !is_raw3b_routed && !is_gguf_routed && pipes.prefer_grouped_moe(s) && scratch.max_s >= 2;
    let fuse_topk_bucket_sort =
        use_grouped_moe && !fuse_router_topk && pipes.can_fuse_moe_topk_bucket_sort(moe_p);

    // Concurrent Stage 2: `[moe_topk8(+bucket_sort) || shared_down (or swiglu_split_last)]` —
    // skipped entirely when both `router+topk` and `shared_down+down_combine` are fused!
    if !fuse_router_topk || !fuse_shared_down {
        if !fuse_router_topk {
            if fuse_topk_bucket_sort {
                let expert_offsets_v = a.view(scratch.moe_expert_offsets)?;
                let sorted_slots_v = a.view(scratch.moe_sorted_slots)?;
                pipes.moe_topk8_bucket_sort(
                    batch,
                    moe_logits_v,
                    moe_idx_v,
                    moe_w_v,
                    expert_offsets_v,
                    sorted_slots_v,
                    moe_p,
                )?;
            } else {
                pipes.moe_topk8(batch, moe_logits_v, moe_idx_v, moe_w_v, moe_p)?;
            }
        }
        if use_fused_shared {
            if !fuse_shared_down {
                mlp.encode_shared_down(pipes, batch, sh_act_v, sh_out_v, s)?;
            }
        } else {
            pipes.swiglu_split_last(
                batch,
                sh_gu_v,
                sh_act_v,
                s,
                tc.shared_expert_intermediate_size,
            )?;
        }
        batch.barrier()?;
    }

    // Stage 3: if `!use_fused_shared`, launch `shared_down` concurrently with routed experts
    // (`shared_out` is not read until the final `combine` step!).
    if !use_fused_shared {
        mlp.encode_shared_down(pipes, batch, sh_act_v, sh_out_v, s)?;
    }
    match &mlp.routed {
        MoeRoutedWeights::Mxfp4 {
            switch_gate_w,
            switch_gate_s,
            switch_up_w,
            switch_up_s,
            switch_down_w,
            switch_down_s,
        } => {
            if use_grouped_moe {
                let expert_offsets_v = a.view(scratch.moe_expert_offsets)?;
                let sorted_slots_v = a.view(scratch.moe_sorted_slots)?;
                let expert_out_v = a.view(scratch.moe_expert_out)?;
                pipes.moe_grouped_mxfp4_and_combine(
                    batch,
                    mixed_v,
                    moe_idx_v,
                    moe_w_v,
                    switch_gate_w.view(),
                    switch_gate_s.view(),
                    switch_up_w.view(),
                    switch_up_s.view(),
                    switch_down_w.view(),
                    switch_down_s.view(),
                    sh_out_v,
                    sh_gate_v,
                    expert_offsets_v,
                    sorted_slots_v,
                    moe_inter_v,
                    expert_out_v,
                    block_out_v,
                    moe_p,
                    fuse_topk_bucket_sort,
                )?;
            } else {
                pipes.moe_decode_and_combine_mxfp4(
                    batch,
                    mixed_v,
                    moe_idx_v,
                    moe_w_v,
                    switch_gate_w.view(),
                    switch_gate_s.view(),
                    switch_up_w.view(),
                    switch_up_s.view(),
                    switch_down_w.view(),
                    switch_down_s.view(),
                    sh_out_v,
                    sh_gate_v,
                    moe_inter_v,
                    block_out_v,
                    moe_p,
                )?;
            }
            batch.barrier()?;
            return Ok(false);
        }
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
        } => {
            if use_grouped_moe {
                let expert_offsets_v = a.view(scratch.moe_expert_offsets)?;
                let sorted_slots_v = a.view(scratch.moe_sorted_slots)?;
                let expert_out_v = a.view(scratch.moe_expert_out)?;
                if fuse_topk_bucket_sort {
                    pipes.moe_grouped_prefill_4b_presorted(
                        batch,
                        mixed_v,
                        moe_idx_v,
                        moe_w_v,
                        switch_gate_w.view(),
                        switch_gate_s.view(),
                        switch_gate_b.view(),
                        switch_up_w.view(),
                        switch_up_s.view(),
                        switch_up_b.view(),
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        sh_out_v,
                        sh_gate_v,
                        expert_offsets_v,
                        sorted_slots_v,
                        moe_inter_v,
                        expert_out_v,
                        block_out_v,
                        moe_p,
                    )?;
                } else {
                    pipes.moe_grouped_prefill_4b(
                        batch,
                        mixed_v,
                        moe_idx_v,
                        moe_w_v,
                        switch_gate_w.view(),
                        switch_gate_s.view(),
                        switch_gate_b.view(),
                        switch_up_w.view(),
                        switch_up_s.view(),
                        switch_up_b.view(),
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        sh_out_v,
                        sh_gate_v,
                        expert_offsets_v,
                        sorted_slots_v,
                        moe_inter_v,
                        expert_out_v,
                        block_out_v,
                        moe_p,
                    )?;
                }
            } else {
                pipes.moe_gate_up_swiglu_4b(
                    batch,
                    mixed_v,
                    moe_idx_v,
                    switch_gate_w.view(),
                    switch_gate_s.view(),
                    switch_gate_b.view(),
                    switch_up_w.view(),
                    switch_up_s.view(),
                    switch_up_b.view(),
                    moe_inter_v,
                    moe_p,
                )?;
                batch.barrier()?;
                if fuse_shared_down && let LinearWeight::Raw(sh_down_q) = &mlp.shared_down {
                    pipes.moe_down_shared_combine(
                        batch,
                        moe_inter_v,
                        moe_idx_v,
                        moe_w_v,
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        sh_act_v,
                        sh_down_q.as_view(),
                        sh_gate_v,
                        block_out_v,
                        moe_p,
                    )?;
                } else {
                    pipes.moe_down_combine_4b(
                        batch,
                        moe_inter_v,
                        moe_idx_v,
                        moe_w_v,
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        sh_out_v,
                        sh_gate_v,
                        block_out_v,
                        moe_p,
                    )?;
                }
            }
        }
        MoeRoutedWeights::Raw3b {
            switch_gate_w,
            switch_gate_s,
            switch_gate_b,
            switch_up_w,
            switch_up_s,
            switch_up_b,
            switch_down_w,
            switch_down_s,
            switch_down_b,
        } => {
            pipes.moe_gate_up_swiglu_3b(
                batch,
                mixed_v,
                moe_idx_v,
                switch_gate_w.view(),
                switch_gate_s.view(),
                switch_gate_b.view(),
                switch_up_w.view(),
                switch_up_s.view(),
                switch_up_b.view(),
                moe_inter_v,
                moe_p,
            )?;
            batch.barrier()?;
            pipes.moe_down_combine_3b(
                batch,
                moe_inter_v,
                moe_idx_v,
                moe_w_v,
                switch_down_w.view(),
                switch_down_s.view(),
                switch_down_b.view(),
                sh_out_v,
                sh_gate_v,
                block_out_v,
                moe_p,
            )?;
        }
        MoeRoutedWeights::Gguf { gate, up, down } => {
            let expert_out_v = a.view(scratch.moe_expert_out)?;
            pipes.gguf_moe_gate_up_swiglu(
                batch,
                mixed_v,
                moe_idx_v,
                gate.as_view(),
                up.as_view(),
                moe_inter_v,
                moe_p,
            )?;
            batch.barrier()?;
            pipes.gguf_moe_down_combine_shared(
                batch,
                moe_inter_v,
                moe_idx_v,
                moe_w_v,
                down.as_view(),
                expert_out_v,
                sh_out_v,
                sh_gate_v,
                block_out_v,
                moe_p,
            )?;
        }
        MoeRoutedWeights::Marlin { .. } | MoeRoutedWeights::Paged { .. } => {
            return Err(EngineError::InvalidInput(
                "unexpected MoE routed weight variant in encode_moe_block".to_owned(),
            ));
        }
    }
    batch.barrier()?;
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_moe_block_paged<B: Backend>(
    ctx: &B,
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    mlp: &Moe<B>,
    scratch: &Scratch<B>,
    s: u32,
    layer_idx: usize,
    ec: &ExpertSlabCache<B>,
) -> Result<()> {
    let a = &scratch.arena;
    let mixed_v = a.view(scratch.mixed_in)?;
    let moe_logits_v = a.view(scratch.moe_logits)?;
    let moe_w_v = a.view(scratch.moe_top_w)?;
    let moe_inter_v = a.view(scratch.moe_inter)?;
    let sh_gu_v = a.view(scratch.shared_gu)?;
    let sh_act_v = a.view(scratch.shared_act)?;
    let sh_out_v = a.view(scratch.shared_out)?;
    let sh_gate_v = a.view(scratch.shared_gate)?;
    let block_out_v = a.view(scratch.block_out)?;

    let d = tc.hidden_size;
    let moe_p = MoeParams {
        s,
        d,
        i: tc.moe_intermediate_size,
        e: tc.num_experts,
        top_k: tc.num_experts_per_tok,
        g: 64,
    };
    let n_slots = (s as usize) * (tc.num_experts_per_tok as usize);
    let layout = ec.layout();

    // Stage 1: Router + Shared Expert (runs ONCE even on routed expert cache miss!).
    pipes.moe_router_mv(batch, mixed_v, mlp.gate_w.view(), moe_logits_v, moe_p)?;
    let use_fused_shared = mlp.lora_shared_gate_up.is_none()
        && match &mlp.shared_gate_up {
            LinearWeight::Raw(q) => pipes.can_fuse_moe_shared_m(s, q.bits, mlp.shared_gate.bits),
            LinearWeight::Marlin(_) | LinearWeight::Mxfp(_) => false,
        };
    if use_fused_shared && let LinearWeight::Raw(q) = &mlp.shared_gate_up {
        pipes.moe_shared_fused_m(
            batch,
            mixed_v,
            q.as_view(),
            mlp.shared_gate.as_view(),
            sh_act_v,
            sh_gate_v,
            s,
            d,
            tc.shared_expert_intermediate_size,
        )?;
    } else {
        mlp.encode_shared_gate_up(pipes, batch, mixed_v, sh_gu_v, s)?;
        pipes.qmv_or_qmm(batch, mixed_v, mlp.shared_gate.as_view(), sh_gate_v, s)?;
    }
    batch.barrier()?;

    let is_prefill = s > 4;

    // Stage 2:
    // - Decode / verify (`s <= 4`): speculative single-pass paged MoE + non-blocking lookahead
    //   prefetch for layer `layer_idx + 1` overlapped with GPU execution!
    // - Prefill (`s > 4`): route-only first pass (skips wasted speculative paged MoE compute that
    //   would miss and replay), bulk-loads all unique active experts via 8-thread `pread`, then
    //   executes the two paged MoE kernels ONCE (`clade:DES-474` Phase 6B)!
    if !is_prefill {
        ec.prefetch_layer_hint(layer_idx + 1);
    }
    if use_fused_shared {
        mlp.encode_shared_down(pipes, batch, sh_act_v, sh_out_v, s)?;
    } else {
        pipes.swiglu_split_last(
            batch,
            sh_gu_v,
            sh_act_v,
            s,
            tc.shared_expert_intermediate_size,
        )?;
    }
    ec.with_layer_step_views(ctx, layer_idx, n_slots, |top_idx_v, addr_v, miss_v| {
        pipes.moe_topk8(batch, moe_logits_v, top_idx_v, moe_w_v, moe_p)?;
        batch.barrier()?;
        if !use_fused_shared {
            mlp.encode_shared_down(pipes, batch, sh_act_v, sh_out_v, s)?;
        }
        if !is_prefill {
            pipes.moe_gate_up_swiglu_4b_paged(
                batch,
                mixed_v,
                top_idx_v,
                addr_v,
                miss_v,
                moe_inter_v,
                moe_p,
                layout,
            )?;
            batch.barrier()?;
            pipes.moe_down_combine_4b_paged(
                batch,
                moe_inter_v,
                top_idx_v,
                moe_w_v,
                addr_v,
                miss_v,
                sh_out_v,
                sh_gate_v,
                block_out_v,
                moe_p,
                layout,
            )?;
        }
        batch.barrier()?;
        Ok(())
    })?;

    // Commit to check `miss_flag` (decode) or retrieve route-only `selected_ids` (prefill).
    let concurrent = pipes.tuning().concurrent_decode;
    std::mem::replace(batch, ctx.begin_concurrent_batch(concurrent)?).commit_and_wait()?;
    let (missed, selected_ids) = ec.read_step_routing(n_slots)?;
    let loaded = ec.ensure_experts(layer_idx, &selected_ids, is_prefill)?;

    if is_prefill || missed || loaded > 0 {
        // Execute the two paged MoE kernels (first and only pass on prefill; targeted replay on
        // decode cache miss — router, shared expert, and KV/GDN caches are untouched!).
        ec.with_layer_step_views(ctx, layer_idx, n_slots, |top_idx_v, addr_v, miss_v| {
            pipes.moe_gate_up_swiglu_4b_paged(
                batch,
                mixed_v,
                top_idx_v,
                addr_v,
                miss_v,
                moe_inter_v,
                moe_p,
                layout,
            )?;
            batch.barrier()?;
            pipes.moe_down_combine_4b_paged(
                batch,
                moe_inter_v,
                top_idx_v,
                moe_w_v,
                addr_v,
                miss_v,
                sh_out_v,
                sh_gate_v,
                block_out_v,
                moe_p,
                layout,
            )?;
            batch.barrier()?;
            Ok(())
        })?;
    }
    Ok(())
}
