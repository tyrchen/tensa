//! Cross-layer zero-bubble ping-pong prefill execution pipeline (`S=1024` 3-slot, `S=512`
//! super-1024, and `w_units == 3` 2-slot fallback) with async Layer-1 Disk PLE prefetch.

use std::{sync::atomic::Ordering, time::Instant};

use tensa_metal::{MetalBuffer, MetalContext};
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, EmbedParams, PendingWork, Placement,
};

use super::{
    D, HC, HD, HETERO_WINDOW_UNITS, HeteroAne, RuntimeState, S,
    gpu_ops::{
        encode_mixer_core_pair, encode_mixer_core_unit, encode_routed_moe_join_inject,
        encode_routed_moe_super1024_join_inject, run_ple_window,
    },
};
use crate::engine::{
    EngineError, LayerCache, ModelCache, Result, Scratch,
    model::{PleTableRef, Qwen4Model},
};

impl HeteroAne {
    /// Execute `chunk_ids` (`3..=8` ANE spatial units of `512` or `1,024` tokens) through all 40
    /// layers with cross-layer zero-bubble ping-pong and Direct `IOSurface` zero-copy GPU<->ANE
    /// handoff.
    ///
    /// Optionally advances MTP cache across all chunks and updates `cache.last_h`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn prefill_window(
        &self,
        model: &Qwen4Model<MetalContext>,
        chunk_ids: &[&[i32]],
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        prefill_h: Option<&MetalBuffer>,
        prev_h: Option<&MetalBuffer>,
        had_prev: &mut bool,
    ) -> Result<()> {
        let ane_s = self.ane_s;
        let sub_per_unit = ane_s / S;
        let w_chunks = chunk_ids.len();
        let w_units = w_chunks / sub_per_unit;
        if !w_chunks.is_multiple_of(sub_per_unit) || !(3..=HETERO_WINDOW_UNITS).contains(&w_units) {
            return Err(EngineError::InvalidInput(format!(
                "hetero prefill window expects 3..={HETERO_WINDOW_UNITS} units of {ane_s} tokens, \
                 got {w_chunks}x{S}"
            )));
        }
        for (ci, ids) in chunk_ids.iter().enumerate() {
            if ids.len() != S {
                return Err(EngineError::InvalidInput(format!(
                    "hetero chunk {ci} len {} != {S}",
                    ids.len()
                )));
            }
        }

        let ctx = model.ctx.as_ref();
        let pipes = &model.pipes;
        let tc = &model.config.text_config;
        let a = &scratch.arena;
        let mut st_guard = self.state.lock().map_err(|_| {
            EngineError::InvalidInput("HeteroAne runtime state mutex poisoned".to_owned())
        })?;
        let st = &mut *st_guard;

        let profile = std::env::var("TENSA_ANE_PROFILE").as_deref() == Ok("1");
        let t_win = Instant::now();
        let (
            mut t_embed_ms,
            mut t_ple_ms,
            mut t_prologue_ms,
            mut t_core_ms,
            mut t_ane_ms,
            mut t_gpu_wait_ms,
            mut t_mtp_ms,
        ) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);

        // Upload all `w_chunks` token ID buffers once (used for Layer-0 embed, Layer-1 PLE, and
        // MTP).
        let t0 = Instant::now();
        let mut id_bufs = Vec::with_capacity(w_chunks);
        for ids in chunk_ids {
            let mut buf = ctx.alloc_buffer(S * 4, Placement::Host)?;
            buf.write_slice(ids)?;
            id_bufs.push(buf);
        }

        // 0. Embedding for all `w_chunks` -> FP16 [HD, ane_s] `h_window[0..w_units]`.
        {
            let mut b = ctx.begin_concurrent_batch(true)?;
            for (c, id_buf) in id_bufs.iter().enumerate() {
                let u = c / sub_per_unit;
                let sub = c % sub_per_unit;
                pipes.embedding_tile(
                    &mut b,
                    id_buf.view(),
                    model.embed.w_q.view(),
                    model.embed.scales.view(),
                    model.embed.biases.view(),
                    a.view(scratch.h_stream)?,
                    EmbedParams {
                        s: S as u32,
                        d: D as u32,
                        hc: HC as u32,
                        bits: model.embed.bits,
                        g: model.embed.group_size,
                    },
                )?;
                b.barrier()?;
                self.pipes.encode_pack_slice(
                    &mut b,
                    a.view(scratch.h_stream)?,
                    st.h_window[u].view(),
                    S,
                    HD,
                    ane_s,
                    sub * S,
                )?;
                b.barrier()?;
            }
            b.commit_and_wait()?;
        }
        if profile {
            t_embed_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        // Locate any single Disk PLE layer (Layer 1 on Qwen4-35B-A3B) so its `pread` + n-gram
        // hash lookup runs on a background CPU thread concurrently while Layer 0 executes on GPU
        // + ANE.
        let ple_layer_idx = model.layers.iter().position(|l| l.ple.is_some());
        let disk_ple_info = ple_layer_idx.and_then(|pli| {
            let ple = model.layers[pli].ple.as_ref()?;
            let PleTableRef::Disk(disk) = ple.table.active_ref() else {
                return None;
            };
            let LayerCache::DeltaNet {
                ple_ngram_tail: Some(ple_nt),
                ple_active,
                ..
            } = &cache.layers[pli]
            else {
                return None;
            };
            let prev_tail = disk.read_tail_host(&ple_nt[*ple_active]).ok()?;
            let mut all_ids = Vec::with_capacity(w_chunks * S);
            for ids in chunk_ids {
                all_ids.extend_from_slice(ids);
            }
            Some((pli, disk, prev_tail, all_ids))
        });

        let n_layers = model.layers.len();
        let mut prefetched_ple: Option<(usize, Vec<u16>, Vec<i32>)> = None;

        // Partition `[0..n_layers]` into contiguous non-PLE segments (e.g. `[0..1]` then
        // `[1..40]`).
        let mut segs: Vec<(usize, usize)> = Vec::new();
        let mut seg_start = 0usize;
        for (li, layer) in model.layers.iter().enumerate() {
            if layer.ple.is_some() {
                if seg_start < li {
                    segs.push((seg_start, li));
                }
                seg_start = li;
            }
        }
        if seg_start < n_layers {
            segs.push((seg_start, n_layers));
        }

        // Execute Layer 0 (first segment before Layer-1 PLE) concurrently with background Disk PLE
        // `pread` prefetch.
        let mut seg_iter_start = 0usize;
        if let Some((pli, disk, prev_tail, all_ids)) = disk_ple_info
            && let Some(&(s0, e0)) = segs.first()
            && e0 == pli
        {
            let eos = i64::from(model.eos_token_id);
            let (seg_res, ple_res) = std::thread::scope(|scope| {
                let handle = scope.spawn(|| disk.prefetch_window_host(&prev_tail, &all_ids, eos));
                let r = self.run_segment(
                    ctx,
                    model,
                    cache,
                    scratch,
                    st,
                    s0,
                    e0,
                    w_units,
                    profile,
                    &mut t_prologue_ms,
                    &mut t_core_ms,
                    &mut t_ane_ms,
                    &mut t_gpu_wait_ms,
                );
                let t_pj = Instant::now();
                let p = handle.join().map_err(|_| {
                    EngineError::InvalidInput("background PLE prefetch thread panicked".to_owned())
                })?;
                if profile {
                    t_ple_ms += t_pj.elapsed().as_secs_f64() * 1e3;
                }
                Ok::<_, EngineError>((r, p))
            })?;
            seg_res?;
            let (emb_u16, new_tail) = ple_res?;
            prefetched_ple = Some((pli, emb_u16, new_tail));
            seg_iter_start = 1;
        }

        for &(s0, e0) in &segs[seg_iter_start..] {
            if let Some(ref ple) = model.layers[s0].ple {
                let tp = Instant::now();
                let pre = prefetched_ple
                    .as_ref()
                    .filter(|(pli, _, _)| *pli == s0)
                    .map(|(_, emb, tail)| (emb.as_slice(), tail.as_slice()));
                run_ple_window(
                    ctx,
                    pipes,
                    &self.pipes,
                    tc,
                    ple,
                    model.eos_token_id,
                    &mut cache.layers[s0],
                    scratch,
                    &id_bufs,
                    &mut st.h_window[..w_units],
                    ane_s,
                    pre,
                )?;
                if profile {
                    t_ple_ms += tp.elapsed().as_secs_f64() * 1e3;
                }
            }
            self.run_segment(
                ctx,
                model,
                cache,
                scratch,
                st,
                s0,
                e0,
                w_units,
                profile,
                &mut t_prologue_ms,
                &mut t_core_ms,
                &mut t_ane_ms,
                &mut t_gpu_wait_ms,
            )?;
        }

        cache.processed_tokens = cache.processed_tokens.saturating_add((w_chunks * S) as u32);
        self.chunks_completed.fetch_add(w_chunks, Ordering::Relaxed);

        // Optional MTP priming across all `w_chunks` chunks in exact order `0..w_chunks`.
        let tm_mtp = Instant::now();
        if let (Some(mtp), Some(mtp_c), Some(ph), Some(ph_prev)) = (
            model.mtp.as_ref(),
            cache.mtp_layer.as_mut(),
            prefill_h,
            prev_h,
        ) {
            let hc_d = (HC * D) as u32;
            for (c, id_buf) in id_bufs.iter().enumerate() {
                let u = c / sub_per_unit;
                let sub = c % sub_per_unit;
                let mut b = ctx.begin_concurrent_batch(true)?;
                self.pipes.encode_unpack_slice(
                    &mut b,
                    st.h_window[u].view(),
                    ph.view(),
                    S,
                    HD,
                    ane_s,
                    sub * S,
                )?;
                b.barrier()?;
                if *had_prev {
                    let first_id_v = id_buf.slice(0, 4)?;
                    mtp.encode_step_nvme(
                        ctx,
                        &mut b,
                        pipes,
                        tc,
                        &model.embed,
                        ph_prev.view(),
                        first_id_v,
                        1,
                        mtp_c,
                        scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                    )?;
                }
                let h_prefix = ph.slice(0, (S - 1) * HD * 2)?;
                let ids_shift = id_buf.slice(4, (S - 1) * 4)?;
                mtp.encode_step_nvme(
                    ctx,
                    &mut b,
                    pipes,
                    tc,
                    &model.embed,
                    h_prefix,
                    ids_shift,
                    (S - 1) as u32,
                    mtp_c,
                    scratch,
                    &mut cache.host_tok_idx_buf,
                    &mut cache.q4_accum_buf,
                    None,
                    None,
                )?;
                pipes.copy_bf16_slice(
                    &mut b,
                    ph.view(),
                    ph_prev.view(),
                    ((S - 1) as u32) * hc_d,
                    0,
                    hc_d,
                )?;
                b.commit_and_wait()?;
                *had_prev = true;
            }
        }
        if profile {
            t_mtp_ms += tm_mtp.elapsed().as_secs_f64() * 1e3;
            let tot = t_win.elapsed().as_secs_f64() * 1e3;
            tracing::info!(
                ane_s,
                w_units,
                w_chunks,
                total_ms = format_args!("{tot:.1}"),
                embed_ms = format_args!("{t_embed_ms:.1}"),
                ple_ms = format_args!("{t_ple_ms:.1}"),
                prologue_ms = format_args!("{t_prologue_ms:.1}"),
                core_sync_ms = format_args!("{t_core_ms:.1}"),
                ane_eval_ms = format_args!("{t_ane_ms:.1}"),
                gpu_tail_wait_ms = format_args!("{t_gpu_wait_ms:.1}"),
                mtp_ms = format_args!("{t_mtp_ms:.1}"),
                "hetero prefill window profile"
            );
        }

        Ok(())
    }

    /// Dispatches the optimal zero-bubble segment schedule based on ANE unit size & count:
    /// - `ane_s == 512 && w_units == 8`: 2-chunk `S_moe = 1,024` Super-Batch 3-pair-slot pipeline,
    /// - `w_units >= 4`: single-unit 3-slot zero-bubble pipeline (`S_ane = S_moe = 1,024` in
    ///   default `S=1024` mode),
    /// - `w_units == 3`: single-unit 2-slot cross-layer pipeline.
    #[allow(clippy::too_many_arguments)]
    fn run_segment(
        &self,
        ctx: &MetalContext,
        model: &Qwen4Model<MetalContext>,
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        st: &mut RuntimeState,
        seg_start: usize,
        seg_end: usize,
        w_units: usize,
        profile: bool,
        t_prologue_ms: &mut f64,
        t_core_ms: &mut f64,
        t_ane_ms: &mut f64,
        t_gpu_wait_ms: &mut f64,
    ) -> Result<()> {
        if self.ane_s == S && w_units == HETERO_WINDOW_UNITS {
            self.run_segment_super1024(
                ctx,
                model,
                cache,
                scratch,
                st,
                seg_start,
                seg_end,
                profile,
                t_prologue_ms,
                t_ane_ms,
                t_gpu_wait_ms,
            )
        } else if w_units >= 4 {
            self.run_segment_3slot(
                ctx,
                model,
                cache,
                scratch,
                st,
                seg_start,
                seg_end,
                w_units,
                profile,
                t_prologue_ms,
                t_ane_ms,
                t_gpu_wait_ms,
            )
        } else {
            self.run_segment_2slot(
                ctx,
                model,
                cache,
                scratch,
                st,
                seg_start,
                seg_end,
                w_units,
                profile,
                t_prologue_ms,
                t_core_ms,
                t_ane_ms,
                t_gpu_wait_ms,
            )
        }
    }

    /// 3-pair-slot `S_moe = 1,024` 2-chunk Super-Batch zero-bubble pipeline (`w == 8`, `4` pairs
    /// per layer) used when running `TENSA_ANE_PREFILL_CHUNK=512`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_segment_super1024(
        &self,
        ctx: &MetalContext,
        model: &Qwen4Model<MetalContext>,
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        st: &mut RuntimeState,
        seg_start: usize,
        seg_end: usize,
        profile: bool,
        t_prologue_ms: &mut f64,
        t_ane_ms: &mut f64,
        t_gpu_wait_ms: &mut f64,
    ) -> Result<()> {
        let pipes = &model.pipes;
        let tc = &model.config.text_config;
        let n_pairs = (seg_end - seg_start) * 4;
        let li_of = |k: usize| seg_start + k / 4;
        let c0_of = |k: usize| (k % 4) * 2;

        let tp = Instant::now();
        {
            let mut b0 = ctx.begin_concurrent_batch(false)?;
            for s in 0..6 {
                self.pipes.encode_copy_bytes(
                    &mut b0,
                    st.h_window[s].view(),
                    st.attn_in[s].metal_view(),
                    HD * S * 2,
                )?;
            }
            b0.commit_and_wait()?;
        }
        let l0 = seg_start;
        for s in 0..2 {
            let _ = st.attn_reqs[l0][s]
                .eval_direct(&mut st.client)
                .map_err(EngineError::InvalidInput)?;
        }
        {
            let mut b1 = ctx.begin_concurrent_batch(true)?;
            encode_mixer_core_pair(
                pipes,
                &self.pipes,
                tc,
                &model.layers[l0],
                &mut cache.layers[l0],
                model.gdn_state_dtype,
                scratch,
                [&st.h_window[0], &st.h_window[1]],
                if self.is_qsa[l0] {
                    [&st.attn_out_qsa[0], &st.attn_out_qsa[1]]
                } else {
                    [&st.attn_out_gdn[0], &st.attn_out_gdn[1]]
                },
                [&st.mlp_in[0], &st.mlp_in[1]],
                &mut b1,
            )?;
            let p1 = b1.commit_async();
            for s in 2..6 {
                let _ = st.attn_reqs[l0][s]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
            }
            p1.wait()?;
        }
        {
            let mut b2 = ctx.begin_concurrent_batch(true)?;
            encode_mixer_core_pair(
                pipes,
                &self.pipes,
                tc,
                &model.layers[l0],
                &mut cache.layers[l0],
                model.gdn_state_dtype,
                scratch,
                [&st.h_window[2], &st.h_window[3]],
                if self.is_qsa[l0] {
                    [&st.attn_out_qsa[2], &st.attn_out_qsa[3]]
                } else {
                    [&st.attn_out_gdn[2], &st.attn_out_gdn[3]]
                },
                [&st.mlp_in[2], &st.mlp_in[3]],
                &mut b2,
            )?;
            for j in 0..2 {
                self.pipes.encode_copy_bytes(
                    &mut b2,
                    st.h_window[6 + j].view(),
                    st.attn_in[j].metal_view(),
                    HD * S * 2,
                )?;
            }
            let p2 = b2.commit_async();
            for s in 0..2 {
                let _ = st.mlp_reqs[l0][s]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
            }
            p2.wait()?;
        }
        if profile {
            *t_prologue_ms += tp.elapsed().as_secs_f64() * 1e3;
        }

        for t in 0..n_pairs {
            let pa = (t % 3) * 2;
            let pb = ((t + 1) % 3) * 2;
            let pc = ((t + 2) % 3) * 2;
            let li_t = li_of(t);
            let c0_t = c0_of(t);

            let mut bm = ctx.begin_concurrent_batch(true)?;
            encode_routed_moe_super1024_join_inject(
                pipes,
                &self.pipes,
                tc,
                &model.layers[li_t].mlp,
                &st.moe1024,
                [&st.mlp_out[pa], &st.mlp_out[pa + 1]],
                [&st.h_window[c0_t], &st.h_window[c0_t + 1]],
                &mut bm,
            )?;
            if t + 2 < n_pairs || t + 4 < n_pairs {
                bm.barrier()?;
            }
            if t + 2 < n_pairs {
                let li_c = li_of(t + 2);
                let c0_c = c0_of(t + 2);
                encode_mixer_core_pair(
                    pipes,
                    &self.pipes,
                    tc,
                    &model.layers[li_c],
                    &mut cache.layers[li_c],
                    model.gdn_state_dtype,
                    scratch,
                    [&st.h_window[c0_c], &st.h_window[c0_c + 1]],
                    if self.is_qsa[li_c] {
                        [&st.attn_out_qsa[pc], &st.attn_out_qsa[pc + 1]]
                    } else {
                        [&st.attn_out_gdn[pc], &st.attn_out_gdn[pc + 1]]
                    },
                    [&st.mlp_in[pc], &st.mlp_in[pc + 1]],
                    &mut bm,
                )?;
            }
            if t + 4 < n_pairs {
                let c0_cp = c0_of(t + 4);
                for j in 0..2 {
                    self.pipes.encode_copy_bytes(
                        &mut bm,
                        st.h_window[c0_cp + j].view(),
                        st.attn_in[pb + j].metal_view(),
                        HD * S * 2,
                    )?;
                }
            }
            let pending = bm.commit_async();

            let ta0 = Instant::now();
            if t + 1 < n_pairs {
                let li_m = li_of(t + 1);
                for j in 0..2 {
                    let _ = st.mlp_reqs[li_m][pb + j]
                        .eval_direct(&mut st.client)
                        .map_err(EngineError::InvalidInput)?;
                }
            }
            if t + 3 < n_pairs {
                let li_a = li_of(t + 3);
                for j in 0..2 {
                    let _ = st.attn_reqs[li_a][pa + j]
                        .eval_direct(&mut st.client)
                        .map_err(EngineError::InvalidInput)?;
                }
            }
            let ane_dt = ta0.elapsed().as_secs_f64() * 1e3;

            let tw0 = Instant::now();
            pending.wait()?;
            if profile {
                *t_ane_ms += ane_dt;
                *t_gpu_wait_ms += tw0.elapsed().as_secs_f64() * 1e3;
            }
        }
        Ok(())
    }

    /// 3-slot zero-bubble flat-segment pipeline (`w_units >= 4`): merges `MOE(t) + CORE(t+2) +
    /// COPY_IN(t+4)` into ONE async Metal `CommandBatch` overlapped 100% with ANE
    /// `MLP_PRE(t+1) + ATTN_PRE(t+3)` (`S = 1,024` or `512` per unit), eliminating `core_sync_ms`.
    #[allow(clippy::too_many_arguments)]
    fn run_segment_3slot(
        &self,
        ctx: &MetalContext,
        model: &Qwen4Model<MetalContext>,
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        st: &mut RuntimeState,
        seg_start: usize,
        seg_end: usize,
        w: usize,
        profile: bool,
        t_prologue_ms: &mut f64,
        t_ane_ms: &mut f64,
        t_gpu_wait_ms: &mut f64,
    ) -> Result<()> {
        let ane_s = self.ane_s;
        let unit_h_bytes = HD * ane_s * 2;
        let pipes = &model.pipes;
        let tc = &model.config.text_config;
        let n_items = (seg_end - seg_start) * w;
        let li_of = |k: usize| seg_start + k / w;
        let ch_of = |k: usize| k % w;

        let tp = Instant::now();
        {
            let mut b0 = ctx.begin_concurrent_batch(false)?;
            for s in 0..3 {
                self.pipes.encode_copy_bytes(
                    &mut b0,
                    st.h_window[s].view(),
                    st.attn_in[s].metal_view(),
                    unit_h_bytes,
                )?;
            }
            b0.commit_and_wait()?;
        }
        let l0 = seg_start;
        let _ = st.attn_reqs[l0][0]
            .eval_direct(&mut st.client)
            .map_err(EngineError::InvalidInput)?;
        {
            let mut b1 = ctx.begin_concurrent_batch(true)?;
            encode_mixer_core_unit(
                pipes,
                &self.pipes,
                tc,
                &model.layers[l0],
                &mut cache.layers[l0],
                model.gdn_state_dtype,
                scratch,
                &st.h_window[0],
                if self.is_qsa[l0] {
                    &st.attn_out_qsa[0]
                } else {
                    &st.attn_out_gdn[0]
                },
                &st.mlp_in[0],
                ane_s,
                &mut b1,
            )?;
            let p1 = b1.commit_async();
            let _ = st.attn_reqs[l0][1]
                .eval_direct(&mut st.client)
                .map_err(EngineError::InvalidInput)?;
            let _ = st.attn_reqs[l0][2]
                .eval_direct(&mut st.client)
                .map_err(EngineError::InvalidInput)?;
            p1.wait()?;
        }
        {
            let mut b2 = ctx.begin_concurrent_batch(true)?;
            encode_mixer_core_unit(
                pipes,
                &self.pipes,
                tc,
                &model.layers[l0],
                &mut cache.layers[l0],
                model.gdn_state_dtype,
                scratch,
                &st.h_window[1],
                if self.is_qsa[l0] {
                    &st.attn_out_qsa[1]
                } else {
                    &st.attn_out_gdn[1]
                },
                &st.mlp_in[1],
                ane_s,
                &mut b2,
            )?;
            self.pipes.encode_copy_bytes(
                &mut b2,
                st.h_window[3].view(),
                st.attn_in[0].metal_view(),
                unit_h_bytes,
            )?;
            let p2 = b2.commit_async();
            let _ = st.mlp_reqs[l0][0]
                .eval_direct(&mut st.client)
                .map_err(EngineError::InvalidInput)?;
            p2.wait()?;
        }
        if profile {
            *t_prologue_ms += tp.elapsed().as_secs_f64() * 1e3;
        }

        for t in 0..n_items {
            let a = t % 3;
            let b = (t + 1) % 3;
            let c = (t + 2) % 3;
            let li_t = li_of(t);
            let ch_t = ch_of(t);

            let mut bm = ctx.begin_concurrent_batch(true)?;
            encode_routed_moe_join_inject(
                pipes,
                &self.pipes,
                tc,
                &model.layers[li_t].mlp,
                scratch,
                &st.moe1024,
                &st.mlp_out[a],
                &st.h_window[ch_t],
                ane_s,
                &mut bm,
            )?;
            if t + 2 < n_items || t + 4 < n_items {
                bm.barrier()?;
            }
            if t + 2 < n_items {
                let li_c = li_of(t + 2);
                let ch_c = ch_of(t + 2);
                encode_mixer_core_unit(
                    pipes,
                    &self.pipes,
                    tc,
                    &model.layers[li_c],
                    &mut cache.layers[li_c],
                    model.gdn_state_dtype,
                    scratch,
                    &st.h_window[ch_c],
                    if self.is_qsa[li_c] {
                        &st.attn_out_qsa[c]
                    } else {
                        &st.attn_out_gdn[c]
                    },
                    &st.mlp_in[c],
                    ane_s,
                    &mut bm,
                )?;
            }
            if t + 4 < n_items {
                let ch_cp = ch_of(t + 4);
                self.pipes.encode_copy_bytes(
                    &mut bm,
                    st.h_window[ch_cp].view(),
                    st.attn_in[b].metal_view(),
                    unit_h_bytes,
                )?;
            }
            let pending = bm.commit_async();

            let ta0 = Instant::now();
            if t + 1 < n_items {
                let li_m = li_of(t + 1);
                let _ = st.mlp_reqs[li_m][b]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
            }
            if t + 3 < n_items {
                let li_a = li_of(t + 3);
                let _ = st.attn_reqs[li_a][a]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
            }
            let ane_dt = ta0.elapsed().as_secs_f64() * 1e3;

            let tw0 = Instant::now();
            pending.wait()?;
            if profile {
                *t_ane_ms += ane_dt;
                *t_gpu_wait_ms += tw0.elapsed().as_secs_f64() * 1e3;
            }
        }
        Ok(())
    }

    /// 2-slot cross-layer pipeline used exclusively when `w_units == 3` (`1,536` tok at `S=512`
    /// or `3,072` tok at `S=1024`).
    #[allow(clippy::too_many_arguments)]
    fn run_segment_2slot(
        &self,
        ctx: &MetalContext,
        model: &Qwen4Model<MetalContext>,
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        st: &mut RuntimeState,
        seg_start: usize,
        seg_end: usize,
        w: usize,
        profile: bool,
        t_prologue_ms: &mut f64,
        t_core_ms: &mut f64,
        t_ane_ms: &mut f64,
        t_gpu_wait_ms: &mut f64,
    ) -> Result<()> {
        let ane_s = self.ane_s;
        let unit_h_bytes = HD * ane_s * 2;
        let pipes = &model.pipes;
        let tc = &model.config.text_config;
        let mut base_slot = 0usize;
        let mut primed = false;

        for li in seg_start..seg_end {
            if !primed {
                let tp = Instant::now();
                let s0 = base_slot;
                let s1 = base_slot ^ 1;
                let mut bp = ctx.begin_concurrent_batch(false)?;
                self.pipes.encode_copy_bytes(
                    &mut bp,
                    st.h_window[0].view(),
                    st.attn_in[s0].metal_view(),
                    unit_h_bytes,
                )?;
                bp.commit_and_wait()?;
                let _ = st.attn_reqs[li][s0]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;

                let mut bc = ctx.begin_concurrent_batch(true)?;
                encode_mixer_core_unit(
                    pipes,
                    &self.pipes,
                    tc,
                    &model.layers[li],
                    &mut cache.layers[li],
                    model.gdn_state_dtype,
                    scratch,
                    &st.h_window[0],
                    if self.is_qsa[li] {
                        &st.attn_out_qsa[s0]
                    } else {
                        &st.attn_out_gdn[s0]
                    },
                    &st.mlp_in[s0],
                    ane_s,
                    &mut bc,
                )?;
                self.pipes.encode_copy_bytes(
                    &mut bc,
                    st.h_window[1].view(),
                    st.attn_in[s1].metal_view(),
                    unit_h_bytes,
                )?;
                bc.commit_and_wait()?;

                let _ = st.mlp_reqs[li][s0]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
                let _ = st.attn_reqs[li][s1]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
                if profile {
                    *t_prologue_ms += tp.elapsed().as_secs_f64() * 1e3;
                }
            }

            let can_cross_layer = li + 1 < seg_end;
            let mut next_primed = false;
            let mut next_base_slot = base_slot;

            for c in 0..w {
                let tc0 = Instant::now();
                let s0 = (base_slot + c) & 1;
                let s1 = s0 ^ 1;
                let mut run_ane_mlp: Option<(usize, usize)> = None;
                let mut run_ane_attn: Option<(usize, usize)> = None;

                if c + 1 < w {
                    let mut bc = ctx.begin_concurrent_batch(true)?;
                    encode_mixer_core_unit(
                        pipes,
                        &self.pipes,
                        tc,
                        &model.layers[li],
                        &mut cache.layers[li],
                        model.gdn_state_dtype,
                        scratch,
                        &st.h_window[c + 1],
                        if self.is_qsa[li] {
                            &st.attn_out_qsa[s1]
                        } else {
                            &st.attn_out_gdn[s1]
                        },
                        &st.mlp_in[s1],
                        ane_s,
                        &mut bc,
                    )?;
                    if c + 2 < w {
                        self.pipes.encode_copy_bytes(
                            &mut bc,
                            st.h_window[c + 2].view(),
                            st.attn_in[s0].metal_view(),
                            unit_h_bytes,
                        )?;
                        run_ane_attn = Some((li, s0));
                    } else if can_cross_layer {
                        self.pipes.encode_copy_bytes(
                            &mut bc,
                            st.h_window[0].view(),
                            st.attn_in[s0].metal_view(),
                            unit_h_bytes,
                        )?;
                        run_ane_attn = Some((li + 1, s0));
                        next_base_slot = s0;
                    }
                    bc.commit_and_wait()?;
                    run_ane_mlp = Some((li, s1));
                } else if can_cross_layer {
                    let mut bc = ctx.begin_concurrent_batch(true)?;
                    encode_mixer_core_unit(
                        pipes,
                        &self.pipes,
                        tc,
                        &model.layers[li + 1],
                        &mut cache.layers[li + 1],
                        model.gdn_state_dtype,
                        scratch,
                        &st.h_window[0],
                        if self.is_qsa[li + 1] {
                            &st.attn_out_qsa[s1]
                        } else {
                            &st.attn_out_gdn[s1]
                        },
                        &st.mlp_in[s1],
                        ane_s,
                        &mut bc,
                    )?;
                    self.pipes.encode_copy_bytes(
                        &mut bc,
                        st.h_window[1].view(),
                        st.attn_in[s0].metal_view(),
                        unit_h_bytes,
                    )?;
                    bc.commit_and_wait()?;
                    run_ane_mlp = Some((li + 1, s1));
                    run_ane_attn = Some((li + 1, s0));
                    next_primed = true;
                    next_base_slot = s1;
                }
                if profile {
                    *t_core_ms += tc0.elapsed().as_secs_f64() * 1e3;
                }

                let mut bm = ctx.begin_concurrent_batch(true)?;
                encode_routed_moe_join_inject(
                    pipes,
                    &self.pipes,
                    tc,
                    &model.layers[li].mlp,
                    scratch,
                    &st.moe1024,
                    &st.mlp_out[s0],
                    &st.h_window[c],
                    ane_s,
                    &mut bm,
                )?;
                let pending = bm.commit_async();

                let ta0 = Instant::now();
                if let Some((ml, ms)) = run_ane_mlp {
                    let _ = st.mlp_reqs[ml][ms]
                        .eval_direct(&mut st.client)
                        .map_err(EngineError::InvalidInput)?;
                }
                if let Some((al, aslot)) = run_ane_attn {
                    let _ = st.attn_reqs[al][aslot]
                        .eval_direct(&mut st.client)
                        .map_err(EngineError::InvalidInput)?;
                }
                let ane_dt = ta0.elapsed().as_secs_f64() * 1e3;

                let tw0 = Instant::now();
                pending.wait()?;
                if profile {
                    *t_ane_ms += ane_dt;
                    *t_gpu_wait_ms += tw0.elapsed().as_secs_f64() * 1e3;
                }
            }

            base_slot = next_base_slot;
            primed = next_primed;
        }
        Ok(())
    }
}
