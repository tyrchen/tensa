use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Allocates reusable activation scratch + host-visible I/O buffers for iteration-level
    /// continuous-batching decode up to `max_batch` concurrent sequences and `max_ctx` context.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_batched_decode_workspace(
        &self,
        max_batch: u32,
        max_ctx: u32,
    ) -> Result<BatchedDecodeWorkspace<B>> {
        let cap = max_batch.max(1);
        let scratch = Scratch::for_batched_decode(
            &*self.ctx,
            &self.config.text_config,
            cap,
            max_ctx,
            self.active_vocab(),
        )?;
        let io_bytes = (cap as usize).saturating_mul(4).max(16);
        let ids_buf = self.ctx.alloc_buffer(io_bytes, Placement::Host)?;
        let out_tok_buf = self.ctx.alloc_buffer(io_bytes, Placement::Host)?;
        let out_tok_alt = self.ctx.alloc_buffer(io_bytes, Placement::Host)?;
        let out_prob_buf = self.ctx.alloc_buffer(io_bytes, Placement::Host)?;
        let out_prob_alt = self.ctx.alloc_buffer(io_bytes, Placement::Host)?;
        let (slot_table, slot_table_alt, layer_slot_offs, ple_slot_offs) =
            if self.pipes.has_batched_slot_tables() {
                let align64 = |n: usize| (n + 63) & !63;
                let cap_usize = cap as usize;
                let mut cursor = 0_usize;
                let mut layer_offs = Vec::with_capacity(self.layers.len());
                let mut ple_offs = Vec::with_capacity(self.layers.len());
                for layer in &self.layers {
                    if layer.ple.is_some() {
                        ple_offs.push(cursor);
                        cursor += align64(cap_usize.saturating_mul(PLE_SLOT_DESC_BYTES));
                    } else {
                        ple_offs.push(usize::MAX);
                    }
                    layer_offs.push(cursor);
                    let desc_bytes = match layer.mixer {
                        Mixer::Gdn(_) => GDN_SLOT_DESC_BYTES,
                        Mixer::Qsa(_) => QSA_SLOT_DESC_BYTES,
                    };
                    cursor += align64(cap_usize.saturating_mul(desc_bytes));
                }
                let buf0 = self.ctx.alloc_buffer(cursor.max(64), Placement::Host)?;
                let buf1 = self.ctx.alloc_buffer(cursor.max(64), Placement::Host)?;
                (Some(buf0), Some(buf1), layer_offs, ple_offs)
            } else {
                (None, None, Vec::new(), Vec::new())
            };
        Ok(BatchedDecodeWorkspace {
            scratch,
            ids_buf,
            out_tok_buf,
            out_tok_alt,
            out_prob_buf,
            out_prob_alt,
            slot_table,
            slot_table_alt,
            layer_slot_offs,
            ple_slot_offs,
            mtp: None,
            mtp_k2: None,
            mtp_k3: None,
            pending_prime: None,
            async_prime: false,
            prefill_scratch: None,
            prefill_h_save: None,
            prefill_ids_buf: None,
            prefill_mtp_ids_buf: None,
            prefill_gdn_descs: None,
            prefill_sample_descs: None,
            dflash2_cap_buf: None,
            max_batch: cap,
            max_ctx,
        })
    }

    /// Ensures `ws` has sufficient batch capacity and sparse-indexer context headroom for
    /// `(batch_size, max_ctx)`, reallocating only when needed.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn ensure_batched_workspace(
        &self,
        ws: &mut BatchedDecodeWorkspace<B>,
        batch_size: u32,
        max_ctx: u32,
    ) -> Result<()> {
        if batch_size <= ws.max_batch && max_ctx <= ws.max_ctx {
            return Ok(());
        }
        ws.drain_pending()?;
        let async_prime = ws.async_prime;
        let next_batch = batch_size.max(ws.max_batch).next_power_of_two().min(64);
        let next_ctx = max_ctx
            .max(ws.max_ctx)
            .next_power_of_two()
            .clamp(4096, 131_072);
        *ws = self.new_batched_decode_workspace(next_batch, next_ctx)?;
        ws.set_async_prime(async_prime);
        Ok(())
    }

    /// Asynchronously submits ONE batched decode step (`clade:RFC-129` M3 1-step overlap).
    ///
    /// When `input` is [`BatchedTokenInput::DeviceRing(prev_ring)`], the GPU directly reads the
    /// previous step's sampled tokens from `ws.out_tok_ring[prev_ring]` on the same FIFO stream
    /// (zero CPU↔GPU roundtrip!) and writes this step's outputs into `prev_ring ^ 1`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on length/capacity mismatch or propagates GPU errors.
    pub fn submit_batched_decode_async(
        &self,
        input: BatchedTokenInput<'_>,
        caches: &mut [&mut ModelCache<B>],
        slots: &[BatchedSlotSampling<'_, B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<PendingBatchedDecode<B>> {
        let b = caches.len();
        if b == 0 || slots.len() != b {
            return Err(EngineError::InvalidInput(format!(
                "batched decode length mismatch: caches={b}, slots={}",
                slots.len()
            )));
        }
        let b_u32 = u32::try_from(b)
            .map_err(|_| EngineError::InvalidInput(format!("batch size {b} overflows u32")))?;
        let tc = &self.config.text_config;

        let ring_idx = match input {
            BatchedTokenInput::Host(token_ids) => {
                if token_ids.len() != b {
                    return Err(EngineError::InvalidInput(format!(
                        "batched decode token_ids mismatch: caches={b}, token_ids={}",
                        token_ids.len()
                    )));
                }
                ws.drain_pending()?;
                let mut max_ctx_needed = ws.max_ctx;
                for cache in caches.iter_mut() {
                    let need = cache.processed_tokens.saturating_add(2);
                    cache.ensure_capacity(&self.ctx, &self.pipes, tc, need)?;
                    max_ctx_needed = max_ctx_needed.max(cache.max_ctx);
                }
                self.ensure_batched_workspace(ws, b_u32, max_ctx_needed)?;
                ws.ids_buf.write_slice(token_ids)?;
                0
            }
            BatchedTokenInput::DeviceRing(prev_ring) => {
                // Must NEVER reallocate live GPU cache/workspace buffers while `prev_ring` is
                // still executing on GPU.
                if b_u32 > ws.max_batch {
                    return Err(EngineError::InvalidInput(format!(
                        "overlapped batch size {b} exceeds workspace capacity {}",
                        ws.max_batch
                    )));
                }
                for cache in caches.iter() {
                    if cache.processed_tokens.saturating_add(2) > cache.max_ctx
                        || cache.max_ctx > ws.max_ctx
                    {
                        return Err(EngineError::InvalidInput(
                            "insufficient KV/workspace headroom for overlapped step".to_owned(),
                        ));
                    }
                }
                prev_ring ^ 1
            }
        };

        let use_slot_table = b >= 2 && self.fill_batched_slot_table_ring(ws, ring_idx, caches)?;
        let mut batch = self.ctx.begin_concurrent_batch(false)?;
        if use_slot_table {
            Self::register_indirect_caches(&mut batch, caches, None)?;
        }
        let slot_table_arg = if use_slot_table {
            let tbl = if ring_idx & 1 == 0 {
                ws.slot_table.as_ref()
            } else {
                ws.slot_table_alt.as_ref()
            };
            tbl.map(|buf| {
                (
                    buf.view(),
                    ws.layer_slot_offs.as_slice(),
                    ws.ple_slot_offs.as_slice(),
                )
            })
        } else {
            None
        };
        let ids_view = match input {
            BatchedTokenInput::Host(_) => ws.ids_buf.view(),
            BatchedTokenInput::DeviceRing(prev_ring) => ws.out_tok_ring_buf(prev_ring).view(),
        };
        let out_tok_view = ws.out_tok_ring_buf(ring_idx).view();
        let out_prob_view = ws.out_prob_ring_buf(ring_idx).view();
        self.encode_batched_decode_step_inner(
            &mut batch,
            ids_view,
            caches,
            &ws.scratch,
            out_tok_view,
            Some(out_prob_view),
            slots,
            slot_table_arg,
        )?;
        let pending = batch.commit_async();
        Ok(PendingBatchedDecode {
            pending,
            ring_idx,
            batch_size: b,
        })
    }

    /// Runs ONE synchronous iteration-level continuous-batching decode step across `B` independent
    /// active sequences (`caches.len() == token_ids.len() == slots.len()`), amortizing all dense
    /// projection, Hyper-Connection, MoE, and `lm_head` weight reads across all `B` sequences in
    /// ONE GPU command list while updating each sequence's independent PLE/GDN/QSA cache state in
    /// parallel!
    ///
    /// Returns the `B` newly sampled token IDs in slot order.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on length mismatch or propagates GPU errors.
    pub fn step_batched_decode(
        &self,
        token_ids: &[i32],
        caches: &mut [&mut ModelCache<B>],
        slots: &[BatchedSlotSampling<'_, B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<u32>> {
        let pending = self.submit_batched_decode_async(
            BatchedTokenInput::Host(token_ids),
            caches,
            slots,
            ws,
        )?;
        let mut sampled = Vec::with_capacity(caches.len());
        pending.wait_and_read(ws, &mut sampled)?;
        Ok(sampled)
    }
}
