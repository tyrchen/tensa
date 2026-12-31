use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Declares all K=3 cache and speculative scratch buffers resident on `batch`.
    pub(super) fn register_indirect_caches_k3(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: &BatchedMtpK3Workspace<B>,
    ) -> Result<()> {
        Self::register_indirect_caches(batch, caches, None)?;
        for bufs_2d in [
            &mtp_ws.spec_gdn_rec,
            &mtp_ws.spec1_gdn_conv,
            &mtp_ws.spec2_gdn_conv,
            &mtp_ws.spec3_gdn_conv,
            &mtp_ws.spec1_ple_conv,
            &mtp_ws.spec2_ple_conv,
            &mtp_ws.spec3_ple_conv,
            &mtp_ws.spec1_ple_tail,
            &mtp_ws.spec2_ple_tail,
            &mtp_ws.spec3_ple_tail,
        ] {
            for layer_bufs in bufs_2d {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
        }
        Ok(())
    }

    /// Declares active `mtp_layer`, `dummy_mtp_qsa`, and GDN replay buffers resident for the K=3
    /// Prime batch.
    pub(super) fn register_indirect_mtp_qsa_k3(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: &BatchedMtpK3Workspace<B>,
    ) -> Result<()> {
        for cache in caches {
            if let Some(last_h) = cache.last_h.as_ref() {
                batch.use_buffer_rw(last_h.view())?;
            }
            if let Some(LayerCache::Qsa {
                k_cache,
                v_cache,
                pending_k,
                block_keys,
                ..
            }) = cache.mtp_layer.as_ref()
            {
                batch.use_buffer_rw(k_cache.view())?;
                batch.use_buffer_rw(v_cache.view())?;
                batch.use_buffer_rw(pending_k.view())?;
                batch.use_buffer_rw(block_keys.view())?;
            }
            for layer in &cache.layers {
                if let LayerCache::DeltaNet {
                    recurrent_state, ..
                } = layer
                {
                    batch.use_buffer_rw(recurrent_state.view())?;
                }
            }
        }
        if let LayerCache::Qsa {
            k_cache,
            v_cache,
            pending_k,
            block_keys,
            ..
        } = &mtp_ws.dummy_mtp_qsa
        {
            batch.use_buffer_rw(k_cache.view())?;
            batch.use_buffer_rw(v_cache.view())?;
            batch.use_buffer_rw(pending_k.view())?;
            batch.use_buffer_rw(block_keys.view())?;
        }
        for layer_bufs in &mtp_ws.spec_gdn_rec {
            for buf in layer_bufs.iter().take(caches.len()) {
                batch.use_buffer_rw(buf.view())?;
            }
        }
        Ok(())
    }

    /// Declares all K=2 cache and speculative scratch buffers resident on `batch`.
    pub(super) fn register_indirect_caches_k2(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: &BatchedMtpK2Workspace<B>,
    ) -> Result<()> {
        Self::register_indirect_caches(batch, caches, None)?;
        for bufs_2d in [
            &mtp_ws.spec1_gdn_rec,
            &mtp_ws.spec2_gdn_rec,
            &mtp_ws.spec1_gdn_conv,
            &mtp_ws.spec2_gdn_conv,
            &mtp_ws.spec1_ple_conv,
            &mtp_ws.spec2_ple_conv,
            &mtp_ws.spec1_ple_tail,
            &mtp_ws.spec2_ple_tail,
        ] {
            for layer_bufs in bufs_2d {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
        }
        Ok(())
    }

    /// Declares active `mtp_layer` + `dummy_mtp_qsa` buffers resident for the K=2 Prime batch.
    pub(super) fn register_indirect_mtp_qsa_k2(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: &BatchedMtpK2Workspace<B>,
    ) -> Result<()> {
        for cache in caches {
            if let Some(last_h) = cache.last_h.as_ref() {
                batch.use_buffer_rw(last_h.view())?;
            }
            if let Some(LayerCache::Qsa {
                k_cache,
                v_cache,
                pending_k,
                block_keys,
                ..
            }) = cache.mtp_layer.as_ref()
            {
                batch.use_buffer_rw(k_cache.view())?;
                batch.use_buffer_rw(v_cache.view())?;
                batch.use_buffer_rw(pending_k.view())?;
                batch.use_buffer_rw(block_keys.view())?;
            }
        }
        if let LayerCache::Qsa {
            k_cache,
            v_cache,
            pending_k,
            block_keys,
            ..
        } = &mtp_ws.dummy_mtp_qsa
        {
            batch.use_buffer_rw(k_cache.view())?;
            batch.use_buffer_rw(v_cache.view())?;
            batch.use_buffer_rw(pending_k.view())?;
            batch.use_buffer_rw(block_keys.view())?;
        }
        if mtp_ws.use_gdn_1write {
            for cache in caches {
                for layer in &cache.layers {
                    if let LayerCache::DeltaNet {
                        recurrent_state, ..
                    } = layer
                    {
                        batch.use_buffer_rw(recurrent_state.view())?;
                    }
                }
            }
            for layer_bufs in &mtp_ws.spec1_gdn_rec {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
        }
        Ok(())
    }

    /// Declares all cache and speculative scratch buffers referenced indirectly through
    /// `slot_table` GPU virtual addresses as resident on `batch` (required by Metal compute
    /// encoders; zero-cost no-op on CUDA).
    pub(super) fn register_indirect_caches(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: Option<&BatchedMtpWorkspace<B>>,
    ) -> Result<()> {
        for cache in caches {
            if let Some(last_h) = cache.last_h.as_ref() {
                batch.use_buffer_rw(last_h.view())?;
            }
            for layer in &cache.layers {
                match layer {
                    LayerCache::DeltaNet {
                        conv_state,
                        recurrent_state,
                        ple_conv_state,
                        ple_ngram_tail,
                        ..
                    } => {
                        batch.use_buffer_rw(conv_state[0].view())?;
                        batch.use_buffer_rw(conv_state[1].view())?;
                        batch.use_buffer_rw(recurrent_state.view())?;
                        if let Some(pcs) = ple_conv_state {
                            batch.use_buffer_rw(pcs[0].view())?;
                            batch.use_buffer_rw(pcs[1].view())?;
                        }
                        if let Some(pnt) = ple_ngram_tail {
                            batch.use_buffer_rw(pnt[0].view())?;
                            batch.use_buffer_rw(pnt[1].view())?;
                        }
                    }
                    LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        pending_k,
                        block_keys,
                        ..
                    } => {
                        batch.use_buffer_rw(k_cache.view())?;
                        batch.use_buffer_rw(v_cache.view())?;
                        batch.use_buffer_rw(pending_k.view())?;
                        batch.use_buffer_rw(block_keys.view())?;
                    }
                    LayerCache::QsaPaged {
                        k_pool,
                        v_pool,
                        pending_k,
                        block_keys,
                        dst_slots_buf,
                        page_table_buf,
                        ..
                    } => {
                        batch.use_buffer_rw(k_pool.view())?;
                        batch.use_buffer_rw(v_pool.view())?;
                        batch.use_buffer_rw(pending_k.view())?;
                        batch.use_buffer_rw(block_keys.view())?;
                        batch.use_buffer_rw(dst_slots_buf.view())?;
                        batch.use_buffer_rw(page_table_buf.view())?;
                    }
                    LayerCache::QsaPagedQ4 {
                        kv_pool,
                        pending_k,
                        block_keys_i8,
                        block_scales,
                        dst_slots_buf,
                        page_table_buf,
                        ..
                    } => {
                        batch.use_buffer_rw(kv_pool.view())?;
                        batch.use_buffer_rw(pending_k.view())?;
                        batch.use_buffer_rw(block_keys_i8.view())?;
                        batch.use_buffer_rw(block_scales.view())?;
                        batch.use_buffer_rw(dst_slots_buf.view())?;
                        batch.use_buffer_rw(page_table_buf.view())?;
                    }
                    LayerCache::QsaFrozenQ8 {
                        k_i8,
                        v_i8,
                        k_scales,
                        v_scales,
                        pending_k,
                        block_keys,
                        ..
                    } => {
                        batch.use_buffer_rw(k_i8.view())?;
                        batch.use_buffer_rw(v_i8.view())?;
                        batch.use_buffer_rw(k_scales.view())?;
                        batch.use_buffer_rw(v_scales.view())?;
                        batch.use_buffer_rw(pending_k.view())?;
                        batch.use_buffer_rw(block_keys.view())?;
                    }
                }
            }
            if let Some(LayerCache::Qsa {
                k_cache,
                v_cache,
                pending_k,
                block_keys,
                ..
            }) = cache.mtp_layer.as_ref()
            {
                batch.use_buffer_rw(k_cache.view())?;
                batch.use_buffer_rw(v_cache.view())?;
                batch.use_buffer_rw(pending_k.view())?;
                batch.use_buffer_rw(block_keys.view())?;
            }
        }
        if let Some(ws) = mtp_ws {
            for layer_bufs in &ws.spec_gdn_rec {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
            for layer_bufs in &ws.spec_gdn_conv {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
            for layer_bufs in &ws.spec_ple_conv {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
            for layer_bufs in &ws.spec_ple_tail {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
        }
        Ok(())
    }

    /// Declares active `mtp_layer` + `dummy_mtp_qsa` buffers resident for the Prime batch.
    pub(super) fn register_indirect_mtp_qsa(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: &BatchedMtpWorkspace<B>,
    ) -> Result<()> {
        for cache in caches {
            if let Some(last_h) = cache.last_h.as_ref() {
                batch.use_buffer_rw(last_h.view())?;
            }
            if let Some(LayerCache::Qsa {
                k_cache,
                v_cache,
                pending_k,
                block_keys,
                ..
            }) = cache.mtp_layer.as_ref()
            {
                batch.use_buffer_rw(k_cache.view())?;
                batch.use_buffer_rw(v_cache.view())?;
                batch.use_buffer_rw(pending_k.view())?;
                batch.use_buffer_rw(block_keys.view())?;
            }
        }
        if let LayerCache::Qsa {
            k_cache,
            v_cache,
            pending_k,
            block_keys,
            ..
        } = &mtp_ws.dummy_mtp_qsa
        {
            batch.use_buffer_rw(k_cache.view())?;
            batch.use_buffer_rw(v_cache.view())?;
            batch.use_buffer_rw(pending_k.view())?;
            batch.use_buffer_rw(block_keys.view())?;
        }
        if mtp_ws.use_gdn_1write {
            for cache in caches {
                for layer in &cache.layers {
                    if let LayerCache::DeltaNet {
                        recurrent_state, ..
                    } = layer
                    {
                        batch.use_buffer_rw(recurrent_state.view())?;
                    }
                }
            }
            for layer_bufs in &mtp_ws.spec_gdn_rec {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
        }
        Ok(())
    }

    /// Populates `ws.slot_table` with every active slot's device pointers and QSA positions for
    /// all 40 layers in one direct host-memory write (`< 5 us`), returning `true` if indirect
    /// pointer-table batched kernels can be used for this step.
    pub(super) fn fill_batched_slot_table_ring(
        &self,
        ws: &mut BatchedDecodeWorkspace<B>,
        ring_idx: usize,
        caches: &[&mut ModelCache<B>],
    ) -> Result<bool> {
        let table_opt = if ring_idx & 1 == 0 {
            &mut ws.slot_table
        } else {
            &mut ws.slot_table_alt
        };
        let Some(ref mut table_buf) = *table_opt else {
            return Ok(false);
        };
        if ws.layer_slot_offs.len() != self.layers.len()
            || ws.ple_slot_offs.len() != self.layers.len()
        {
            return Ok(false);
        }
        let r = self.config.text_config.indexer_compress_ratio.max(1);
        let bytes = table_buf.as_mut_bytes()?;
        let write_u64 = |dst: &mut [u8], off: usize, v: u64| {
            dst[off..off + 8].copy_from_slice(&v.to_ne_bytes());
        };
        let write_u32 = |dst: &mut [u8], off: usize, v: u32| {
            dst[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        };

        for (li, layer) in self.layers.iter().enumerate() {
            let ple_off = ws.ple_slot_offs[li];
            if layer.ple.is_some() && ple_off != usize::MAX {
                for (b, cache) in caches.iter().enumerate() {
                    let LayerCache::DeltaNet {
                        ple_ngram_tail: Some(ple_nt),
                        ple_conv_state: Some(ple_cs),
                        ple_active,
                        ..
                    } = &cache.layers[li]
                    else {
                        return Err(EngineError::InvalidInput(
                            "missing PLE cache state on PLE layer".to_owned(),
                        ));
                    };
                    let cur_p = *ple_active;
                    let nxt_p = 1 - cur_p;
                    let (Some(p_nt), Some(n_nt), Some(p_cs), Some(n_cs)) = (
                        ple_nt[cur_p].view().gpu_address(),
                        ple_nt[nxt_p].view().gpu_address(),
                        ple_cs[cur_p].view().gpu_address(),
                        ple_cs[nxt_p].view().gpu_address(),
                    ) else {
                        return Ok(false);
                    };
                    let off = ple_off + b * PLE_SLOT_DESC_BYTES;
                    write_u64(bytes, off, p_nt);
                    write_u64(bytes, off + 8, n_nt);
                    write_u64(bytes, off + 16, p_cs);
                    write_u64(bytes, off + 24, n_cs);
                }
            }
            let base_off = ws.layer_slot_offs[li];
            match &layer.mixer {
                Mixer::Gdn(_) => {
                    for (b, cache) in caches.iter().enumerate() {
                        let LayerCache::DeltaNet {
                            conv_state,
                            conv_active,
                            recurrent_state,
                            ..
                        } = &cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "mismatched GDN layer cache slot".to_owned(),
                            ));
                        };
                        let cur_c = *conv_active;
                        let nxt_c = 1 - cur_c;
                        let (Some(p_c), Some(n_c), Some(rec)) = (
                            conv_state[cur_c].view().gpu_address(),
                            conv_state[nxt_c].view().gpu_address(),
                            recurrent_state.view().gpu_address(),
                        ) else {
                            return Ok(false);
                        };
                        let off = base_off + b * GDN_SLOT_DESC_BYTES;
                        write_u64(bytes, off, p_c);
                        write_u64(bytes, off + 8, n_c);
                        write_u64(bytes, off + 16, rec);
                    }
                }
                Mixer::Qsa(_) => {
                    for (b, cache) in caches.iter().enumerate() {
                        let LayerCache::Qsa {
                            k_cache,
                            v_cache,
                            pending_k,
                            block_keys,
                            offset,
                            max_ctx,
                        } = &cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "mismatched QSA layer cache slot".to_owned(),
                            ));
                        };
                        let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                            k_cache.view().gpu_address(),
                            v_cache.view().gpu_address(),
                            pending_k.view().gpu_address(),
                            block_keys.view().gpu_address(),
                        ) else {
                            return Ok(false);
                        };
                        let n_blocks = (*offset + 1) / r;
                        let off = base_off + b * QSA_SLOT_DESC_BYTES;
                        write_u64(bytes, off, kc);
                        write_u64(bytes, off + 8, vc);
                        write_u64(bytes, off + 16, pk);
                        write_u64(bytes, off + 24, bk);
                        write_u32(bytes, off + 32, *offset);
                        write_u32(bytes, off + 36, *max_ctx);
                        write_u32(bytes, off + 40, n_blocks);
                        write_u32(bytes, off + 44, 0);
                    }
                }
            }
        }
        Ok(true)
    }
}
