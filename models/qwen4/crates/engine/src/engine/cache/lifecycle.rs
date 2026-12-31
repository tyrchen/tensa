use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, Placement, Qwen4Kernels};

use super::{LayerCache, ModelCache};
use crate::engine::{
    config::TextConfig,
    error::{EngineError, Result},
};

impl<B: Backend> ModelCache<B> {
    /// Zeroes any lazily deferred GDN `conv_state` / `recurrent_state` buffers if
    /// `self.gdn_state_dirty` is set (safety guard for non-varlen prefill paths).
    ///
    /// # Errors
    ///
    /// Propagates GPU memset errors.
    pub fn flush_dirty_gdn(&mut self, ctx: &B) -> Result<()> {
        if !self.gdn_state_dirty {
            return Ok(());
        }
        for layer in &mut self.layers {
            if let LayerCache::DeltaNet {
                conv_state,
                conv_active,
                recurrent_state,
                ..
            } = layer
            {
                ctx.zero_buffer(&mut conv_state[*conv_active])?;
                ctx.zero_buffer(recurrent_state)?;
            }
        }
        self.gdn_state_dirty = false;
        Ok(())
    }

    /// Resets a recycled [`ModelCache`] in place for batched varlen prefill: skips all 60 GDN
    /// `conv_state` / `recurrent_state` and 11 QSA `pending_k` memsets (2,300+ driver calls at
    /// `B = 32`!) by marking `gdn_state_dirty = true` for
    /// `gdn_varlen_prefill_batched(zero_init=1)`, resetting only Layer-1 PLE buffers
    /// (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU memset or capacity-growth errors.
    pub fn reset_in_place_lazy(
        &mut self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        cfg: &TextConfig,
        required_ctx: u32,
        eos_token_id: i32,
    ) -> Result<()> {
        let eos_u32 = u32::from_ne_bytes(eos_token_id.to_ne_bytes());
        for layer in &mut self.layers {
            match layer {
                LayerCache::DeltaNet {
                    conv_active,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active,
                    ..
                } => {
                    *conv_active = 0;
                    *ple_active = 0;
                    if let Some(pc) = ple_conv_state {
                        ctx.zero_buffer(&mut pc[0])?;
                    }
                    if let Some(pt) = ple_ngram_tail {
                        ctx.fill_u32_buffer(&mut pt[0], eos_u32)?;
                    }
                }
                LayerCache::Qsa { offset, .. } | LayerCache::QsaFrozenQ8 { offset, .. } => {
                    *offset = 0;
                }
                LayerCache::QsaPaged {
                    page_table, offset, ..
                } => {
                    *offset = 0;
                    page_table.reset();
                }
                LayerCache::QsaPagedQ4 {
                    page_table,
                    cold_store,
                    offset,
                    ..
                } => {
                    *offset = 0;
                    page_table.reset();
                    if let Some(cs) = cold_store.as_mut() {
                        cs.reset();
                    }
                }
            }
        }
        match self.mtp_layer.as_mut() {
            Some(LayerCache::Qsa { offset, .. }) => {
                *offset = 0;
            }
            Some(LayerCache::QsaPaged {
                page_table, offset, ..
            }) => {
                *offset = 0;
                page_table.reset();
            }
            Some(LayerCache::QsaPagedQ4 {
                page_table,
                cold_store,
                offset,
                ..
            }) => {
                *offset = 0;
                page_table.reset();
                if let Some(cs) = cold_store.as_mut() {
                    cs.reset();
                }
            }
            _ => {}
        }
        self.processed_tokens = 0;
        self.rope_delta = 0;
        self.pending_pos_0 = [0, 0, 0];
        self.pending_pos_0_block = None;
        self.mtp_pending_pos_0 = [0, 0, 0];
        self.mtp_pending_pos_0_block = None;
        self.dflash2_tail = None;
        self.gdn_state_dirty = true;
        self.ensure_capacity(ctx, pipes, cfg, required_ctx)?;
        Ok(())
    }

    /// Resets all recurrent, convolutional, PLE, and QSA offsets in place so a recycled
    /// [`ModelCache`] can be reused by a new request without `cuMemAllocAsync` / `cuMemFreeAsync`
    /// pool churn (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU memset or capacity-growth errors.
    pub fn reset_in_place(
        &mut self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        cfg: &TextConfig,
        required_ctx: u32,
        eos_token_id: i32,
    ) -> Result<()> {
        let eos_u32 = u32::from_ne_bytes(eos_token_id.to_ne_bytes());
        for layer in &mut self.layers {
            match layer {
                LayerCache::DeltaNet {
                    conv_state,
                    conv_active,
                    recurrent_state,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active,
                } => {
                    *conv_active = 0;
                    ctx.zero_buffer(&mut conv_state[0])?;
                    ctx.zero_buffer(recurrent_state)?;
                    *ple_active = 0;
                    if let Some(pc) = ple_conv_state {
                        ctx.zero_buffer(&mut pc[0])?;
                    }
                    if let Some(pt) = ple_ngram_tail {
                        ctx.fill_u32_buffer(&mut pt[0], eos_u32)?;
                    }
                }
                LayerCache::Qsa {
                    pending_k, offset, ..
                }
                | LayerCache::QsaFrozenQ8 {
                    pending_k, offset, ..
                } => {
                    *offset = 0;
                    ctx.zero_buffer(pending_k)?;
                }
                LayerCache::QsaPaged {
                    pending_k,
                    page_table,
                    offset,
                    ..
                } => {
                    *offset = 0;
                    page_table.reset();
                    ctx.zero_buffer(pending_k)?;
                }
                LayerCache::QsaPagedQ4 {
                    pending_k,
                    page_table,
                    cold_store,
                    offset,
                    ..
                } => {
                    *offset = 0;
                    page_table.reset();
                    if let Some(cs) = cold_store.as_mut() {
                        cs.reset();
                    }
                    ctx.zero_buffer(pending_k)?;
                }
            }
        }
        match self.mtp_layer.as_mut() {
            Some(LayerCache::Qsa {
                pending_k, offset, ..
            }) => {
                *offset = 0;
                ctx.zero_buffer(pending_k)?;
            }
            Some(LayerCache::QsaPaged {
                pending_k,
                page_table,
                offset,
                ..
            }) => {
                *offset = 0;
                page_table.reset();
                ctx.zero_buffer(pending_k)?;
            }
            Some(LayerCache::QsaPagedQ4 {
                pending_k,
                page_table,
                cold_store,
                offset,
                ..
            }) => {
                *offset = 0;
                page_table.reset();
                if let Some(cs) = cold_store.as_mut() {
                    cs.reset();
                }
                ctx.zero_buffer(pending_k)?;
            }
            _ => {}
        }
        self.processed_tokens = 0;
        self.rope_delta = 0;
        self.pending_pos_0 = [0, 0, 0];
        self.pending_pos_0_block = None;
        self.mtp_pending_pos_0 = [0, 0, 0];
        self.mtp_pending_pos_0_block = None;
        self.dflash2_tail = None;
        self.gdn_state_dirty = false;
        self.ensure_capacity(ctx, pipes, cfg, required_ctx)?;
        Ok(())
    }

    /// Ensures all QSA KV caches (and the embedded MTP QSA layer if present) have capacity for at
    /// least `required_ctx` tokens, growing dynamically on GPU via powers of two without losing
    /// existing KV entries or DeltaNet states.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or copy errors.
    pub fn ensure_capacity(
        &mut self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        cfg: &TextConfig,
        required_ctx: u32,
    ) -> Result<()> {
        if required_ctx <= self.max_ctx {
            return Ok(());
        }
        let overflow =
            || EngineError::InvalidConfig("ModelCache capacity growth overflow".to_owned());
        let new_max = if required_ctx <= 8192 {
            required_ctx
                .next_power_of_two()
                .max(self.max_ctx.saturating_mul(2))
                .max(512)
        } else {
            required_ctx
                .max(self.max_ctx.saturating_add(4096))
                .div_ceil(4096)
                .checked_mul(4096)
                .ok_or_else(overflow)?
        };
        let hk = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim;
        let new_max_blocks = new_max
            .div_ceil(r)
            .max(1)
            .checked_add(2)
            .ok_or_else(overflow)?;

        let kv_bytes = (hk as usize)
            .checked_mul(new_max as usize)
            .and_then(|v| v.checked_mul(hd as usize))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let block_keys_bytes = (new_max_blocks as usize)
            .checked_mul(idx_d as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;

        // Keep old buffers alive until `commit_and_wait()` completes!
        let mut old_keepalive: Vec<B::Buffer> =
            Vec::with_capacity(self.layers.len().saturating_mul(3).saturating_add(3));
        let mut batch = ctx.begin_concurrent_batch(true)?;
        let mut grow_qsa = |b: &mut B::Batch, layer: &mut LayerCache<B>| -> Result<()> {
            match layer {
                LayerCache::Qsa {
                    k_cache,
                    v_cache,
                    block_keys,
                    max_ctx,
                    offset,
                    ..
                } => {
                    let old_max = *max_ctx;
                    let cur_off = *offset;
                    let new_k = ctx.alloc_buffer(kv_bytes, Placement::DeviceUntracked)?;
                    let new_v = ctx.alloc_buffer(kv_bytes, Placement::DeviceUntracked)?;
                    let new_bk = ctx.alloc_buffer(block_keys_bytes, Placement::DeviceUntracked)?;
                    if cur_off > 0 {
                        let copy_elems = cur_off.checked_mul(hd).ok_or_else(overflow)?;
                        for h in 0..hk {
                            let src_off = h
                                .checked_mul(old_max)
                                .and_then(|v| v.checked_mul(hd))
                                .ok_or_else(overflow)?;
                            let dst_off = h
                                .checked_mul(new_max)
                                .and_then(|v| v.checked_mul(hd))
                                .ok_or_else(overflow)?;
                            pipes.copy_bf16_slice(
                                b,
                                k_cache.view(),
                                new_k.view(),
                                src_off,
                                dst_off,
                                copy_elems,
                            )?;
                            pipes.copy_bf16_slice(
                                b,
                                v_cache.view(),
                                new_v.view(),
                                src_off,
                                dst_off,
                                copy_elems,
                            )?;
                        }
                        let cur_blocks = cur_off / r;
                        if cur_blocks > 0 {
                            let copy_bk_elems =
                                cur_blocks.checked_mul(idx_d).ok_or_else(overflow)?;
                            pipes.copy_bf16_slice(
                                b,
                                block_keys.view(),
                                new_bk.view(),
                                0,
                                0,
                                copy_bk_elems,
                            )?;
                        }
                    }
                    old_keepalive.push(std::mem::replace(k_cache, new_k));
                    old_keepalive.push(std::mem::replace(v_cache, new_v));
                    old_keepalive.push(std::mem::replace(block_keys, new_bk));
                    *max_ctx = new_max;
                }
                LayerCache::QsaPaged {
                    block_keys,
                    page_table_buf,
                    page_table,
                    offset,
                    ..
                } => {
                    let cur_off = *offset;
                    let new_bk = ctx.alloc_buffer(block_keys_bytes, Placement::DeviceUntracked)?;
                    if cur_off > 0 {
                        let cur_blocks = cur_off / r;
                        if cur_blocks > 0 {
                            let copy_bk_elems =
                                cur_blocks.checked_mul(idx_d).ok_or_else(overflow)?;
                            pipes.copy_bf16_slice(
                                b,
                                block_keys.view(),
                                new_bk.view(),
                                0,
                                0,
                                copy_bk_elems,
                            )?;
                        }
                    }
                    old_keepalive.push(std::mem::replace(block_keys, new_bk));
                    page_table.grow_max_ctx(new_max);
                    let pt_bytes = (page_table.num_logical_pages() as usize)
                        .max(1)
                        .checked_mul(4)
                        .ok_or_else(overflow)?;
                    if pt_bytes > page_table_buf.len_bytes() {
                        let mut new_pt_buf = ctx.alloc_buffer(pt_bytes, Placement::Host)?;
                        new_pt_buf.write_slice(page_table.logical_to_phys_slice())?;
                        old_keepalive.push(std::mem::replace(page_table_buf, new_pt_buf));
                    }
                }
                LayerCache::QsaPagedQ4 {
                    block_keys_i8,
                    block_scales,
                    page_table_buf,
                    page_table,
                    cold_store,
                    offset,
                    ..
                } => {
                    let cur_off = *offset;
                    let bk_i8_bytes = (new_max_blocks as usize)
                        .checked_mul(idx_d as usize)
                        .ok_or_else(overflow)?;
                    let bk_sc_bytes = (new_max_blocks as usize)
                        .checked_mul(2)
                        .ok_or_else(overflow)?;
                    let new_bk_i8 = ctx.alloc_buffer(bk_i8_bytes, Placement::DeviceUntracked)?;
                    let new_bk_sc = ctx.alloc_buffer(bk_sc_bytes, Placement::DeviceUntracked)?;
                    if cur_off > 0 {
                        let cur_blocks = cur_off / r;
                        if cur_blocks > 0 {
                            let copy_i8_bf16 =
                                cur_blocks.checked_mul(idx_d / 2).ok_or_else(overflow)?;
                            pipes.copy_bf16_slice(
                                b,
                                block_keys_i8.view(),
                                new_bk_i8.view(),
                                0,
                                0,
                                copy_i8_bf16,
                            )?;
                            pipes.copy_bf16_slice(
                                b,
                                block_scales.view(),
                                new_bk_sc.view(),
                                0,
                                0,
                                cur_blocks,
                            )?;
                        }
                    }
                    old_keepalive.push(std::mem::replace(block_keys_i8, new_bk_i8));
                    old_keepalive.push(std::mem::replace(block_scales, new_bk_sc));
                    page_table.grow_max_ctx(new_max);
                    if let Some(cs) = cold_store.as_mut() {
                        cs.grow_logical_pages(page_table.num_logical_pages());
                    }
                    let pt_bytes = (page_table.num_logical_pages() as usize)
                        .max(1)
                        .checked_mul(4)
                        .ok_or_else(overflow)?;
                    if pt_bytes > page_table_buf.len_bytes() {
                        let mut new_pt_buf = ctx.alloc_buffer(pt_bytes, Placement::Host)?;
                        new_pt_buf.write_slice(page_table.logical_to_phys_slice())?;
                        old_keepalive.push(std::mem::replace(page_table_buf, new_pt_buf));
                    }
                }
                LayerCache::DeltaNet { .. } | LayerCache::QsaFrozenQ8 { .. } => {}
            }
            Ok(())
        };

        for layer in &mut self.layers {
            grow_qsa(&mut batch, layer)?;
        }
        if let Some(ref mut mtp) = self.mtp_layer {
            grow_qsa(&mut batch, mtp)?;
        }
        batch.commit_and_wait()?;
        drop(old_keepalive);
        self.max_ctx = new_max;
        Ok(())
    }
}
