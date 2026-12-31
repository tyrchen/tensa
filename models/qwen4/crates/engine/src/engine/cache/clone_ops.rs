use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, DeviceKind, Placement, QsaKvQ8Params, Qwen4Kernels,
};

use super::{LayerCache, ModelCache};
use crate::engine::{
    config::TextConfig,
    error::Result,
    paged_kv::{PagedKvConfig, QsaKvMode},
};

impl<B: Backend> ModelCache<B> {
    /// Deep-clones the active GPU state into a brand-new independent [`ModelCache`] entirely
    /// on GPU (copying only active `[0..offset]` KV slices per QSA head so forks remain
    /// sub-millisecond!), used by `PrefixCache` and `/v1/state/*` snapshots in Phase M4.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or command-buffer errors.
    pub fn clone_on_gpu(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        cfg: &TextConfig,
        eos_token_id: i32,
    ) -> Result<Self> {
        let paged_cfg = self.layers.iter().find_map(|l| match l {
            LayerCache::QsaPaged { page_table, .. } => PagedKvConfig::new(
                self.max_ctx.max(page_table.max_ctx()),
                page_table.hot_pages(),
                QsaKvMode::PagedBf16,
            )
            .ok(),
            LayerCache::QsaPagedQ4 {
                page_table,
                cold_store,
                ..
            } => PagedKvConfig::new(
                self.max_ctx.max(page_table.max_ctx()),
                page_table.hot_pages(),
                if cold_store.is_some() {
                    QsaKvMode::PagedQ4Nvme
                } else {
                    QsaKvMode::PagedQ4
                },
            )
            .ok(),
            _ => None,
        });
        let dst_max_ctx = self
            .processed_tokens
            .saturating_add(256)
            .next_power_of_two()
            .clamp(512, self.max_ctx.max(512));
        // For `PagedQ4Nvme`, avoid creating a redundant new spill file: allocate `PagedQ4`
        // Host-placed pools and attach zero-copy CoW forks of `self`'s cold stores below!
        let mut dst = if let Some(ref pcfg) = paged_cfg {
            if pcfg.mode == QsaKvMode::PagedQ4Nvme {
                let mut dst_q4 = Self::new_paged(
                    ctx,
                    cfg,
                    &PagedKvConfig::new(pcfg.max_ctx, pcfg.hot_pages, QsaKvMode::PagedQ4)?,
                    eos_token_id,
                    self.gdn_state_dtype,
                )?;
                for (s_l, d_l) in self.layers.iter().zip(dst_q4.layers.iter_mut()) {
                    if let (
                        LayerCache::QsaPagedQ4 {
                            cold_store: Some(scs),
                            ..
                        },
                        LayerCache::QsaPagedQ4 {
                            kv_pool: dkv,
                            page_bytes,
                            cold_store: dcs,
                            page_table: dpt,
                            ..
                        },
                    ) = (s_l, d_l)
                    {
                        let pool_placement = if ctx.caps().kind == DeviceKind::Metal {
                            Placement::Host
                        } else {
                            Placement::DeviceUntracked
                        };
                        *dkv = ctx.alloc_buffer(
                            (dpt.hot_pages() as usize) * (*page_bytes),
                            pool_placement,
                        )?;
                        *dcs = Some(scs.fork_cow()?);
                    }
                }
                dst_q4
            } else {
                Self::new_paged(ctx, cfg, pcfg, eos_token_id, self.gdn_state_dtype)?
            }
        } else {
            Self::new_with_gdn_dtype(ctx, cfg, dst_max_ctx, eos_token_id, self.gdn_state_dtype)?
        };
        dst.processed_tokens = self.processed_tokens;
        dst.rope_delta = self.rope_delta;
        dst.pending_pos_0 = self.pending_pos_0;
        dst.pending_pos_0_block = self.pending_pos_0_block;
        dst.mtp_pending_pos_0 = self.mtp_pending_pos_0;
        dst.mtp_pending_pos_0_block = self.mtp_pending_pos_0_block;
        let hk = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim;
        let mut batch = ctx.begin_concurrent_batch(true)?;

        let copy_buf = |b: &mut B::Batch, src_b: &B::Buffer, dst_b: &B::Buffer| -> Result<()> {
            let n_bf16 = u32::try_from(src_b.len_bytes() / 2).unwrap_or(0);
            if n_bf16 >= 4 {
                pipes.copy_bf16_slice(b, src_b.view(), dst_b.view(), 0, 0, n_bf16)?;
            }
            Ok(())
        };

        let copy_qsa_active = |b: &mut B::Batch,
                               sk: &B::Buffer,
                               sv: &B::Buffer,
                               spk: &B::Buffer,
                               sbk: &B::Buffer,
                               so: u32,
                               smax: u32,
                               dk: &B::Buffer,
                               dv: &B::Buffer,
                               dpk: &B::Buffer,
                               dbk: &B::Buffer,
                               dmax: u32|
         -> Result<()> {
            if so > 0 {
                // Quantize copy lengths to coarse buckets (64 tokens / 4 indexer blocks) so
                // `clone_on_gpu` reuses one cached CUDA graph instead of re-instantiating a
                // 128-launch graph for every distinct integer `processed_tokens` (`clade:RFC-132`).
                let copy_toks = so.next_multiple_of(64).min(smax).min(dmax);
                let copy_elems = copy_toks * hd;
                for h in 0..hk {
                    let src_off = h * smax * hd;
                    let dst_off = h * dmax * hd;
                    pipes.copy_bf16_slice(b, sk.view(), dk.view(), src_off, dst_off, copy_elems)?;
                    pipes.copy_bf16_slice(b, sv.view(), dv.view(), src_off, dst_off, copy_elems)?;
                }
                let cur_blocks = so / r;
                if cur_blocks > 0 {
                    let max_blocks = (smax / r).min(dmax / r);
                    let copy_blocks = cur_blocks.next_multiple_of(4).min(max_blocks);
                    pipes.copy_bf16_slice(b, sbk.view(), dbk.view(), 0, 0, copy_blocks * idx_d)?;
                }
            }
            copy_buf(b, spk, dpk)?;
            Ok(())
        };

        for (s_layer, d_layer) in self.layers.iter().zip(dst.layers.iter_mut()) {
            match (s_layer, d_layer) {
                (
                    LayerCache::DeltaNet {
                        conv_state: sc,
                        conv_active: sca,
                        recurrent_state: sr,
                        ple_conv_state: spc,
                        ple_ngram_tail: spt,
                        ple_active: spa,
                    },
                    LayerCache::DeltaNet {
                        conv_state: dc,
                        conv_active: dca,
                        recurrent_state: dr,
                        ple_conv_state: dpc,
                        ple_ngram_tail: dpt,
                        ple_active: dpa,
                    },
                ) => {
                    copy_buf(&mut batch, &sc[*sca], &dc[0])?;
                    *dca = 0;
                    copy_buf(&mut batch, sr, dr)?;
                    if let (Some(sp), Some(dp)) = (spc, dpc) {
                        copy_buf(&mut batch, &sp[*spa], &dp[0])?;
                    }
                    if let (Some(st), Some(dt)) = (spt, dpt) {
                        copy_buf(&mut batch, &st[*spa], &dt[0])?;
                    }
                    *dpa = 0;
                }
                (
                    LayerCache::Qsa {
                        k_cache: sk,
                        v_cache: sv,
                        pending_k: spk,
                        block_keys: sbk,
                        max_ctx: smax,
                        offset: so,
                    },
                    LayerCache::Qsa {
                        k_cache: dk,
                        v_cache: dv,
                        pending_k: dpk,
                        block_keys: dbk,
                        max_ctx: dmax,
                        offset: doff,
                    },
                ) => {
                    copy_qsa_active(
                        &mut batch, sk, sv, spk, sbk, *so, *smax, dk, dv, dpk, dbk, *dmax,
                    )?;
                    *doff = *so;
                }
                (
                    LayerCache::QsaFrozenQ8 {
                        k_i8,
                        v_i8,
                        k_scales,
                        v_scales,
                        pending_k: spk,
                        block_keys: sbk,
                        orig_max_ctx,
                        offset: so,
                    },
                    LayerCache::Qsa {
                        k_cache: dk,
                        v_cache: dv,
                        pending_k: dpk,
                        block_keys: dbk,
                        max_ctx: dmax,
                        offset: doff,
                    },
                ) => {
                    if *so > 0 {
                        let copy_len = (*so).min(*dmax);
                        pipes.qsa_kv_dequantize_q8(
                            &mut batch,
                            k_i8.view(),
                            v_i8.view(),
                            k_scales.view(),
                            v_scales.view(),
                            dk.view(),
                            dv.view(),
                            QsaKvQ8Params {
                                hk,
                                len: copy_len,
                                src_max_ctx: *so,
                                dst_max_ctx: *dmax,
                                d: hd,
                                pad0: 0,
                            },
                        )?;
                        let cur_blocks = *so / r;
                        if cur_blocks > 0 {
                            let max_blocks = (*orig_max_ctx / r).min(*dmax / r);
                            let copy_blocks = cur_blocks.next_multiple_of(4).min(max_blocks);
                            pipes.copy_bf16_slice(
                                &mut batch,
                                sbk.view(),
                                dbk.view(),
                                0,
                                0,
                                copy_blocks * idx_d,
                            )?;
                        }
                    }
                    copy_buf(&mut batch, spk, dpk)?;
                    *doff = *so;
                }
                (
                    LayerCache::QsaPaged {
                        k_pool: sk,
                        v_pool: sv,
                        pending_k: spk,
                        block_keys: sbk,
                        page_table: spt,
                        offset: so,
                        ..
                    },
                    LayerCache::QsaPaged {
                        k_pool: dk,
                        v_pool: dv,
                        pending_k: dpk,
                        block_keys: dbk,
                        page_table_buf: dpt_buf,
                        page_table: dpt,
                        offset: doff,
                        ..
                    },
                ) => {
                    copy_buf(&mut batch, sk, dk)?;
                    copy_buf(&mut batch, sv, dv)?;
                    copy_buf(&mut batch, spk, dpk)?;
                    let cur_blocks = *so / r;
                    if cur_blocks > 0 {
                        let copy_blocks = cur_blocks
                            .next_multiple_of(4)
                            .min(spt.max_ctx() / r)
                            .min(dpt.max_ctx() / r);
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk.view(),
                            dbk.view(),
                            0,
                            0,
                            copy_blocks * idx_d,
                        )?;
                    }
                    *dpt = spt.clone();
                    dpt_buf.write_slice(dpt.logical_to_phys_slice())?;
                    *doff = *so;
                }
                (
                    LayerCache::QsaPagedQ4 {
                        kv_pool: skv,
                        pending_k: spk,
                        block_keys_i8: sbk_i8,
                        block_scales: sbk_sc,
                        page_table: spt,
                        offset: so,
                        ..
                    },
                    LayerCache::QsaPagedQ4 {
                        kv_pool: dkv,
                        pending_k: dpk,
                        block_keys_i8: dbk_i8,
                        block_scales: dbk_sc,
                        page_table_buf: dpt_buf,
                        page_table: dpt,
                        offset: doff,
                        ..
                    },
                ) => {
                    copy_buf(&mut batch, skv, dkv)?;
                    copy_buf(&mut batch, spk, dpk)?;
                    let cur_blocks = *so / r;
                    if cur_blocks > 0 {
                        let copy_blocks = cur_blocks
                            .next_multiple_of(4)
                            .min(spt.max_ctx() / r)
                            .min(dpt.max_ctx() / r);
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk_i8.view(),
                            dbk_i8.view(),
                            0,
                            0,
                            copy_blocks * (idx_d / 2),
                        )?;
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk_sc.view(),
                            dbk_sc.view(),
                            0,
                            0,
                            copy_blocks,
                        )?;
                    }
                    *dpt = spt.clone();
                    dpt_buf.write_slice(dpt.logical_to_phys_slice())?;
                    *doff = *so;
                }
                _ => {}
            }
        }

        match &self.mtp_layer {
            Some(LayerCache::Qsa {
                k_cache: sk,
                v_cache: sv,
                pending_k: spk,
                block_keys: sbk,
                max_ctx: smax,
                offset: so,
            }) => {
                let mtp_dst_max = (*so)
                    .saturating_add(256)
                    .next_power_of_two()
                    .clamp(512, (*smax).max(512))
                    .max(dst_max_ctx);
                let mut dm = Self::new_qsa_layer(ctx, cfg, mtp_dst_max)?;
                if let LayerCache::Qsa {
                    k_cache: dk,
                    v_cache: dv,
                    pending_k: dpk,
                    block_keys: dbk,
                    max_ctx: dmax,
                    offset: doff,
                } = &mut dm
                {
                    copy_qsa_active(
                        &mut batch, sk, sv, spk, sbk, *so, *smax, dk, dv, dpk, dbk, *dmax,
                    )?;
                    *doff = *so;
                }
                dst.mtp_layer = Some(dm);
            }
            Some(LayerCache::QsaFrozenQ8 {
                k_i8,
                v_i8,
                k_scales,
                v_scales,
                pending_k: spk,
                block_keys: sbk,
                orig_max_ctx,
                offset: so,
            }) => {
                let mtp_dst_max = (*so)
                    .saturating_add(256)
                    .next_power_of_two()
                    .clamp(512, (*orig_max_ctx).max(512))
                    .max(dst_max_ctx);
                let mut dm = Self::new_qsa_layer(ctx, cfg, mtp_dst_max)?;
                if let LayerCache::Qsa {
                    k_cache: dk,
                    v_cache: dv,
                    pending_k: dpk,
                    block_keys: dbk,
                    max_ctx: dmax,
                    offset: doff,
                } = &mut dm
                {
                    if *so > 0 {
                        let copy_len = (*so).min(*dmax);
                        pipes.qsa_kv_dequantize_q8(
                            &mut batch,
                            k_i8.view(),
                            v_i8.view(),
                            k_scales.view(),
                            v_scales.view(),
                            dk.view(),
                            dv.view(),
                            QsaKvQ8Params {
                                hk,
                                len: copy_len,
                                src_max_ctx: *so,
                                dst_max_ctx: *dmax,
                                d: hd,
                                pad0: 0,
                            },
                        )?;
                        let cur_blocks = *so / r;
                        if cur_blocks > 0 {
                            let max_blocks = (*orig_max_ctx / r).min(*dmax / r);
                            let copy_blocks = cur_blocks.next_multiple_of(4).min(max_blocks);
                            pipes.copy_bf16_slice(
                                &mut batch,
                                sbk.view(),
                                dbk.view(),
                                0,
                                0,
                                copy_blocks * idx_d,
                            )?;
                        }
                    }
                    copy_buf(&mut batch, spk, dpk)?;
                    *doff = *so;
                }
                dst.mtp_layer = Some(dm);
            }
            Some(LayerCache::QsaPaged {
                k_pool: sk,
                v_pool: sv,
                pending_k: spk,
                block_keys: sbk,
                page_table: spt,
                offset: so,
                ..
            }) => {
                let pcfg =
                    PagedKvConfig::new(spt.max_ctx(), spt.hot_pages(), QsaKvMode::PagedBf16)?;
                let mut dm = Self::new_qsa_paged_layer(ctx, cfg, &pcfg)?;
                if let LayerCache::QsaPaged {
                    k_pool: dk,
                    v_pool: dv,
                    pending_k: dpk,
                    block_keys: dbk,
                    page_table_buf: dpt_buf,
                    page_table: dpt,
                    offset: doff,
                    ..
                } = &mut dm
                {
                    copy_buf(&mut batch, sk, dk)?;
                    copy_buf(&mut batch, sv, dv)?;
                    copy_buf(&mut batch, spk, dpk)?;
                    let cur_blocks = *so / r;
                    if cur_blocks > 0 {
                        let copy_blocks = cur_blocks
                            .next_multiple_of(4)
                            .min(spt.max_ctx() / r)
                            .min(dpt.max_ctx() / r);
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk.view(),
                            dbk.view(),
                            0,
                            0,
                            copy_blocks * idx_d,
                        )?;
                    }
                    *dpt = spt.clone();
                    dpt_buf.write_slice(dpt.logical_to_phys_slice())?;
                    *doff = *so;
                }
                dst.mtp_layer = Some(dm);
            }
            Some(LayerCache::QsaPagedQ4 {
                kv_pool: skv,
                pending_k: spk,
                block_keys_i8: sbk_i8,
                block_scales: sbk_sc,
                page_table: spt,
                cold_store: scs,
                offset: so,
                ..
            }) => {
                let mode = if scs.is_some() {
                    QsaKvMode::PagedQ4Nvme
                } else {
                    QsaKvMode::PagedQ4
                };
                let pcfg = PagedKvConfig::new(spt.max_ctx(), spt.hot_pages(), mode)?;
                let cow_store = match scs {
                    Some(cs) => Some(cs.fork_cow()?),
                    None => None,
                };
                let mut dm = Self::new_qsa_paged_layer_with_store(ctx, cfg, &pcfg, cow_store)?;
                if let LayerCache::QsaPagedQ4 {
                    kv_pool: dkv,
                    pending_k: dpk,
                    block_keys_i8: dbk_i8,
                    block_scales: dbk_sc,
                    page_table_buf: dpt_buf,
                    page_table: dpt,
                    offset: doff,
                    ..
                } = &mut dm
                {
                    copy_buf(&mut batch, skv, dkv)?;
                    copy_buf(&mut batch, spk, dpk)?;
                    let cur_blocks = *so / r;
                    if cur_blocks > 0 {
                        let copy_blocks = cur_blocks
                            .next_multiple_of(4)
                            .min(spt.max_ctx() / r)
                            .min(dpt.max_ctx() / r);
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk_i8.view(),
                            dbk_i8.view(),
                            0,
                            0,
                            copy_blocks * (idx_d / 2),
                        )?;
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk_sc.view(),
                            dbk_sc.view(),
                            0,
                            0,
                            copy_blocks,
                        )?;
                    }
                    *dpt = spt.clone();
                    dpt_buf.write_slice(dpt.logical_to_phys_slice())?;
                    *doff = *so;
                }
                dst.mtp_layer = Some(dm);
            }
            _ => {}
        }

        if let Some(lh) = &self.last_h {
            let dh = ctx.alloc_buffer(lh.len_bytes(), Placement::DeviceUntracked)?;
            copy_buf(&mut batch, lh, &dh)?;
            dst.last_h = Some(dh);
        }
        dst.dflash2_tail = self.dflash2_tail.clone();

        batch.commit_and_wait()?;
        Ok(dst)
    }

    /// Returns `true` if any QSA layer inside this cache is stored in frozen symmetric-INT8
    /// `PrefixCache` form (`LayerCache::QsaFrozenQ8`, `clade:DES-477` V4-P3).
    #[must_use]
    pub fn is_qsa_frozen_q8(&self) -> bool {
        self.layers
            .iter()
            .chain(self.mtp_layer.iter())
            .any(|l| matches!(l, LayerCache::QsaFrozenQ8 { .. }))
    }

    /// Compresses dense BF16 QSA layers (`offset >= 64`) in-place into compact symmetric INT8
    /// `LayerCache::QsaFrozenQ8` snapshots (`[HK, offset, D]` INT8 + `[HK, offset]` FP32 scales),
    /// freeing the oversized BF16 buffers immediately and returning net bytes saved
    /// (`clade:DES-477` V4-P3).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or kernel dispatch errors.
    pub fn compress_qsa_to_q8(
        &mut self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        cfg: &TextConfig,
    ) -> Result<usize> {
        if !pipes.has_qsa_kv_q8() {
            return Ok(0);
        }
        let hk = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let has_compressible = self
            .layers
            .iter()
            .chain(self.mtp_layer.iter())
            .any(|l| matches!(l, LayerCache::Qsa { offset, .. } if *offset >= 64));
        if !has_compressible {
            return Ok(0);
        }

        let mut old_keepalive: Vec<B::Buffer> = Vec::new();
        let mut saved_bytes = 0_usize;
        let mut batch = ctx.begin_concurrent_batch(true)?;

        let mut compress_layer = |layer: &mut LayerCache<B>| -> Result<()> {
            let (orig_max_ctx, offset) = match layer {
                LayerCache::Qsa {
                    max_ctx, offset, ..
                } if *offset >= 64 => (*max_ctx, *offset),
                _ => return Ok(()),
            };
            let q8_bytes = (hk as usize) * (offset as usize) * (hd as usize);
            let sc_bytes = (hk as usize) * (offset as usize) * 4;
            let k_i8 = ctx.alloc_buffer(q8_bytes, Placement::DeviceUntracked)?;
            let v_i8 = ctx.alloc_buffer(q8_bytes, Placement::DeviceUntracked)?;
            let k_scales = ctx.alloc_buffer(sc_bytes, Placement::DeviceUntracked)?;
            let v_scales = ctx.alloc_buffer(sc_bytes, Placement::DeviceUntracked)?;

            let params = QsaKvQ8Params {
                hk,
                len: offset,
                src_max_ctx: orig_max_ctx,
                dst_max_ctx: offset,
                d: hd,
                pad0: 0,
            };
            if let LayerCache::Qsa {
                k_cache, v_cache, ..
            } = layer
            {
                pipes.qsa_kv_quantize_q8(
                    &mut batch,
                    k_cache.view(),
                    v_cache.view(),
                    k_i8.view(),
                    v_i8.view(),
                    k_scales.view(),
                    v_scales.view(),
                    params,
                )?;
            }

            let dummy_p = ctx.alloc_buffer(4, Placement::DeviceUntracked)?;
            let dummy_b = ctx.alloc_buffer(4, Placement::DeviceUntracked)?;
            let old = std::mem::replace(
                layer,
                LayerCache::QsaFrozenQ8 {
                    k_i8,
                    v_i8,
                    k_scales,
                    v_scales,
                    pending_k: dummy_p,
                    block_keys: dummy_b,
                    orig_max_ctx,
                    offset,
                },
            );
            if let (
                LayerCache::Qsa {
                    k_cache,
                    v_cache,
                    pending_k,
                    block_keys,
                    ..
                },
                LayerCache::QsaFrozenQ8 {
                    pending_k: dst_p,
                    block_keys: dst_b,
                    ..
                },
            ) = (old, layer)
            {
                let orig_kv = k_cache.len_bytes() + v_cache.len_bytes();
                let new_kv = q8_bytes * 2 + sc_bytes * 2;
                saved_bytes = saved_bytes.saturating_add(orig_kv.saturating_sub(new_kv));
                *dst_p = pending_k;
                *dst_b = block_keys;
                old_keepalive.push(k_cache);
                old_keepalive.push(v_cache);
            }
            Ok(())
        };

        for layer in &mut self.layers {
            compress_layer(layer)?;
        }
        if let Some(mtp) = self.mtp_layer.as_mut() {
            compress_layer(mtp)?;
        }
        batch.commit_and_wait()?;
        drop(old_keepalive);
        Ok(saved_bytes)
    }

    /// Approximate GPU memory footprint in bytes (for `/v1/state/*` & `PrefixCache` budgets).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut total = 0_usize;
        for l in &self.layers {
            match l {
                LayerCache::DeltaNet {
                    conv_state,
                    recurrent_state,
                    ple_conv_state,
                    ..
                } => {
                    total += conv_state[0].len_bytes() * 2 + recurrent_state.len_bytes();
                    if let Some(p) = ple_conv_state {
                        total += p[0].len_bytes() * 2;
                    }
                }
                LayerCache::Qsa {
                    k_cache,
                    v_cache,
                    block_keys,
                    ..
                } => {
                    total += k_cache.len_bytes() + v_cache.len_bytes() + block_keys.len_bytes();
                }
                LayerCache::QsaFrozenQ8 {
                    k_i8,
                    v_i8,
                    k_scales,
                    v_scales,
                    block_keys,
                    ..
                } => {
                    total += k_i8.len_bytes()
                        + v_i8.len_bytes()
                        + k_scales.len_bytes()
                        + v_scales.len_bytes()
                        + block_keys.len_bytes();
                }
                LayerCache::QsaPaged {
                    k_pool,
                    v_pool,
                    block_keys,
                    dst_slots_buf,
                    page_table_buf,
                    ..
                } => {
                    total += k_pool.len_bytes()
                        + v_pool.len_bytes()
                        + block_keys.len_bytes()
                        + dst_slots_buf.len_bytes()
                        + page_table_buf.len_bytes();
                }
                LayerCache::QsaPagedQ4 {
                    kv_pool,
                    block_keys_i8,
                    block_scales,
                    dst_slots_buf,
                    page_table_buf,
                    ..
                } => {
                    total += kv_pool.len_bytes()
                        + block_keys_i8.len_bytes()
                        + block_scales.len_bytes()
                        + dst_slots_buf.len_bytes()
                        + page_table_buf.len_bytes();
                }
            }
        }
        if let Some(ref b) = self.host_tok_idx_buf {
            total += b.len_bytes();
        }
        if let Some(ref b) = self.q4_accum_buf {
            total += b.len_bytes();
        }
        total
    }

    /// Returns `true` if this cache uses paged QSA storage (`QsaPaged` or `QsaPagedQ4`).
    #[must_use]
    pub fn is_paged(&self) -> bool {
        self.paged_kv_config().is_some()
    }

    /// Returns the effective paged KV configuration if this cache uses paged QSA layers.
    #[must_use]
    pub fn paged_kv_config(&self) -> Option<PagedKvConfig> {
        self.layers.iter().find_map(|l| match l {
            LayerCache::QsaPaged { page_table, .. } => PagedKvConfig::new(
                self.max_ctx.max(page_table.max_ctx()),
                page_table.hot_pages(),
                QsaKvMode::PagedBf16,
            )
            .ok(),
            LayerCache::QsaPagedQ4 {
                page_table,
                cold_store,
                ..
            } => PagedKvConfig::new(
                self.max_ctx.max(page_table.max_ctx()),
                page_table.hot_pages(),
                if cold_store.is_some() {
                    QsaKvMode::PagedQ4Nvme
                } else {
                    QsaKvMode::PagedQ4
                },
            )
            .ok(),
            _ => None,
        })
    }

    /// Allocates an MTP QSA layer matching this cache's QSA storage mode (contiguous BF16,
    /// paged BF16, paged Q4, or paged Q4 + NVMe).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU allocation errors.
    pub fn new_mtp_layer(&self, ctx: &B, cfg: &TextConfig) -> Result<LayerCache<B>> {
        if let Some(pcfg) = self.paged_kv_config() {
            if pcfg.mode == QsaKvMode::PagedQ4Nvme
                && let Some(sibling_cs) = self.layers.iter().find_map(|l| match l {
                    LayerCache::QsaPagedQ4 {
                        cold_store: Some(cs),
                        ..
                    } => Some(cs),
                    _ => None,
                })
            {
                let mtp_cs = sibling_cs.new_sibling()?;
                return Self::new_qsa_paged_layer_with_store(ctx, cfg, &pcfg, Some(mtp_cs));
            }
            Self::new_qsa_paged_layer(ctx, cfg, &pcfg)
        } else {
            Self::new_qsa_layer(ctx, cfg, self.max_ctx)
        }
    }

    /// Returns a safe prefill chunk size capped so a single chunk never touches more logical pages
    /// than fit simultaneously in the GPU hot pool.
    #[must_use]
    pub fn max_prefill_chunk(&self, default_chunk: usize) -> usize {
        match self.paged_kv_config() {
            Some(cfg) => {
                let max_toks = (cfg.hot_pages.saturating_sub(1).max(1) as usize)
                    .saturating_mul(crate::engine::paged_kv::PAGE_TOKENS as usize);
                default_chunk.min(max_toks).max(1)
            }
            None => default_chunk,
        }
    }
}
