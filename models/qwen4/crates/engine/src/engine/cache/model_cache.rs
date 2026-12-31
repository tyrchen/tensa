use tensa_qwen4_backend::{Backend, DeviceBuffer, DeviceKind, Placement};

use super::{DFlash2TailContext, GdnStateDtype, LayerCache, MAX_PAGED_WRITE_SLOTS};
use crate::engine::{
    config::TextConfig,
    error::{EngineError, Result},
    nvme_store::{NvmeColdStore, default_spill_dir},
    paged_kv::{PageTable, PagedKvConfig, QsaKvMode, q4_page_bytes},
};

/// Complete 40-layer GPU inference state (+ optional 1-layer MTP QSA cache) for one
/// generation session.
#[derive(Debug)]
pub struct ModelCache<B: Backend> {
    /// One GPU state slot per decoder layer (`len == 40`).
    pub layers: Vec<LayerCache<B>>,
    /// Optional 1-layer QSA cache for the embedded Lightning MTP draft head.
    pub mtp_layer: Option<LayerCache<B>>,
    /// Saved 4-stream hidden state of the last committed token `[1, HC*D]` (BF16) for MTP
    /// continuation.
    pub last_h: Option<B::Buffer>,
    /// Optional rolling tail of captured target features for DFlash2 prefix-cache resumption.
    pub dflash2_tail: Option<DFlash2TailContext>,
    /// Total tokens processed so far.
    pub processed_tokens: u32,
    /// Interleaved MRoPE position delta (`max_pos + 1 - seq_len`, `0` for text-only sessions,
    /// typically negative after images, `clade:DES-508`). Subsequent 1D decode token at KV slot
    /// `kv_pos` uses logical RoPE position `kv_pos as i32 + rope_delta`.
    pub rope_delta: i32,
    /// Exact 3D `(T, H, W)` MRoPE coordinates of the 0th token currently buffered in each QSA
    /// layer's `pending_k` partial block (used when `processed_tokens % r != 0` across multimodal
    /// chunk boundaries, `clade:DES-508`).
    pub pending_pos_0: [i32; 3],
    /// Block index (`processed_tokens / r`) whose 0th token carries [`Self::pending_pos_0`], so
    /// post-image decode preserves the exact 3D anchor even across MTP verify rollbacks.
    pub pending_pos_0_block: Option<u32>,
    /// Trailing partial block 3D `(T, H, W)` coordinates for `mtp_layer` (`clade:DES-508`).
    pub mtp_pending_pos_0: [i32; 3],
    /// Block index owning [`Self::mtp_pending_pos_0`] in `mtp_layer`.
    pub mtp_pending_pos_0_block: Option<u32>,
    /// Maximum context capacity allocated.
    pub max_ctx: u32,
    /// Storage precision of every GDN layer's `recurrent_state`.
    pub gdn_state_dtype: GdnStateDtype,
    /// When `true`, GDN `recurrent_state` and `conv_state` hold stale/uninitialized bytes from a
    /// lazy allocation or recycle and MUST either be consumed with `zero_init = 1` in
    /// `gdn_varlen_prefill_batched` or cleared via [`Self::flush_dirty_gdn`] before reading
    /// (`clade:RFC-132`).
    pub gdn_state_dirty: bool,
    /// Shared host-visible `tok_indices` staging buffer for NVMe cold-page fault readback/upload
    /// (`Some` only when `PagedQ4Nvme` is active, lazily grown as needed).
    pub host_tok_idx_buf: Option<B::Buffer>,
    /// Shared FP32 multi-pass online-softmax accumulator `[S, HQ, 258]` (lazily allocated only
    /// when a query's selected pages exceed `hot_pages`).
    pub q4_accum_buf: Option<B::Buffer>,
}

impl<B: Backend> ModelCache<B> {
    #[cfg(test)]
    pub(crate) fn empty_for_tests() -> Self {
        Self {
            layers: Vec::new(),
            mtp_layer: None,
            last_h: None,
            dflash2_tail: None,
            processed_tokens: 0,
            rope_delta: 0,
            pending_pos_0: [0, 0, 0],
            pending_pos_0_block: None,
            mtp_pending_pos_0: [0, 0, 0],
            mtp_pending_pos_0_block: None,
            max_ctx: 4096,
            gdn_state_dtype: GdnStateDtype::Fp32,
            gdn_state_dirty: false,
            host_tok_idx_buf: None,
            q4_accum_buf: None,
        }
    }

    /// Allocates a single QSA layer cache slot packed into one aligned GPU allocation (shared by
    /// main QSA layers and the 1-layer MTP head).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_qsa_layer(ctx: &B, cfg: &TextConfig, max_ctx: u32) -> Result<LayerCache<B>> {
        let overflow =
            || EngineError::InvalidConfig("QSA layer cache buffer size overflow".to_owned());
        let align256 = |n: usize| n.checked_add(255).map(|v| v & !255).ok_or_else(overflow);
        let kv_bytes = (cfg.num_key_value_heads as usize)
            .checked_mul(max_ctx as usize)
            .and_then(|v| v.checked_mul(cfg.head_dim as usize))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim as usize;
        let max_blocks = ((max_ctx / r) as usize)
            .checked_add(2)
            .ok_or_else(overflow)?;
        let pending_bytes = (r as usize)
            .checked_mul(idx_d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let block_keys_bytes = max_blocks
            .checked_mul(idx_d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let off_k = 0_usize;
        let off_v = align256(kv_bytes)?;
        let off_pk = off_v
            .checked_add(align256(kv_bytes)?)
            .ok_or_else(overflow)?;
        let off_bk = off_pk
            .checked_add(align256(pending_bytes)?)
            .ok_or_else(overflow)?;
        let total = off_bk
            .checked_add(align256(block_keys_bytes)?)
            .ok_or_else(overflow)?;
        let arena = ctx.alloc_buffer(total, Placement::DeviceUntracked)?;
        Ok(LayerCache::Qsa {
            k_cache: arena.slice_owned(off_k, kv_bytes)?,
            v_cache: arena.slice_owned(off_v, kv_bytes)?,
            pending_k: arena.slice_owned(off_pk, pending_bytes)?,
            block_keys: arena.slice_owned(off_bk, block_keys_bytes)?,
            max_ctx,
            offset: 0,
        })
    }

    /// Allocates a single paged QSA layer cache slot (`PagedBf16`, `PagedQ4`, or `PagedQ4Nvme`,
    /// `clade:DES-458`, Phases 1–3).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU allocation errors.
    pub fn new_qsa_paged_layer(
        ctx: &B,
        cfg: &TextConfig,
        paged_cfg: &PagedKvConfig,
    ) -> Result<LayerCache<B>> {
        let cold_store = if paged_cfg.mode == QsaKvMode::PagedQ4Nvme {
            let page_bytes =
                q4_page_bytes(cfg.num_key_value_heads, cfg.head_dim).ok_or_else(|| {
                    EngineError::InvalidConfig("PagedQ4Nvme page_bytes overflow".to_owned())
                })?;
            let dir = paged_cfg
                .spill_dir
                .clone()
                .unwrap_or_else(default_spill_dir);
            Some(NvmeColdStore::create_single(
                &dir,
                page_bytes,
                paged_cfg.num_logical_pages(),
                paged_cfg.max_spill_bytes,
            )?)
        } else {
            None
        };
        Self::new_qsa_paged_layer_with_store(ctx, cfg, paged_cfg, cold_store)
    }

    /// Allocates a single paged QSA layer cache slot with an optional pre-created session
    /// [`NvmeColdStore`].
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU allocation errors.
    pub fn new_qsa_paged_layer_with_store(
        ctx: &B,
        cfg: &TextConfig,
        paged_cfg: &PagedKvConfig,
        cold_store: Option<NvmeColdStore>,
    ) -> Result<LayerCache<B>> {
        let overflow =
            || EngineError::InvalidConfig("Paged QSA layer cache buffer size overflow".to_owned());
        let align256 = |n: usize| n.checked_add(255).map(|v| v & !255).ok_or_else(overflow);
        let page_table = PageTable::new(paged_cfg.max_ctx, paged_cfg.hot_pages)?;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim as usize;
        let max_blocks = ((paged_cfg.max_ctx / r) as usize)
            .checked_add(2)
            .ok_or_else(overflow)?;
        let pending_bytes = (r as usize)
            .checked_mul(idx_d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let dst_slots_buf = ctx.alloc_zeroed_buffer(
            MAX_PAGED_WRITE_SLOTS.checked_mul(4).ok_or_else(overflow)?,
            Placement::Host,
        )?;
        let pt_bytes = (page_table.num_logical_pages() as usize)
            .max(1)
            .checked_mul(4)
            .ok_or_else(overflow)?;
        let mut page_table_buf = ctx.alloc_buffer(pt_bytes, Placement::Host)?;
        page_table_buf.write_slice(page_table.logical_to_phys_slice())?;

        match paged_cfg.mode {
            QsaKvMode::PagedQ4 | QsaKvMode::PagedQ4Nvme => {
                if cfg.head_dim != 256 {
                    return Err(EngineError::InvalidConfig(format!(
                        "PagedQ4 QSA requires head_dim=256, got {}",
                        cfg.head_dim
                    )));
                }
                let page_bytes =
                    q4_page_bytes(cfg.num_key_value_heads, cfg.head_dim).ok_or_else(overflow)?;
                let pool_bytes = (paged_cfg.hot_pages as usize)
                    .checked_mul(page_bytes)
                    .ok_or_else(overflow)?;
                let bk_i8_bytes = max_blocks.checked_mul(idx_d).ok_or_else(overflow)?;
                let bk_scale_bytes = max_blocks.checked_mul(2).ok_or_else(overflow)?;

                let off_pk = 0_usize;
                let off_bk_i8 = align256(pending_bytes)?;
                let off_bk_sc = off_bk_i8
                    .checked_add(align256(bk_i8_bytes)?)
                    .ok_or_else(overflow)?;
                let idx_total = off_bk_sc
                    .checked_add(align256(bk_scale_bytes)?)
                    .ok_or_else(overflow)?;

                // Backend-optimal hot-pool placement:
                // - Apple Metal (unified memory): `Placement::Host`
                //   (`MTLResourceStorageModeShared`) enables zero-copy direct `pread`/`pwrite`
                //   between NVMe and GPU memory.
                // - NVIDIA CUDA (discrete VRAM): `Placement::DeviceUntracked` keeps hot pages in
                //   full-bandwidth HBM with zero UVM page faults, using 40 KiB async PCIe DMA
                //   (`cuMemcpyDtoH` / `cuMemcpyHtoDAsync`) only on cold-page evictions/faults.
                let pool_placement = if cold_store.is_some() && ctx.caps().kind == DeviceKind::Metal
                {
                    Placement::Host
                } else {
                    Placement::DeviceUntracked
                };
                let kv_pool = ctx.alloc_buffer(pool_bytes, pool_placement)?;
                let idx_arena = ctx.alloc_buffer(idx_total, Placement::DeviceUntracked)?;
                Ok(LayerCache::QsaPagedQ4 {
                    kv_pool,
                    page_bytes,
                    pending_k: idx_arena.slice_owned(off_pk, pending_bytes)?,
                    block_keys_i8: idx_arena.slice_owned(off_bk_i8, bk_i8_bytes)?,
                    block_scales: idx_arena.slice_owned(off_bk_sc, bk_scale_bytes)?,
                    dst_slots_buf,
                    page_table_buf,
                    page_table,
                    cold_store,
                    offset: 0,
                })
            }
            QsaKvMode::PagedBf16 | QsaKvMode::ContiguousBf16 => {
                let hot_tokens = page_table.hot_tokens() as usize;
                let kv_bytes = (cfg.num_key_value_heads as usize)
                    .checked_mul(hot_tokens)
                    .and_then(|v| v.checked_mul(cfg.head_dim as usize))
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(overflow)?;
                let block_keys_bytes = max_blocks
                    .checked_mul(idx_d)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(overflow)?;
                let off_k = 0_usize;
                let off_v = align256(kv_bytes)?;
                let off_pk = off_v
                    .checked_add(align256(kv_bytes)?)
                    .ok_or_else(overflow)?;
                let off_bk = off_pk
                    .checked_add(align256(pending_bytes)?)
                    .ok_or_else(overflow)?;
                let total = off_bk
                    .checked_add(align256(block_keys_bytes)?)
                    .ok_or_else(overflow)?;
                let arena = ctx.alloc_buffer(total, Placement::DeviceUntracked)?;
                Ok(LayerCache::QsaPaged {
                    k_pool: arena.slice_owned(off_k, kv_bytes)?,
                    v_pool: arena.slice_owned(off_v, kv_bytes)?,
                    pending_k: arena.slice_owned(off_pk, pending_bytes)?,
                    block_keys: arena.slice_owned(off_bk, block_keys_bytes)?,
                    dst_slots_buf,
                    page_table_buf,
                    page_table,
                    offset: 0,
                })
            }
        }
    }

    /// Allocates a fresh zero-initialized 40-layer GPU cache with paged QSA layers (`PagedBf16`,
    /// `PagedQ4`, or `PagedQ4Nvme`).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU buffer allocation errors.
    pub fn new_paged(
        ctx: &B,
        cfg: &TextConfig,
        paged_cfg: &PagedKvConfig,
        eos_token_id: i32,
        gdn_state_dtype: GdnStateDtype,
    ) -> Result<Self> {
        if paged_cfg.mode == QsaKvMode::ContiguousBf16 {
            return Self::new_with_gdn_dtype(
                ctx,
                cfg,
                paged_cfg.max_ctx,
                eos_token_id,
                gdn_state_dtype,
            );
        }
        Self::new_inner(
            ctx,
            cfg,
            paged_cfg.max_ctx,
            eos_token_id,
            gdn_state_dtype,
            false,
            Some(paged_cfg),
            None,
        )
    }

    /// Allocates a `PagedQ4Nvme` [`ModelCache`] attaching pre-opened per-layer [`NvmeColdStore`]
    /// handles (e.g., mounted read-only snapshot base + lazy CoW overlay).
    ///
    /// # Errors
    ///
    /// Propagates GPU buffer allocation or store-count mismatch errors.
    pub fn new_paged_with_stores(
        ctx: &B,
        cfg: &TextConfig,
        paged_cfg: &PagedKvConfig,
        eos_token_id: i32,
        gdn_state_dtype: GdnStateDtype,
        stores: Vec<NvmeColdStore>,
    ) -> Result<Self> {
        Self::new_inner(
            ctx,
            cfg,
            paged_cfg.max_ctx,
            eos_token_id,
            gdn_state_dtype,
            false,
            Some(paged_cfg),
            Some(stores),
        )
    }

    /// Allocates a fresh zero-initialized 40-layer GPU cache sized for up to `max_ctx` tokens
    /// using default FP32 GDN recurrent state storage.
    ///
    /// # Errors
    ///
    /// Propagates GPU buffer allocation errors.
    pub fn new(ctx: &B, cfg: &TextConfig, max_ctx: u32, eos_token_id: i32) -> Result<Self> {
        Self::new_with_gdn_dtype(ctx, cfg, max_ctx, eos_token_id, GdnStateDtype::Fp32)
    }

    /// Allocates a fresh zero-initialized 40-layer GPU cache with an explicit [`GdnStateDtype`].
    ///
    /// # Errors
    ///
    /// Propagates GPU buffer allocation errors.
    pub fn new_with_gdn_dtype(
        ctx: &B,
        cfg: &TextConfig,
        max_ctx: u32,
        eos_token_id: i32,
        gdn_state_dtype: GdnStateDtype,
    ) -> Result<Self> {
        Self::new_inner(
            ctx,
            cfg,
            max_ctx,
            eos_token_id,
            gdn_state_dtype,
            false,
            None,
            None,
        )
    }

    /// Allocates a 40-layer GPU cache for batched prefill; when `lazy_gdn_zero` is `true`, GDN
    /// `conv_state` and `recurrent_state` buffers are allocated without zeroing (`gdn_state_dirty
    /// = true`), letting `gdn_varlen_prefill_batched(zero_init=1)` initialize them in registers
    /// with zero `cuMemsetD8Async` overhead (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU buffer allocation errors.
    pub fn new_for_batched_prefill(
        ctx: &B,
        cfg: &TextConfig,
        max_ctx: u32,
        eos_token_id: i32,
        gdn_state_dtype: GdnStateDtype,
        lazy_gdn_zero: bool,
    ) -> Result<Self> {
        Self::new_inner(
            ctx,
            cfg,
            max_ctx,
            eos_token_id,
            gdn_state_dtype,
            lazy_gdn_zero,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        ctx: &B,
        cfg: &TextConfig,
        max_ctx: u32,
        eos_token_id: i32,
        gdn_state_dtype: GdnStateDtype,
        lazy_gdn_zero: bool,
        paged_cfg: Option<&PagedKvConfig>,
        preopened_stores: Option<Vec<NvmeColdStore>>,
    ) -> Result<Self> {
        let overflow = || EngineError::InvalidConfig("ModelCache buffer size overflow".to_owned());
        let conv_dim = (cfg.linear_num_key_heads as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(cfg.linear_num_value_heads as usize))
            .and_then(|v| v.checked_mul(cfg.linear_key_head_dim as usize))
            .ok_or_else(overflow)?;
        let conv_keep = cfg.linear_conv_kernel_dim.saturating_sub(1) as usize;
        let conv_bytes = conv_keep
            .checked_mul(conv_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let rec_bytes = gdn_state_dtype
            .state_bytes(
                cfg.linear_num_value_heads as usize,
                cfg.linear_value_head_dim as usize,
                cfg.linear_key_head_dim as usize,
            )
            .ok_or_else(overflow)?;
        let hc_d = (cfg.hc_count as usize)
            .checked_mul(cfg.hidden_size as usize)
            .ok_or_else(overflow)?;
        let ple_keep = (cfg.ple_conv_kernel_size.saturating_sub(1) as usize)
            .checked_mul(cfg.ngram_size)
            .ok_or_else(overflow)?;
        let ple_conv_bytes = ple_keep
            .checked_mul(hc_d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let ngram_keep = cfg.ngram_size.saturating_sub(1);

        let qsa_count = (0..cfg.num_hidden_layers)
            .filter(|&i| cfg.is_full_attention(i))
            .count();
        let mut session_cold_stores: Vec<NvmeColdStore> = if let Some(stores) = preopened_stores {
            if stores.len() != qsa_count {
                return Err(EngineError::InvalidInput(format!(
                    "expected {qsa_count} QSA cold stores, got {}",
                    stores.len()
                )));
            }
            stores
        } else {
            match paged_cfg {
                Some(pcfg) if pcfg.mode == QsaKvMode::PagedQ4Nvme => {
                    let page_bytes = q4_page_bytes(cfg.num_key_value_heads, cfg.head_dim)
                        .ok_or_else(overflow)?;
                    let dir = pcfg.spill_dir.clone().unwrap_or_else(default_spill_dir);
                    NvmeColdStore::create_session_stores(
                        &dir,
                        page_bytes,
                        pcfg.num_logical_pages(),
                        qsa_count,
                        pcfg.max_spill_bytes,
                    )?
                }
                _ => Vec::new(),
            }
        };
        let mut cold_iter = session_cold_stores.drain(..);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention(i) {
                if let Some(pcfg) = paged_cfg {
                    layers.push(Self::new_qsa_paged_layer_with_store(
                        ctx,
                        cfg,
                        pcfg,
                        cold_iter.next(),
                    )?);
                } else {
                    layers.push(Self::new_qsa_layer(ctx, cfg, max_ctx)?);
                }
            } else {
                let (ple_conv_state, ple_ngram_tail) = if cfg.ple_index_for_layer(i).is_some() {
                    let eos_u32 = u32::from_ne_bytes(eos_token_id.to_ne_bytes());
                    (
                        Some([
                            ctx.alloc_zeroed_buffer(ple_conv_bytes, Placement::DeviceUntracked)?,
                            ctx.alloc_zeroed_buffer(ple_conv_bytes, Placement::DeviceUntracked)?,
                        ]),
                        Some([
                            ctx.alloc_filled_u32_buffer(ngram_keep, eos_u32, Placement::Host)?,
                            ctx.alloc_filled_u32_buffer(ngram_keep, eos_u32, Placement::Host)?,
                        ]),
                    )
                } else {
                    (None, None)
                };
                let alloc_gdn = |bytes: usize| -> Result<B::Buffer> {
                    if lazy_gdn_zero {
                        ctx.alloc_buffer(bytes, Placement::DeviceUntracked)
                    } else {
                        ctx.alloc_zeroed_buffer(bytes, Placement::DeviceUntracked)
                    }
                    .map_err(Into::into)
                };
                layers.push(LayerCache::DeltaNet {
                    conv_state: [alloc_gdn(conv_bytes)?, alloc_gdn(conv_bytes)?],
                    conv_active: 0,
                    recurrent_state: alloc_gdn(rec_bytes)?,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active: 0,
                });
            }
        }

        Ok(Self {
            layers,
            mtp_layer: None,
            last_h: None,
            dflash2_tail: None,
            processed_tokens: 0,
            rope_delta: 0,
            pending_pos_0: [0, 0, 0],
            pending_pos_0_block: None,
            mtp_pending_pos_0: [0, 0, 0],
            mtp_pending_pos_0_block: None,
            max_ctx,
            gdn_state_dtype,
            gdn_state_dirty: lazy_gdn_zero,
            host_tok_idx_buf: None,
            q4_accum_buf: None,
        })
    }
}
