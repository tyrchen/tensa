use std::sync::{Arc, Mutex, atomic::Ordering};

use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, DeviceView, GgufRepo, Placement, Qwen4Kernels,
    SafetensorsRepo, SpecTreeMetaW8,
};

use super::{
    DiskPleCore, DiskPlePool, DiskPleSource, HotPleRowCache, PLE_IO_WORKERS, PleShardSpan,
    ple_cache_mib_from_env,
};
use crate::engine::{
    config::NgramLayout,
    error::{EngineError, Result},
};

/// Zero-GPU-resident on-disk PLE n-gram table backed by a bounded lock-sharded in-RAM hot-row
/// cache (`TENSA_PLE_CACHE_MIB`) and persistent QD=16 `pread` I/O pool (`clade:DES-477` V4-P3).
pub(crate) struct DiskPleTable<B: Backend> {
    core: Arc<DiskPleCore>,
    pool: DiskPlePool,
    hot_cache: Option<HotPleRowCache>,
    staging_emb: Mutex<B::Buffer>,
}

impl<B: Backend> std::fmt::Debug for DiskPleTable<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("DiskPleTable");
        match &self.core.source {
            DiskPleSource::Safetensors {
                shards,
                bits,
                group_size,
                ..
            } => {
                s.field("format", &"safetensors")
                    .field("shards", &shards.len())
                    .field("bits", bits)
                    .field("group_size", group_size);
            }
            DiskPleSource::Gguf {
                ggml_type,
                row_bytes,
                total_rows,
                ..
            } => {
                s.field("format", &"gguf")
                    .field("ggml_type", ggml_type)
                    .field("row_bytes", row_bytes)
                    .field("total_rows", total_rows);
            }
        }
        s.field("num_heads", &self.core.num_heads)
            .field("head_dim", &self.core.head_dim)
            .field("io_workers", &self.pool.workers.len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> DiskPleTable<B> {
    /// Builds a disk-backed PLE table index purely from SafeTensors JSON headers (zero weight
    /// reads, zero large GPU allocations).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if any expected shard tensor is missing or has unexpected shape.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_repo(
        ctx: &B,
        repo: Arc<SafetensorsRepo>,
        prefixes: &[String],
        layout: &NgramLayout,
        head_dim: u32,
        bits: u32,
        group_size: u32,
        ngram_size: usize,
        heads_per_ngram: usize,
    ) -> Result<Self> {
        if !matches!(bits, 3 | 4 | 8) {
            return Err(EngineError::InvalidConfig(format!(
                "DiskPleTable supports 3/4/8-bit affine PLE tables, got bits={bits}"
            )));
        }
        if group_size == 0 || !head_dim.is_multiple_of(group_size) {
            return Err(EngineError::InvalidConfig(format!(
                "invalid PLE head_dim={head_dim} / group_size={group_size}"
            )));
        }
        let expected_w_row_bytes = (head_dim as usize)
            .checked_mul(bits as usize)
            .ok_or_else(|| EngineError::InvalidConfig("PLE w_row_bytes overflow".to_owned()))?
            / 8;
        let expected_sb_row_bytes = ((head_dim / group_size) as usize)
            .checked_mul(2)
            .ok_or_else(|| EngineError::InvalidConfig("PLE sb_row_bytes overflow".to_owned()))?;

        let mut shards = Vec::with_capacity(prefixes.len());
        let mut cur_row = 0_usize;
        for pfx in prefixes {
            let w_name = format!("{pfx}.weight");
            let s_name = format!("{pfx}.scales");
            let b_name = format!("{pfx}.biases");
            let wm = repo
                .meta(&w_name)
                .ok_or_else(|| EngineError::InvalidConfig(format!("missing {w_name}")))?;
            let sm = repo
                .meta(&s_name)
                .ok_or_else(|| EngineError::InvalidConfig(format!("missing {s_name}")))?;
            let bm = repo
                .meta(&b_name)
                .ok_or_else(|| EngineError::InvalidConfig(format!("missing {b_name}")))?;
            let rows = *wm
                .shape
                .first()
                .ok_or_else(|| EngineError::InvalidConfig(format!("empty shape on {w_name}")))?;
            if rows == 0
                || wm.len_bytes != rows.saturating_mul(expected_w_row_bytes)
                || sm.len_bytes != rows.saturating_mul(expected_sb_row_bytes)
                || bm.len_bytes != rows.saturating_mul(expected_sb_row_bytes)
            {
                return Err(EngineError::InvalidConfig(format!(
                    "PLE shard {pfx} byte-length mismatch (rows={rows}, w={}, s={}, b={})",
                    wm.len_bytes, sm.len_bytes, bm.len_bytes
                )));
            }
            let row_end = cur_row
                .checked_add(rows)
                .ok_or_else(|| EngineError::InvalidConfig("PLE total rows overflow".to_owned()))?;
            shards.push(PleShardSpan {
                row_start: cur_row,
                row_end,
                w_shard_idx: wm.shard_idx,
                w_base_offset: wm.file_offset as u64,
                w_row_bytes: expected_w_row_bytes,
                s_shard_idx: sm.shard_idx,
                s_base_offset: sm.file_offset as u64,
                s_row_bytes: expected_sb_row_bytes,
                b_shard_idx: bm.shard_idx,
                b_base_offset: bm.file_offset as u64,
                b_row_bytes: expected_sb_row_bytes,
            });
            cur_row = row_end;
        }

        let num_heads = u32::try_from(layout.ngram_heads).unwrap_or(16);
        let expected_total_rows: usize = layout
            .head_vocab_sizes
            .iter()
            .try_fold(0_usize, |acc, &sz| {
                let s = usize::try_from(sz).ok()?;
                acc.checked_add(s)
            })
            .ok_or_else(|| {
                EngineError::InvalidConfig("PLE head_vocab_sizes overflow".to_owned())
            })?;
        if cur_row < expected_total_rows {
            return Err(EngineError::InvalidConfig(format!(
                "PLE shards have {cur_row} rows, expected at least {expected_total_rows}"
            )));
        }

        // Initial 64 KiB host staging buffer covers S=16 decode/verify steps with zero reallocs.
        let init_bytes = (num_heads as usize)
            .saturating_mul(head_dim as usize)
            .saturating_mul(2)
            .saturating_mul(16)
            .max(4096);
        let staging_emb = ctx.alloc_zeroed_buffer(init_bytes, Placement::Host)?;

        let shard_count = shards.len();
        let core = Arc::new(DiskPleCore {
            source: DiskPleSource::Safetensors {
                repo,
                shards,
                bits,
                group_size,
            },
            multipliers: layout.multipliers.clone(),
            head_vocab_sizes: layout.head_vocab_sizes.clone(),
            head_offsets: layout.head_offsets.clone(),
            head_dim,
            num_heads,
            ngram_size: u32::try_from(ngram_size).unwrap_or(3),
            heads_per_ngram: u32::try_from(heads_per_ngram).unwrap_or(8),
        });
        let pool = DiskPlePool::new(Arc::clone(&core), PLE_IO_WORKERS);
        let cache_mib = ple_cache_mib_from_env();
        let hot_cache = HotPleRowCache::new(head_dim as usize, cache_mib);

        tracing::info!(
            shards = shard_count,
            total_rows = cur_row,
            num_heads,
            head_dim,
            bits,
            group_size,
            io_workers = pool.workers.len(),
            hot_cache_mib = cache_mib,
            hot_cache_rows = hot_cache.as_ref().map_or(0, HotPleRowCache::capacity_rows),
            bytes_per_token =
                (num_heads as usize) * (expected_w_row_bytes + 2 * expected_sb_row_bytes),
            "initialized hybrid hot-cache + on-disk PLE table (TENSA_PLE_DISK=1)"
        );

        Ok(Self {
            core,
            pool,
            hot_cache,
            staging_emb: Mutex::new(staging_emb),
        })
    }

    /// Builds a zero-GPU-resident on-disk PLE table directly from a GGUF tensor
    /// (`per_layer_token_embd.weight`, e.g. `IQ4_NL` at 72 B/row in Shard 2 of
    /// `Qwen4-35B-A3B-GGUF`).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if the tensor is missing, has invalid shape/type, or has fewer
    /// rows than required by `layout`.
    pub(crate) fn from_gguf_repo(
        ctx: &B,
        repo: Arc<GgufRepo>,
        tensor_name: &str,
        layout: &NgramLayout,
        head_dim: u32,
        ngram_size: usize,
        heads_per_ngram: usize,
    ) -> Result<Self> {
        let info = repo.meta(tensor_name).ok_or_else(|| {
            EngineError::InvalidConfig(format!("missing GGUF PLE tensor `{tensor_name}`"))
        })?;
        let shape = info.row_major_shape();
        if shape.len() != 2 {
            return Err(EngineError::InvalidConfig(format!(
                "GGUF PLE tensor `{tensor_name}` expected 2D shape, got {shape:?}"
            )));
        }
        let total_rows = shape[0];
        let cols = shape[1];
        if cols != head_dim as usize {
            return Err(EngineError::InvalidConfig(format!(
                "GGUF PLE tensor `{tensor_name}` cols={cols} != head_dim={head_dim}"
            )));
        }
        let expected_total_rows: usize = layout
            .head_vocab_sizes
            .iter()
            .try_fold(0_usize, |acc, &sz| {
                let s = usize::try_from(sz).ok()?;
                acc.checked_add(s)
            })
            .ok_or_else(|| {
                EngineError::InvalidConfig("PLE head_vocab_sizes overflow".to_owned())
            })?;
        if total_rows < expected_total_rows {
            return Err(EngineError::InvalidConfig(format!(
                "GGUF PLE `{tensor_name}` has {total_rows} rows, expected at least \
                 {expected_total_rows}"
            )));
        }
        let row_bytes_u64 = info
            .ggml_type
            .tensor_byte_len(u64::from(head_dim), u64::from(head_dim))?;
        let row_bytes = usize::try_from(row_bytes_u64).map_err(|_| {
            EngineError::InvalidConfig("GGUF PLE row_bytes exceeds usize".to_owned())
        })?;
        let expected_bytes = (total_rows as u64)
            .checked_mul(row_bytes_u64)
            .ok_or_else(|| EngineError::InvalidConfig("GGUF PLE byte_len overflow".to_owned()))?;
        if info.byte_len != expected_bytes {
            return Err(EngineError::InvalidConfig(format!(
                "GGUF PLE `{tensor_name}` byte_len {} != expected {expected_bytes}",
                info.byte_len
            )));
        }
        let shard_idx = info.shard_idx;
        let base_offset = info.file_offset;
        let ggml_type = info.ggml_type;

        let num_heads = u32::try_from(layout.ngram_heads).unwrap_or(16);
        let init_bytes = (num_heads as usize)
            .saturating_mul(head_dim as usize)
            .saturating_mul(2)
            .saturating_mul(16)
            .max(4096);
        let staging_emb = ctx.alloc_zeroed_buffer(init_bytes, Placement::Host)?;

        let core = Arc::new(DiskPleCore {
            source: DiskPleSource::Gguf {
                repo,
                shard_idx,
                base_offset,
                ggml_type,
                row_bytes,
                total_rows,
            },
            multipliers: layout.multipliers.clone(),
            head_vocab_sizes: layout.head_vocab_sizes.clone(),
            head_offsets: layout.head_offsets.clone(),
            head_dim,
            num_heads,
            ngram_size: u32::try_from(ngram_size).unwrap_or(3),
            heads_per_ngram: u32::try_from(heads_per_ngram).unwrap_or(8),
        });
        let pool = DiskPlePool::new(Arc::clone(&core), PLE_IO_WORKERS);
        let cache_mib = ple_cache_mib_from_env();
        let hot_cache = HotPleRowCache::new(head_dim as usize, cache_mib);

        tracing::info!(
            tensor = tensor_name,
            ggml_type = ggml_type.name(),
            total_rows,
            num_heads,
            head_dim,
            row_bytes,
            bytes_per_token = (num_heads as usize) * row_bytes,
            io_workers = pool.workers.len(),
            hot_cache_mib = cache_mib,
            hot_cache_rows = hot_cache.as_ref().map_or(0, HotPleRowCache::capacity_rows),
            "initialized hybrid hot-cache + on-disk GGUF PLE table (0 GiB GPU VRAM)"
        );

        Ok(Self {
            core,
            pool,
            hot_cache,
            staging_emb: Mutex::new(staging_emb),
        })
    }

    /// Returns cumulative `(hits, misses)` of the in-RAM hot n-gram row cache.
    #[cfg(all(test, target_os = "macos", not(feature = "cuda")))]
    pub(crate) fn cache_stats(&self) -> (u64, u64) {
        self.hot_cache
            .as_ref()
            .map_or((0, 0), HotPleRowCache::stats)
    }

    /// Executes `global_rows` lookup through the bounded in-RAM [`HotPleRowCache`] first, fanning
    /// out ONLY missed rows to the persistent QD=16 NVMe `pread` worker pool (`clade:DES-477`
    /// V4-P3).
    fn fetch_rows(
        &self,
        global_rows: &[usize],
        weight_scale: f32,
        out_emb_bf16: &mut [u16],
    ) -> Result<()> {
        let Some(cache) = self.hot_cache.as_ref() else {
            return self
                .pool
                .execute_rows(&self.core, global_rows, weight_scale, out_emb_bf16);
        };
        if (weight_scale - 1.0).abs() > 1e-6 {
            return self
                .pool
                .execute_rows(&self.core, global_rows, weight_scale, out_emb_bf16);
        }
        let head_dim = self.core.head_dim as usize;
        let mut miss_positions = Vec::new();
        let mut miss_rows = Vec::new();
        let mut hits = 0_u64;
        for (i, &row) in global_rows.iter().enumerate() {
            let dst = &mut out_emb_bf16[i * head_dim..(i + 1) * head_dim];
            if cache.get_into(row, dst) {
                hits += 1;
            } else {
                miss_positions.push(i);
                miss_rows.push(row);
            }
        }
        cache.hits.fetch_add(hits, Ordering::Relaxed);
        if miss_rows.is_empty() {
            return Ok(());
        }
        cache
            .misses
            .fetch_add(miss_rows.len() as u64, Ordering::Relaxed);

        let mut miss_out = vec![0_u16; miss_rows.len().saturating_mul(head_dim)];
        self.pool
            .execute_rows(&self.core, &miss_rows, 1.0, &mut miss_out)?;
        for (mi, (&pos, &row)) in miss_positions.iter().zip(&miss_rows).enumerate() {
            let src = &miss_out[mi * head_dim..(mi + 1) * head_dim];
            out_emb_bf16[pos * head_dim..(pos + 1) * head_dim].copy_from_slice(src);
            cache.insert(row, src);
        }
        Ok(())
    }

    /// Computes exact 64-bit n-gram hashes for `token_ids` given `prev_tail`, reads & dequantizes
    /// all `token_ids.len() * num_heads` rows in parallel (QD=16) into `out_emb_bf16`
    /// (`[S, num_heads * head_dim]` raw BF16 `u16` bits), and writes the rolling
    /// `new_tail[0..ngram_size - 1]`.
    pub(crate) fn lookup_bf16(
        &self,
        prev_tail: &[i32],
        token_ids: &[i32],
        eos_token_id: i64,
        weight_scale: f32,
        out_emb_bf16: &mut [u16],
        new_tail: &mut [i32],
    ) -> Result<()> {
        let s_len = token_ids.len();
        let prev_len = (self.core.ngram_size as usize).saturating_sub(1);
        let num_heads = self.core.num_heads as usize;
        let head_dim = self.core.head_dim as usize;
        let d_total = num_heads.saturating_mul(head_dim);
        if prev_tail.len() < prev_len || new_tail.len() < prev_len {
            return Err(EngineError::InvalidInput(format!(
                "PLE tail slice too short (need {prev_len})"
            )));
        }
        if out_emb_bf16.len() < s_len.saturating_mul(d_total) {
            return Err(EngineError::InvalidInput(format!(
                "PLE output slice too short (need {} u16s, got {})",
                s_len.saturating_mul(d_total),
                out_emb_bf16.len()
            )));
        }

        // Update rolling tail matching `ple_ngram_hash_lookup_native`.
        let s_isize = isize::try_from(s_len).unwrap_or(0);
        let prev_isize = isize::try_from(prev_len).unwrap_or(0);
        for (d, dst) in new_tail.iter_mut().enumerate().take(prev_len) {
            let src_idx = s_isize - prev_isize + isize::try_from(d).unwrap_or(0);
            *dst = if src_idx < 0 {
                prev_tail[(src_idx + prev_isize) as usize]
            } else {
                token_ids[src_idx as usize]
            };
        }

        // Compute all `s_len * num_heads` global row indices up front (< 1 µs) so the QD=16
        // worker pool fans out EVERY head read concurrently even on `S = 1` decode!
        let heads_per_ngram = self.core.heads_per_ngram as usize;
        let mut global_rows = Vec::with_capacity(s_len.saturating_mul(num_heads));
        for (s, &t0_i32) in token_ids.iter().enumerate() {
            let t0 = i64::from(t0_i32);
            for h in 0..num_heads {
                let target_order = 1 + (h / heads_per_ngram);
                let mut mixed = t0.wrapping_mul(self.core.multipliers[0]);
                let mut prev_tok = t0;
                for (order, &mult) in self
                    .core
                    .multipliers
                    .iter()
                    .enumerate()
                    .take(target_order + 1)
                    .skip(1)
                {
                    let src_idx =
                        isize::try_from(s).unwrap_or(0) - isize::try_from(order).unwrap_or(0);
                    let raw_older = if src_idx < 0 {
                        i64::from(prev_tail[(src_idx + prev_isize) as usize])
                    } else {
                        i64::from(token_ids[src_idx as usize])
                    };
                    let tok = if order >= 2 && prev_tok == eos_token_id {
                        eos_token_id
                    } else {
                        raw_older
                    };
                    prev_tok = tok;
                    mixed ^= tok.wrapping_mul(mult);
                }
                let sz = self.core.head_vocab_sizes[h];
                let r = mixed.rem_euclid(sz);
                let global_row = usize::try_from(self.core.head_offsets[h].saturating_add(r))
                    .map_err(|_| EngineError::InvalidInput("negative PLE global_row".to_owned()))?;
                global_rows.push(global_row);
            }
        }

        self.fetch_rows(
            &global_rows,
            weight_scale,
            &mut out_emb_bf16[..s_len * d_total],
        )
    }

    /// Reads `count` little-endian `i32` values from a host-accessible [`DeviceView`].
    fn read_view_i32s(view: B::View<'_>, count: usize) -> Result<Vec<i32>> {
        let bytes = view.as_host_bytes().ok_or_else(|| {
            EngineError::InvalidInput(
                "TENSA_PLE_DISK=1 requires host-accessible token_ids buffer".to_owned(),
            )
        })?;
        let need = count.saturating_mul(4);
        let slice = bytes.get(..need).ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "token_ids view shorter than {need} bytes (len={})",
                bytes.len()
            ))
        })?;
        let mut out = Vec::with_capacity(count);
        for &chunk in slice.as_chunks::<4>().0 {
            out.push(i32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    /// Reads `count` little-endian `i32` values from a `Placement::Host` [`DeviceBuffer`].
    fn read_buf_i32s(buf: &B::Buffer, count: usize) -> Result<Vec<i32>> {
        let bytes = buf.as_bytes()?;
        let need = count.saturating_mul(4);
        let slice = bytes.get(..need).ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "ple_ngram_tail buffer shorter than {need} bytes (len={})",
                bytes.len()
            ))
        })?;
        let mut out = Vec::with_capacity(count);
        for &chunk in slice.as_chunks::<4>().0 {
            out.push(i32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    /// Writes `vals` as little-endian `i32` bytes into a `Placement::Host` [`DeviceBuffer`].
    fn write_buf_i32s(buf: &mut B::Buffer, vals: &[i32]) -> Result<()> {
        let bytes = buf.as_mut_bytes()?;
        let bytes_len = bytes.len();
        let need = vals.len().saturating_mul(4);
        let dst = bytes.get_mut(..need).ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "ple_ngram_tail buffer shorter than {need} bytes (len={bytes_len})"
            ))
        })?;
        for (chunk, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(vals) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }

    /// Reads the rolling `ngram_size - 1` PLE n-gram tail from a host-visible cache buffer.
    pub(crate) fn read_tail_host(&self, ple_nt: &B::Buffer) -> Result<Vec<i32>> {
        let prev_len = (self.core.ngram_size as usize).saturating_sub(1);
        Self::read_buf_i32s(ple_nt, prev_len)
    }

    /// Prefetches and dequantizes on-disk PLE rows for an entire `token_ids` window on CPU,
    /// returning `(embeddings_bf16, new_tail)` so callers can overlap NVMe I/O with co-processor
    /// compute before uploading per-chunk slices via [`Self::encode_upload_prefetched_chunk`].
    pub(crate) fn prefetch_window_host(
        &self,
        prev_tail: &[i32],
        token_ids: &[i32],
        eos_token_id: i64,
    ) -> Result<(Vec<u16>, Vec<i32>)> {
        let prev_len = (self.core.ngram_size as usize).saturating_sub(1);
        let d_total = (self.core.num_heads as usize).saturating_mul(self.core.head_dim as usize);
        let total_elems = token_ids.len().saturating_mul(d_total);
        let mut emb_bf16 = vec![0_u16; total_elems];
        let mut new_tail = vec![0_i32; prev_len];
        self.lookup_bf16(
            prev_tail,
            token_ids,
            eos_token_id,
            1.0,
            &mut emb_bf16,
            &mut new_tail,
        )?;
        Ok((emb_bf16, new_tail))
    }

    /// Uploads a host-prefetched BF16 PLE chunk into `ple_emb_v` and writes the updated rolling
    /// n-gram tail into `ple_nt_nxt` without repeating disk reads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_upload_prefetched_chunk(
        &self,
        ctx: &B,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        ple_nt_nxt: &mut B::Buffer,
        chunk_bf16: &[u16],
        new_tail: &[i32],
        ple_emb_v: B::View<'_>,
    ) -> Result<()> {
        let total_elems = chunk_bf16.len();
        let total_bytes = total_elems.saturating_mul(2);
        let mut staging = self.staging_emb.lock().unwrap_or_else(|e| e.into_inner());
        if staging.len_bytes() < total_bytes {
            *staging = ctx.alloc_zeroed_buffer(total_bytes, Placement::Host)?;
        }
        let dst_bytes = &mut staging.as_mut_bytes()?[..total_bytes];
        for (chunk, &u) in dst_bytes.as_chunks_mut::<2>().0.iter_mut().zip(chunk_bf16) {
            chunk.copy_from_slice(&u.to_le_bytes());
        }
        Self::write_buf_i32s(ple_nt_nxt, new_tail)?;
        let count_elems = u32::try_from(total_elems).map_err(|_| {
            EngineError::InvalidInput("PLE staging elems exceed u32::MAX".to_owned())
        })?;
        pipes.copy_bf16_slice(
            batch,
            staging.slice(0, total_bytes)?,
            ple_emb_v,
            0,
            0,
            count_elems,
        )?;
        Ok(())
    }

    /// Executes solo on-disk PLE lookup for `encode_forward_impl`, flushing any prior GPU writes
    /// in `batch` ONLY when `flush_prior_gpu` is `true` (e.g. deferred `ple_rollback` or fused
    /// GPU `mtp_draft` prepended to this batch).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_lookup_solo(
        &self,
        ctx: &B,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        ple_nt_cur: &B::Buffer,
        ple_nt_nxt: &mut B::Buffer,
        token_ids: B::View<'_>,
        s: u32,
        eos_token_id: i64,
        ple_emb_v: B::View<'_>,
        flush_prior_gpu: bool,
    ) -> Result<()> {
        if flush_prior_gpu {
            let concurrent = pipes.tuning().concurrent_decode;
            std::mem::replace(batch, ctx.begin_concurrent_batch(concurrent)?).commit_and_wait()?;
        }

        let s_usize = s as usize;
        let prev_len = (self.core.ngram_size as usize).saturating_sub(1);
        let prev_tail = Self::read_buf_i32s(ple_nt_cur, prev_len)?;
        let ids = Self::read_view_i32s(token_ids, s_usize)?;
        let d_total = (self.core.num_heads as usize).saturating_mul(self.core.head_dim as usize);
        let total_elems = s_usize.saturating_mul(d_total);
        let total_bytes = total_elems.saturating_mul(2);

        let mut staging = self.staging_emb.lock().unwrap_or_else(|e| e.into_inner());
        if staging.len_bytes() < total_bytes {
            *staging = ctx.alloc_zeroed_buffer(total_bytes, Placement::Host)?;
        }
        let mut new_tail = vec![0_i32; prev_len];
        {
            let mut emb_u16 = vec![0_u16; total_elems];
            self.lookup_bf16(
                &prev_tail,
                &ids,
                eos_token_id,
                1.0,
                &mut emb_u16,
                &mut new_tail,
            )?;
            let dst_bytes = &mut staging.as_mut_bytes()?[..total_bytes];
            for (chunk, &u) in dst_bytes.as_chunks_mut::<2>().0.iter_mut().zip(&emb_u16) {
                chunk.copy_from_slice(&u.to_le_bytes());
            }
        }
        Self::write_buf_i32s(ple_nt_nxt, &new_tail)?;

        let count_elems = u32::try_from(total_elems).map_err(|_| {
            EngineError::InvalidInput("PLE staging elems exceed u32::MAX".to_owned())
        })?;
        pipes.copy_bf16_slice(
            batch,
            staging.slice(0, total_bytes)?,
            ple_emb_v,
            0,
            0,
            count_elems,
        )?;
        Ok(())
    }

    /// Tree-aware on-disk PLE lookup (`clade:DES-476` P3): computes n-gram hashes along each
    /// node's ancestor path in `tree.parent` and leaves `ple_nt_cur` untouched.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_lookup_solo_tree_w8(
        &self,
        ctx: &B,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        ple_nt_cur: &B::Buffer,
        token_ids: B::View<'_>,
        eos_token_id: i64,
        ple_emb_v: B::View<'_>,
        tree: SpecTreeMetaW8,
        flush_prior_gpu: bool,
    ) -> Result<()> {
        if flush_prior_gpu {
            let concurrent = pipes.tuning().concurrent_decode;
            std::mem::replace(batch, ctx.begin_concurrent_batch(concurrent)?).commit_and_wait()?;
        }

        let s_len = tree.width as usize;
        let prev_len = (self.core.ngram_size as usize).saturating_sub(1);
        let prev_tail = Self::read_buf_i32s(ple_nt_cur, prev_len)?;
        let ids = Self::read_view_i32s(token_ids, s_len)?;
        let num_heads = self.core.num_heads as usize;
        let head_dim = self.core.head_dim as usize;
        let d_total = num_heads.saturating_mul(head_dim);
        let total_elems = s_len.saturating_mul(d_total);
        let total_bytes = total_elems.saturating_mul(2);

        let heads_per_ngram = self.core.heads_per_ngram as usize;
        let mut global_rows = Vec::with_capacity(s_len.saturating_mul(num_heads));
        for (s, &t0_i32) in ids.iter().enumerate() {
            let t0 = i64::from(t0_i32);
            for h in 0..num_heads {
                let target_order = 1 + (h / heads_per_ngram);
                let mut mixed = t0.wrapping_mul(self.core.multipliers[0]);
                let mut prev_tok = t0;
                let mut cur = s as i32;
                let mut underflow = 0_usize;
                for (order, &mult) in self
                    .core
                    .multipliers
                    .iter()
                    .enumerate()
                    .take(target_order + 1)
                    .skip(1)
                {
                    if cur >= 0 {
                        cur = tree.parent[cur as usize];
                        if cur < 0 {
                            underflow = 1;
                        }
                    } else {
                        underflow += 1;
                    }
                    let raw_older = if cur >= 0 {
                        i64::from(ids[cur as usize])
                    } else {
                        i64::from(prev_tail[prev_len.saturating_sub(underflow)])
                    };
                    let tok = if order >= 2 && prev_tok == eos_token_id {
                        eos_token_id
                    } else {
                        raw_older
                    };
                    prev_tok = tok;
                    mixed ^= tok.wrapping_mul(mult);
                }
                let sz = self.core.head_vocab_sizes[h];
                let r = mixed.rem_euclid(sz);
                let global_row = usize::try_from(self.core.head_offsets[h].saturating_add(r))
                    .map_err(|_| EngineError::InvalidInput("negative PLE global_row".to_owned()))?;
                global_rows.push(global_row);
            }
        }

        let mut staging = self.staging_emb.lock().unwrap_or_else(|e| e.into_inner());
        if staging.len_bytes() < total_bytes {
            *staging = ctx.alloc_zeroed_buffer(total_bytes, Placement::Host)?;
        }
        {
            let mut emb_u16 = vec![0_u16; total_elems];
            self.fetch_rows(&global_rows, 1.0, &mut emb_u16)?;
            let dst_bytes = &mut staging.as_mut_bytes()?[..total_bytes];
            for (chunk, &u) in dst_bytes.as_chunks_mut::<2>().0.iter_mut().zip(&emb_u16) {
                chunk.copy_from_slice(&u.to_le_bytes());
            }
        }

        let count_elems = u32::try_from(total_elems).map_err(|_| {
            EngineError::InvalidInput("PLE staging elems exceed u32::MAX".to_owned())
        })?;
        pipes.copy_bf16_slice(
            batch,
            staging.slice(0, total_bytes)?,
            ple_emb_v,
            0,
            0,
            count_elems,
        )?;
        Ok(())
    }

    /// Executes multi-sequence on-disk PLE lookup (covering `prefill_packed`,
    /// `encode_batched_decode_step`, and `step_batched_mtp` across `1..=4` verify segments!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_lookup_segments(
        &self,
        ctx: &B,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        total_tokens: usize,
        eos_token_id: i64,
        ple_emb_v: B::View<'_>,
        flush_prior_gpu: bool,
        mut fill_segments: impl FnMut(&Self, &mut [u16], i64) -> Result<()>,
    ) -> Result<()> {
        if flush_prior_gpu {
            let concurrent = pipes.tuning().concurrent_decode;
            std::mem::replace(batch, ctx.begin_concurrent_batch(concurrent)?).commit_and_wait()?;
        }
        let d_total = (self.core.num_heads as usize).saturating_mul(self.core.head_dim as usize);
        let total_elems = total_tokens.saturating_mul(d_total);
        let total_bytes = total_elems.saturating_mul(2);

        let mut staging = self.staging_emb.lock().unwrap_or_else(|e| e.into_inner());
        if staging.len_bytes() < total_bytes {
            *staging = ctx.alloc_zeroed_buffer(total_bytes, Placement::Host)?;
        }
        let mut emb_u16 = vec![0_u16; total_elems];
        fill_segments(self, &mut emb_u16, eos_token_id)?;
        let dst_bytes = &mut staging.as_mut_bytes()?[..total_bytes];
        for (chunk, &u) in dst_bytes.as_chunks_mut::<2>().0.iter_mut().zip(&emb_u16) {
            chunk.copy_from_slice(&u.to_le_bytes());
        }
        let count_elems = u32::try_from(total_elems).map_err(|_| {
            EngineError::InvalidInput("PLE staging elems exceed u32::MAX".to_owned())
        })?;
        pipes.copy_bf16_slice(
            batch,
            staging.slice(0, total_bytes)?,
            ple_emb_v,
            0,
            0,
            count_elems,
        )?;
        Ok(())
    }

    /// Helper used by batched callers inside [`Self::encode_lookup_segments`] to process one
    /// sequence slice and update its `ple_nt_nxt`.
    pub(crate) fn lookup_one_slot_into(
        &self,
        ple_nt_cur: &B::Buffer,
        ple_nt_nxt: &mut B::Buffer,
        token_ids: B::View<'_>,
        s: usize,
        eos_token_id: i64,
        out_emb_slot: &mut [u16],
    ) -> Result<()> {
        let prev_len = (self.core.ngram_size as usize).saturating_sub(1);
        let prev_tail = Self::read_buf_i32s(ple_nt_cur, prev_len)?;
        let ids = Self::read_view_i32s(token_ids, s)?;
        let mut new_tail = vec![0_i32; prev_len];
        self.lookup_bf16(
            &prev_tail,
            &ids,
            eos_token_id,
            1.0,
            out_emb_slot,
            &mut new_tail,
        )?;
        Self::write_buf_i32s(ple_nt_nxt, &new_tail)?;
        Ok(())
    }
}
