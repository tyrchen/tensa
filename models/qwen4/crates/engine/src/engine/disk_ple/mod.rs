//! Zero-GPU-resident on-disk `pread` PLE (Per-Layer Embedding) lookup table (`clade:DES-474`
//! Phase 6A).
//!
//! When enabled via [`crate::engine::ModelLoadOptions::ple_disk`] or `TENSA_PLE_DISK=1`, the 12.23
//! GiB Layer-1 PLE n-gram embedding table (`table_w`, `table_s`, `table_b`) is NOT loaded into GPU
//! memory at all. Instead:
//! - Cold load skips ~12.23 GiB of disk reads and GPU allocations (saving ~5 s load time and 12.2
//!   GiB of wired unified memory).
//! - Each forward pass computes the exact 64-bit XOR-multiply-mod n-gram hashes on CPU, matching
//!   `ple_ngram_hash_lookup_native` bit-for-bit, and reads ONLY the `16` active rows per token (`16
//!   × 80 B = 1.25 KiB/token` at 4-bit g32!) directly from the SafeTensors shards via
//!   `FileExt::read_exact_at` (`pread`).
//! - A persistent 16-worker NVMe I/O pool fans out every `(token, head)` row read concurrently
//!   (QD=16 even on `S = 1` single-token decode!), saturating Apple Silicon NVMe random-read IOPS
//!   with zero per-step thread creation overhead and zero `unsafe`.
//! - The resulting `[S, 2048]` BF16 embedding slice is staged into a tiny reusable
//!   `Placement::Host` buffer and copied into the GPU `Scratch.ple_emb` slot, leaving all
//!   downstream Layer-1 PLE ops (`key_proj`, `value_proj`, `ple_gate_and_conv`) 100% unchanged.

use std::{
    sync::{Arc, Condvar, Mutex, atomic::AtomicU64},
    thread::JoinHandle,
};

use half::bf16;
use tensa_qwen4_backend::{
    GgmlType, GgufRepo, SafetensorsRepo, dequantize_gguf_bytes_to_f32, dequantize_iq4_nl_block,
    dequantize_q8_0_block,
};

use crate::engine::error::{EngineError, Result};

/// Persistent NVMe random-read worker count (matches Qwen4's 16 PLE heads so `S = 1` decode
/// issues all 16 head `pread`s in parallel at QD=16!).
pub(super) const PLE_IO_WORKERS: usize = 16;

/// Reads optional `TENSA_PLE_DISK` env override (`1` / `true` / `yes` / `on` enables disk PLE).
#[must_use]
pub fn ple_disk_from_env() -> bool {
    std::env::var("TENSA_PLE_DISK").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on" | "enabled"
        )
    })
}

/// Reads optional `TENSA_PLE_CACHE_MIB` env override for the bounded in-RAM hot n-gram row cache
/// layered in front of `DiskPleTable` (`clade:DES-477` V4-P3; defaults to `512` MiB when
/// `TENSA_PLE_DISK=1`, `0` disables caching for raw-NVMe testing).
#[must_use]
pub fn ple_cache_mib_from_env() -> usize {
    std::env::var("TENSA_PLE_CACHE_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(512)
}

const HOT_PLE_SHARDS: usize = 64;

struct HotPleShard {
    tags: Vec<usize>,
    data: Vec<u16>,
}

/// Bounded, lock-sharded direct-mapped in-RAM cache storing dequantized BF16 PLE n-gram rows
/// (`global_row -> [u16; head_dim]`, `clade:DES-477` V4-P3).
///
/// Serves hot English/CJK/code n-grams in ~20 ns RAM memcpy without waking the QD=16 NVMe
/// worker pool, cutting wired GPU memory by ~12 GiB while eliminating SSD stalls on repeated
/// tokens.
pub(super) struct HotPleRowCache {
    shards: Vec<Mutex<HotPleShard>>,
    head_dim: usize,
    slots_per_shard: usize,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl HotPleRowCache {
    pub(super) fn new(head_dim: usize, max_mib: usize) -> Option<Self> {
        if max_mib == 0 || head_dim == 0 {
            return None;
        }
        let max_bytes = max_mib.saturating_mul(1024 * 1024);
        let entry_bytes = head_dim.saturating_mul(2).saturating_add(8);
        let total_slots = max_bytes / entry_bytes;
        let slots_per_shard = (total_slots / HOT_PLE_SHARDS).max(16);
        let mut shards = Vec::with_capacity(HOT_PLE_SHARDS);
        for _ in 0..HOT_PLE_SHARDS {
            shards.push(Mutex::new(HotPleShard {
                tags: vec![usize::MAX; slots_per_shard],
                data: vec![0_u16; slots_per_shard.saturating_mul(head_dim)],
            }));
        }
        Some(Self {
            shards,
            head_dim,
            slots_per_shard,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    #[inline]
    pub(super) fn hash_row(global_row: usize) -> usize {
        let mut x = (global_row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x as usize
    }

    #[inline]
    pub(super) fn get_into(&self, global_row: usize, dst: &mut [u16]) -> bool {
        let h = Self::hash_row(global_row);
        let shard = &self.shards[h & (HOT_PLE_SHARDS - 1)];
        let slot = (h >> 6) % self.slots_per_shard;
        let g = shard.lock().unwrap_or_else(|e| e.into_inner());
        if g.tags[slot] == global_row {
            let off = slot * self.head_dim;
            dst.copy_from_slice(&g.data[off..off + self.head_dim]);
            true
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn insert(&self, global_row: usize, src: &[u16]) {
        let h = Self::hash_row(global_row);
        let shard = &self.shards[h & (HOT_PLE_SHARDS - 1)];
        let slot = (h >> 6) % self.slots_per_shard;
        let mut g = shard.lock().unwrap_or_else(|e| e.into_inner());
        g.tags[slot] = global_row;
        let off = slot * self.head_dim;
        g.data[off..off + self.head_dim].copy_from_slice(src);
    }

    #[cfg(all(test, target_os = "macos", not(feature = "cuda")))]
    pub(super) fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(std::sync::atomic::Ordering::Relaxed),
            self.misses.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    pub(super) fn capacity_rows(&self) -> usize {
        self.slots_per_shard.saturating_mul(HOT_PLE_SHARDS)
    }
}

/// On-disk byte location of one contiguous PLE shard tensor triplet (`weight`, `scales`, `biases`).
#[derive(Debug, Clone, Copy)]
pub(super) struct PleShardSpan {
    pub(super) row_start: usize,
    pub(super) row_end: usize,
    pub(super) w_shard_idx: usize,
    pub(super) w_base_offset: u64,
    pub(super) w_row_bytes: usize,
    pub(super) s_shard_idx: usize,
    pub(super) s_base_offset: u64,
    pub(super) s_row_bytes: usize,
    pub(super) b_shard_idx: usize,
    pub(super) b_base_offset: u64,
    pub(super) b_row_bytes: usize,
}

/// Backing on-disk storage format for [`DiskPleCore`].
#[derive(Debug)]
pub(super) enum DiskPleSource {
    /// Multi-shard MLX affine quantized SafeTensors (`weight` / `scales` / `biases`).
    Safetensors {
        repo: Arc<SafetensorsRepo>,
        shards: Vec<PleShardSpan>,
        bits: u32,
        group_size: u32,
    },
    /// Contiguous GGUF tensor (`per_layer_token_embd.weight`, e.g. `IQ4_NL`, `Q8_0`, `BF16`).
    Gguf {
        repo: Arc<GgufRepo>,
        shard_idx: usize,
        base_offset: u64,
        ggml_type: GgmlType,
        row_bytes: usize,
        total_rows: usize,
    },
}

/// Immutable read-only core shared between the main thread and persistent NVMe `pread` workers.
#[derive(Debug)]
pub(super) struct DiskPleCore {
    pub(super) source: DiskPleSource,
    pub(super) multipliers: Vec<i64>,
    pub(super) head_vocab_sizes: Vec<i64>,
    pub(super) head_offsets: Vec<i64>,
    pub(super) head_dim: u32,
    pub(super) num_heads: u32,
    pub(super) ngram_size: u32,
    pub(super) heads_per_ngram: u32,
}

impl DiskPleCore {
    #[inline]
    pub(super) fn locate_safetensors_row(
        shards: &[PleShardSpan],
        global_row: usize,
    ) -> Result<(&PleShardSpan, usize)> {
        let idx = shards.partition_point(|sp| sp.row_end <= global_row);
        let span = shards.get(idx).ok_or_else(|| {
            EngineError::InvalidInput(format!("PLE global_row {global_row} out of shard range"))
        })?;
        Ok((span, global_row - span.row_start))
    }

    /// Reads and dequantizes ONE `(s, h)` row into `dst_bf16[..head_dim]` matching
    /// `ple_ngram_hash_lookup_native` bit-for-bit.
    pub(super) fn read_and_dequant_row(
        &self,
        global_row: usize,
        weight_scale: f32,
        dst_bf16: &mut [u16],
    ) -> Result<()> {
        let head_dim = self.head_dim as usize;
        match &self.source {
            DiskPleSource::Safetensors {
                repo,
                shards,
                bits,
                group_size,
            } => {
                let (span, local_row) = Self::locate_safetensors_row(shards, global_row)?;
                let group_size = *group_size as usize;
                let n_groups = head_dim / group_size;

                // Stack-allocated fast path covers all Qwen4 configurations (head_dim <= 128, bits
                // <= 8).
                let mut w_stack = [0_u8; 128];
                let mut s_stack = [0_u8; 32];
                let mut b_stack = [0_u8; 32];
                let mut w_heap = Vec::new();
                let mut s_heap = Vec::new();
                let mut b_heap = Vec::new();

                let w_buf: &mut [u8] = if span.w_row_bytes <= w_stack.len() {
                    &mut w_stack[..span.w_row_bytes]
                } else {
                    w_heap.resize(span.w_row_bytes, 0);
                    &mut w_heap
                };
                let s_buf: &mut [u8] = if span.s_row_bytes <= s_stack.len() {
                    &mut s_stack[..span.s_row_bytes]
                } else {
                    s_heap.resize(span.s_row_bytes, 0);
                    &mut s_heap
                };
                let b_buf: &mut [u8] = if span.b_row_bytes <= b_stack.len() {
                    &mut b_stack[..span.b_row_bytes]
                } else {
                    b_heap.resize(span.b_row_bytes, 0);
                    &mut b_heap
                };

                let w_off = span
                    .w_base_offset
                    .saturating_add((local_row.saturating_mul(span.w_row_bytes)) as u64);
                let s_off = span
                    .s_base_offset
                    .saturating_add((local_row.saturating_mul(span.s_row_bytes)) as u64);
                let b_off = span
                    .b_base_offset
                    .saturating_add((local_row.saturating_mul(span.b_row_bytes)) as u64);

                repo.read_slice_at(span.w_shard_idx, w_off, w_buf)?;
                repo.read_slice_at(span.s_shard_idx, s_off, s_buf)?;
                repo.read_slice_at(span.b_shard_idx, b_off, b_buf)?;

                let mut scales = [0.0_f32; 16];
                let mut biases = [0.0_f32; 16];
                let mut scales_heap = Vec::new();
                let mut biases_heap = Vec::new();
                let (sc_slice, bi_slice): (&mut [f32], &mut [f32]) = if n_groups <= scales.len() {
                    (&mut scales[..n_groups], &mut biases[..n_groups])
                } else {
                    scales_heap.resize(n_groups, 0.0);
                    biases_heap.resize(n_groups, 0.0);
                    (&mut scales_heap, &mut biases_heap)
                };
                for g in 0..n_groups {
                    let s_u16 = u16::from_le_bytes([s_buf[g * 2], s_buf[g * 2 + 1]]);
                    let b_u16 = u16::from_le_bytes([b_buf[g * 2], b_buf[g * 2 + 1]]);
                    sc_slice[g] = bf16::from_bits(s_u16).to_f32();
                    bi_slice[g] = bf16::from_bits(b_u16).to_f32();
                }

                match *bits {
                    4 => {
                        for (d, out) in dst_bf16.iter_mut().enumerate().take(head_dim) {
                            let bv = w_buf[d >> 1];
                            let q = if (d & 1) != 0 {
                                (bv >> 4) & 0xF
                            } else {
                                bv & 0xF
                            };
                            let g = d / group_size;
                            let val = f32::from(q).mul_add(sc_slice[g], bi_slice[g]) * weight_scale;
                            *out = bf16::from_f32(val).to_bits();
                        }
                    }
                    3 => {
                        for (d, out) in dst_bf16.iter_mut().enumerate().take(head_dim) {
                            let grp = d >> 3;
                            let rem = d & 7;
                            let p = grp * 3;
                            let bits24 = u32::from(w_buf[p])
                                | (u32::from(w_buf[p + 1]) << 8)
                                | (u32::from(w_buf[p + 2]) << 16);
                            let q = ((bits24 >> (rem * 3)) & 0x7) as u8;
                            let g = d / group_size;
                            let val = f32::from(q).mul_add(sc_slice[g], bi_slice[g]) * weight_scale;
                            *out = bf16::from_f32(val).to_bits();
                        }
                    }
                    8 => {
                        for (d, out) in dst_bf16.iter_mut().enumerate().take(head_dim) {
                            let q = w_buf[d];
                            let g = d / group_size;
                            let val = f32::from(q).mul_add(sc_slice[g], bi_slice[g]) * weight_scale;
                            *out = bf16::from_f32(val).to_bits();
                        }
                    }
                    bits => {
                        return Err(EngineError::InvalidConfig(format!(
                            "unsupported PLE bit width {bits}"
                        )));
                    }
                }
                Ok(())
            }
            DiskPleSource::Gguf {
                repo,
                shard_idx,
                base_offset,
                ggml_type,
                row_bytes,
                total_rows,
            } => {
                if global_row >= *total_rows {
                    return Err(EngineError::InvalidInput(format!(
                        "GGUF PLE global_row {global_row} out of range (total_rows={total_rows})"
                    )));
                }
                // Stack buffer covers head_dim <= 128 up to F32 (512 B) with zero heap allocs.
                let mut raw_stack = [0_u8; 512];
                let mut raw_heap = Vec::new();
                let raw_buf: &mut [u8] = if *row_bytes <= raw_stack.len() {
                    &mut raw_stack[..*row_bytes]
                } else {
                    raw_heap.resize(*row_bytes, 0);
                    &mut raw_heap
                };
                let row_off = base_offset
                    .checked_add((global_row as u64).saturating_mul(*row_bytes as u64))
                    .ok_or_else(|| {
                        EngineError::InvalidInput("GGUF PLE row byte offset overflow".to_owned())
                    })?;
                repo.read_slice_at(*shard_idx, row_off, raw_buf)?;

                match *ggml_type {
                    GgmlType::Iq4Nl if head_dim.is_multiple_of(32) => {
                        let mut block_f32 = [0.0_f32; 32];
                        let (chunks, _) = raw_buf.as_chunks::<18>();
                        for (b, chunk) in chunks.iter().enumerate() {
                            dequantize_iq4_nl_block(chunk, &mut block_f32);
                            for (j, &v) in block_f32.iter().enumerate() {
                                dst_bf16[b * 32 + j] = bf16::from_f32(v * weight_scale).to_bits();
                            }
                        }
                    }
                    GgmlType::Q8_0 if head_dim.is_multiple_of(32) => {
                        let mut block_f32 = [0.0_f32; 32];
                        let (chunks, _) = raw_buf.as_chunks::<34>();
                        for (b, chunk) in chunks.iter().enumerate() {
                            dequantize_q8_0_block(chunk, &mut block_f32);
                            for (j, &v) in block_f32.iter().enumerate() {
                                dst_bf16[b * 32 + j] = bf16::from_f32(v * weight_scale).to_bits();
                            }
                        }
                    }
                    GgmlType::Bf16 if (weight_scale - 1.0).abs() <= 1e-6 => {
                        for (dst, pair) in dst_bf16
                            .iter_mut()
                            .take(head_dim)
                            .zip(raw_buf.as_chunks::<2>().0)
                        {
                            *dst = u16::from_le_bytes(*pair);
                        }
                    }
                    other => {
                        let f32_row = dequantize_gguf_bytes_to_f32(other, raw_buf, head_dim)?;
                        for (dst, &v) in dst_bf16.iter_mut().take(head_dim).zip(&f32_row) {
                            *dst = bf16::from_f32(v * weight_scale).to_bits();
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

struct PoolShared {
    generation: u64,
    shutdown: bool,
    active_workers: usize,
    done_workers: usize,
    weight_scale: f32,
    /// Per-worker assigned slice of `global_row` indices (`jobs[worker_id]`).
    jobs: Vec<Vec<usize>>,
    /// Per-worker dequantized BF16 output buffer (`outputs[worker_id]`).
    outputs: Vec<Vec<u16>>,
    first_err: Option<EngineError>,
}

/// Persistent zero-`unsafe` worker pool issuing concurrent QD=16 `pread` calls across all PLE
/// heads even on `S = 1` decode (eliminating both QD=1 SSD latency and per-step thread spawn
/// overhead).
pub(super) struct DiskPlePool {
    state: Arc<(Mutex<PoolShared>, Condvar, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl DiskPlePool {
    pub(super) fn new(core: Arc<DiskPleCore>, num_workers: usize) -> Self {
        let shared = PoolShared {
            generation: 0,
            shutdown: false,
            active_workers: 0,
            done_workers: 0,
            weight_scale: 1.0,
            jobs: vec![Vec::new(); num_workers],
            outputs: vec![Vec::new(); num_workers],
            first_err: None,
        };
        let state = Arc::new((Mutex::new(shared), Condvar::new(), Condvar::new()));
        let mut workers = Vec::with_capacity(num_workers);
        for wid in 0..num_workers {
            let st = Arc::clone(&state);
            let core_w = Arc::clone(&core);
            let handle = std::thread::Builder::new()
                .name(format!("tensa-ple-io-{wid}"))
                .spawn(move || {
                    let head_dim = core_w.head_dim as usize;
                    let mut seen_gen = 0_u64;
                    let mut local_out: Vec<u16> = Vec::new();
                    loop {
                        let (my_jobs, weight_scale) = {
                            let (lock, wake_cv, _) = &*st;
                            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                            while g.generation == seen_gen && !g.shutdown {
                                g = wake_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                            }
                            if g.shutdown {
                                return;
                            }
                            seen_gen = g.generation;
                            if wid >= g.active_workers {
                                continue;
                            }
                            let jobs = std::mem::take(&mut g.jobs[wid]);
                            (jobs, g.weight_scale)
                        };

                        local_out.resize(my_jobs.len().saturating_mul(head_dim), 0);
                        let mut err_opt = None;
                        for (i, &global_row) in my_jobs.iter().enumerate() {
                            let dst = &mut local_out[i * head_dim..(i + 1) * head_dim];
                            if let Err(err) =
                                core_w.read_and_dequant_row(global_row, weight_scale, dst)
                            {
                                err_opt = Some(err);
                                break;
                            }
                        }

                        let (lock, _, done_cv) = &*st;
                        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(err) = err_opt
                            && g.first_err.is_none()
                        {
                            g.first_err = Some(err);
                        }
                        std::mem::swap(&mut g.outputs[wid], &mut local_out);
                        g.jobs[wid] = my_jobs;
                        g.done_workers += 1;
                        if g.done_workers >= g.active_workers {
                            done_cv.notify_one();
                        }
                    }
                })
                .ok();
            if let Some(h) = handle {
                workers.push(h);
            }
        }
        Self { state, workers }
    }

    pub(super) fn execute_rows(
        &self,
        core: &DiskPleCore,
        global_rows: &[usize],
        weight_scale: f32,
        out_emb_bf16: &mut [u16],
    ) -> Result<()> {
        let head_dim = core.head_dim as usize;
        let total_rows = global_rows.len();
        if total_rows == 0 {
            return Ok(());
        }
        let n_workers = self.workers.len().min(total_rows);
        if n_workers <= 1 {
            for (i, &row) in global_rows.iter().enumerate() {
                core.read_and_dequant_row(
                    row,
                    weight_scale,
                    &mut out_emb_bf16[i * head_dim..(i + 1) * head_dim],
                )?;
            }
            return Ok(());
        }

        let chunk = total_rows.div_ceil(n_workers);
        let active_workers = total_rows.div_ceil(chunk);
        let (lock, wake_cv, done_cv) = &*self.state;
        {
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            g.first_err = None;
            g.weight_scale = weight_scale;
            g.active_workers = active_workers;
            g.done_workers = 0;
            for (wid, job_vec) in g.jobs.iter_mut().enumerate().take(active_workers) {
                let start = wid * chunk;
                let end = (start + chunk).min(total_rows);
                job_vec.clear();
                job_vec.extend_from_slice(&global_rows[start..end]);
            }
            g.generation = g.generation.wrapping_add(1);
            wake_cv.notify_all();

            while g.done_workers < active_workers {
                g = done_cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            if let Some(err) = g.first_err.take() {
                return Err(err);
            }
            for (wid, out_vec) in g.outputs.iter().enumerate().take(active_workers) {
                let start = wid * chunk;
                let end = (start + chunk).min(total_rows);
                let elems = (end - start) * head_dim;
                out_emb_bf16[start * head_dim..end * head_dim].copy_from_slice(&out_vec[..elems]);
            }
        }
        Ok(())
    }
}

impl Drop for DiskPlePool {
    fn drop(&mut self) {
        {
            let (lock, wake_cv, _) = &*self.state;
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            g.shutdown = true;
            wake_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

mod table;
#[cfg(all(test, target_os = "macos", not(feature = "cuda")))]
#[allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]
mod tests;

pub(crate) use table::DiskPleTable;
