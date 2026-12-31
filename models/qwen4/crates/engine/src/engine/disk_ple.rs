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
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread::JoinHandle,
};

use half::bf16;
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, DeviceView, GgmlType, GgufRepo, Placement, Qwen4Kernels,
    SafetensorsRepo, SpecTreeMetaW8, dequantize_gguf_bytes_to_f32, dequantize_iq4_nl_block,
    dequantize_q8_0_block,
};

use crate::engine::{
    config::NgramLayout,
    error::{EngineError, Result},
};

/// Persistent NVMe random-read worker count (matches Qwen4's 16 PLE heads so `S = 1` decode
/// issues all 16 head `pread`s in parallel at QD=16!).
const PLE_IO_WORKERS: usize = 16;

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
struct HotPleRowCache {
    shards: Vec<Mutex<HotPleShard>>,
    head_dim: usize,
    slots_per_shard: usize,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl HotPleRowCache {
    fn new(head_dim: usize, max_mib: usize) -> Option<Self> {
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
    fn hash_row(global_row: usize) -> usize {
        let mut x = (global_row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x as usize
    }

    #[inline]
    fn get_into(&self, global_row: usize, dst: &mut [u16]) -> bool {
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
    fn insert(&self, global_row: usize, src: &[u16]) {
        let h = Self::hash_row(global_row);
        let shard = &self.shards[h & (HOT_PLE_SHARDS - 1)];
        let slot = (h >> 6) % self.slots_per_shard;
        let mut g = shard.lock().unwrap_or_else(|e| e.into_inner());
        g.tags[slot] = global_row;
        let off = slot * self.head_dim;
        g.data[off..off + self.head_dim].copy_from_slice(src);
    }

    #[cfg(all(test, target_os = "macos", not(feature = "cuda")))]
    fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    fn capacity_rows(&self) -> usize {
        self.slots_per_shard.saturating_mul(HOT_PLE_SHARDS)
    }
}

/// On-disk byte location of one contiguous PLE shard tensor triplet (`weight`, `scales`, `biases`).
#[derive(Debug, Clone, Copy)]
struct PleShardSpan {
    row_start: usize,
    row_end: usize,
    w_shard_idx: usize,
    w_base_offset: u64,
    w_row_bytes: usize,
    s_shard_idx: usize,
    s_base_offset: u64,
    s_row_bytes: usize,
    b_shard_idx: usize,
    b_base_offset: u64,
    b_row_bytes: usize,
}

/// Backing on-disk storage format for [`DiskPleCore`].
#[derive(Debug)]
enum DiskPleSource {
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
struct DiskPleCore {
    source: DiskPleSource,
    multipliers: Vec<i64>,
    head_vocab_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
    head_dim: u32,
    num_heads: u32,
    ngram_size: u32,
    heads_per_ngram: u32,
}

impl DiskPleCore {
    #[inline]
    fn locate_safetensors_row(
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
    fn read_and_dequant_row(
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
struct DiskPlePool {
    state: Arc<(Mutex<PoolShared>, Condvar, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl DiskPlePool {
    fn new(core: Arc<DiskPleCore>, num_workers: usize) -> Self {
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

    fn execute_rows(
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

#[cfg(all(test, target_os = "macos", not(feature = "cuda")))]
#[allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]
mod tests {
    use std::{collections::BTreeMap, fs::File, io::Write, sync::Arc};

    use half::bf16;
    use tensa_metal::MetalContext;
    use tensa_qwen4_backend::{
        Backend, CommandList, DeviceBuffer, Placement, PleHashParams, Qwen4Kernels, SafetensorsRepo,
    };

    use super::DiskPleTable;
    use crate::engine::config::NgramLayout;

    /// Writes a minimal valid `.safetensors` file from `(name, dtype, shape, raw_bytes)` entries.
    fn write_safetensors(
        path: &std::path::Path,
        tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    ) -> std::io::Result<()> {
        let mut header = BTreeMap::new();
        let mut cur = 0_usize;
        for (name, dtype, shape, data) in tensors {
            let end = cur + data.len();
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [cur, end],
                }),
            );
            cur = end;
        }
        let header_bytes = serde_json::to_vec(&header).expect("serialize header");
        let mut file = File::create(path)?;
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        file.write_all(&header_bytes)?;
        for (_, _, _, data) in tensors {
            file.write_all(data)?;
        }
        file.flush()
    }

    #[test]
    fn test_should_match_gpu_ple_hash_lookup_bit_for_bit_across_bits_and_shards() {
        let ctx = MetalContext::open().expect("open metal");
        let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");
        let tmp_dir =
            std::env::temp_dir().join(format!("tensa_disk_ple_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");

        // Small synthetic multi-head layout (4 heads: 2 bigram + 2 trigram) split across 2 shards
        // whose boundary intentionally cuts across the middle of head 1!
        let layout = NgramLayout {
            ngram_heads: 4,
            head_vocab_sizes: vec![17, 23, 19, 29],
            head_offsets: vec![0, 17, 40, 59],
            multipliers: vec![
                6364136223846793005_i64,
                1442695040888963407_i64,
                98765432101234567_i64,
            ],
        };
        let total_rows: usize = 88; // 17 + 23 + 19 + 29
        let split_row: usize = 25; // cuts inside head 1 (rows 17..40)!
        let head_dim: u32 = 128;
        let eos_id: i32 = 999;

        for (bits, group_size) in [(4_u32, 32_u32), (3_u32, 64_u32), (8_u32, 32_u32)] {
            let w_row_bytes = (head_dim as usize * bits as usize) / 8;
            let n_groups = (head_dim / group_size) as usize;
            let sb_row_bytes = n_groups * 2;

            let mut all_w = vec![0_u8; total_rows * w_row_bytes];
            let mut all_s = vec![0_u8; total_rows * sb_row_bytes];
            let mut all_b = vec![0_u8; total_rows * sb_row_bytes];
            for r in 0..total_rows {
                for c in 0..w_row_bytes {
                    all_w[r * w_row_bytes + c] = ((r
                        .wrapping_mul(37)
                        .wrapping_add(c.wrapping_mul(13))
                        .wrapping_add(bits as usize))
                        & 0xFF) as u8;
                }
                for g in 0..n_groups {
                    let sc = bf16::from_f32(0.015 * (1 + ((r + g) % 7)) as f32).to_bits();
                    let bi = bf16::from_f32(-0.12 + 0.03 * ((r * 3 + g) % 5) as f32).to_bits();
                    let off = r * sb_row_bytes + g * 2;
                    all_s[off..off + 2].copy_from_slice(&sc.to_le_bytes());
                    all_b[off..off + 2].copy_from_slice(&bi.to_le_bytes());
                }
            }

            let st_path = tmp_dir.join(format!("ple_b{bits}.safetensors"));
            let pfx0 = "ple.shards.0";
            let pfx1 = "ple.shards.1";
            write_safetensors(
                &st_path,
                &[
                    (
                        "ple.shards.0.weight",
                        "U32",
                        vec![split_row, w_row_bytes / 4],
                        all_w[..split_row * w_row_bytes].to_vec(),
                    ),
                    (
                        "ple.shards.0.scales",
                        "BF16",
                        vec![split_row, n_groups],
                        all_s[..split_row * sb_row_bytes].to_vec(),
                    ),
                    (
                        "ple.shards.0.biases",
                        "BF16",
                        vec![split_row, n_groups],
                        all_b[..split_row * sb_row_bytes].to_vec(),
                    ),
                    (
                        "ple.shards.1.weight",
                        "U32",
                        vec![total_rows - split_row, w_row_bytes / 4],
                        all_w[split_row * w_row_bytes..].to_vec(),
                    ),
                    (
                        "ple.shards.1.scales",
                        "BF16",
                        vec![total_rows - split_row, n_groups],
                        all_s[split_row * sb_row_bytes..].to_vec(),
                    ),
                    (
                        "ple.shards.1.biases",
                        "BF16",
                        vec![total_rows - split_row, n_groups],
                        all_b[split_row * sb_row_bytes..].to_vec(),
                    ),
                ],
            )
            .expect("write safetensors");

            let repo = Arc::new(SafetensorsRepo::open_file(&st_path).expect("open repo"));
            let disk = DiskPleTable::from_repo(
                &ctx,
                repo,
                &[pfx0.to_owned(), pfx1.to_owned()],
                &layout,
                head_dim,
                bits,
                group_size,
                3,
                2,
            )
            .expect("build DiskPleTable");

            // Upload concatenated GPU table for reference comparison.
            let mults_gpu = ctx.buffer_from_slice(&layout.multipliers).expect("mults");
            let sizes_gpu = ctx
                .buffer_from_slice(&layout.head_vocab_sizes)
                .expect("sizes");
            let offs_gpu = ctx.buffer_from_slice(&layout.head_offsets).expect("offs");
            let tw_gpu = ctx.buffer_from_slice(&all_w).expect("tw");
            let ts_gpu = ctx.buffer_from_slice(&all_s).expect("ts");
            let tb_gpu = ctx.buffer_from_slice(&all_b).expect("tb");

            // Test both S=1 (single-token decode) and S=7 (multi-threaded prefill with EOS clamp).
            for (prev_tail, token_ids) in [
                (vec![eos_id, 42_i32], vec![12345_i32]),
                (
                    vec![77_i32, eos_id],
                    vec![10, eos_id, 200, 300, 400, eos_id, 500],
                ),
            ] {
                let s = token_ids.len() as u32;
                let prev_gpu = ctx.buffer_from_slice(&prev_tail).expect("prev");
                let ids_gpu = ctx.buffer_from_slice(&token_ids).expect("ids");
                let out_elems = (s as usize) * layout.ngram_heads * (head_dim as usize);
                let emb_gpu = ctx
                    .alloc_zeroed_buffer(out_elems * 2, Placement::Host)
                    .expect("emb_gpu");
                let tail_gpu = ctx
                    .alloc_zeroed_buffer(8, Placement::Host)
                    .expect("tail_gpu");

                let mut batch = ctx.begin_batch().expect("batch");
                pipes
                    .ple_hash_lookup(
                        &mut batch,
                        prev_gpu.view(),
                        ids_gpu.view(),
                        mults_gpu.view(),
                        sizes_gpu.view(),
                        offs_gpu.view(),
                        tw_gpu.view(),
                        ts_gpu.view(),
                        tb_gpu.view(),
                        emb_gpu.view(),
                        tail_gpu.view(),
                        PleHashParams {
                            s,
                            ngram_size: 3,
                            heads_per_ngram: 2,
                            num_heads: 4,
                            head_dim,
                            bits,
                            group_size,
                            _pad0: 0,
                            eos_token_id: i64::from(eos_id),
                            weight_scale: 1.0,
                            _pad1: 0,
                        },
                    )
                    .expect("encode ple_hash_lookup");
                batch.commit_and_wait().expect("wait gpu");

                let mut cpu_emb = vec![0_u16; out_elems];
                let mut cpu_tail = vec![0_i32; 2];
                disk.lookup_bf16(
                    &prev_tail,
                    &token_ids,
                    i64::from(eos_id),
                    1.0,
                    &mut cpu_emb,
                    &mut cpu_tail,
                )
                .expect("cpu disk lookup");

                let gpu_emb: Vec<u16> = emb_gpu.to_vec().expect("read gpu emb");
                let gpu_tail: Vec<i32> = tail_gpu.to_vec().expect("read gpu tail");
                assert_eq!(
                    cpu_tail, gpu_tail,
                    "PLE new_tail mismatch for bits={bits} s={s}"
                );
                assert_eq!(
                    cpu_emb, gpu_emb,
                    "PLE BF16 output must match GPU kernel bit-for-bit (bits={bits}, s={s})"
                );

                // Second lookup of identical tokens must hit HotPleRowCache 100% and match
                // bit-for-bit with zero NVMe misses!
                let (h_before, m_before) = disk.cache_stats();
                let mut cpu_emb2 = vec![0_u16; out_elems];
                let mut cpu_tail2 = vec![0_i32; 2];
                disk.lookup_bf16(
                    &prev_tail,
                    &token_ids,
                    i64::from(eos_id),
                    1.0,
                    &mut cpu_emb2,
                    &mut cpu_tail2,
                )
                .expect("warm cached lookup");
                let (h_after, m_after) = disk.cache_stats();
                assert_eq!(cpu_emb2, gpu_emb, "warm HotPleRowCache BF16 mismatch");
                assert_eq!(m_after, m_before, "warm lookup must incur 0 NVMe misses");
                assert_eq!(
                    h_after - h_before,
                    (s as u64) * (layout.ngram_heads as u64),
                    "warm lookup must hit cache for every (token, head) row"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
