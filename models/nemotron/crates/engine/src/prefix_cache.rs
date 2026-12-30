//! Bounded LRU prefix snapshot cache (`NemotronPrefixCache`) for hybrid Mamba-2 + NoPE Attention
//! states (`clade:RFC-160`, `clade:PLAN-122` Phase 3).
//!
//! Because Mamba-2 recurrent states (`conv_state` + FP32 `ssm_state`) cannot be rolled back to an
//! earlier token position, multi-turn agentic prefix reuse stores atomic full-prefix snapshots
//! (all 23 Mamba states + valid `0..prefix_len` slices of all 6 NoPE KV layers) keyed by
//! `blake3(prefix_tokens)`.
//!
//! When used via [`NemotronPrefixCache::capture_gpu`] and
//! [`NemotronPrefixCache::restore_longest_prefix_gpu`], each snapshot resides in a single packed
//! device buffer (`Placement::Device`) and is captured/restored in one concurrent D2D GPU command
//! batch (`< 0.3 ms` on Blackwell GDDR7 vs `~35 ms` over PCIe host bounce).
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use tensa_core::{Backend, BatchOptions, CommandList, DeviceBuffer, Placement};
use tensa_ops::{SharedMamba2Ops, mamba2::SsmStatePrecision};

use crate::{
    cache::{AttnLayerCache, NemotronCache, NemotronKvPrecision},
    error::{NemotronError, Result},
};

/// Default bounded LRU slot count for [`NemotronPrefixCache`].
pub const DEFAULT_PREFIX_CACHE_SLOTS: usize = 8;

/// Telemetry counters for [`NemotronPrefixCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    /// Number of snapshot restores that skipped prefill tokens.
    pub hits: u64,
    /// Number of lookups with no matching cached prefix.
    pub misses: u64,
    /// Number of LRU slots evicted due to capacity bounds.
    pub evictions: u64,
    /// Currently resident snapshot count.
    pub slots_used: usize,
    /// Total snapshot payload bytes held in device or host memory.
    pub bytes_used: u64,
}

#[derive(Debug, Clone)]
enum HostAttnKvSlice {
    Bf16 {
        k_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
    },
    RotQ4 {
        k_packed: Vec<u8>,
        k_meta: Vec<u8>,
        v_packed: Vec<u8>,
        v_meta: Vec<u8>,
    },
}

impl HostAttnKvSlice {
    fn byte_len(&self) -> u64 {
        match self {
            Self::Bf16 { k_bytes, v_bytes } => (k_bytes.len() + v_bytes.len()) as u64,
            Self::RotQ4 {
                k_packed,
                k_meta,
                v_packed,
                v_meta,
            } => (k_packed.len() + k_meta.len() + v_packed.len() + v_meta.len()) as u64,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SliceSpan {
    pub(crate) offset: usize,
    pub(crate) len: usize,
}

#[derive(Debug, Clone, Copy)]
enum DeviceAttnKvSpan {
    Bf16 {
        k: SliceSpan,
        v: SliceSpan,
    },
    RotQ4 {
        k_packed: SliceSpan,
        k_meta: SliceSpan,
        v_packed: SliceSpan,
        v_meta: SliceSpan,
    },
}

/// Pre-allocated device-resident snapshot target populated mid-pass during a single-pass prefill
/// (`forward_last_logits_with_mid_snapshot`) and published atomically into [`NemotronPrefixCache`]
/// upon command-batch completion.
#[derive(Debug)]
pub(crate) struct MidPassSnapshotTarget<B: Backend> {
    pub(crate) buf: B::Buffer,
    pub(crate) mamba_conv: Vec<SliceSpan>,
    pub(crate) mamba_ssm: Vec<SliceSpan>,
    pub(crate) mamba_ssm_scales: Vec<Option<SliceSpan>>,
    attn_kv: Vec<DeviceAttnKvSpan>,
    precision: NemotronKvPrecision,
    ssm_precision: SsmStatePrecision,
}

impl<B: Backend> MidPassSnapshotTarget<B> {
    pub(crate) fn encode_attn_kv_copy(
        &self,
        enc: &mut B::Batch,
        mamba2_ops: &SharedMamba2Ops<B>,
        cache: &NemotronCache<B>,
    ) -> Result<()> {
        for (slot, &kv_span) in cache.attn_slots().iter().zip(self.attn_kv.iter()) {
            match (slot, kv_span) {
                (AttnLayerCache::Bf16 { k, v }, DeviceAttnKvSpan::Bf16 { k: ks, v: vs }) => {
                    if ks.len > 0 {
                        mamba2_ops.copy_bytes_u32(
                            enc,
                            k.slice(0, ks.len)?,
                            self.buf.slice(ks.offset, ks.len)?,
                            ks.len,
                        )?;
                        mamba2_ops.copy_bytes_u32(
                            enc,
                            v.slice(0, vs.len)?,
                            self.buf.slice(vs.offset, vs.len)?,
                            vs.len,
                        )?;
                    }
                }
                (
                    AttnLayerCache::RotQ4 {
                        k_packed,
                        k_meta,
                        v_packed,
                        v_meta,
                        ..
                    },
                    DeviceAttnKvSpan::RotQ4 {
                        k_packed: kp,
                        k_meta: km,
                        v_packed: vp,
                        v_meta: vm,
                    },
                ) => {
                    if kp.len > 0 {
                        mamba2_ops.copy_bytes_u32(
                            enc,
                            k_packed.slice(0, kp.len)?,
                            self.buf.slice(kp.offset, kp.len)?,
                            kp.len,
                        )?;
                        mamba2_ops.copy_bytes_u32(
                            enc,
                            k_meta.slice(0, km.len)?,
                            self.buf.slice(km.offset, km.len)?,
                            km.len,
                        )?;
                        mamba2_ops.copy_bytes_u32(
                            enc,
                            v_packed.slice(0, vp.len)?,
                            self.buf.slice(vp.offset, vp.len)?,
                            vp.len,
                        )?;
                        mamba2_ops.copy_bytes_u32(
                            enc,
                            v_meta.slice(0, vm.len)?,
                            self.buf.slice(vm.offset, vm.len)?,
                            vm.len,
                        )?;
                    }
                }
                _ => {
                    return Err(NemotronError::InvalidArgument(
                        "prefix snapshot KV precision mismatch during mid-pass capture".to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
enum SnapshotPayload<B: Backend> {
    Device {
        buf: B::Buffer,
        mamba_conv: Vec<SliceSpan>,
        mamba_ssm: Vec<SliceSpan>,
        mamba_ssm_scales: Vec<Option<SliceSpan>>,
        attn_kv: Vec<DeviceAttnKvSpan>,
    },
    Host {
        mamba_conv: Vec<Vec<u8>>,
        mamba_ssm: Vec<Vec<u8>>,
        mamba_ssm_scales: Vec<Option<Vec<u8>>>,
        attn_kv: Vec<HostAttnKvSlice>,
    },
}

#[derive(Debug)]
struct PrefixSnapshot<B: Backend> {
    key_hash: [u8; 32],
    prefix_tokens: Vec<u32>,
    precision: NemotronKvPrecision,
    ssm_precision: SsmStatePrecision,
    payload: SnapshotPayload<B>,
    bytes: u64,
}

const fn align_up_16(n: usize) -> usize {
    (n + 15) & !15
}

/// Bounded LRU pool of immutable hybrid Mamba-2 + NoPE Attention prefix snapshots.
#[derive(Debug)]
pub struct NemotronPrefixCache<B: Backend> {
    max_slots: usize,
    /// Back = most recently used, front = least recently used.
    entries: VecDeque<PrefixSnapshot<B>>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<B: Backend> NemotronPrefixCache<B> {
    /// Creates a new bounded prefix cache (`max_slots == 0` disables caching).
    #[must_use]
    pub fn new(max_slots: usize) -> Self {
        Self {
            max_slots,
            entries: VecDeque::with_capacity(max_slots),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Maximum configured LRU slots.
    #[must_use]
    pub const fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Current number of cached prefix snapshots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no snapshots are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drops all cached snapshots immediately.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Returns current hit/miss/eviction/memory statistics.
    #[must_use]
    pub fn stats(&self) -> PrefixCacheStats {
        let bytes_used: u64 = self.entries.iter().map(|e| e.bytes).sum();
        PrefixCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            slots_used: self.entries.len(),
            bytes_used,
        }
    }

    /// Prepares a device-resident [`MidPassSnapshotTarget`] sized for `snap_seq_len` tokens so a
    /// single-pass prefill can capture Mamba-2 + Attention KV states mid-pass with zero extra
    /// forward pass. Returns `Ok(None)` if caching is disabled, `snap_seq_len == 0`, an identical
    /// snapshot is already cached, or slice byte lengths are not 4-byte aligned.
    pub(crate) fn prepare_mid_pass_snapshot(
        &mut self,
        dev: &B,
        cache: &NemotronCache<B>,
        prefix_tokens: &[u32],
    ) -> Result<Option<MidPassSnapshotTarget<B>>> {
        let snap_seq_len = prefix_tokens.len();
        if self.max_slots == 0 || snap_seq_len == 0 {
            return Ok(None);
        }
        let key_hash = hash_tokens(prefix_tokens);
        let precision = cache.precision();
        let ssm_precision = cache.ssm_precision();
        if self.touch_existing(key_hash, precision, ssm_precision, prefix_tokens) {
            return Ok(None);
        }

        let n_kv = cache.n_kv_heads();
        let hd = cache.head_dim();
        let mut cursor = 0usize;
        let mut alloc_span = |len: usize| -> Option<SliceSpan> {
            if !len.is_multiple_of(4) {
                return None;
            }
            let offset = cursor;
            cursor = cursor.checked_add(align_up_16(len))?;
            Some(SliceSpan { offset, len })
        };

        let mut mamba_conv = Vec::with_capacity(cache.mamba_slots().len());
        let mut mamba_ssm = Vec::with_capacity(cache.mamba_slots().len());
        let mut mamba_ssm_scales = Vec::with_capacity(cache.mamba_slots().len());
        for slot in cache.mamba_slots() {
            let (Some(cs), Some(ss)) = (
                alloc_span(slot.active_conv_buf().len_bytes()),
                alloc_span(slot.ssm_state().data_buf().len_bytes()),
            ) else {
                return Ok(None);
            };
            let sc_span = if let Some(sc_buf) = slot.ssm_state().scales_buf() {
                let Some(s) = alloc_span(sc_buf.len_bytes()) else {
                    return Ok(None);
                };
                Some(s)
            } else {
                None
            };
            mamba_conv.push(cs);
            mamba_ssm.push(ss);
            mamba_ssm_scales.push(sc_span);
        }

        let mut attn_kv = Vec::with_capacity(cache.attn_slots().len());
        for slot in cache.attn_slots() {
            match slot {
                AttnLayerCache::Bf16 { .. } => {
                    let valid_bytes = snap_seq_len * n_kv * hd * 2;
                    let (Some(ks), Some(vs)) = (alloc_span(valid_bytes), alloc_span(valid_bytes))
                    else {
                        return Ok(None);
                    };
                    attn_kv.push(DeviceAttnKvSpan::Bf16 { k: ks, v: vs });
                }
                AttnLayerCache::RotQ4 { group_size, .. } => {
                    let n_grps = hd / *group_size;
                    let pk_bytes = snap_seq_len * n_kv * (hd / 2);
                    let mt_bytes = snap_seq_len * n_kv * n_grps * 4;
                    let (Some(kp), Some(km), Some(vp), Some(vm)) = (
                        alloc_span(pk_bytes),
                        alloc_span(mt_bytes),
                        alloc_span(pk_bytes),
                        alloc_span(mt_bytes),
                    ) else {
                        return Ok(None);
                    };
                    attn_kv.push(DeviceAttnKvSpan::RotQ4 {
                        k_packed: kp,
                        k_meta: km,
                        v_packed: vp,
                        v_meta: vm,
                    });
                }
            }
        }

        let buf = dev.alloc_buffer(cursor.max(64), Placement::Device)?;
        Ok(Some(MidPassSnapshotTarget {
            buf,
            mamba_conv,
            mamba_ssm,
            mamba_ssm_scales,
            attn_kv,
            precision,
            ssm_precision,
        }))
    }

    /// Publishes a completed [`MidPassSnapshotTarget`] into the LRU pool after the GPU batch has
    /// finished executing.
    pub(crate) fn publish_mid_pass_snapshot(
        &mut self,
        prefix_tokens: &[u32],
        target: MidPassSnapshotTarget<B>,
    ) -> bool {
        if self.max_slots == 0 || prefix_tokens.is_empty() {
            return false;
        }
        let key_hash = hash_tokens(prefix_tokens);
        if self.touch_existing(
            key_hash,
            target.precision,
            target.ssm_precision,
            prefix_tokens,
        ) {
            return false;
        }
        let bytes = target.buf.len_bytes() as u64;
        self.insert_entry(PrefixSnapshot {
            key_hash,
            prefix_tokens: prefix_tokens.to_vec(),
            precision: target.precision,
            ssm_precision: target.ssm_precision,
            bytes,
            payload: SnapshotPayload::Device {
                buf: target.buf,
                mamba_conv: target.mamba_conv,
                mamba_ssm: target.mamba_ssm,
                mamba_ssm_scales: target.mamba_ssm_scales,
                attn_kv: target.attn_kv,
            },
        });
        true
    }

    /// Atomically captures the committed state of `cache` into a device-resident GPU snapshot via
    /// a single concurrent D2D command batch (zero PCIe host bounce).
    ///
    /// Falls back transparently to host capture if any slice length is not 4-byte aligned.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or D2D copy errors. Existing entries remain untouched on error.
    pub fn capture_gpu(
        &mut self,
        dev: &B,
        mamba2_ops: &SharedMamba2Ops<B>,
        cache: &NemotronCache<B>,
    ) -> Result<bool> {
        if self.max_slots == 0 || cache.seq_len() == 0 {
            return Ok(false);
        }
        let tokens = cache.committed_tokens();
        if tokens.len() != cache.seq_len() {
            return Err(NemotronError::Poisoned(format!(
                "cache seq_len ({}) != committed_tokens.len() ({})",
                cache.seq_len(),
                tokens.len()
            )));
        }
        let key_hash = hash_tokens(tokens);
        let precision = cache.precision();
        let ssm_precision = cache.ssm_precision();
        if self.touch_existing(key_hash, precision, ssm_precision, tokens) {
            return Ok(false);
        }

        let seq_len = cache.seq_len();
        let n_kv = cache.n_kv_heads();
        let hd = cache.head_dim();

        let mut cursor = 0usize;
        let mut alloc_span = |len: usize| -> Option<SliceSpan> {
            if !len.is_multiple_of(4) {
                return None;
            }
            let offset = cursor;
            cursor = cursor.checked_add(align_up_16(len))?;
            Some(SliceSpan { offset, len })
        };

        let mut mamba_conv = Vec::with_capacity(cache.mamba_slots().len());
        let mut mamba_ssm = Vec::with_capacity(cache.mamba_slots().len());
        let mut mamba_ssm_scales = Vec::with_capacity(cache.mamba_slots().len());
        let mut aligned_ok = true;
        for slot in cache.mamba_slots() {
            let Some(cs) = alloc_span(slot.active_conv_buf().len_bytes()) else {
                aligned_ok = false;
                break;
            };
            let Some(ss) = alloc_span(slot.ssm_state().data_buf().len_bytes()) else {
                aligned_ok = false;
                break;
            };
            let sc_span = if let Some(sc_buf) = slot.ssm_state().scales_buf() {
                let Some(s) = alloc_span(sc_buf.len_bytes()) else {
                    aligned_ok = false;
                    break;
                };
                Some(s)
            } else {
                None
            };
            mamba_conv.push(cs);
            mamba_ssm.push(ss);
            mamba_ssm_scales.push(sc_span);
        }

        let mut attn_kv = Vec::with_capacity(cache.attn_slots().len());
        if aligned_ok {
            for slot in cache.attn_slots() {
                match slot {
                    AttnLayerCache::Bf16 { .. } => {
                        let valid_bytes = seq_len * n_kv * hd * 2;
                        let (Some(ks), Some(vs)) =
                            (alloc_span(valid_bytes), alloc_span(valid_bytes))
                        else {
                            aligned_ok = false;
                            break;
                        };
                        attn_kv.push(DeviceAttnKvSpan::Bf16 { k: ks, v: vs });
                    }
                    AttnLayerCache::RotQ4 { group_size, .. } => {
                        let n_grps = hd / *group_size;
                        let pk_bytes = seq_len * n_kv * (hd / 2);
                        let mt_bytes = seq_len * n_kv * n_grps * 4;
                        let (Some(kp), Some(km), Some(vp), Some(vm)) = (
                            alloc_span(pk_bytes),
                            alloc_span(mt_bytes),
                            alloc_span(pk_bytes),
                            alloc_span(mt_bytes),
                        ) else {
                            aligned_ok = false;
                            break;
                        };
                        attn_kv.push(DeviceAttnKvSpan::RotQ4 {
                            k_packed: kp,
                            k_meta: km,
                            v_packed: vp,
                            v_meta: vm,
                        });
                    }
                }
            }
        }

        if !aligned_ok {
            return self.capture(dev, cache);
        }

        let buf = dev.alloc_buffer(cursor.max(64), Placement::Device)?;
        let mut enc = dev.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive: true,
        })?;

        for (((slot, &c_span), &s_span), &sc_span_opt) in cache
            .mamba_slots()
            .iter()
            .zip(mamba_conv.iter())
            .zip(mamba_ssm.iter())
            .zip(mamba_ssm_scales.iter())
        {
            if c_span.len > 0 {
                mamba2_ops.copy_bytes_u32(
                    &mut enc,
                    slot.active_conv_buf().slice(0, c_span.len)?,
                    buf.slice(c_span.offset, c_span.len)?,
                    c_span.len,
                )?;
            }
            if s_span.len > 0 {
                mamba2_ops.copy_bytes_u32(
                    &mut enc,
                    slot.ssm_state().data_buf().slice(0, s_span.len)?,
                    buf.slice(s_span.offset, s_span.len)?,
                    s_span.len,
                )?;
            }
            if let (Some(sc_buf), Some(sc_span)) = (slot.ssm_state().scales_buf(), sc_span_opt)
                && sc_span.len > 0
            {
                mamba2_ops.copy_bytes_u32(
                    &mut enc,
                    sc_buf.slice(0, sc_span.len)?,
                    buf.slice(sc_span.offset, sc_span.len)?,
                    sc_span.len,
                )?;
            }
        }

        for (slot, &kv_span) in cache.attn_slots().iter().zip(attn_kv.iter()) {
            match (slot, kv_span) {
                (AttnLayerCache::Bf16 { k, v }, DeviceAttnKvSpan::Bf16 { k: ks, v: vs }) => {
                    if ks.len > 0 {
                        mamba2_ops.copy_bytes_u32(
                            &mut enc,
                            k.slice(0, ks.len)?,
                            buf.slice(ks.offset, ks.len)?,
                            ks.len,
                        )?;
                        mamba2_ops.copy_bytes_u32(
                            &mut enc,
                            v.slice(0, vs.len)?,
                            buf.slice(vs.offset, vs.len)?,
                            vs.len,
                        )?;
                    }
                }
                (
                    AttnLayerCache::RotQ4 {
                        k_packed,
                        k_meta,
                        v_packed,
                        v_meta,
                        ..
                    },
                    DeviceAttnKvSpan::RotQ4 {
                        k_packed: kp,
                        k_meta: km,
                        v_packed: vp,
                        v_meta: vm,
                    },
                ) => {
                    if kp.len > 0 {
                        mamba2_ops.copy_bytes_u32(
                            &mut enc,
                            k_packed.slice(0, kp.len)?,
                            buf.slice(kp.offset, kp.len)?,
                            kp.len,
                        )?;
                        mamba2_ops.copy_bytes_u32(
                            &mut enc,
                            k_meta.slice(0, km.len)?,
                            buf.slice(km.offset, km.len)?,
                            km.len,
                        )?;
                        mamba2_ops.copy_bytes_u32(
                            &mut enc,
                            v_packed.slice(0, vp.len)?,
                            buf.slice(vp.offset, vp.len)?,
                            vp.len,
                        )?;
                        mamba2_ops.copy_bytes_u32(
                            &mut enc,
                            v_meta.slice(0, vm.len)?,
                            buf.slice(vm.offset, vm.len)?,
                            vm.len,
                        )?;
                    }
                }
                _ => {
                    return Err(NemotronError::InvalidArgument(
                        "prefix snapshot KV precision mismatch during GPU capture".to_owned(),
                    ));
                }
            }
        }
        enc.commit_and_wait()?;

        self.insert_entry(PrefixSnapshot {
            key_hash,
            prefix_tokens: tokens.to_vec(),
            precision,
            ssm_precision,
            bytes: buf.len_bytes() as u64,
            payload: SnapshotPayload::Device {
                buf,
                mamba_conv,
                mamba_ssm,
                mamba_ssm_scales,
                attn_kv,
            },
        });
        Ok(true)
    }

    /// Atomically captures the committed state of `cache` into a host-backed immutable LRU
    /// snapshot.
    ///
    /// Returns `Ok(true)` if a new snapshot was stored, or `Ok(false)` if caching is disabled,
    /// `cache` is empty, or an identical prefix snapshot is already cached (in which case its LRU
    /// recency is refreshed).
    ///
    /// # Errors
    ///
    /// Propagates GPU-to-host read errors. On error, existing cache entries remain untouched.
    pub fn capture(&mut self, dev: &B, cache: &NemotronCache<B>) -> Result<bool> {
        if self.max_slots == 0 || cache.seq_len() == 0 {
            return Ok(false);
        }
        let tokens = cache.committed_tokens();
        if tokens.len() != cache.seq_len() {
            return Err(NemotronError::Poisoned(format!(
                "cache seq_len ({}) != committed_tokens.len() ({})",
                cache.seq_len(),
                tokens.len()
            )));
        }
        let key_hash = hash_tokens(tokens);
        let precision = cache.precision();
        let ssm_precision = cache.ssm_precision();
        if self.touch_existing(key_hash, precision, ssm_precision, tokens) {
            return Ok(false);
        }

        // Read all Mamba-2 states and valid 0..seq_len Attention KV slices before publishing.
        let mut mamba_conv = Vec::with_capacity(cache.mamba_slots().len());
        let mut mamba_ssm = Vec::with_capacity(cache.mamba_slots().len());
        let mut mamba_ssm_scales = Vec::with_capacity(cache.mamba_slots().len());
        let mut total_bytes = 0u64;

        for slot in cache.mamba_slots() {
            let conv_buf = slot.active_conv_buf();
            let mut conv_bytes = vec![0u8; conv_buf.len_bytes()];
            dev.read_device_bytes_at(conv_buf, 0, &mut conv_bytes)?;
            total_bytes += conv_bytes.len() as u64;
            mamba_conv.push(conv_bytes);

            let ssm_buf = slot.ssm_state().data_buf();
            let mut ssm_bytes = vec![0u8; ssm_buf.len_bytes()];
            dev.read_device_bytes_at(ssm_buf, 0, &mut ssm_bytes)?;
            total_bytes += ssm_bytes.len() as u64;
            mamba_ssm.push(ssm_bytes);

            if let Some(sc_buf) = slot.ssm_state().scales_buf() {
                let mut sc_bytes = vec![0u8; sc_buf.len_bytes()];
                dev.read_device_bytes_at(sc_buf, 0, &mut sc_bytes)?;
                total_bytes += sc_bytes.len() as u64;
                mamba_ssm_scales.push(Some(sc_bytes));
            } else {
                mamba_ssm_scales.push(None);
            }
        }

        let seq_len = cache.seq_len();
        let n_kv = cache.n_kv_heads();
        let hd = cache.head_dim();
        let mut attn_kv = Vec::with_capacity(cache.attn_slots().len());
        for slot in cache.attn_slots() {
            let snap = match slot {
                AttnLayerCache::Bf16 { k, v } => {
                    let valid_bytes = seq_len * n_kv * hd * 2;
                    let mut k_bytes = vec![0u8; valid_bytes];
                    let mut v_bytes = vec![0u8; valid_bytes];
                    dev.read_device_bytes_at(k, 0, &mut k_bytes)?;
                    dev.read_device_bytes_at(v, 0, &mut v_bytes)?;
                    HostAttnKvSlice::Bf16 { k_bytes, v_bytes }
                }
                AttnLayerCache::RotQ4 {
                    k_packed,
                    k_meta,
                    v_packed,
                    v_meta,
                    group_size,
                } => {
                    let n_grps = hd / *group_size;
                    let pk_bytes = seq_len * n_kv * (hd / 2);
                    let mt_bytes = seq_len * n_kv * n_grps * 4;
                    let mut kp = vec![0u8; pk_bytes];
                    let mut km = vec![0u8; mt_bytes];
                    let mut vp = vec![0u8; pk_bytes];
                    let mut vm = vec![0u8; mt_bytes];
                    dev.read_device_bytes_at(k_packed, 0, &mut kp)?;
                    dev.read_device_bytes_at(k_meta, 0, &mut km)?;
                    dev.read_device_bytes_at(v_packed, 0, &mut vp)?;
                    dev.read_device_bytes_at(v_meta, 0, &mut vm)?;
                    HostAttnKvSlice::RotQ4 {
                        k_packed: kp,
                        k_meta: km,
                        v_packed: vp,
                        v_meta: vm,
                    }
                }
            };
            total_bytes += snap.byte_len();
            attn_kv.push(snap);
        }

        self.insert_entry(PrefixSnapshot {
            key_hash,
            prefix_tokens: tokens.to_vec(),
            precision,
            ssm_precision,
            payload: SnapshotPayload::Host {
                mamba_conv,
                mamba_ssm,
                mamba_ssm_scales,
                attn_kv,
            },
            bytes: total_bytes,
        });
        Ok(true)
    }

    /// Searches for the longest cached snapshot that is a **strict** prefix of `prompt_tokens` and
    /// restores it into `cache` via a single concurrent GPU D2D command batch when device-resident
    /// (falling back seamlessly to host upload for host-backed entries).
    ///
    /// # Errors
    ///
    /// Propagates GPU copy/upload errors and resets `cache` on partial failure.
    pub fn restore_longest_prefix_gpu(
        &mut self,
        dev: &B,
        mamba2_ops: &SharedMamba2Ops<B>,
        prompt_tokens: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<usize> {
        self.restore_longest_prefix_inner(dev, Some(mamba2_ops), prompt_tokens, cache)
    }

    /// Searches for the longest cached snapshot that is a **strict** prefix of `prompt_tokens`
    /// (`snapshot_len < prompt_tokens.len()`, leaving at least 1 token to evaluate for logits) and
    /// restores it atomically into `cache`.
    ///
    /// Returns the number of restored prefix tokens (`0` on miss).
    ///
    /// # Errors
    ///
    /// Propagates GPU upload errors (and resets `cache` on partial-restore failure so no corrupt
    /// state survives).
    pub fn restore_longest_prefix(
        &mut self,
        dev: &B,
        prompt_tokens: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<usize> {
        self.restore_longest_prefix_inner(dev, None, prompt_tokens, cache)
    }

    fn touch_existing(
        &mut self,
        key_hash: [u8; 32],
        precision: NemotronKvPrecision,
        ssm_precision: SsmStatePrecision,
        tokens: &[u32],
    ) -> bool {
        if let Some(pos) = self.entries.iter().position(|e| {
            e.key_hash == key_hash
                && e.precision == precision
                && e.ssm_precision == ssm_precision
                && e.prefix_tokens == tokens
        }) {
            if let Some(entry) = self.entries.remove(pos) {
                self.entries.push_back(entry);
            }
            return true;
        }
        false
    }

    fn insert_entry(&mut self, entry: PrefixSnapshot<B>) {
        while self.entries.len() >= self.max_slots {
            self.entries.pop_front();
            self.evictions += 1;
        }
        self.entries.push_back(entry);
    }

    fn restore_longest_prefix_inner(
        &mut self,
        dev: &B,
        mamba2_ops: Option<&SharedMamba2Ops<B>>,
        prompt_tokens: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<usize> {
        if self.max_slots == 0 || prompt_tokens.len() <= 1 {
            self.misses += 1;
            return Ok(0);
        }
        let precision = cache.precision();
        let ssm_precision = cache.ssm_precision();
        let best_idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.precision == precision
                    && e.ssm_precision == ssm_precision
                    && !e.prefix_tokens.is_empty()
                    && e.prefix_tokens.len() < prompt_tokens.len()
                    && e.prefix_tokens.len() <= cache.max_context()
                    && prompt_tokens.starts_with(&e.prefix_tokens)
            })
            .max_by_key(|(_, e)| e.prefix_tokens.len())
            .map(|(i, _)| i);

        let Some(idx) = best_idx else {
            self.misses += 1;
            return Ok(0);
        };

        let Some(entry) = self.entries.remove(idx) else {
            self.misses += 1;
            return Ok(0);
        };
        let restore_res = apply_snapshot_to_cache(dev, mamba2_ops, &entry, cache);
        let restored_len = entry.prefix_tokens.len();
        self.entries.push_back(entry);

        match restore_res {
            Ok(()) => {
                self.hits += 1;
                Ok(restored_len)
            }
            Err(err) => {
                let _ = cache.reset(dev);
                Err(err)
            }
        }
    }
}

fn apply_snapshot_to_cache<B: Backend>(
    dev: &B,
    mamba2_ops: Option<&SharedMamba2Ops<B>>,
    snap: &PrefixSnapshot<B>,
    cache: &mut NemotronCache<B>,
) -> Result<()> {
    match &snap.payload {
        SnapshotPayload::Device {
            buf,
            mamba_conv,
            mamba_ssm,
            mamba_ssm_scales,
            attn_kv,
        } => {
            if mamba_conv.len() != cache.mamba_slots().len()
                || attn_kv.len() != cache.attn_slots().len()
            {
                return Err(NemotronError::InvalidArgument(
                    "prefix snapshot slot geometry mismatch".to_owned(),
                ));
            }
            if let Some(ops) = mamba2_ops {
                let mut enc = dev.begin(BatchOptions {
                    concurrent: true,
                    caller_keeps_alive: true,
                })?;
                for (((slot, &c_span), &s_span), &sc_span_opt) in cache
                    .mamba_slots()
                    .iter()
                    .zip(mamba_conv.iter())
                    .zip(mamba_ssm.iter())
                    .zip(mamba_ssm_scales.iter())
                {
                    if c_span.len > 0 {
                        ops.copy_bytes_u32(
                            &mut enc,
                            buf.slice(c_span.offset, c_span.len)?,
                            slot.active_conv_buf().slice(0, c_span.len)?,
                            c_span.len,
                        )?;
                    }
                    if s_span.len > 0 {
                        ops.copy_bytes_u32(
                            &mut enc,
                            buf.slice(s_span.offset, s_span.len)?,
                            slot.ssm_state().data_buf().slice(0, s_span.len)?,
                            s_span.len,
                        )?;
                    }
                    if let (Some(sc_buf), Some(sc_span)) =
                        (slot.ssm_state().scales_buf(), sc_span_opt)
                        && sc_span.len > 0
                    {
                        ops.copy_bytes_u32(
                            &mut enc,
                            buf.slice(sc_span.offset, sc_span.len)?,
                            sc_buf.slice(0, sc_span.len)?,
                            sc_span.len,
                        )?;
                    }
                }
                for (slot, &kv_span) in cache.attn_slots().iter().zip(attn_kv.iter()) {
                    match (slot, kv_span) {
                        (
                            AttnLayerCache::Bf16 { k, v },
                            DeviceAttnKvSpan::Bf16 { k: ks, v: vs },
                        ) => {
                            if ks.len > 0 {
                                ops.copy_bytes_u32(
                                    &mut enc,
                                    buf.slice(ks.offset, ks.len)?,
                                    k.slice(0, ks.len)?,
                                    ks.len,
                                )?;
                                ops.copy_bytes_u32(
                                    &mut enc,
                                    buf.slice(vs.offset, vs.len)?,
                                    v.slice(0, vs.len)?,
                                    vs.len,
                                )?;
                            }
                        }
                        (
                            AttnLayerCache::RotQ4 {
                                k_packed,
                                k_meta,
                                v_packed,
                                v_meta,
                                ..
                            },
                            DeviceAttnKvSpan::RotQ4 {
                                k_packed: kp,
                                k_meta: km,
                                v_packed: vp,
                                v_meta: vm,
                            },
                        ) => {
                            if kp.len > 0 {
                                ops.copy_bytes_u32(
                                    &mut enc,
                                    buf.slice(kp.offset, kp.len)?,
                                    k_packed.slice(0, kp.len)?,
                                    kp.len,
                                )?;
                                ops.copy_bytes_u32(
                                    &mut enc,
                                    buf.slice(km.offset, km.len)?,
                                    k_meta.slice(0, km.len)?,
                                    km.len,
                                )?;
                                ops.copy_bytes_u32(
                                    &mut enc,
                                    buf.slice(vp.offset, vp.len)?,
                                    v_packed.slice(0, vp.len)?,
                                    vp.len,
                                )?;
                                ops.copy_bytes_u32(
                                    &mut enc,
                                    buf.slice(vm.offset, vm.len)?,
                                    v_meta.slice(0, vm.len)?,
                                    vm.len,
                                )?;
                            }
                        }
                        _ => {
                            return Err(NemotronError::InvalidArgument(
                                "prefix snapshot KV precision mismatch".to_owned(),
                            ));
                        }
                    }
                }
                enc.commit_and_wait()?;
            } else {
                // Fallback when caller invoked host restore on a device-resident entry.
                let mut bounce = Vec::new();
                let mut copy_via_host = |src_span: SliceSpan, dst: &mut B::Buffer| -> Result<()> {
                    if src_span.len == 0 {
                        return Ok(());
                    }
                    bounce.resize(src_span.len, 0u8);
                    dev.read_device_bytes_at(buf, src_span.offset, &mut bounce)?;
                    dev.write_device_bytes_at(dst, 0, &bounce)?;
                    Ok(())
                };
                for (((slot, &c_span), &s_span), &sc_span_opt) in cache
                    .mamba_slots_mut()
                    .iter_mut()
                    .zip(mamba_conv.iter())
                    .zip(mamba_ssm.iter())
                    .zip(mamba_ssm_scales.iter())
                {
                    copy_via_host(c_span, slot.active_conv_buf_mut())?;
                    copy_via_host(s_span, slot.ssm_state_mut().data_buf_mut())?;
                    if let (Some(sc_buf), Some(sc_span)) =
                        (slot.ssm_state_mut().scales_buf_mut(), sc_span_opt)
                    {
                        copy_via_host(sc_span, sc_buf)?;
                    }
                }
                for (slot, &kv_span) in cache.attn_slots_mut().iter_mut().zip(attn_kv.iter()) {
                    match (slot, kv_span) {
                        (
                            AttnLayerCache::Bf16 { k, v },
                            DeviceAttnKvSpan::Bf16 { k: ks, v: vs },
                        ) => {
                            copy_via_host(ks, k)?;
                            copy_via_host(vs, v)?;
                        }
                        (
                            AttnLayerCache::RotQ4 {
                                k_packed,
                                k_meta,
                                v_packed,
                                v_meta,
                                ..
                            },
                            DeviceAttnKvSpan::RotQ4 {
                                k_packed: kp,
                                k_meta: km,
                                v_packed: vp,
                                v_meta: vm,
                            },
                        ) => {
                            copy_via_host(kp, k_packed)?;
                            copy_via_host(km, k_meta)?;
                            copy_via_host(vp, v_packed)?;
                            copy_via_host(vm, v_meta)?;
                        }
                        _ => {
                            return Err(NemotronError::InvalidArgument(
                                "prefix snapshot KV precision mismatch".to_owned(),
                            ));
                        }
                    }
                }
            }
        }
        SnapshotPayload::Host {
            mamba_conv,
            mamba_ssm,
            mamba_ssm_scales,
            attn_kv,
        } => {
            if mamba_conv.len() != cache.mamba_slots().len()
                || attn_kv.len() != cache.attn_slots().len()
            {
                return Err(NemotronError::InvalidArgument(
                    "prefix snapshot slot geometry mismatch".to_owned(),
                ));
            }
            for (((slot, conv_bytes), ssm_bytes), sc_bytes_opt) in cache
                .mamba_slots_mut()
                .iter_mut()
                .zip(mamba_conv.iter())
                .zip(mamba_ssm.iter())
                .zip(mamba_ssm_scales.iter())
            {
                dev.write_device_bytes_at(slot.active_conv_buf_mut(), 0, conv_bytes)?;
                dev.write_device_bytes_at(slot.ssm_state_mut().data_buf_mut(), 0, ssm_bytes)?;
                if let (Some(sc_buf), Some(sc_bytes)) =
                    (slot.ssm_state_mut().scales_buf_mut(), sc_bytes_opt)
                {
                    dev.write_device_bytes_at(sc_buf, 0, sc_bytes)?;
                }
            }
            for (slot, kv_snap) in cache.attn_slots_mut().iter_mut().zip(attn_kv.iter()) {
                match (slot, kv_snap) {
                    (AttnLayerCache::Bf16 { k, v }, HostAttnKvSlice::Bf16 { k_bytes, v_bytes }) => {
                        dev.write_device_bytes_at(k, 0, k_bytes)?;
                        dev.write_device_bytes_at(v, 0, v_bytes)?;
                    }
                    (
                        AttnLayerCache::RotQ4 {
                            k_packed,
                            k_meta,
                            v_packed,
                            v_meta,
                            ..
                        },
                        HostAttnKvSlice::RotQ4 {
                            k_packed: kp,
                            k_meta: km,
                            v_packed: vp,
                            v_meta: vm,
                        },
                    ) => {
                        dev.write_device_bytes_at(k_packed, 0, kp)?;
                        dev.write_device_bytes_at(k_meta, 0, km)?;
                        dev.write_device_bytes_at(v_packed, 0, vp)?;
                        dev.write_device_bytes_at(v_meta, 0, vm)?;
                    }
                    _ => {
                        return Err(NemotronError::InvalidArgument(
                            "prefix snapshot KV precision mismatch".to_owned(),
                        ));
                    }
                }
            }
        }
    }

    cache.set_committed_tokens(&snap.prefix_tokens);
    Ok(())
}

/// Computes canonical `blake3` hash over a token sequence.
#[must_use]
pub fn hash_tokens(tokens: &[u32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for &t in tokens {
        h.update(&t.to_le_bytes());
    }
    *h.finalize().as_bytes()
}
