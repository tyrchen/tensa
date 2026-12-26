//! Logical-slot KV and 4-way SConv rolling state cache with atomic transaction staging and
//! rollback for `tensa-inkling2` (`clade:DES-525` §4.3 & §4.4).
//!
//! Indexed strictly by [`CacheSlotIdx`] (never [`crate::schedule::PhysLayerIdx`]) so loop passes
//! `0..num_passes` never alias each other's KV or convolution states.

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};

use crate::{
    config::Inkling2TextConfig,
    error::{Inkling2Error, Result},
    kernels::Inkling2Kernels,
    schedule::{CacheSlotIdx, LoopedSchedule},
};

/// Single-slot KV buffers (`[max_seq_len, n_kv_heads, head_dim]` BF16).
#[derive(Debug)]
#[non_exhaustive]
pub struct KvSlot<B: Backend> {
    /// Key cache buffer.
    pub k: B::Buffer,
    /// Value cache buffer.
    pub v: B::Buffer,
}

/// 4-way FP32 SConv rolling history for one logical slot (`k`, `v`, `post_attn`, `post_mlp`),
/// packed contiguously as `(kernel_size - 1) * (2 * kv_dim + 2 * hidden_dim)` floats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct SlotConvOffsets {
    /// Byte offset of `k_sconv` state (`(K - 1) * kv_dim` f32).
    pub k_off: usize,
    /// Byte offset of `v_sconv` state (`(K - 1) * kv_dim` f32).
    pub v_off: usize,
    /// Byte offset of `post_attn_sconv` state (`(K - 1) * hidden_dim` f32).
    pub post_attn_off: usize,
    /// Byte offset of `post_mlp_sconv` state (`(K - 1) * hidden_dim` f32).
    pub post_mlp_off: usize,
    /// Byte size of `k_sconv` or `v_sconv` state.
    pub kv_bytes: usize,
    /// Byte size of `post_attn` or `post_mlp` state.
    pub hidden_bytes: usize,
    /// Total bytes per logical slot.
    pub slot_bytes: usize,
}

impl SlotConvOffsets {
    /// Computes checked byte offsets for one logical slot's 4 SConv states.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on arithmetic overflow.
    pub fn try_from_config(cfg: &Inkling2TextConfig) -> Result<Self> {
        let hist = cfg.sconv_kernel_size.saturating_sub(1);
        let kv_dim = cfg
            .num_key_value_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| Inkling2Error::InvalidArgs("kv_dim overflow".to_owned()))?;
        let kv_bytes = hist
            .checked_mul(kv_dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| Inkling2Error::InvalidArgs("kv SConv byte size overflow".to_owned()))?;
        let hidden_bytes = hist
            .checked_mul(cfg.hidden_size)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                Inkling2Error::InvalidArgs("hidden SConv byte size overflow".to_owned())
            })?;
        let two_kv = kv_bytes
            .checked_mul(2)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv offset overflow".to_owned()))?;
        let post_mlp_off = two_kv
            .checked_add(hidden_bytes)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv offset overflow".to_owned()))?;
        let slot_bytes = post_mlp_off
            .checked_add(hidden_bytes)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv slot_bytes overflow".to_owned()))?;
        Ok(Self {
            k_off: 0,
            v_off: kv_bytes,
            post_attn_off: two_kv,
            post_mlp_off,
            kv_bytes,
            hidden_bytes,
            slot_bytes,
        })
    }
}

/// Geometry fingerprint binding a [`LoopedStateCache`] to the exact model config that allocated it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CacheGeometry {
    num_slots: usize,
    n_kv_heads: usize,
    head_dim: usize,
    hidden_size: usize,
    sconv_kernel_size: usize,
}

impl CacheGeometry {
    const fn from_cfg(cfg: &Inkling2TextConfig, schedule: &LoopedSchedule) -> Self {
        Self {
            num_slots: schedule.num_cache_slots(),
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            hidden_size: cfg.hidden_size,
            sconv_kernel_size: cfg.sconv_kernel_size,
        }
    }
}

/// Full mutable inference state for one sequence across all `total_logical_layers` cache slots.
///
/// `committed_len` is the single source of truth governing KV write offsets, attention ranges,
/// and position IDs (`clade:DES-525` §4.4). Forward passes stage SConv updates into `conv_staging`
/// and atomically swap into `conv_active` upon completion so mid-forward errors leave zero torn
/// state.
#[derive(Debug)]
pub struct LoopedStateCache<B: Backend> {
    kv_slots: Vec<KvSlot<B>>,
    conv_active: B::Buffer,
    conv_staging: B::Buffer,
    conv_checkpoint: B::Buffer,
    conv_offsets: SlotConvOffsets,
    total_conv_bytes: usize,
    geometry: CacheGeometry,
    max_seq_len: usize,
    committed_len: usize,
    checkpoint_len: Option<usize>,
}

impl<B: Backend> LoopedStateCache<B> {
    /// Allocates zero-initialized KV and 4-way SConv state buffers for `max_seq_len` tokens.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on invalid `max_seq_len`/overflow or propagates GPU
    /// allocation errors.
    pub fn allocate(
        dev: &B,
        cfg: &Inkling2TextConfig,
        schedule: &LoopedSchedule,
        max_seq_len: usize,
    ) -> Result<Self> {
        cfg.validate()?;
        if max_seq_len == 0 || max_seq_len > cfg.model_max_length {
            return Err(Inkling2Error::InvalidArgs(format!(
                "max_seq_len {max_seq_len} must be in 1..={}",
                cfg.model_max_length
            )));
        }
        let geometry = CacheGeometry::from_cfg(cfg, schedule);
        let kv_bytes_per_slot = max_seq_len
            .checked_mul(cfg.num_key_value_heads)
            .and_then(|v| v.checked_mul(cfg.head_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Inkling2Error::InvalidArgs("KV cache size overflow".to_owned()))?;

        let mut kv_slots = Vec::with_capacity(geometry.num_slots);
        for _ in 0..geometry.num_slots {
            let k = dev.alloc_zeroed_buffer(kv_bytes_per_slot, Placement::Device)?;
            let v = dev.alloc_zeroed_buffer(kv_bytes_per_slot, Placement::Device)?;
            kv_slots.push(KvSlot { k, v });
        }

        let conv_offsets = SlotConvOffsets::try_from_config(cfg)?;
        let total_conv_bytes = conv_offsets
            .slot_bytes
            .checked_mul(geometry.num_slots)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv state size overflow".to_owned()))?;
        let alloc_bytes = total_conv_bytes.max(64);
        let conv_active = dev.alloc_zeroed_buffer(alloc_bytes, Placement::Device)?;
        let conv_staging = dev.alloc_zeroed_buffer(alloc_bytes, Placement::Device)?;
        let conv_checkpoint = dev.alloc_zeroed_buffer(alloc_bytes, Placement::Device)?;

        Ok(Self {
            kv_slots,
            conv_active,
            conv_staging,
            conv_checkpoint,
            conv_offsets,
            total_conv_bytes,
            geometry,
            max_seq_len,
            committed_len: 0,
            checkpoint_len: None,
        })
    }

    /// Number of tokens currently committed in this cache (single source of truth).
    #[inline]
    #[must_use]
    pub const fn committed_len(&self) -> usize {
        self.committed_len
    }

    /// Maximum sequence length capacity allocated for this cache.
    #[inline]
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Verifies that this cache was allocated for a model with matching geometry.
    pub(crate) fn check_geometry(
        &self,
        cfg: &Inkling2TextConfig,
        schedule: &LoopedSchedule,
    ) -> Result<()> {
        let expected = CacheGeometry::from_cfg(cfg, schedule);
        if self.geometry != expected {
            return Err(Inkling2Error::InvalidArgs(format!(
                "cache geometry {:?} does not match model geometry {:?}",
                self.geometry, expected
            )));
        }
        Ok(())
    }

    /// Returns the KV slot buffers for `slot`.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] if `slot` is out of range.
    pub fn kv_slot(&self, slot: CacheSlotIdx) -> Result<&KvSlot<B>> {
        self.kv_slots.get(slot.as_usize()).ok_or_else(|| {
            Inkling2Error::InvalidArgs(format!("cache slot {:?} out of range", slot))
        })
    }

    fn conv_view_in<'a>(
        &'a self,
        buf: &'a B::Buffer,
        slot: CacheSlotIdx,
        cid: u8,
    ) -> Result<B::View<'a>> {
        let s = slot.as_usize();
        if s >= self.geometry.num_slots {
            return Err(Inkling2Error::InvalidArgs(format!(
                "cache slot {:?} out of range",
                slot
            )));
        }
        let base = s
            .checked_mul(self.conv_offsets.slot_bytes)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv slot offset overflow".to_owned()))?;
        let (rel, len) = match cid {
            0 => (self.conv_offsets.k_off, self.conv_offsets.kv_bytes),
            1 => (self.conv_offsets.v_off, self.conv_offsets.kv_bytes),
            2 => (
                self.conv_offsets.post_attn_off,
                self.conv_offsets.hidden_bytes,
            ),
            3 => (
                self.conv_offsets.post_mlp_off,
                self.conv_offsets.hidden_bytes,
            ),
            _ => {
                return Err(Inkling2Error::InvalidArgs(format!(
                    "invalid SConv state index {cid} (expected 0..4)"
                )));
            }
        };
        let off = base
            .checked_add(rel)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv slice offset overflow".to_owned()))?;
        Ok(buf.slice(off, len)?)
    }

    /// Returns a bounds-checked device view for one of the 4 active SConv states (`cid in 0..4`)
    /// of `slot`.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on invalid slot or `cid`.
    pub fn conv_state_view(&self, slot: CacheSlotIdx, cid: u8) -> Result<B::View<'_>> {
        self.conv_view_in(&self.conv_active, slot, cid)
    }

    /// Returns a bounds-checked device view into the transaction staging SConv buffer.
    pub(crate) fn conv_staging_view(&self, slot: CacheSlotIdx, cid: u8) -> Result<B::View<'_>> {
        self.conv_view_in(&self.conv_staging, slot, cid)
    }

    /// Returns the total active SConv float count and whole-buffer views for transaction staging.
    pub(crate) fn conv_staging_copy_views(&self) -> (B::View<'_>, B::View<'_>, usize) {
        (
            self.conv_active.view(),
            self.conv_staging.view(),
            self.total_conv_bytes / 4,
        )
    }

    /// Atomically publishes staged SConv state into `conv_active` and advances `committed_len`.
    pub(crate) fn commit_staging_and_advance(&mut self, delta: usize) -> Result<()> {
        let next = self
            .committed_len
            .checked_add(delta)
            .ok_or_else(|| Inkling2Error::InvalidArgs("committed_len overflow".to_owned()))?;
        if next > self.max_seq_len {
            return Err(Inkling2Error::InvalidArgs(format!(
                "committed_len {next} exceeds max_seq_len {}",
                self.max_seq_len
            )));
        }
        std::mem::swap(&mut self.conv_active, &mut self.conv_staging);
        self.committed_len = next;
        Ok(())
    }

    /// Advances `committed_len` after a forward pass succeeds on GPU.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] if advancing would exceed `max_seq_len`.
    pub fn advance(&mut self, delta: usize) -> Result<()> {
        let next = self
            .committed_len
            .checked_add(delta)
            .ok_or_else(|| Inkling2Error::InvalidArgs("committed_len overflow".to_owned()))?;
        if next > self.max_seq_len {
            return Err(Inkling2Error::InvalidArgs(format!(
                "committed_len {next} exceeds max_seq_len {}",
                self.max_seq_len
            )));
        }
        self.committed_len = next;
        Ok(())
    }

    /// Snapshots `committed_len` and all 48 slots of SConv rolling state on GPU for atomic
    /// transaction / speculative-decode rollback (`clade:DES-525` §4.4).
    ///
    /// Invalidates any previous snapshot before writing so a mid-copy failure can never leave a
    /// torn checkpoint paired with an older length.
    ///
    /// # Errors
    ///
    /// Propagates GPU copy errors.
    pub fn snapshot(&mut self, dev: &B, kernels: &Inkling2Kernels<B>) -> Result<()> {
        self.checkpoint_len = None;
        let total_floats = self.total_conv_bytes / 4;
        let mut batch = dev.begin_batch()?;
        kernels.copy_f32(
            &mut batch,
            self.conv_active.view(),
            self.conv_checkpoint.view(),
            total_floats,
        )?;
        batch.commit_and_wait()?;
        self.checkpoint_len = Some(self.committed_len);
        Ok(())
    }

    /// Atomically rolls back both `committed_len` and all 48 SConv states to the last
    /// [`Self::snapshot`], leaving zero ghost SConv residue.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] when no snapshot exists, or propagates GPU errors.
    pub fn rollback_to_snapshot(&mut self, dev: &B, kernels: &Inkling2Kernels<B>) -> Result<()> {
        let saved_len = self.checkpoint_len.ok_or_else(|| {
            Inkling2Error::InvalidArgs("cannot rollback: no active cache snapshot".to_owned())
        })?;
        let total_floats = self.total_conv_bytes / 4;
        let mut batch = dev.begin_batch()?;
        kernels.copy_f32(
            &mut batch,
            self.conv_checkpoint.view(),
            self.conv_active.view(),
            total_floats,
        )?;
        batch.commit_and_wait()?;
        self.committed_len = saved_len;
        Ok(())
    }

    /// Resets the cache to empty (`committed_len = 0`, all 48 SConv active/staging/checkpoint
    /// states zeroed, snapshot cleared) so the cache can be safely reused for a fresh session.
    ///
    /// # Errors
    ///
    /// Propagates buffer zeroing errors.
    pub fn reset(&mut self, dev: &B) -> Result<()> {
        self.committed_len = 0;
        self.checkpoint_len = None;
        dev.zero_buffer(&mut self.conv_active)?;
        dev.zero_buffer(&mut self.conv_staging)?;
        dev.zero_buffer(&mut self.conv_checkpoint)?;
        Ok(())
    }

    /// Total GPU memory footprint in bytes (KV + active/staging/checkpoint SConv buffers).
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        let kv: u64 = self
            .kv_slots
            .iter()
            .map(|s| (s.k.len_bytes() + s.v.len_bytes()) as u64)
            .sum();
        kv + self.conv_active.len_bytes() as u64
            + self.conv_staging.len_bytes() as u64
            + self.conv_checkpoint.len_bytes() as u64
    }
}
