//! Logical-slot KV and 4-way SConv rolling state cache with atomic rollback for `tensa-inkling2`
//! (`clade:DES-525` §4.3 & §4.4).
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
pub struct KvSlot<B: Backend> {
    /// Key cache buffer.
    pub k: B::Buffer,
    /// Value cache buffer.
    pub v: B::Buffer,
}

/// 4-way FP32 SConv rolling history for one logical slot (`k`, `v`, `post_attn`, `post_mlp`),
/// packed contiguously as `(kernel_size - 1) * (2 * kv_dim + 2 * hidden_dim)` floats.
#[derive(Debug)]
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
    /// Computes exact byte offsets for one logical slot's 4 SConv states.
    #[must_use]
    pub fn from_config(cfg: &Inkling2TextConfig) -> Self {
        let hist = cfg.sconv_kernel_size.saturating_sub(1);
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let kv_bytes = hist * kv_dim * 4;
        let hidden_bytes = hist * cfg.hidden_size * 4;
        let k_off = 0;
        let v_off = kv_bytes;
        let post_attn_off = 2 * kv_bytes;
        let post_mlp_off = 2 * kv_bytes + hidden_bytes;
        let slot_bytes = 2 * kv_bytes + 2 * hidden_bytes;
        Self {
            k_off,
            v_off,
            post_attn_off,
            post_mlp_off,
            kv_bytes,
            hidden_bytes,
            slot_bytes,
        }
    }
}

/// Full mutable inference state for one sequence across all `total_logical_layers` cache slots.
///
/// `committed_len` is the single source of truth governing KV write offsets, attention ranges,
/// and position IDs (`clade:DES-525` §4.4).
#[derive(Debug)]
pub struct LoopedStateCache<B: Backend> {
    kv_slots: Vec<KvSlot<B>>,
    conv_active: B::Buffer,
    conv_checkpoint: B::Buffer,
    conv_offsets: SlotConvOffsets,
    max_seq_len: usize,
    committed_len: usize,
    checkpoint_len: Option<usize>,
    num_slots: usize,
}

impl<B: Backend> LoopedStateCache<B> {
    /// Allocates zero-initialized KV and 4-way SConv state buffers for `max_seq_len` tokens.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on zero `max_seq_len` or propagates GPU allocation
    /// errors.
    pub fn allocate(
        dev: &B,
        cfg: &Inkling2TextConfig,
        schedule: &LoopedSchedule,
        max_seq_len: usize,
    ) -> Result<Self> {
        if max_seq_len == 0 || max_seq_len > cfg.model_max_length {
            return Err(Inkling2Error::InvalidArgs(format!(
                "max_seq_len {max_seq_len} must be in 1..={}",
                cfg.model_max_length
            )));
        }
        let num_slots = schedule.num_cache_slots();
        let kv_bytes_per_slot = max_seq_len
            .checked_mul(cfg.num_key_value_heads)
            .and_then(|v| v.checked_mul(cfg.head_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Inkling2Error::InvalidArgs("KV cache size overflow".to_owned()))?;

        let mut kv_slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            let k = dev.alloc_zeroed_buffer(kv_bytes_per_slot, Placement::Device)?;
            let v = dev.alloc_zeroed_buffer(kv_bytes_per_slot, Placement::Device)?;
            kv_slots.push(KvSlot { k, v });
        }

        let conv_offsets = SlotConvOffsets::from_config(cfg);
        let total_conv_bytes = conv_offsets
            .slot_bytes
            .checked_mul(num_slots)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv state size overflow".to_owned()))?;
        let conv_active = dev.alloc_zeroed_buffer(total_conv_bytes.max(64), Placement::Device)?;
        let conv_checkpoint =
            dev.alloc_zeroed_buffer(total_conv_bytes.max(64), Placement::Device)?;

        Ok(Self {
            kv_slots,
            conv_active,
            conv_checkpoint,
            conv_offsets,
            max_seq_len,
            committed_len: 0,
            checkpoint_len: None,
            num_slots,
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

    /// Returns a bounds-checked device view for one of the 4 SConv states (`cid in 0..4`) of
    /// `slot`.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on invalid slot or `cid`.
    pub fn conv_state_view(&self, slot: CacheSlotIdx, cid: u8) -> Result<B::View<'_>> {
        let s = slot.as_usize();
        if s >= self.num_slots {
            return Err(Inkling2Error::InvalidArgs(format!(
                "cache slot {:?} out of range",
                slot
            )));
        }
        let base = s * self.conv_offsets.slot_bytes;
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
        Ok(self.conv_active.slice(base + rel, len)?)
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
    /// # Errors
    ///
    /// Propagates GPU copy errors.
    pub fn snapshot(&mut self, dev: &B, kernels: &Inkling2Kernels<B>) -> Result<()> {
        let total_floats = (self.num_slots * self.conv_offsets.slot_bytes) / 4;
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
        let total_floats = (self.num_slots * self.conv_offsets.slot_bytes) / 4;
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

    /// Resets the cache to empty (`committed_len = 0`, all 48 SConv states zeroed, snapshot
    /// cleared) so the cache can be safely reused for a fresh session.
    ///
    /// # Errors
    ///
    /// Propagates buffer zeroing errors.
    pub fn reset(&mut self, dev: &B) -> Result<()> {
        dev.zero_buffer(&mut self.conv_active)?;
        dev.zero_buffer(&mut self.conv_checkpoint)?;
        self.committed_len = 0;
        self.checkpoint_len = None;
        Ok(())
    }

    /// Total GPU memory footprint in bytes (KV + active & checkpoint SConv buffers).
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        let kv: u64 = self
            .kv_slots
            .iter()
            .map(|s| (s.k.len_bytes() + s.v.len_bytes()) as u64)
            .sum();
        kv + self.conv_active.len_bytes() as u64 + self.conv_checkpoint.len_bytes() as u64
    }
}
