//! Hybrid Mamba-2 recurrent state + 6-layer NoPE Attention KV cache (BF16 or 4-bit Hadamard
//! Rotated KV) for `tensa-nemotron` (`clade:RFC-160`).
//!
//! Indexed strictly by strongly typed [`MambaSlotIdx`] and [`AttnSlotIdx`] so Mamba-2 and
//! Attention layers can never alias. Mamba Conv1d states are double-buffered (`[2]`) so multi-token
//! Conv1d updates are race-free without an intra-encoder copy.
#![forbid(unsafe_code)]

use tensa_core::{Backend, DeviceBuffer, Placement};
use tensa_ops::{is_valid_kv_rot_head_dim, kv_rot_4b_group_size};

use crate::{
    config::{AttnSlotIdx, MambaSlotIdx, NemotronConfig, NemotronSchedule},
    error::{NemotronError, Result},
};

/// KV cache precision policy for the 6 NoPE attention layers.
///
/// The 23 Mamba-2 recurrent states always remain fixed-size (`conv_state` BF16 + `ssm_state` FP32,
/// ~46.8 MiB total for `Cascade-3-30B-A3B`) independent of context length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum NemotronKvPrecision {
    /// Lossless BF16 KV cache (`6 KiB/token` across all 6 attention layers).
    #[default]
    Bf16,
    /// 4-bit Walsh-Hadamard rotated KV cache (`~1.6 KiB/token` via `SharedKvRotOps`).
    RotQ4,
}

/// Per-Mamba-slot recurrent state (fixed size regardless of context length).
#[derive(Debug)]
pub struct MambaLayerState<B: Backend> {
    /// Double-buffered depthwise Conv1d rolling window (`[conv_dim, conv_k - 1]` BF16 each).
    conv_state: [B::Buffer; 2],
    /// Index (`0` or `1`) of the currently valid Conv1d state buffer.
    conv_active: usize,
    /// FP32 SSM recurrent state (`[mamba_num_heads, mamba_head_dim, ssm_state_size]` F32).
    pub ssm_state_f32: B::Buffer,
}

impl<B: Backend> MambaLayerState<B> {
    /// Borrowed view of the active Conv1d rolling window (input to `conv1d_silu_bf16`).
    #[must_use]
    pub fn conv_prev_view(&self) -> B::View<'_> {
        self.conv_state[self.conv_active].view()
    }

    /// Borrowed view of the inactive Conv1d slot (output target for `conv1d_silu_bf16`).
    #[must_use]
    pub fn conv_next_view(&self) -> B::View<'_> {
        self.conv_state[1 - self.conv_active].view()
    }

    /// Returns `(prev_view, next_view)` simultaneously for `conv1d_silu_bf16`.
    #[must_use]
    pub fn conv_views(&self) -> (B::View<'_>, B::View<'_>) {
        (
            self.conv_state[self.conv_active].view(),
            self.conv_state[1 - self.conv_active].view(),
        )
    }

    /// Advances the active Conv1d buffer after encoding `conv1d_silu_bf16`.
    pub fn swap_conv(&mut self) {
        self.conv_active = 1 - self.conv_active;
    }

    /// Borrowed reference to the currently active Conv1d buffer.
    #[must_use]
    pub fn active_conv_buf(&self) -> &B::Buffer {
        &self.conv_state[self.conv_active]
    }

    /// Mutable reference to the currently active Conv1d buffer.
    #[must_use]
    pub fn active_conv_buf_mut(&mut self) -> &mut B::Buffer {
        &mut self.conv_state[self.conv_active]
    }

    /// Total GPU bytes held by this Mamba slot.
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        (self.conv_state[0].len_bytes()
            + self.conv_state[1].len_bytes()
            + self.ssm_state_f32.len_bytes()) as u64
    }
}

/// Per-attention-slot KV storage (BF16 or 4-bit Walsh-Hadamard rotated).
#[derive(Debug)]
#[non_exhaustive]
pub enum AttnLayerCache<B: Backend> {
    /// Lossless contiguous BF16 KV (`[max_context, n_kv_heads, head_dim]` BF16).
    Bf16 {
        /// Key cache.
        k: B::Buffer,
        /// Value cache.
        v: B::Buffer,
    },
    /// 4-bit Hadamard rotated KV (`SharedKvRotOps` layout).
    RotQ4 {
        /// Packed 4-bit rotated keys (`[max_context, n_kv_heads, head_dim / 2]` u8).
        k_packed: B::Buffer,
        /// Per-group FP16 `(scale, min)` metadata (`[max_context, n_kv_heads, n_grps, 2]` f16).
        k_meta: B::Buffer,
        /// Packed 4-bit rotated values (`[max_context, n_kv_heads, head_dim / 2]` u8).
        v_packed: B::Buffer,
        /// Per-group FP16 `(scale, min)` metadata (`[max_context, n_kv_heads, n_grps, 2]` f16).
        v_meta: B::Buffer,
        /// Quantization group size (`min(32, head_dim)`).
        group_size: usize,
    },
}

impl<B: Backend> AttnLayerCache<B> {
    /// Total GPU bytes held by this attention KV slot.
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        match self {
            Self::Bf16 { k, v } => (k.len_bytes() + v.len_bytes()) as u64,
            Self::RotQ4 {
                k_packed,
                k_meta,
                v_packed,
                v_meta,
                ..
            } => {
                (k_packed.len_bytes()
                    + k_meta.len_bytes()
                    + v_packed.len_bytes()
                    + v_meta.len_bytes()) as u64
            }
        }
    }
}

/// Complete hybrid recurrent + KV state for one active `NemotronH` sequence.
#[derive(Debug)]
pub struct NemotronCache<B: Backend> {
    mamba: Vec<MambaLayerState<B>>,
    attn: Vec<AttnLayerCache<B>>,
    precision: NemotronKvPrecision,
    max_context: usize,
    seq_len: usize,
    committed_tokens: Vec<u32>,
    n_kv_heads: usize,
    head_dim: usize,
}

impl<B: Backend> NemotronCache<B> {
    /// Allocates zero-initialized Mamba-2 states and Attention KV caches for `max_context` tokens.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] if `max_context == 0` or `RotQ4` is requested
    /// with an incompatible `head_dim`, or propagates GPU allocation failures.
    pub fn new(
        dev: &B,
        cfg: &NemotronConfig,
        schedule: &NemotronSchedule,
        max_context: usize,
        precision: NemotronKvPrecision,
    ) -> Result<Self> {
        if max_context == 0 {
            return Err(NemotronError::InvalidArgument(
                "max_context must be >= 1".to_owned(),
            ));
        }
        if precision == NemotronKvPrecision::RotQ4 && !is_valid_kv_rot_head_dim(cfg.head_dim) {
            return Err(NemotronError::InvalidArgument(format!(
                "RotQ4 KV requires power-of-two head_dim in 16..=256, got {}",
                cfg.head_dim
            )));
        }

        let conv_hist = cfg.conv_kernel.saturating_sub(1);
        let conv_bytes = (cfg.mamba_conv_dim() * conv_hist * 2).max(64);
        let ssm_bytes = (cfg.mamba_num_heads * cfg.mamba_head_dim * cfg.ssm_state_size * 4).max(64);

        let mut mamba = Vec::with_capacity(schedule.num_mamba);
        for _ in 0..schedule.num_mamba {
            mamba.push(MambaLayerState {
                conv_state: [
                    dev.alloc_zeroed_buffer(conv_bytes, Placement::Device)?,
                    dev.alloc_zeroed_buffer(conv_bytes, Placement::Device)?,
                ],
                conv_active: 0,
                ssm_state_f32: dev.alloc_zeroed_buffer(ssm_bytes, Placement::Device)?,
            });
        }

        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let mut attn = Vec::with_capacity(schedule.num_attention);
        for _ in 0..schedule.num_attention {
            match precision {
                NemotronKvPrecision::Bf16 => {
                    let kv_bytes = max_context
                        .checked_mul(n_kv)
                        .and_then(|v| v.checked_mul(hd))
                        .and_then(|v| v.checked_mul(2))
                        .ok_or_else(|| {
                            NemotronError::InvalidArgument("BF16 KV byte size overflow".to_owned())
                        })?;
                    attn.push(AttnLayerCache::Bf16 {
                        k: dev.alloc_zeroed_buffer(kv_bytes, Placement::Device)?,
                        v: dev.alloc_zeroed_buffer(kv_bytes, Placement::Device)?,
                    });
                }
                NemotronKvPrecision::RotQ4 => {
                    let gs = kv_rot_4b_group_size(hd);
                    let n_grps = hd / gs;
                    let pk_bytes = max_context
                        .checked_mul(n_kv)
                        .and_then(|v| v.checked_mul(hd / 2))
                        .ok_or_else(|| {
                            NemotronError::InvalidArgument("RotQ4 packed size overflow".to_owned())
                        })?;
                    let meta_bytes = max_context
                        .checked_mul(n_kv)
                        .and_then(|v| v.checked_mul(n_grps))
                        .and_then(|v| v.checked_mul(4))
                        .ok_or_else(|| {
                            NemotronError::InvalidArgument("RotQ4 meta size overflow".to_owned())
                        })?;
                    attn.push(AttnLayerCache::RotQ4 {
                        k_packed: dev.alloc_zeroed_buffer(pk_bytes, Placement::Device)?,
                        k_meta: dev.alloc_zeroed_buffer(meta_bytes, Placement::Device)?,
                        v_packed: dev.alloc_zeroed_buffer(pk_bytes, Placement::Device)?,
                        v_meta: dev.alloc_zeroed_buffer(meta_bytes, Placement::Device)?,
                        group_size: gs,
                    });
                }
            }
        }

        Ok(Self {
            mamba,
            attn,
            precision,
            max_context,
            seq_len: 0,
            committed_tokens: Vec::new(),
            n_kv_heads: n_kv,
            head_dim: hd,
        })
    }

    /// Resets the entire sequence state cleanly without reallocating GPU buffers.
    ///
    /// Zeroes all 23 Mamba-2 Conv1d and FP32 SSM states, resets `seq_len = 0`, and clears
    /// `committed_tokens` so no ghost state can leak across turns or sessions.
    ///
    /// # Errors
    ///
    /// Propagates GPU zero-fill errors.
    pub fn reset(&mut self, dev: &B) -> Result<()> {
        for m in &mut self.mamba {
            dev.zero_buffer(&mut m.conv_state[0])?;
            dev.zero_buffer(&mut m.conv_state[1])?;
            m.conv_active = 0;
            dev.zero_buffer(&mut m.ssm_state_f32)?;
        }
        self.seq_len = 0;
        self.committed_tokens.clear();
        Ok(())
    }

    /// Current committed token count in this cache.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Maximum supported context length in tokens.
    #[must_use]
    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    /// Active KV precision policy.
    #[must_use]
    pub const fn precision(&self) -> NemotronKvPrecision {
        self.precision
    }

    /// Committed token prefix currently represented by this cache.
    #[must_use]
    pub fn committed_tokens(&self) -> &[u32] {
        &self.committed_tokens
    }

    /// Borrowed Mamba-2 slot state.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] if `slot` is out of range.
    pub fn mamba_slot(&self, slot: MambaSlotIdx) -> Result<&MambaLayerState<B>> {
        self.mamba
            .get(slot.0)
            .ok_or_else(|| NemotronError::InvalidArgument(format!("invalid Mamba slot {slot:?}")))
    }

    /// Mutable Mamba-2 slot state.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] if `slot` is out of range.
    pub fn mamba_slot_mut(&mut self, slot: MambaSlotIdx) -> Result<&mut MambaLayerState<B>> {
        self.mamba
            .get_mut(slot.0)
            .ok_or_else(|| NemotronError::InvalidArgument(format!("invalid Mamba slot {slot:?}")))
    }

    /// Borrowed Attention KV slot.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] if `slot` is out of range.
    pub fn attn_slot(&self, slot: AttnSlotIdx) -> Result<&AttnLayerCache<B>> {
        self.attn
            .get(slot.0)
            .ok_or_else(|| NemotronError::InvalidArgument(format!("invalid Attn slot {slot:?}")))
    }

    /// Immutable slice of all Mamba states (used by prefix snapshot capture).
    #[must_use]
    pub fn mamba_slots(&self) -> &[MambaLayerState<B>] {
        &self.mamba
    }

    /// Mutable slice of all Mamba states (used by prefix snapshot restore).
    #[must_use]
    pub fn mamba_slots_mut(&mut self) -> &mut [MambaLayerState<B>] {
        &mut self.mamba
    }

    /// Immutable slice of all Attention KV slots (used by prefix snapshot capture).
    #[must_use]
    pub fn attn_slots(&self) -> &[AttnLayerCache<B>] {
        &self.attn
    }

    /// Mutable slice of all Attention KV slots (used by prefix snapshot restore).
    #[must_use]
    pub fn attn_slots_mut(&mut self) -> &mut [AttnLayerCache<B>] {
        &mut self.attn
    }

    /// Records `tokens` as committed after the corresponding GPU batch has completed.
    pub(crate) fn commit_tokens(&mut self, tokens: &[u32]) {
        self.seq_len += tokens.len();
        self.committed_tokens.extend_from_slice(tokens);
    }

    /// Overwrites `seq_len` and `committed_tokens` after an atomic prefix snapshot restore.
    pub fn set_committed_tokens(&mut self, tokens: &[u32]) {
        self.seq_len = tokens.len();
        self.committed_tokens.clear();
        self.committed_tokens.extend_from_slice(tokens);
    }

    /// Number of KV heads per attention layer.
    #[must_use]
    pub const fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    /// Per-head attention dimension.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Total GPU-resident bytes held by this cache (Mamba states + Attention KV).
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        let m: u64 = self.mamba.iter().map(MambaLayerState::memory_bytes).sum();
        let a: u64 = self.attn.iter().map(AttnLayerCache::memory_bytes).sum();
        m + a
    }
}
