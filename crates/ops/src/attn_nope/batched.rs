//! Pointer-table batched and CUDA-Graph-invariant devpos/devlen BF16 KV append and Split-KV
//! FlashDecoding on [`SharedNopeAttnOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, CommandList, DeviceView, KernelEncoder, Result};

use super::{
    NOPE_ATTN_MAX_BATCH, NOPE_ATTN_MAX_HEAD_DIM, NopeAttnParams, NopeKvAppendParams,
    SharedNopeAttnOps, check_len, checked_bytes,
};

impl<B: Backend> SharedNopeAttnOps<B> {
    /// Encodes pointer-table batched single-token KV append for `1..=16` BF16 slots in a single
    /// GPU launch when supported (CUDA). Returns `Ok(true)` if dispatched, `Ok(false)` to fall
    /// back to per-slot [`Self::kv_append_bf16`].
    ///
    /// Callers must keep all buffers referenced by `k_caches` and `v_caches` alive until `enc`
    /// completes.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_kv_append_batched_bf16(
        &self,
        enc: &mut B::Batch,
        k_in_all_bf16: B::View<'_>,
        v_in_all_bf16: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        start_positions: &[u32],
        capacities: &[u32],
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<bool> {
        const K: &str = "SharedNopeAttnOps::try_kv_append_batched_bf16";
        let Some(ref kernel) = self.kv_append_batched_bf16 else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0
            || b > NOPE_ATTN_MAX_BATCH
            || b != v_caches.len()
            || b != start_positions.len()
            || b != capacities.len()
            || n_kv_heads == 0
            || head_dim == 0
        {
            return Ok(false);
        }
        let in_need = checked_bytes(K, &[b, n_kv_heads, head_dim], 2)?;
        check_len(K, "k_in_all", k_in_all_bf16.len_bytes(), in_need)?;
        check_len(K, "v_in_all", v_in_all_bf16.len_bytes(), in_need)?;
        let mut k_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut v_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut spos = [0u32; NOPE_ATTN_MAX_BATCH];
        let mut caps = [0u32; NOPE_ATTN_MAX_BATCH];
        for i in 0..b {
            let cap_i = capacities[i] as usize;
            if (start_positions[i] as usize) >= cap_i {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("slot {i} start_pos >= capacity ({cap_i})"),
                });
            }
            let c_need = checked_bytes(K, &[cap_i, n_kv_heads, head_dim], 2)?;
            check_len(K, "k_cache", k_caches[i].len_bytes(), c_need)?;
            check_len(K, "v_cache", v_caches[i].len_bytes(), c_need)?;
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
            spos[i] = start_positions[i];
            caps[i] = capacities[i];
        }
        let p = NopeKvAppendParams {
            num_tokens: b as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: 0,
            capacity: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, k_in_all_bf16)?;
        enc.set_buffer(1, v_in_all_bf16)?;
        enc.set_bytes(2, &p)?;
        enc.set_bytes(3, &k_ptrs)?;
        enc.set_bytes(4, &v_ptrs)?;
        enc.set_bytes(5, &spos)?;
        enc.set_bytes(6, &caps)?;
        enc.dispatch_threadgroups(((n_kv_heads * head_dim).div_ceil(64), b, 1), (64, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched Split-KV FlashDecoding (Pass 1 + barrier + Pass 2) for
    /// `1..=16` BF16 decode slots in 2 total launches instead of `2 * B` launches when supported
    /// (CUDA). Returns `Ok(true)` if dispatched, `Ok(false)` to fall back to per-slot waves.
    ///
    /// Callers must keep all buffers referenced by `k_caches` and `v_caches` alive until `enc`
    /// completes.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gqa_decode_splitkv_batched_bf16(
        &self,
        enc: &mut B::Batch,
        q_all_bf16: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        kv_lens: &[u32],
        partial_o_all_f32: B::View<'_>,
        partial_lse_all_f32: B::View<'_>,
        out_all_bf16: B::View<'_>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        num_splits: usize,
        max_splits: usize,
        scale: f32,
    ) -> Result<bool> {
        const K: &str = "SharedNopeAttnOps::try_gqa_decode_splitkv_batched_bf16";
        let (Some(p1), Some(p2)) = (
            &self.splitkv_batched_pass1_bf16,
            &self.splitkv_batched_pass2_bf16,
        ) else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0
            || b > NOPE_ATTN_MAX_BATCH
            || b != v_caches.len()
            || b != kv_lens.len()
            || num_splits == 0
            || num_splits > max_splits
            || head_dim == 0
            || head_dim > NOPE_ATTN_MAX_HEAD_DIM
            || n_heads == 0
            || n_kv_heads == 0
            || !n_heads.is_multiple_of(n_kv_heads)
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Ok(false);
        }
        check_len(
            K,
            "q_all",
            q_all_bf16.len_bytes(),
            checked_bytes(K, &[b, n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "out_all",
            out_all_bf16.len_bytes(),
            checked_bytes(K, &[b, n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "partial_o_all",
            partial_o_all_f32.len_bytes(),
            checked_bytes(K, &[b, n_heads, max_splits, head_dim], 4)?,
        )?;
        check_len(
            K,
            "partial_lse_all",
            partial_lse_all_f32.len_bytes(),
            checked_bytes(K, &[b, n_heads, max_splits, 2], 4)?,
        )?;

        let mut k_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut v_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut kvl_arr = [0u32; NOPE_ATTN_MAX_BATCH];
        for i in 0..b {
            let kvl = kv_lens[i] as usize;
            if kvl == 0 {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("slot {i} kv_len must be non-zero"),
                });
            }
            let c_need = checked_bytes(K, &[kvl, n_kv_heads, head_dim], 2)?;
            check_len(K, "k_cache", k_caches[i].len_bytes(), c_need)?;
            check_len(K, "v_cache", v_caches[i].len_bytes(), c_need)?;
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
            kvl_arr[i] = kv_lens[i];
        }
        let p = NopeAttnParams {
            q_len: b as u32,
            kv_len: 1,
            start_pos: 0,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            num_splits: num_splits as u32,
            group_size: 0,
            scale,
            pad0: max_splits as u32,
            pad1: 0,
            pad2: 0,
        };

        enc.set_kernel(p1)?;
        enc.set_buffer(0, q_all_bf16)?;
        enc.set_buffer(1, B::reborrow(partial_o_all_f32))?;
        enc.set_buffer(2, B::reborrow(partial_lse_all_f32))?;
        enc.set_bytes(3, &p)?;
        enc.set_bytes(4, &k_ptrs)?;
        enc.set_bytes(5, &v_ptrs)?;
        enc.set_bytes(6, &kvl_arr)?;
        enc.dispatch_threadgroups((n_heads, num_splits, b), (32, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(p2)?;
        enc.set_buffer(0, partial_o_all_f32)?;
        enc.set_buffer(1, partial_lse_all_f32)?;
        enc.set_buffer(2, out_all_bf16)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((n_heads, b, 1), (32, 1, 1))?;
        Ok(true)
    }

    /// Encodes CUDA-Graph-invariant batched single-token KV append reading per-slot `start_pos`
    /// from device-visible `start_pos_dev` (`[B]` `u32`), avoiding per-step
    /// `cuGraphExecKernelNodeSetParams` updates.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_kv_append_batched_devpos_bf16(
        &self,
        enc: &mut B::Batch,
        k_in_all_bf16: B::View<'_>,
        v_in_all_bf16: B::View<'_>,
        start_pos_dev: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        start_positions: &[u32],
        capacities: &[u32],
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<bool> {
        const K: &str = "SharedNopeAttnOps::try_kv_append_batched_devpos_bf16";
        let Some(ref kernel) = self.kv_append_batched_devpos_bf16 else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0
            || b > NOPE_ATTN_MAX_BATCH
            || b != v_caches.len()
            || b != start_positions.len()
            || b != capacities.len()
            || n_kv_heads == 0
            || head_dim == 0
        {
            return Ok(false);
        }
        let in_need = checked_bytes(K, &[b, n_kv_heads, head_dim], 2)?;
        check_len(K, "k_in_all", k_in_all_bf16.len_bytes(), in_need)?;
        check_len(K, "v_in_all", v_in_all_bf16.len_bytes(), in_need)?;
        check_len(
            K,
            "start_pos_dev",
            start_pos_dev.len_bytes(),
            checked_bytes(K, &[b], 4)?,
        )?;
        let mut k_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut v_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut caps = [0u32; NOPE_ATTN_MAX_BATCH];
        for i in 0..b {
            let cap_i = capacities[i] as usize;
            if (start_positions[i] as usize) >= cap_i {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("slot {i} start_pos >= capacity ({cap_i})"),
                });
            }
            let c_need = checked_bytes(K, &[cap_i, n_kv_heads, head_dim], 2)?;
            check_len(K, "k_cache", k_caches[i].len_bytes(), c_need)?;
            check_len(K, "v_cache", v_caches[i].len_bytes(), c_need)?;
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
            caps[i] = capacities[i];
        }
        let p = NopeKvAppendParams {
            num_tokens: b as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: 0,
            capacity: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, k_in_all_bf16)?;
        enc.set_buffer(1, v_in_all_bf16)?;
        enc.set_buffer(2, start_pos_dev)?;
        enc.set_bytes(3, &p)?;
        enc.set_bytes(4, &k_ptrs)?;
        enc.set_bytes(5, &v_ptrs)?;
        enc.set_bytes(6, &caps)?;
        enc.dispatch_threadgroups(((n_kv_heads * head_dim).div_ceil(64), b, 1), (64, 1, 1))?;
        Ok(true)
    }

    /// Encodes CUDA-Graph-invariant batched Split-KV FlashDecoding reading per-slot `kv_len`
    /// from device-visible `kv_lens_dev` (`[B]` `u32`), avoiding per-step
    /// `cuGraphExecKernelNodeSetParams` updates.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gqa_decode_splitkv_batched_devlen_bf16(
        &self,
        enc: &mut B::Batch,
        q_all_bf16: B::View<'_>,
        kv_lens_dev: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        kv_lens: &[u32],
        partial_o_all_f32: B::View<'_>,
        partial_lse_all_f32: B::View<'_>,
        out_all_bf16: B::View<'_>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        num_splits: usize,
        max_splits: usize,
        scale: f32,
    ) -> Result<bool> {
        const K: &str = "SharedNopeAttnOps::try_gqa_decode_splitkv_batched_devlen_bf16";
        let (Some(p1), Some(p2)) = (
            &self.splitkv_batched_devlen_pass1_bf16,
            &self.splitkv_batched_pass2_bf16,
        ) else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0
            || b > NOPE_ATTN_MAX_BATCH
            || b != v_caches.len()
            || b != kv_lens.len()
            || num_splits == 0
            || num_splits > max_splits
            || head_dim == 0
            || head_dim > NOPE_ATTN_MAX_HEAD_DIM
            || n_heads == 0
            || n_kv_heads == 0
            || !n_heads.is_multiple_of(n_kv_heads)
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Ok(false);
        }
        check_len(
            K,
            "q_all",
            q_all_bf16.len_bytes(),
            checked_bytes(K, &[b, n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "kv_lens_dev",
            kv_lens_dev.len_bytes(),
            checked_bytes(K, &[b], 4)?,
        )?;
        check_len(
            K,
            "out_all",
            out_all_bf16.len_bytes(),
            checked_bytes(K, &[b, n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "partial_o_all",
            partial_o_all_f32.len_bytes(),
            checked_bytes(K, &[b, n_heads, max_splits, head_dim], 4)?,
        )?;
        check_len(
            K,
            "partial_lse_all",
            partial_lse_all_f32.len_bytes(),
            checked_bytes(K, &[b, n_heads, max_splits, 2], 4)?,
        )?;

        let mut k_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut v_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        for i in 0..b {
            let kvl = kv_lens[i] as usize;
            if kvl == 0 {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("slot {i} kv_len must be non-zero"),
                });
            }
            let c_need = checked_bytes(K, &[kvl, n_kv_heads, head_dim], 2)?;
            check_len(K, "k_cache", k_caches[i].len_bytes(), c_need)?;
            check_len(K, "v_cache", v_caches[i].len_bytes(), c_need)?;
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
        }
        let p = NopeAttnParams {
            q_len: b as u32,
            kv_len: 1,
            start_pos: 0,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            num_splits: num_splits as u32,
            group_size: 0,
            scale,
            pad0: max_splits as u32,
            pad1: 0,
            pad2: 0,
        };

        enc.set_kernel(p1)?;
        enc.set_buffer(0, q_all_bf16)?;
        enc.set_buffer(1, B::reborrow(partial_o_all_f32))?;
        enc.set_buffer(2, B::reborrow(partial_lse_all_f32))?;
        enc.set_buffer(3, kv_lens_dev)?;
        enc.set_bytes(4, &p)?;
        enc.set_bytes(5, &k_ptrs)?;
        enc.set_bytes(6, &v_ptrs)?;
        enc.dispatch_threadgroups((n_heads, num_splits, b), (32, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(p2)?;
        enc.set_buffer(0, partial_o_all_f32)?;
        enc.set_buffer(1, partial_lse_all_f32)?;
        enc.set_buffer(2, out_all_bf16)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((n_heads, b, 1), (32, 1, 1))?;
        Ok(true)
    }
}
