//! Multi-tensor single-kernel foreach AdamW entry point on [`Tensor`] (`clade:DES-539` §2C).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{DType, DeviceView};

use super::Tensor;
use crate::{
    error::{Result, TensorError},
    prim_ops::{AdamWForeachEntry, AdamWForeachParams, PrimBackend, QueuedPrim, to_u32},
};

impl<B: PrimBackend> Tensor<B> {
    /// Batched single-kernel in-place fused AdamW update over a slice of contiguous `F32`
    /// `(param, grad, m, v)` tuples sharing the same hyper-parameters (`clade:DES-539` §2C).
    ///
    /// Falls back transparently to per-tensor [`Self::adamw_step_inplace`] on CPU or backends
    /// without 64-bit indirect buffer addresses (`DeviceView::gpu_address`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] when any tuple has mismatched sizes, non-contiguous layout,
    /// or non-`F32` dtype.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_foreach_inplace(
        items: &[(&Self, &Self, &Self, &Self)],
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            let (p, g, m, v) = items[0];
            return p.adamw_step_inplace(g, m, v, lr, beta1, beta2, eps, weight_decay, bc1, bc2);
        }
        let dev = &items[0].0.device;
        let can_foreach = dev.ops.fused.adamw_foreach_f32.is_some();

        // Validate every entry and normalize grads to contiguous F32.
        let mut norm_grads: Vec<Self> = Vec::with_capacity(items.len());
        let mut entries: Vec<AdamWForeachEntry> = Vec::with_capacity(items.len());
        let mut params_bufs = Vec::with_capacity(items.len());
        let mut grads_bufs = Vec::with_capacity(items.len());
        let mut m_bufs = Vec::with_capacity(items.len());
        let mut v_bufs = Vec::with_capacity(items.len());
        let mut total_blocks: u32 = 0;
        let mut all_have_addrs = can_foreach;

        for &(p, g, m, v) in items {
            let count = p.numel();
            if count == 0 {
                continue;
            }
            if !p.is_contiguous()
                || !m.is_contiguous()
                || !v.is_contiguous()
                || p.dtype() != DType::F32
                || m.dtype() != DType::F32
                || v.dtype() != DType::F32
                || g.numel() != count
                || m.numel() != count
                || v.numel() != count
            {
                return Err(TensorError::Shape(
                    "adamw_foreach_inplace requires equal-sized contiguous F32 param/m/v and grad"
                        .to_owned(),
                ));
            }
            let g_c = if g.dtype() == DType::F32 {
                g.contiguous()?
            } else {
                g.to_dtype(DType::F32)?.contiguous()?
            };
            if all_have_addrs && p.device.same_queue(dev) {
                let p_v = p.storage.view()?;
                let g_v = g_c.storage.view()?;
                let m_v = m.storage.view()?;
                let v_v = v.storage.view()?;
                let p_off = (p.layout.offset_elems() * 4) as u64;
                let g_off = (g_c.layout.offset_elems() * 4) as u64;
                let m_off = (m.layout.offset_elems() * 4) as u64;
                let v_off = (v.layout.offset_elems() * 4) as u64;
                if let (Some(pa), Some(ga), Some(ma), Some(va)) = (
                    p_v.gpu_address(),
                    g_v.gpu_address(),
                    m_v.gpu_address(),
                    v_v.gpu_address(),
                ) {
                    let block_count = to_u32(count.div_ceil(1024), "block_count")?;
                    let next_total = total_blocks.checked_add(block_count).ok_or_else(|| {
                        TensorError::Shape("adamw_foreach total_blocks overflow".to_owned())
                    })?;
                    entries.push(AdamWForeachEntry {
                        param_ptr: pa.wrapping_add(p_off),
                        grad_ptr: ga.wrapping_add(g_off),
                        m_ptr: ma.wrapping_add(m_off),
                        v_ptr: va.wrapping_add(v_off),
                        count: to_u32(count, "count")?,
                        block_offset: total_blocks,
                        block_count,
                        pad0: 0,
                    });
                    total_blocks = next_total;
                    params_bufs.push(Arc::clone(&p.storage));
                    grads_bufs.push(Arc::clone(&g_c.storage));
                    m_bufs.push(Arc::clone(&m.storage));
                    v_bufs.push(Arc::clone(&v.storage));
                } else {
                    all_have_addrs = false;
                }
            } else {
                all_have_addrs = false;
            }
            norm_grads.push(g_c);
        }

        if entries.is_empty() && norm_grads.is_empty() {
            return Ok(());
        }
        if !all_have_addrs || entries.len() <= 1 {
            let mut gi = 0_usize;
            for &(p, _, m, v) in items {
                if p.numel() == 0 {
                    continue;
                }
                p.adamw_step_inplace(
                    &norm_grads[gi],
                    m,
                    v,
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    bc1,
                    bc2,
                )?;
                gi += 1;
            }
            return Ok(());
        }

        // Pack `AdamWForeachEntry` table into a pooled device buffer (48 bytes per entry).
        let mut table_bytes = Vec::with_capacity(entries.len() * 48);
        for e in &entries {
            table_bytes.extend_from_slice(&e.param_ptr.to_le_bytes());
            table_bytes.extend_from_slice(&e.grad_ptr.to_le_bytes());
            table_bytes.extend_from_slice(&e.m_ptr.to_le_bytes());
            table_bytes.extend_from_slice(&e.v_ptr.to_le_bytes());
            table_bytes.extend_from_slice(&e.count.to_le_bytes());
            table_bytes.extend_from_slice(&e.block_offset.to_le_bytes());
            table_bytes.extend_from_slice(&e.block_count.to_le_bytes());
            table_bytes.extend_from_slice(&e.pad0.to_le_bytes());
        }
        let table = Arc::new(dev.allocator.from_slice(&table_bytes, dev.placement)?);
        let params = AdamWForeachParams {
            num_tensors: to_u32(entries.len(), "num_tensors")?,
            total_blocks,
            beta1,
            beta2,
            one_minus_beta1: 1.0 - beta1,
            one_minus_beta2: 1.0 - beta2,
            inv_bc2: 1.0 / bc2,
            step_size: lr / bc1,
            decay_factor: 1.0 - lr * weight_decay,
            eps,
            pad0: 0,
            pad1: 0,
        };
        dev.enqueue(QueuedPrim::AdamWForeach {
            table,
            params_bufs,
            grads_bufs,
            m_bufs,
            v_bufs,
            params,
        })
    }
}
