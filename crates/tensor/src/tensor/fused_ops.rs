//! High-level fused training super-op methods on [`Tensor`] (`AdamW`, `RMSNorm`, `LayerNorm`,
//! `SwiGLU`, FlashAttention-2 `SDPA`, and fused `SiLU`/`GeLU` backward) (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;

use super::Tensor;
use crate::{
    error::{Result, TensorError},
    prim_ops::{
        AdaLnParams, AdamWParams, BinaryOp, CausalSoftmaxParams, NormParams, PrimBackend,
        QueuedPrim, SdpaParams, SoftmaxBwdParams, SwiGluParams, to_u32,
    },
};

impl<B: PrimBackend> Tensor<B> {
    /// Single-pass in-place fused AdamW update on contiguous `F32` `(self, m, v)` from `grad`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if sizes disagree or inputs are not contiguous `F32`.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step_inplace(
        &self,
        grad: &Self,
        m: &Self,
        v: &Self,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
    ) -> Result<()> {
        let count = self.numel();
        if count == 0 {
            return Ok(());
        }
        if !self.is_contiguous()
            || !m.is_contiguous()
            || !v.is_contiguous()
            || self.dtype() != DType::F32
            || m.dtype() != DType::F32
            || v.dtype() != DType::F32
            || grad.numel() != count
            || m.numel() != count
            || v.numel() != count
        {
            return Err(TensorError::Shape(
                "adamw_step_inplace requires equal-sized contiguous F32 param/m/v and grad"
                    .to_owned(),
            ));
        }
        let g_c = if grad.dtype() == DType::F32 {
            grad.contiguous()?
        } else {
            grad.to_dtype(DType::F32)?.contiguous()?
        };
        let params = AdamWParams {
            count: to_u32(count, "count")?,
            beta1,
            beta2,
            one_minus_beta1: 1.0 - beta1,
            one_minus_beta2: 1.0 - beta2,
            inv_bc2: 1.0 / bc2,
            step_size: lr / bc1,
            decay_factor: 1.0 - lr * weight_decay,
            eps,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.device.enqueue(QueuedPrim::AdamW {
            param: Arc::clone(&self.storage),
            grad: Arc::clone(&g_c.storage),
            m: Arc::clone(&m.storage),
            v: Arc::clone(&v.storage),
            params,
        })
    }

    /// Fused single-pass `RMSNorm` forward returning `(y, rstd)` over the last axis.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn rms_norm_fwd(&self, weight: Option<&Self>, eps: f32) -> Result<(Self, Self)> {
        if self.rank() == 0 {
            return Err(TensorError::Shape(
                "rms_norm_fwd requires rank >= 1".to_owned(),
            ));
        }
        let cols = *self.dims().last().unwrap_or(&1);
        let rows = self.numel() / cols.max(1);
        let x_c = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let w_c = match weight {
            Some(w) => {
                if w.dtype() == DType::F32 {
                    w.contiguous()?
                } else {
                    w.to_dtype(DType::F32)?.contiguous()?
                }
            }
            None => x_c.clone(),
        };
        let y = Self::alloc_uninit(&self.device, self.dims().to_vec(), DType::F32)?;
        let rstd = Self::alloc_uninit(&self.device, [rows], DType::F32)?;
        let params = NormParams {
            rows: to_u32(rows, "rows")?,
            cols: to_u32(cols, "cols")?,
            eps,
            flags: u32::from(weight.is_some()),
        };
        self.device.enqueue(QueuedPrim::RmsNormFwd {
            x: Arc::clone(&x_c.storage),
            w: Arc::clone(&w_c.storage),
            y: Arc::clone(&y.storage),
            rstd: Arc::clone(&rstd.storage),
            params,
        })?;
        Ok((y, rstd))
    }

    /// Fused `RMSNorm` backward returning `(dx, dw_opt)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn rms_norm_bwd(
        dy: &Self,
        x: &Self,
        weight: Option<&Self>,
        rstd: &Self,
        need_dx: bool,
        need_dw: bool,
    ) -> Result<(Option<Self>, Option<Self>)> {
        let cols = *x.dims().last().unwrap_or(&1);
        let rows = x.numel() / cols.max(1);
        let dy_c = dy.contiguous()?;
        let x_c = x.contiguous()?;
        let rstd_c = rstd.contiguous()?;
        let params = NormParams {
            rows: to_u32(rows, "rows")?,
            cols: to_u32(cols, "cols")?,
            eps: 0.0,
            flags: u32::from(weight.is_some()),
        };
        let dx = if need_dx {
            let w_c = match weight {
                Some(w) => w.contiguous()?,
                None => x_c.clone(),
            };
            let dx_t = Self::alloc_uninit(&x.device, x.dims().to_vec(), DType::F32)?;
            x.device.enqueue(QueuedPrim::RmsNormBwdDx {
                dy: Arc::clone(&dy_c.storage),
                x: Arc::clone(&x_c.storage),
                w: Arc::clone(&w_c.storage),
                rstd: Arc::clone(&rstd_c.storage),
                dx: Arc::clone(&dx_t.storage),
                params,
            })?;
            Some(dx_t)
        } else {
            None
        };
        let dw = if need_dw && weight.is_some() {
            let dw_t = Self::alloc_uninit(&x.device, [cols], DType::F32)?;
            x.device.enqueue(QueuedPrim::RmsNormBwdDw {
                dy: Arc::clone(&dy_c.storage),
                x: Arc::clone(&x_c.storage),
                rstd: Arc::clone(&rstd_c.storage),
                dw: Arc::clone(&dw_t.storage),
                params,
            })?;
            Some(dw_t)
        } else {
            None
        };
        Ok((dx, dw))
    }

    /// Fused single-pass `LayerNorm` forward returning `(y, mean, rstd)` over the last axis.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn layer_norm_fwd(
        &self,
        weight: Option<&Self>,
        bias: Option<&Self>,
        eps: f32,
    ) -> Result<(Self, Self, Self)> {
        if self.rank() == 0 {
            return Err(TensorError::Shape(
                "layer_norm_fwd requires rank >= 1".to_owned(),
            ));
        }
        let cols = *self.dims().last().unwrap_or(&1);
        let rows = self.numel() / cols.max(1);
        let x_c = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let w_c = match weight {
            Some(w) => w.contiguous()?,
            None => x_c.clone(),
        };
        let b_c = match bias {
            Some(b) => b.contiguous()?,
            None => x_c.clone(),
        };
        let y = Self::alloc_uninit(&self.device, self.dims().to_vec(), DType::F32)?;
        let mean = Self::alloc_uninit(&self.device, [rows], DType::F32)?;
        let rstd = Self::alloc_uninit(&self.device, [rows], DType::F32)?;
        let flags = u32::from(weight.is_some()) | (u32::from(bias.is_some()) << 1);
        let params = NormParams {
            rows: to_u32(rows, "rows")?,
            cols: to_u32(cols, "cols")?,
            eps,
            flags,
        };
        self.device.enqueue(QueuedPrim::LayerNormFwd {
            x: Arc::clone(&x_c.storage),
            w: Arc::clone(&w_c.storage),
            b: Arc::clone(&b_c.storage),
            y: Arc::clone(&y.storage),
            mean: Arc::clone(&mean.storage),
            rstd: Arc::clone(&rstd.storage),
            params,
        })?;
        Ok((y, mean, rstd))
    }

    /// Fused `LayerNorm` backward returning `(dx, dw, db)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_bwd(
        dy: &Self,
        x: &Self,
        weight: Option<&Self>,
        mean: &Self,
        rstd: &Self,
        need_dx: bool,
        need_dw: bool,
        need_db: bool,
    ) -> Result<(Option<Self>, Option<Self>, Option<Self>)> {
        let cols = *x.dims().last().unwrap_or(&1);
        let rows = x.numel() / cols.max(1);
        let dy_c = dy.contiguous()?;
        let x_c = x.contiguous()?;
        let mean_c = mean.contiguous()?;
        let rstd_c = rstd.contiguous()?;

        let dx = if need_dx {
            let w_c = match weight {
                Some(w) => w.contiguous()?,
                None => x_c.clone(),
            };
            let dx_t = Self::alloc_uninit(&x.device, x.dims().to_vec(), DType::F32)?;
            let params = NormParams {
                rows: to_u32(rows, "rows")?,
                cols: to_u32(cols, "cols")?,
                eps: 0.0,
                flags: u32::from(weight.is_some()),
            };
            x.device.enqueue(QueuedPrim::LayerNormBwdDx {
                dy: Arc::clone(&dy_c.storage),
                x: Arc::clone(&x_c.storage),
                w: Arc::clone(&w_c.storage),
                mean: Arc::clone(&mean_c.storage),
                rstd: Arc::clone(&rstd_c.storage),
                dx: Arc::clone(&dx_t.storage),
                params,
            })?;
            Some(dx_t)
        } else {
            None
        };

        let (dw, db) = if need_dw || need_db {
            let dw_t = if need_dw {
                Some(Self::alloc_uninit(&x.device, [cols], DType::F32)?)
            } else {
                None
            };
            let db_t = if need_db {
                Some(Self::alloc_uninit(&x.device, [cols], DType::F32)?)
            } else {
                None
            };
            let dw_buf = dw_t
                .as_ref()
                .map_or_else(|| Arc::clone(&x_c.storage), |t| Arc::clone(&t.storage));
            let db_buf = db_t
                .as_ref()
                .map_or_else(|| Arc::clone(&x_c.storage), |t| Arc::clone(&t.storage));
            let params = NormParams {
                rows: to_u32(rows, "rows")?,
                cols: to_u32(cols, "cols")?,
                eps: 0.0,
                flags: u32::from(need_dw) | (u32::from(need_db) << 1),
            };
            x.device.enqueue(QueuedPrim::LayerNormBwdDwDb {
                dy: Arc::clone(&dy_c.storage),
                x: Arc::clone(&x_c.storage),
                mean: Arc::clone(&mean_c.storage),
                rstd: Arc::clone(&rstd_c.storage),
                dw: dw_buf,
                db: db_buf,
                params,
            })?;
            (dw_t, db_t)
        } else {
            (None, None)
        };
        Ok((dx, dw, db))
    }

    /// Fused `SwiGLU(gate, up) = silu(gate) * up` forward.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes differ.
    pub fn swiglu_fwd(&self, up: &Self) -> Result<Self> {
        if self.dims() != up.dims() {
            return Err(TensorError::Shape(format!(
                "swiglu_fwd shape mismatch: {:?} vs {:?}",
                self.dims(),
                up.dims()
            )));
        }
        let g_c = self.contiguous()?;
        let u_c = up.contiguous()?;
        let out = Self::alloc_uninit(&self.device, self.dims().to_vec(), DType::F32)?;
        let params = SwiGluParams {
            count: to_u32(self.numel(), "count")?,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.device.enqueue(QueuedPrim::SwiGluFwd {
            gate: Arc::clone(&g_c.storage),
            up: Arc::clone(&u_c.storage),
            out: Arc::clone(&out.storage),
            params,
        })?;
        Ok(out)
    }

    /// Fused `SwiGLU` backward returning `(dgate, dup)` in one single pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn swiglu_bwd(dy: &Self, gate: &Self, up: &Self) -> Result<(Self, Self)> {
        let dy_c = dy.contiguous()?;
        let g_c = gate.contiguous()?;
        let u_c = up.contiguous()?;
        let dgate = Self::alloc_uninit(&gate.device, gate.dims().to_vec(), DType::F32)?;
        let dup = Self::alloc_uninit(&up.device, up.dims().to_vec(), DType::F32)?;
        let params = SwiGluParams {
            count: to_u32(gate.numel(), "count")?,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        gate.device.enqueue(QueuedPrim::SwiGluBwd {
            dy: Arc::clone(&dy_c.storage),
            gate: Arc::clone(&g_c.storage),
            up: Arc::clone(&u_c.storage),
            dgate: Arc::clone(&dgate.storage),
            dup: Arc::clone(&dup.storage),
            params,
        })?;
        Ok((dgate, dup))
    }

    /// Fused zero-transpose `[B, S, H, D]` FlashAttention forward returning `(output, lse)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn sdpa_bshd_fwd(
        q: &Self,
        k: &Self,
        v: &Self,
        is_causal: bool,
        scale: f32,
    ) -> Result<(Self, Self)> {
        let (b, s_q, h_q, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let (s_kv, h_kv) = (k.dims()[1], k.dims()[2]);
        let q_c = q.contiguous()?;
        let k_c = k.contiguous()?;
        let v_c = v.contiguous()?;
        let o = Self::alloc_uninit(&q.device, [b, s_q, h_q, d], DType::F32)?;
        let lse = Self::alloc_uninit(&q.device, [b, h_q, s_q], DType::F32)?;
        let params = SdpaParams {
            batch: to_u32(b, "batch")?,
            h_q: to_u32(h_q, "h_q")?,
            h_kv: to_u32(h_kv, "h_kv")?,
            s_q: to_u32(s_q, "s_q")?,
            s_kv: to_u32(s_kv, "s_kv")?,
            d: to_u32(d, "d")?,
            is_causal: u32::from(is_causal),
            scale,
        };
        q.device.enqueue(QueuedPrim::SdpaBshdFwd {
            q: Arc::clone(&q_c.storage),
            k: Arc::clone(&k_c.storage),
            v: Arc::clone(&v_c.storage),
            o: Arc::clone(&o.storage),
            lse: Arc::clone(&lse.storage),
            params,
        })?;
        Ok((o, lse))
    }

    /// Fused zero-transpose `[B, S, H, D]` FlashAttention single-pass joint backward returning
    /// `(dq, dk, dv)` for MHA (`h_q == h_kv`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bshd_bwd(
        q: &Self,
        k: &Self,
        v: &Self,
        o: &Self,
        d_o: &Self,
        lse: &Self,
        is_causal: bool,
        scale: f32,
    ) -> Result<(Self, Self, Self)> {
        let (b, s_q, h_q, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let (s_kv, h_kv) = (k.dims()[1], k.dims()[2]);
        let q_c = q.contiguous()?;
        let k_c = k.contiguous()?;
        let v_c = v.contiguous()?;
        let o_c = o.contiguous()?;
        let do_c = d_o.contiguous()?;
        let lse_c = lse.contiguous()?;
        let dq = Self::alloc_uninit(&q.device, [b, s_q, h_q, d], DType::F32)?;
        let dk = Self::alloc_uninit(&q.device, [b, s_kv, h_kv, d], DType::F32)?;
        let dv = Self::alloc_uninit(&q.device, [b, s_kv, h_kv, d], DType::F32)?;
        let params = SdpaParams {
            batch: to_u32(b, "batch")?,
            h_q: to_u32(h_q, "h_q")?,
            h_kv: to_u32(h_kv, "h_kv")?,
            s_q: to_u32(s_q, "s_q")?,
            s_kv: to_u32(s_kv, "s_kv")?,
            d: to_u32(d, "d")?,
            is_causal: u32::from(is_causal),
            scale,
        };
        q.device.enqueue(QueuedPrim::SdpaBshdBwd {
            q: Arc::clone(&q_c.storage),
            k: Arc::clone(&k_c.storage),
            v: Arc::clone(&v_c.storage),
            o: Arc::clone(&o_c.storage),
            d_o: Arc::clone(&do_c.storage),
            lse: Arc::clone(&lse_c.storage),
            dq: Arc::clone(&dq.storage),
            dk: Arc::clone(&dk.storage),
            dv: Arc::clone(&dv.storage),
            params,
        })?;
        Ok((dq, dk, dv))
    }

    /// Metal 4 NAX hardware-cooperative zero-transpose `[B, S, H, D]` FlashAttention-2 forward
    /// returning `(output, lse)` with zero `O(S^2)` VRAM allocation. Dispatches directly to the
    /// BF16×BF16→FP32 NAX kernel when `q`, `k`, and `v` are `DType::BF16` and the backend exposes
    /// it; otherwise upcasts to `F32` transparently.
    ///
    /// # Errors
    /// Propagates shape, dtype, or execution errors.
    pub fn sdpa_bshd_nax_fwd(
        q: &Self,
        k: &Self,
        v: &Self,
        is_causal: bool,
        scale: f32,
    ) -> Result<(Self, Self)> {
        let (b, s_q, h_q, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let (s_kv, h_kv) = (k.dims()[1], k.dims()[2]);
        let o = Self::alloc_uninit(&q.device, [b, s_q, h_q, d], DType::F32)?;
        let lse = Self::alloc_uninit(&q.device, [b, h_q, s_q], DType::F32)?;
        let params = SdpaParams {
            batch: to_u32(b, "batch")?,
            h_q: to_u32(h_q, "h_q")?,
            h_kv: to_u32(h_kv, "h_kv")?,
            s_q: to_u32(s_q, "s_q")?,
            s_kv: to_u32(s_kv, "s_kv")?,
            d: to_u32(d, "d")?,
            is_causal: u32::from(is_causal),
            scale,
        };
        if q.dtype() == DType::BF16
            && k.dtype() == DType::BF16
            && v.dtype() == DType::BF16
            && q.device.prim_ops().has_sdpa_bshd_nax_bf16(d)
        {
            let q_c = q.contiguous()?;
            let k_c = k.contiguous()?;
            let v_c = v.contiguous()?;
            q.device.enqueue(QueuedPrim::SdpaBshdNaxFwdBf16 {
                q: Arc::clone(&q_c.storage),
                k: Arc::clone(&k_c.storage),
                v: Arc::clone(&v_c.storage),
                o: Arc::clone(&o.storage),
                lse: Arc::clone(&lse.storage),
                params,
            })?;
            return Ok((o, lse));
        }
        let q_c = if q.dtype() == DType::F32 {
            q.contiguous()?
        } else {
            q.to_dtype(DType::F32)?.contiguous()?
        };
        let k_c = if k.dtype() == DType::F32 {
            k.contiguous()?
        } else {
            k.to_dtype(DType::F32)?.contiguous()?
        };
        let v_c = if v.dtype() == DType::F32 {
            v.contiguous()?
        } else {
            v.to_dtype(DType::F32)?.contiguous()?
        };
        q.device.enqueue(QueuedPrim::SdpaBshdNaxFwd {
            q: Arc::clone(&q_c.storage),
            k: Arc::clone(&k_c.storage),
            v: Arc::clone(&v_c.storage),
            o: Arc::clone(&o.storage),
            lse: Arc::clone(&lse.storage),
            params,
        })?;
        Ok((o, lse))
    }

    /// Metal 4 NAX hardware-cooperative zero-transpose `[B, S, H, D]` FlashAttention-2 backward
    /// returning `(dq, dk, dv)` with saved `lse` (zero Pass-1 LSE recomputation) and zero atomics.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bshd_nax_bwd(
        q: &Self,
        k: &Self,
        v: &Self,
        o: &Self,
        d_o: &Self,
        lse: &Self,
        is_causal: bool,
        scale: f32,
    ) -> Result<(Self, Self, Self)> {
        let (b, s_q, h_q, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let (s_kv, h_kv) = (k.dims()[1], k.dims()[2]);
        let q_c = q.contiguous()?;
        let k_c = k.contiguous()?;
        let v_c = v.contiguous()?;
        let o_c = o.contiguous()?;
        let do_c = d_o.contiguous()?;
        let lse_c = lse.contiguous()?;
        let dq = Self::alloc_uninit(&q.device, [b, s_q, h_q, d], DType::F32)?;
        let delta = Self::alloc_uninit(&q.device, [b, h_q, s_q], DType::F32)?;
        let dk = Self::alloc_uninit(&q.device, [b, s_kv, h_kv, d], DType::F32)?;
        let dv = Self::alloc_uninit(&q.device, [b, s_kv, h_kv, d], DType::F32)?;
        let params = SdpaParams {
            batch: to_u32(b, "batch")?,
            h_q: to_u32(h_q, "h_q")?,
            h_kv: to_u32(h_kv, "h_kv")?,
            s_q: to_u32(s_q, "s_q")?,
            s_kv: to_u32(s_kv, "s_kv")?,
            d: to_u32(d, "d")?,
            is_causal: u32::from(is_causal),
            scale,
        };
        q.device.enqueue(QueuedPrim::SdpaBshdNaxBwdDq {
            q: Arc::clone(&q_c.storage),
            k: Arc::clone(&k_c.storage),
            v: Arc::clone(&v_c.storage),
            o: Arc::clone(&o_c.storage),
            d_o: Arc::clone(&do_c.storage),
            lse: Arc::clone(&lse_c.storage),
            dq: Arc::clone(&dq.storage),
            delta: Arc::clone(&delta.storage),
            params,
        })?;
        q.device.enqueue(QueuedPrim::SdpaBshdNaxBwdDkv {
            q: Arc::clone(&q_c.storage),
            k: Arc::clone(&k_c.storage),
            v: Arc::clone(&v_c.storage),
            d_o: Arc::clone(&do_c.storage),
            lse: Arc::clone(&lse_c.storage),
            delta: Arc::clone(&delta.storage),
            dk: Arc::clone(&dk.storage),
            dv: Arc::clone(&dv.storage),
            params,
        })?;
        Ok((dq, dk, dv))
    }

    /// Fused FlashAttention-2 forward (`q: [B, H_q, S_q, D]`, `k/v: [B, H_kv, S_kv, D]`, `D <=
    /// 256`) returning `(output, lse)`. Zero `O(S^2)` allocation, native GQA and causal skip.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn sdpa_fwd(
        q: &Self,
        k: &Self,
        v: &Self,
        is_causal: bool,
        scale: f32,
    ) -> Result<(Self, Self)> {
        if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
            return Err(TensorError::Shape(format!(
                "sdpa_fwd expects 4D [B, H, S, D] inputs, got q={:?}, k={:?}, v={:?}",
                q.dims(),
                k.dims(),
                v.dims()
            )));
        }
        let (b, h_q, s_q, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let (h_kv, s_kv) = (k.dims()[1], k.dims()[2]);
        if k.dims()[0] != b || k.dims()[3] != d || v.dims() != [b, h_kv, s_kv, d] {
            return Err(TensorError::Shape(format!(
                "sdpa_fwd shape mismatch: q={:?}, k={:?}, v={:?}",
                q.dims(),
                k.dims(),
                v.dims()
            )));
        }
        let q_c = q.contiguous()?;
        let k_c = k.contiguous()?;
        let v_c = v.contiguous()?;
        let o = Self::alloc_uninit(&q.device, [b, h_q, s_q, d], DType::F32)?;
        let lse = Self::alloc_uninit(&q.device, [b, h_q, s_q], DType::F32)?;
        let params = SdpaParams {
            batch: to_u32(b, "batch")?,
            h_q: to_u32(h_q, "h_q")?,
            h_kv: to_u32(h_kv, "h_kv")?,
            s_q: to_u32(s_q, "s_q")?,
            s_kv: to_u32(s_kv, "s_kv")?,
            d: to_u32(d, "d")?,
            is_causal: u32::from(is_causal),
            scale,
        };
        q.device.enqueue(QueuedPrim::SdpaFwd {
            q: Arc::clone(&q_c.storage),
            k: Arc::clone(&k_c.storage),
            v: Arc::clone(&v_c.storage),
            o: Arc::clone(&o.storage),
            lse: Arc::clone(&lse.storage),
            params,
        })?;
        Ok((o, lse))
    }

    /// Fused FlashAttention-2 backward returning `(dq, dk, dv)` with zero atomics and zero
    /// `O(S^2)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd(
        q: &Self,
        k: &Self,
        v: &Self,
        o: &Self,
        d_o: &Self,
        lse: &Self,
        is_causal: bool,
        scale: f32,
    ) -> Result<(Self, Self, Self)> {
        let (b, h_q, s_q, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let (h_kv, s_kv) = (k.dims()[1], k.dims()[2]);
        let q_c = q.contiguous()?;
        let k_c = k.contiguous()?;
        let v_c = v.contiguous()?;
        let o_c = o.contiguous()?;
        let do_c = d_o.contiguous()?;
        let lse_c = lse.contiguous()?;
        let dq = Self::alloc_uninit(&q.device, [b, h_q, s_q, d], DType::F32)?;
        let delta = Self::alloc_uninit(&q.device, [b, h_q, s_q], DType::F32)?;
        let dk = Self::alloc_uninit(&q.device, [b, h_kv, s_kv, d], DType::F32)?;
        let dv = Self::alloc_uninit(&q.device, [b, h_kv, s_kv, d], DType::F32)?;
        let params = SdpaParams {
            batch: to_u32(b, "batch")?,
            h_q: to_u32(h_q, "h_q")?,
            h_kv: to_u32(h_kv, "h_kv")?,
            s_q: to_u32(s_q, "s_q")?,
            s_kv: to_u32(s_kv, "s_kv")?,
            d: to_u32(d, "d")?,
            is_causal: u32::from(is_causal),
            scale,
        };
        q.device.enqueue(QueuedPrim::SdpaBwdDq {
            q: Arc::clone(&q_c.storage),
            k: Arc::clone(&k_c.storage),
            v: Arc::clone(&v_c.storage),
            o: Arc::clone(&o_c.storage),
            d_o: Arc::clone(&do_c.storage),
            lse: Arc::clone(&lse_c.storage),
            dq: Arc::clone(&dq.storage),
            delta: Arc::clone(&delta.storage),
            params,
        })?;
        q.device.enqueue(QueuedPrim::SdpaBwdDkv {
            q: Arc::clone(&q_c.storage),
            k: Arc::clone(&k_c.storage),
            v: Arc::clone(&v_c.storage),
            d_o: Arc::clone(&do_c.storage),
            lse: Arc::clone(&lse_c.storage),
            delta: Arc::clone(&delta.storage),
            dk: Arc::clone(&dk.storage),
            dv: Arc::clone(&dv.storage),
            params,
        })?;
        Ok((dq, dk, dv))
    }

    /// Fused `SiLU` backward: `self * silu'(x)` in 1 op (replaces 6-op autograd chain).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn silu_bwd(&self, x: &Self) -> Result<Self> {
        self.binary_op(x, BinaryOp::SiluBwd)
    }

    /// Fused `GeLU` (tanh approximation) backward: `self * gelu'(x)` in 1 op (replaces 15-op
    /// chain).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn gelu_bwd(&self, x: &Self) -> Result<Self> {
        self.binary_op(x, BinaryOp::GeluBwd)
    }

    /// Fused causal-masked softmax over the last axis of `[..., S_q, S_kv]` (zero mask allocation).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn causal_softmax(&self, is_causal: bool) -> Result<Self> {
        if self.rank() < 2 {
            return Err(TensorError::Shape(
                "causal_softmax expects rank >= 2 ([..., S_q, S_kv])".to_owned(),
            ));
        }
        let s_kv = self.dims()[self.rank() - 1];
        let s_q = self.dims()[self.rank() - 2];
        let bh = self.numel() / (s_q * s_kv).max(1);
        let src_c = self.contiguous()?;
        let dst = Self::alloc_uninit(&self.device, self.dims().to_vec(), DType::F32)?;
        let params = CausalSoftmaxParams {
            batch_heads: to_u32(bh, "batch_heads")?,
            s_q: to_u32(s_q, "s_q")?,
            s_kv: to_u32(s_kv, "s_kv")?,
            is_causal: u32::from(is_causal),
        };
        self.device.enqueue(QueuedPrim::CausalSoftmax {
            src: Arc::clone(&src_c.storage),
            dst: Arc::clone(&dst.storage),
            params,
        })?;
        Ok(dst)
    }

    /// Fused softmax backward scaled by `scale`:
    /// `ds[r, j] = probs[r, j] * (dp[r, j] - sum_k(dp[r, k] * probs[r, k])) * scale`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn softmax_bwd(dp: &Self, probs: &Self, scale: f32) -> Result<Self> {
        let cols = *probs.dims().last().unwrap_or(&1);
        let rows = probs.numel() / cols.max(1);
        let dp_c = dp.contiguous()?;
        let p_c = probs.contiguous()?;
        let ds = Self::alloc_uninit(&probs.device, probs.dims().to_vec(), DType::F32)?;
        let params = SoftmaxBwdParams {
            rows: to_u32(rows, "rows")?,
            cols: to_u32(cols, "cols")?,
            scale,
            _pad: 0,
        };
        probs.device.enqueue(QueuedPrim::SoftmaxBwd {
            dp: Arc::clone(&dp_c.storage),
            probs: Arc::clone(&p_c.storage),
            ds: Arc::clone(&ds.storage),
            params,
        })?;
        Ok(ds)
    }

    /// Fused DiT adaLN modulation: `y[b, s, d] = x[b, s, d] * (1 + mod_all[b, scale_off + d]) +
    /// mod_all[b, shift_off + d]`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn adaln_mod_fwd(
        &self,
        mod_all: &Self,
        shift_off: usize,
        scale_off: usize,
    ) -> Result<Self> {
        if self.rank() != 3 || mod_all.rank() != 2 {
            return Err(TensorError::Shape(format!(
                "adaln_mod_fwd expects 3D x and 2D mod_all, got x={:?}, mod_all={:?}",
                self.dims(),
                mod_all.dims()
            )));
        }
        let (b, s, d) = (self.dims()[0], self.dims()[1], self.dims()[2]);
        let ms = mod_all.dims()[1];
        if mod_all.dims()[0] != b
            || shift_off.checked_add(d).is_none_or(|end| end > ms)
            || scale_off.checked_add(d).is_none_or(|end| end > ms)
        {
            return Err(TensorError::Shape(format!(
                "adaln_mod_fwd incompatible mod_all {:?} for x {:?} (shift_off={shift_off}, \
                 scale_off={scale_off})",
                mod_all.dims(),
                self.dims()
            )));
        }
        let x_c = self.contiguous()?;
        let m_c = mod_all.contiguous()?;
        let y = Self::alloc_uninit(&self.device, [b, s, d], DType::F32)?;
        let params = AdaLnParams {
            batch: to_u32(b, "batch")?,
            seq: to_u32(s, "seq")?,
            dim: to_u32(d, "dim")?,
            mod_stride: to_u32(ms, "mod_stride")?,
            shift_off: to_u32(shift_off, "shift_off")?,
            scale_off: to_u32(scale_off, "scale_off")?,
            _pad0: 0,
            _pad1: 0,
        };
        self.device.enqueue(QueuedPrim::AdaLnModFwd {
            x: Arc::clone(&x_c.storage),
            mod_all: Arc::clone(&m_c.storage),
            y: Arc::clone(&y.storage),
            params,
        })?;
        Ok(y)
    }

    /// Fused DiT adaLN modulation backward returning `(dx, d_mod_all)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn adaln_mod_bwd(
        dy: &Self,
        x: &Self,
        mod_all: &Self,
        shift_off: usize,
        scale_off: usize,
        need_dx: bool,
        need_dmod: bool,
    ) -> Result<(Option<Self>, Option<Self>)> {
        let (b, s, d) = (x.dims()[0], x.dims()[1], x.dims()[2]);
        let ms = mod_all.dims()[1];
        let dy_c = dy.contiguous()?;
        let x_c = x.contiguous()?;
        let m_c = mod_all.contiguous()?;
        let params = AdaLnParams {
            batch: to_u32(b, "batch")?,
            seq: to_u32(s, "seq")?,
            dim: to_u32(d, "dim")?,
            mod_stride: to_u32(ms, "mod_stride")?,
            shift_off: to_u32(shift_off, "shift_off")?,
            scale_off: to_u32(scale_off, "scale_off")?,
            _pad0: 0,
            _pad1: 0,
        };
        let dx = if need_dx {
            let t = Self::alloc_uninit(&x.device, [b, s, d], DType::F32)?;
            x.device.enqueue(QueuedPrim::AdaLnModBwdDx {
                dy: Arc::clone(&dy_c.storage),
                mod_all: Arc::clone(&m_c.storage),
                dx: Arc::clone(&t.storage),
                params,
            })?;
            Some(t)
        } else {
            None
        };
        let dmod = if need_dmod {
            let t = Self::zeros(&x.device, [b, ms], DType::F32)?;
            x.device.enqueue(QueuedPrim::AdaLnModBwdDmod {
                dy: Arc::clone(&dy_c.storage),
                x: Arc::clone(&x_c.storage),
                d_mod_all: Arc::clone(&t.storage),
                params,
            })?;
            Some(t)
        } else {
            None
        };
        Ok((dx, dmod))
    }

    /// Fused DiT gated residual add: `out[b, s, d] = res[b, s, d] + x[b, s, d] * mod_all[b,
    /// gate_off + d]`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn gate_add_fwd(&self, x: &Self, mod_all: &Self, gate_off: usize) -> Result<Self> {
        if self.rank() != 3 || x.rank() != 3 || mod_all.rank() != 2 {
            return Err(TensorError::Shape(format!(
                "gate_add_fwd expects 3D res/x and 2D mod_all, got res={:?}, x={:?}, mod_all={:?}",
                self.dims(),
                x.dims(),
                mod_all.dims()
            )));
        }
        let (b, s, d) = (self.dims()[0], self.dims()[1], self.dims()[2]);
        let ms = mod_all.dims()[1];
        if x.dims() != self.dims()
            || mod_all.dims()[0] != b
            || gate_off.checked_add(d).is_none_or(|end| end > ms)
        {
            return Err(TensorError::Shape(format!(
                "gate_add_fwd shape mismatch: res={:?}, x={:?}, mod_all={:?}, gate_off={gate_off}",
                self.dims(),
                x.dims(),
                mod_all.dims()
            )));
        }
        let r_c = self.contiguous()?;
        let x_c = x.contiguous()?;
        let m_c = mod_all.contiguous()?;
        let out = Self::alloc_uninit(&self.device, [b, s, d], DType::F32)?;
        let params = AdaLnParams {
            batch: to_u32(b, "batch")?,
            seq: to_u32(s, "seq")?,
            dim: to_u32(d, "dim")?,
            mod_stride: to_u32(ms, "mod_stride")?,
            shift_off: to_u32(gate_off, "gate_off")?,
            scale_off: 0,
            _pad0: 0,
            _pad1: 0,
        };
        self.device.enqueue(QueuedPrim::GateAddFwd {
            res: Arc::clone(&r_c.storage),
            x: Arc::clone(&x_c.storage),
            mod_all: Arc::clone(&m_c.storage),
            out: Arc::clone(&out.storage),
            params,
        })?;
        Ok(out)
    }

    /// Fused DiT gated residual add backward returning `(dx, d_mod_all)` (`d_res = dy` zero-copy).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn gate_add_bwd(
        dy: &Self,
        x: &Self,
        mod_all: &Self,
        gate_off: usize,
        need_dx: bool,
        need_dmod: bool,
    ) -> Result<(Option<Self>, Option<Self>)> {
        let (b, s, d) = (x.dims()[0], x.dims()[1], x.dims()[2]);
        let ms = mod_all.dims()[1];
        let dy_c = dy.contiguous()?;
        let x_c = x.contiguous()?;
        let m_c = mod_all.contiguous()?;
        let params = AdaLnParams {
            batch: to_u32(b, "batch")?,
            seq: to_u32(s, "seq")?,
            dim: to_u32(d, "dim")?,
            mod_stride: to_u32(ms, "mod_stride")?,
            shift_off: to_u32(gate_off, "gate_off")?,
            scale_off: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let dx = if need_dx {
            let t = Self::alloc_uninit(&x.device, [b, s, d], DType::F32)?;
            x.device.enqueue(QueuedPrim::GateAddBwdDx {
                dy: Arc::clone(&dy_c.storage),
                mod_all: Arc::clone(&m_c.storage),
                dx: Arc::clone(&t.storage),
                params,
            })?;
            Some(t)
        } else {
            None
        };
        let dmod = if need_dmod {
            let t = Self::zeros(&x.device, [b, ms], DType::F32)?;
            x.device.enqueue(QueuedPrim::GateAddBwdDmod {
                dy: Arc::clone(&dy_c.storage),
                x: Arc::clone(&x_c.storage),
                d_mod_all: Arc::clone(&t.storage),
                params,
            })?;
            Some(t)
        } else {
            None
        };
        Ok((dx, dmod))
    }
}
