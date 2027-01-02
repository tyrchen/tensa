//! Elementwise, tensor-manipulation, and CFM Euler compute dispatchers for [`MetalOps`].

use super::{
    MetalOps, check_bf16_bounds, check_f32_bounds, checked_add, checked_mul, dispatch_kernel,
    to_u32, to_u32s,
};
use crate::metal_runtime::{
    MetalError,
    context::{BufferSlice, CommandBatch, MetalBuffer},
};

#[repr(C)]
#[derive(Clone, Copy)]
struct Vbf16ConcatParams {
    batch: u32,
    c_a: u32,
    c_b: u32,
    hw: u32,
    beta_a: f32,
    beta_b: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AddScaledF32Params {
    count: u32,
    alpha: f32,
    beta: f32,
}

impl MetalOps {
    /// Encodes FSQ nonlinearity `out[i] = rint(tanh(x[i]) * scale) / scale`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    pub fn fsq_tanh_round_bf16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        scale: f32,
        count: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("fsq.x", x, 1, count)?;
        check_bf16_bounds("fsq.out", out, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("fsq.count", count)?;
        dispatch_kernel!(
            threads batch, &self.fsq_tanh_round_bf16, (count, 1, 1), (256, 1, 1) =>
            slice(x), slice(out), val(scale), val(n_u)
        );
        Ok(())
    }

    /// Encodes row-wise masked blend `dst[r, c] = mask_a[r] * a[r, c] + mask_b[r] * b[r, c]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn masked_blend_bf16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        mask_a: BufferSlice<'_>,
        mask_b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("masked_blend.a", a, rows, cols)?;
        check_bf16_bounds("masked_blend.b", b, rows, cols)?;
        check_bf16_bounds("masked_blend.dst", dst, rows, cols)?;
        check_f32_bounds("masked_blend.mask_a", mask_a, rows)?;
        check_f32_bounds("masked_blend.mask_b", mask_b, rows)?;
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let [r_u, c_u] = to_u32s("masked_blend", [rows, cols])?;
        dispatch_kernel!(
            threads batch, &self.masked_blend_bf16, (cols, rows, 1), (64, 4, 1) =>
            slice(a), slice(b), slice(mask_a), slice(mask_b), slice(dst), val(r_u), val(c_u)
        );
        Ok(())
    }

    /// Encodes row-wise mask `dst[r, c] = mask[r] * a[r, c]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    pub fn mask_rows_bf16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        mask: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("mask_rows.a", a, rows, cols)?;
        check_bf16_bounds("mask_rows.dst", dst, rows, cols)?;
        check_f32_bounds("mask_rows.mask", mask, rows)?;
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let [r_u, c_u] = to_u32s("mask_rows", [rows, cols])?;
        dispatch_kernel!(
            threads batch, &self.mask_rows_bf16, (cols, rows, 1), (64, 4, 1) =>
            slice(a), slice(mask), slice(dst), val(r_u), val(c_u)
        );
        Ok(())
    }

    /// Concatenates `a[rows, d1]` and `b[rows, d2]` along the last axis into `dst[rows, d1+d2]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_last_dim_bf16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        d1: usize,
        d2: usize,
    ) -> Result<(), MetalError> {
        let total = checked_add("concat_last_dim", d1, d2)?;
        check_bf16_bounds("concat.a", a, rows, d1)?;
        check_bf16_bounds("concat.b", b, rows, d2)?;
        check_bf16_bounds("concat.dst", dst, rows, total)?;
        if rows == 0 || total == 0 {
            return Ok(());
        }
        let [c_a, c_b, hw] = to_u32s("concat", [d1, d2, rows])?;
        let params = Vbf16ConcatParams {
            batch: 1,
            c_a,
            c_b,
            hw,
            beta_a: 0.0,
            beta_b: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        dispatch_kernel!(
            threads batch, &self.concat_channels_bf16, (total, rows, 1), (64, 4, 1) =>
            slice(a), slice(b), slice(dst), val(params)
        );
        Ok(())
    }

    /// Prepends `cls_tok[hidden]` to each of `batch` body sequences `[batch, body_len, hidden]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn prepend_cls_token_bf16(
        &self,
        batch_enc: &CommandBatch,
        cls_tok: &MetalBuffer,
        body: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        batch: usize,
        body_len: usize,
        hidden: usize,
    ) -> Result<(), MetalError> {
        let b_in = checked_mul("prepend_cls", batch, body_len)?;
        let b_out = checked_mul("prepend_cls out", batch, body_len + 1)?;
        check_bf16_bounds("prepend_cls.body", body, b_in, hidden)?;
        check_bf16_bounds("prepend_cls.dst", dst, b_out, hidden)?;
        if batch == 0 || hidden == 0 {
            return Ok(());
        }
        let [b_u, l_u, h_u] = to_u32s("prepend_cls", [batch, body_len, hidden])?;
        dispatch_kernel!(
            threads batch_enc, &self.prepend_cls_token_bf16, (hidden, body_len + 1, batch), (64, 4, 1) =>
            buf(cls_tok), slice(body), slice(dst), val(b_u), val(l_u), val(h_u)
        );
        Ok(())
    }

    /// Extracts position `pos_idx` from `[batch, seq_len, hidden]` -> `[batch, hidden]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_seq_pos_bf16(
        &self,
        batch_enc: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        batch: usize,
        seq_len: usize,
        hidden: usize,
        pos_idx: usize,
    ) -> Result<(), MetalError> {
        if pos_idx >= seq_len {
            return Err(MetalError::Shape(format!(
                "gather_seq_pos: pos_idx {pos_idx} >= seq_len {seq_len}"
            )));
        }
        let b_in = checked_mul("gather_seq_pos", batch, seq_len)?;
        check_bf16_bounds("gather_seq_pos.src", src, b_in, hidden)?;
        check_bf16_bounds("gather_seq_pos.dst", dst, batch, hidden)?;
        if batch == 0 || hidden == 0 {
            return Ok(());
        }
        let [b_u, l_u, h_u, p_u] = to_u32s("gather", [batch, seq_len, hidden, pos_idx])?;
        dispatch_kernel!(
            threads batch_enc, &self.gather_seq_pos_bf16, (hidden, batch, 1), (64, 4, 1) =>
            slice(src), slice(dst), val(b_u), val(l_u), val(h_u), val(p_u)
        );
        Ok(())
    }

    /// Applies an in-place F32 Euler step `x[i] -= dt * v[i]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    pub fn f32_euler_step(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        v: BufferSlice<'_>,
        dt: f32,
        count: usize,
    ) -> Result<(), MetalError> {
        check_f32_bounds("f32_euler_step.x", x, count)?;
        check_f32_bounds("f32_euler_step.v", v, count)?;
        if count == 0 {
            return Ok(());
        }
        let params = AddScaledF32Params {
            count: to_u32("f32_euler_step.count", count)?,
            alpha: -dt,
            beta: 1.0,
        };
        dispatch_kernel!(
            threads batch, &self.add_scaled_f32, (count, 1, 1), (256, 1, 1) =>
            slice(v), slice(x), slice(x), val(params)
        );
        Ok(())
    }

    /// Fused CFG / CFG-Zero\* guidance + F32 Euler update `x -= dt * guided`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn cfm_cfg_euler_step(
        &self,
        batch_enc: &CommandBatch,
        x_f32: BufferSlice<'_>,
        pos_bf16: BufferSlice<'_>,
        neg_bf16: BufferSlice<'_>,
        batch: usize,
        count_per_batch: usize,
        cfg_value: f32,
        dt: f32,
        use_cfg_zero_star: bool,
    ) -> Result<(), MetalError> {
        let total = checked_mul("cfm_cfg_euler_step", batch, count_per_batch)?;
        check_f32_bounds("cfm_cfg.x", x_f32, total)?;
        check_bf16_bounds("cfm_cfg.pos", pos_bf16, batch, count_per_batch)?;
        check_bf16_bounds("cfm_cfg.neg", neg_bf16, batch, count_per_batch)?;
        if batch == 0 || count_per_batch == 0 {
            return Ok(());
        }
        let c_u = to_u32("cfm_cfg.count_per_batch", count_per_batch)?;
        let zs_u = u32::from(use_cfg_zero_star);
        dispatch_kernel!(
            groups batch_enc, &self.cfm_cfg_euler_step, (batch, 1, 1), (256, 1, 1) =>
            slice(x_f32), slice(pos_bf16), slice(neg_bf16), val(c_u), val(cfg_value), val(dt), val(zs_u)
        );
        Ok(())
    }

    /// Assembles `LocDiT V2` input sequence `[batch, num_mu + 1 + prefix_len + x_len, hidden]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_dit_tokens_bf16(
        &self,
        batch_enc: &CommandBatch,
        mu: BufferSlice<'_>,
        t_comb: BufferSlice<'_>,
        cond_proj: BufferSlice<'_>,
        x_proj: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        batch: usize,
        num_mu: usize,
        prefix_len: usize,
        x_len: usize,
        hidden: usize,
    ) -> Result<(), MetalError> {
        let total = num_mu + 1 + prefix_len + x_len;
        check_bf16_bounds("dit_asm.mu", mu, num_mu, hidden)?;
        check_bf16_bounds("dit_asm.t", t_comb, 1, hidden)?;
        check_bf16_bounds("dit_asm.cond", cond_proj, prefix_len, hidden)?;
        check_bf16_bounds("dit_asm.x", x_proj, x_len, hidden)?;
        check_bf16_bounds("dit_asm.dst", dst, batch * total, hidden)?;
        let [b_u, nm_u, pl_u, xl_u, h_u] =
            to_u32s("dit_asm", [batch, num_mu, prefix_len, x_len, hidden])?;
        dispatch_kernel!(
            threads batch_enc, &self.assemble_dit_tokens_bf16, (hidden, total, batch), (64, 4, 1) =>
            slice(mu), slice(t_comb), slice(cond_proj), slice(x_proj), slice(dst),
            val(b_u), val(nm_u), val(pl_u), val(xl_u), val(h_u)
        );
        Ok(())
    }

    /// Slices `[start_pos .. start_pos + take_len)` per batch item from `[batch, seq_len, hidden]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_seq_tail_bf16(
        &self,
        batch_enc: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        batch: usize,
        seq_len: usize,
        start_pos: usize,
        take_len: usize,
        hidden: usize,
    ) -> Result<(), MetalError> {
        if start_pos + take_len > seq_len {
            return Err(MetalError::Shape(format!(
                "slice_seq_tail out of bounds: {start_pos}+{take_len} > {seq_len}"
            )));
        }
        check_bf16_bounds("slice_tail.src", src, batch * seq_len, hidden)?;
        check_bf16_bounds("slice_tail.dst", dst, batch * take_len, hidden)?;
        let [b_u, l_u, s_u, t_u, h_u] =
            to_u32s("slice_tail", [batch, seq_len, start_pos, take_len, hidden])?;
        dispatch_kernel!(
            threads batch_enc, &self.slice_seq_tail_bf16, (hidden, take_len, batch), (64, 4, 1) =>
            slice(src), slice(dst), val(b_u), val(l_u), val(s_u), val(t_u), val(h_u)
        );
        Ok(())
    }

    /// Elementwise BF16 buffer copy (`dst[0..count] = src[0..count]`), keeping device buffer
    /// addresses constant across steps for single-variant CUDA Graph capture.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    pub fn copy_bf16(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("copy_bf16.src", src, 1, count)?;
        check_bf16_bounds("copy_bf16.dst", dst, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("copy_bf16.count", count)?;
        dispatch_kernel!(
            threads batch, &self.copy_bf16, (count, 1, 1), (256.min(count), 1, 1) =>
            slice(src), slice(dst), val(n_u)
        );
        Ok(())
    }
}
