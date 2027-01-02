//! Safe zero-allocation GPU compute kernel dispatchers for [`GroovaGpu`] (`clade:DES-597` §2–5).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    reason = "GPU kernel dispatchers pass u32/i32 dimensions and flat buffer slices"
)]

use tensa_ops::NopeAttnParams;

use crate::{
    core::error::Result,
    gpu::{BufferSlice, GroovaGpu, SPLITKV_NUM_SPLITS, ScopedBatch},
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

/// Mode selector for [`GroovaGpu::cfm_step_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum CfmStepMode {
    /// CFG-Zero* optimal projection scaling (`st_star`).
    CfgZeroStar = 0,
    /// Adaptive Projected Guidance with persistent momentum buffer.
    Apg = 1,
    /// Classic Classifier-Free Guidance (`uncond + cfg * (cond - uncond)`).
    StandardCfg = 2,
    /// Late-step CFG-free update (`B = 1`, conditional velocity directly).
    UncondFree = 3,
}

impl GroovaGpu {
    /// Splits fused QKV `[B*S, (Hq + 2*Hkv)*D]`, applies optional RoPE, and writes `k_dst`/`v_dst`
    /// either sequentially or into KV cache at `pos = (use_dev_pos ? dev_pos[0] : host_pos) + s`.
    pub fn split_qkv_rope_kv_bf16(
        &self,
        batch: &ScopedBatch,
        qkv: BufferSlice<'_>,
        q_out: BufferSlice<'_>,
        k_dst: BufferSlice<'_>,
        v_dst: BufferSlice<'_>,
        cos_tbl: BufferSlice<'_>,
        sin_tbl: BufferSlice<'_>,
        dev_pos: Option<BufferSlice<'_>>,
        batch_size: usize,
        seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        host_pos: usize,
        apply_rope: bool,
        kv_write_at_pos: bool,
    ) {
        let total = batch_size * seq_len * (num_q_heads + num_kv_heads) * (head_dim / 2);
        if total == 0 {
            return;
        }
        let use_dev = u32::from(dev_pos.is_some());
        let rope_u = u32::from(apply_rope);
        let kv_pos_u = u32::from(kv_write_at_pos);
        let dev_slice = dev_pos.unwrap_or_else(|| self.dummy_buf.as_slice());

        batch.set_pipeline(&self.split_qkv_rope_kv_bf16);
        batch.set_slice(0, qkv);
        batch.set_slice(1, q_out);
        batch.set_slice(2, k_dst);
        batch.set_slice(3, v_dst);
        batch.set_slice(4, cos_tbl);
        batch.set_slice(5, sin_tbl);
        batch.set_slice(6, dev_slice);
        batch.set_bytes(7, &(seq_len as u32));
        batch.set_bytes(8, &(num_q_heads as u32));
        batch.set_bytes(9, &(num_kv_heads as u32));
        batch.set_bytes(10, &(head_dim as u32));
        batch.set_bytes(11, &(host_pos as u32));
        batch.set_bytes(12, &use_dev);
        batch.set_bytes(13, &rope_u);
        batch.set_bytes(14, &kv_pos_u);
        batch.set_bytes(15, &(batch_size as u32));
        batch.dispatch_threads((total, 1, 1), (total.min(256), 1, 1));
    }

    /// Causal GQA FlashAttention reading KV cache `[max_len, Hkv, D]` up to `pos + qi + 1` via
    /// `tensa-ops` (`nope_gqa_decode_splitkv_devlen_pass{1,2}_bf16` for graph-invariant `dev_pos`
    /// decode, `nope_gqa_attn[_fa2_tc]_bf16` for host-position prefill/decode).
    pub fn sdpa_causal_gqa_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k_cache: BufferSlice<'_>,
        v_cache: BufferSlice<'_>,
        out: BufferSlice<'_>,
        dev_pos: Option<BufferSlice<'_>>,
        q_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        host_pos: usize,
    ) {
        if q_len == 0 || num_q_heads == 0 || num_kv_heads == 0 {
            return;
        }
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        if let Some(dev_slice) = dev_pos {
            debug_assert_eq!(
                q_len, 1,
                "dev_pos GQA decode expects q_len == 1, got {q_len}"
            );
            let params = NopeAttnParams {
                q_len: 1,
                kv_len: 1,
                start_pos: 0,
                n_heads: num_q_heads as u32,
                n_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                num_splits: SPLITKV_NUM_SPLITS as u32,
                group_size: 0,
                scale,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            batch.set_pipeline(&self.nope_splitkv_devlen_pass1_bf16);
            batch.set_slice(0, q);
            batch.set_slice(1, k_cache);
            batch.set_slice(2, v_cache);
            batch.set_buffer(3, &self.splitkv_partial_o, 0);
            batch.set_buffer(4, &self.splitkv_partial_lse, 0);
            // `dev_pos` stores `[pos, pos + 1]`; offset +4 holds `kv_len = pos + 1`.
            batch.set_buffer(5, dev_slice.buffer(), dev_slice.offset() + 4);
            batch.set_bytes(6, &params);
            batch.dispatch_threadgroups((num_q_heads, SPLITKV_NUM_SPLITS, 1), (32, 1, 1));

            batch.set_pipeline(&self.nope_splitkv_pass2_bf16);
            batch.set_buffer(0, &self.splitkv_partial_o, 0);
            batch.set_buffer(1, &self.splitkv_partial_lse, 0);
            batch.set_slice(2, out);
            batch.set_bytes(3, &params);
            batch.dispatch_threadgroups((num_q_heads, 1, 1), (32, 1, 1));
            return;
        }

        let kv_len = host_pos + q_len;
        let params = NopeAttnParams {
            q_len: q_len as u32,
            kv_len: kv_len as u32,
            start_pos: host_pos as u32,
            n_heads: num_q_heads as u32,
            n_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            num_splits: 1,
            group_size: 0,
            scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        if (q_len >= 16 || (q_len >= 2 && kv_len >= 128))
            && head_dim <= 128
            && let Some(ref fa2_tc) = self.nope_gqa_attn_fa2_tc_bf16
        {
            batch.set_pipeline(fa2_tc);
            batch.set_slice(0, q);
            batch.set_slice(1, k_cache);
            batch.set_slice(2, v_cache);
            batch.set_slice(3, out);
            batch.set_bytes(4, &params);
            batch.dispatch_threadgroups((1, q_len.div_ceil(64), num_q_heads), (128, 1, 1));
            return;
        }
        let gqa = num_q_heads / num_kv_heads;
        let g_blocks = gqa.div_ceil(16);
        batch.set_pipeline(&self.nope_gqa_attn_bf16);
        batch.set_slice(0, q);
        batch.set_slice(1, k_cache);
        batch.set_slice(2, v_cache);
        batch.set_slice(3, out);
        batch.set_bytes(4, &params);
        batch.dispatch_threadgroups((num_kv_heads * g_blocks, q_len, 1), (128, 1, 1));
    }

    /// Bidirectional MHA SDPA for `FlowHead` DiT (`B=2, S=23, H=16, D=96`) and
    /// `AudioFeatureEncoder` (`B=1, S=5, H=16, D=64`) with inline `cond_free_layers` masking.
    pub fn dit_sdpa_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        batch_size: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        cond_free_range: Option<(usize, usize)>,
    ) {
        if batch_size == 0 || seq_len == 0 || num_heads == 0 {
            return;
        }
        let (cond_free, cond_start, cond_end) = match cond_free_range {
            Some((s, e)) => (1u32, s as u32, e as u32),
            None => (0u32, 0u32, 0u32),
        };
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        batch.set_pipeline(&self.dit_sdpa_bf16);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, out);
        batch.set_bytes(4, &(batch_size as u32));
        batch.set_bytes(5, &(seq_len as u32));
        batch.set_bytes(6, &(num_heads as u32));
        batch.set_bytes(7, &(head_dim as u32));
        batch.set_bytes(8, &cond_free);
        batch.set_bytes(9, &cond_start);
        batch.set_bytes(10, &cond_end);
        batch.set_bytes(11, &scale);
        batch.dispatch_threadgroups((num_heads, seq_len, batch_size), (32, 1, 1));
    }

    /// Fused QKV-split + RoPE + SRAM-cached bidirectional MHA SDPA (`seq_len <= 32`,
    /// `head_dim <= 128`). Eliminates all intermediate Q/K/V global memory traffic.
    pub fn fused_rope_dit_sdpa_bf16(
        &self,
        batch: &ScopedBatch,
        qkv: BufferSlice<'_>,
        cos_tbl: BufferSlice<'_>,
        sin_tbl: BufferSlice<'_>,
        out: BufferSlice<'_>,
        batch_size: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        cond_free_range: Option<(usize, usize)>,
    ) {
        if batch_size == 0 || seq_len == 0 || num_heads == 0 {
            return;
        }
        let (cond_free, cond_start, cond_end) = match cond_free_range {
            Some((s, e)) => (1u32, s as u32, e as u32),
            None => (0u32, 0u32, 0u32),
        };
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        batch.set_pipeline(&self.fused_rope_dit_sdpa_bf16);
        batch.set_slice(0, qkv);
        batch.set_slice(1, cos_tbl);
        batch.set_slice(2, sin_tbl);
        batch.set_slice(3, out);
        batch.set_bytes(4, &(batch_size as u32));
        batch.set_bytes(5, &(seq_len as u32));
        batch.set_bytes(6, &(num_heads as u32));
        batch.set_bytes(7, &(head_dim as u32));
        batch.set_bytes(8, &cond_free);
        batch.set_bytes(9, &cond_start);
        batch.set_bytes(10, &cond_end);
        batch.set_bytes(11, &scale);
        batch.dispatch_threadgroups((num_heads, batch_size, 1), (128, 1, 1));
    }

    /// Applies time-dependent per-channel history conditioning noise in FP32 and outputs BF16.
    pub fn history_noise_bf16(
        &self,
        batch: &ScopedBatch,
        cond_f32: BufferSlice<'_>,
        noise_f32: BufferSlice<'_>,
        cond_mask: BufferSlice<'_>,
        mean_f32: BufferSlice<'_>,
        std_f32: BufferSlice<'_>,
        out_bf16: BufferSlice<'_>,
        cond_len: usize,
        feat_dim: usize,
        t_val: f32,
        amax: f32,
        enabled: bool,
    ) {
        let total = cond_len * feat_dim;
        if total == 0 {
            return;
        }
        let enabled_u = u32::from(enabled);
        batch.set_pipeline(&self.history_noise_bf16);
        batch.set_slice(0, cond_f32);
        batch.set_slice(1, noise_f32);
        batch.set_slice(2, cond_mask);
        batch.set_slice(3, mean_f32);
        batch.set_slice(4, std_f32);
        batch.set_slice(5, out_bf16);
        batch.set_bytes(6, &(cond_len as u32));
        batch.set_bytes(7, &(feat_dim as u32));
        batch.set_bytes(8, &t_val);
        batch.set_bytes(9, &amax);
        batch.set_bytes(10, &enabled_u);
        batch.dispatch_threads((total, 1, 1), (total.min(256), 1, 1));
    }

    /// Packs the DiT input (`batch_size = 2` for CFG or `1` for late-step CFG-free) into `dst`.
    pub fn pack_dit_cfg_bf16(
        &self,
        batch: &ScopedBatch,
        mu: BufferSlice<'_>,
        t_emb_table: BufferSlice<'_>,
        cond_proj: BufferSlice<'_>,
        x_proj: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        mu_tokens: usize,
        cond_len: usize,
        patch_size: usize,
        hidden: usize,
        step_idx: usize,
        batch_size: usize,
    ) {
        let seq_len = mu_tokens + 1 + cond_len + patch_size;
        let total = batch_size * seq_len * hidden;
        if total == 0 {
            return;
        }
        batch.set_pipeline(&self.pack_dit_cfg_bf16);
        batch.set_slice(0, mu);
        batch.set_slice(1, t_emb_table);
        batch.set_slice(2, cond_proj);
        batch.set_slice(3, x_proj);
        batch.set_slice(4, dst);
        batch.set_bytes(5, &(mu_tokens as u32));
        batch.set_bytes(6, &(cond_len as u32));
        batch.set_bytes(7, &(patch_size as u32));
        batch.set_bytes(8, &(hidden as u32));
        batch.set_bytes(9, &(step_idx as u32));
        batch.set_bytes(10, &(batch_size as u32));
        batch.dispatch_threads((total, 1, 1), (total.min(256), 1, 1));
    }

    /// Extracts the last `patch_size` tokens of `batch_size` branches from `[B, seq_len, hidden]`.
    pub fn slice_dit_tail_bf16(
        &self,
        batch: &ScopedBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        seq_len: usize,
        patch_size: usize,
        hidden: usize,
        batch_size: usize,
    ) {
        let total = batch_size * patch_size * hidden;
        if total == 0 {
            return;
        }
        batch.set_pipeline(&self.slice_dit_tail_bf16);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(seq_len as u32));
        batch.set_bytes(3, &(patch_size as u32));
        batch.set_bytes(4, &(hidden as u32));
        batch.set_bytes(5, &(batch_size as u32));
        batch.dispatch_threads((total, 1, 1), (total.min(256), 1, 1));
    }

    /// Executes one full CFG-Zero* / APG / Standard-CFG / CFG-free Euler or 2nd-order AB2 ODE
    /// step on-device in a single 256-lane threadgroup with zero host synchronization.
    pub fn cfm_step_f32(
        &self,
        batch: &ScopedBatch,
        pred_both: BufferSlice<'_>,
        x_f32: BufferSlice<'_>,
        x_bf16: BufferSlice<'_>,
        apg_mom: BufferSlice<'_>,
        prev_v: BufferSlice<'_>,
        n_elem: usize,
        mode: CfmStepMode,
        dt: f32,
        cfg_scale: f32,
        apg_momentum: f32,
        apg_eta: f32,
        apg_norm_threshold: f32,
        ab2_coef: f32,
    ) {
        if n_elem == 0 {
            return;
        }
        let mode_u = mode as u32;
        batch.set_pipeline(&self.cfm_step_f32);
        batch.set_slice(0, pred_both);
        batch.set_slice(1, x_f32);
        batch.set_slice(2, x_bf16);
        batch.set_slice(3, apg_mom);
        batch.set_slice(4, prev_v);
        batch.set_bytes(5, &(n_elem as u32));
        batch.set_bytes(6, &mode_u);
        batch.set_bytes(7, &dt);
        batch.set_bytes(8, &cfg_scale);
        batch.set_bytes(9, &apg_momentum);
        batch.set_bytes(10, &apg_eta);
        batch.set_bytes(11, &apg_norm_threshold);
        batch.set_bytes(12, &ab2_coef);
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
    }

    /// In-place FSQ bottleneck: `data = round(tanh(data) * scale) / scale`.
    pub fn fsq_tanh_round_bf16(
        &self,
        batch: &ScopedBatch,
        data: BufferSlice<'_>,
        n_elem: usize,
        scale: f32,
    ) {
        if n_elem == 0 {
            return;
        }
        batch.set_pipeline(&self.fsq_tanh_round_bf16);
        batch.set_slice(0, data);
        batch.set_bytes(1, &(n_elem as u32));
        batch.set_bytes(2, &scale);
        batch.dispatch_threads((n_elem, 1, 1), (n_elem.min(256), 1, 1));
    }

    /// Concatenates `a[rows, d_a]` and `b[rows, d_b]` along the last axis into `out[rows, d_a +
    /// d_b]` via `tensa-ops` `vbf16_concat_channels_nhwc`.
    pub fn concat_last_bf16(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        d_a: usize,
        d_b: usize,
    ) {
        let total_cols = d_a + d_b;
        if rows == 0 || total_cols == 0 {
            return;
        }
        let params = Vbf16ConcatParams {
            batch: 1,
            c_a: d_a as u32,
            c_b: d_b as u32,
            hw: rows as u32,
            beta_a: 0.0,
            beta_b: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_pipeline(&self.concat_channels_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, out);
        batch.set_bytes(3, &params);
        batch.dispatch_threads((total_cols, rows, 1), (total_cols.min(64), rows.min(4), 1));
    }

    /// Prepends `cls_tok[1, hidden]` ahead of `patch_emb[patch_size, hidden]` via `tensa-ops`
    /// `infer_copy_bf16`.
    pub fn prepend_cls_bf16(
        &self,
        batch: &ScopedBatch,
        cls_tok: BufferSlice<'_>,
        patch_emb: BufferSlice<'_>,
        out: BufferSlice<'_>,
        patch_size: usize,
        hidden: usize,
    ) {
        if hidden == 0 {
            return;
        }
        batch.set_pipeline(&self.copy_bf16);
        batch.set_slice(0, cls_tok);
        batch.set_slice(1, out);
        batch.set_bytes(2, &(hidden as u32));
        batch.dispatch_threads((hidden, 1, 1), (hidden.min(256), 1, 1));

        let tail = patch_size * hidden;
        if tail > 0 {
            batch.set_pipeline(&self.copy_bf16);
            batch.set_slice(0, patch_emb);
            batch.set_buffer(1, out.buffer(), out.offset() + hidden * 2);
            batch.set_bytes(2, &(tail as u32));
            batch.dispatch_threads((tail, 1, 1), (tail.min(256), 1, 1));
        }
    }

    /// Shifts sliding history buffer left by 1 patch and appends `new_patch` on-device.
    pub fn shift_history_f32(
        &self,
        batch: &ScopedBatch,
        cond_f32: BufferSlice<'_>,
        cond_mask: BufferSlice<'_>,
        new_patch: BufferSlice<'_>,
        n_patches: usize,
        patch_size: usize,
        feat_dim: usize,
    ) {
        if n_patches == 0 || patch_size == 0 || feat_dim == 0 {
            return;
        }
        batch.set_pipeline(&self.shift_history_f32);
        batch.set_slice(0, cond_f32);
        batch.set_slice(1, cond_mask);
        batch.set_slice(2, new_patch);
        batch.set_bytes(3, &(n_patches as u32));
        batch.set_bytes(4, &(patch_size as u32));
        batch.set_bytes(5, &(feat_dim as u32));
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
    }

    /// Increments on-device scalar `dev_pos[0]` by `delta`.
    pub fn devpos_add_u32(&self, batch: &ScopedBatch, dev_pos: BufferSlice<'_>, delta: u32) {
        batch.set_pipeline(&self.devpos_add_u32);
        batch.set_slice(0, dev_pos);
        batch.set_bytes(1, &delta);
        batch.dispatch_threads((1, 1, 1), (1, 1, 1));
    }

    /// Zero-fills an FP32 buffer of `n_elem` floats on-device via `tensa-ops` `zero_u32`.
    pub fn zero_f32(&self, batch: &ScopedBatch, dst: BufferSlice<'_>, n_elem: usize) {
        if n_elem == 0 {
            return;
        }
        batch.set_pipeline(&self.zero_u32);
        batch.set_slice(0, dst);
        batch.set_bytes(1, &(n_elem as u32));
        batch.dispatch_threads((n_elem, 1, 1), (n_elem.min(256), 1, 1));
    }

    /// 1D `im2col` (`[T_in, C_in] -> [T_out, K * C_in]`) for BigVGAN implicit-GEMM `Conv1d`.
    pub fn im2col_1d_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        col: BufferSlice<'_>,
        t_in: usize,
        t_out: usize,
        c_in: usize,
        kernel_size: usize,
        stride: usize,
        dilation: usize,
        pad_left: i32,
    ) {
        let k_c = kernel_size * c_in;
        if k_c == 0 || t_out == 0 {
            return;
        }
        batch.set_pipeline(&self.im2col_1d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, col);
        batch.set_bytes(2, &(t_in as u32));
        batch.set_bytes(3, &(t_out as u32));
        batch.set_bytes(4, &(c_in as u32));
        batch.set_bytes(5, &(kernel_size as u32));
        batch.set_bytes(6, &(stride as u32));
        batch.set_bytes(7, &(dilation as u32));
        batch.set_bytes(8, &pad_left);
        batch.dispatch_threads((k_c, t_out, 1), (k_c.min(32), t_out.min(8), 1));
    }

    /// Dispatches FP32 GEMM `Y[M, N] = X[M, K] @ W[N, K]^T (+ bias)` using `SharedF32Ops`
    /// (automatically selecting Metal 4 NAX 64x64 `f32_gemm_nax`, 32x32 `f32_gemm`, or `f32_gemv`).
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on dispatch error.
    pub fn matmul_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let has_bias = u32::from(bias.is_some());
        let bias_slice = bias.unwrap_or_else(|| self.dummy_buf.as_slice());

        if m == 1 {
            batch.set_pipeline(self.f32_ops.f32_gemv());
            batch.set_slice(0, x);
            batch.set_slice(1, w);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &(k as u32));
            batch.set_bytes(5, &(n as u32));
            batch.set_bytes(6, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        } else {
            let (pso, tile) = if let Some(nax) = self.f32_ops.f32_gemm_nax()
                && m >= 32
                && n >= 32
            {
                (nax, 64usize)
            } else {
                (self.f32_ops.f32_gemm(), 32usize)
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_slice(1, w);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &(m as u32));
            batch.set_bytes(5, &(k as u32));
            batch.set_bytes(6, &(n as u32));
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(tile), m.div_ceil(tile), 1), (128, 1, 1));
        }
        Ok(())
    }

    /// Direct FP32 1D convolution (`[T_in, C_in] -> [T_out, C_out]`) for small-channel stages.
    pub fn conv1d_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        t_in: usize,
        t_out: usize,
        c_in: usize,
        c_out: usize,
        kernel_size: usize,
        stride: usize,
        dilation: usize,
        pad_left: i32,
    ) {
        if c_out == 0 || t_out == 0 {
            return;
        }
        let has_bias = u32::from(bias.is_some());
        let bias_slice = bias.unwrap_or_else(|| self.dummy_buf.as_slice());
        batch.set_pipeline(&self.conv1d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, w);
        batch.set_slice(2, bias_slice);
        batch.set_slice(3, y);
        batch.set_bytes(4, &(t_in as u32));
        batch.set_bytes(5, &(t_out as u32));
        batch.set_bytes(6, &(c_in as u32));
        batch.set_bytes(7, &(c_out as u32));
        batch.set_bytes(8, &(kernel_size as u32));
        batch.set_bytes(9, &(stride as u32));
        batch.set_bytes(10, &(dilation as u32));
        batch.set_bytes(11, &pad_left);
        batch.set_bytes(12, &has_bias);
        batch.dispatch_threads((c_out, t_out, 1), (c_out.min(32), t_out.min(8), 1));
    }

    /// FP32 `ConvTranspose1d` with integrated `left_skip` cropping, automatically choosing the
    /// phase-grouped tiled Implicit-GEMM fast path for large channels.
    pub fn conv_transpose1d_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        t_in: usize,
        t_out_len: usize,
        left_skip: usize,
        c_in: usize,
        c_out: usize,
        kernel_size: usize,
        stride: usize,
    ) {
        if c_out == 0 || t_out_len == 0 || stride == 0 {
            return;
        }
        let has_bias = u32::from(bias.is_some());
        let bias_slice = bias.unwrap_or_else(|| self.dummy_buf.as_slice());

        if c_in >= 16 && c_out >= 16 && t_out_len >= 16 {
            let q_min = left_skip / stride;
            let q_max = (left_skip + t_out_len - 1) / stride;
            let num_q = q_max - q_min + 1;
            batch.set_pipeline(&self.conv_transpose1d_tiled_f32);
            batch.set_slice(0, x);
            batch.set_slice(1, w);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &(t_in as u32));
            batch.set_bytes(5, &(t_out_len as u32));
            batch.set_bytes(6, &(left_skip as u32));
            batch.set_bytes(7, &(c_in as u32));
            batch.set_bytes(8, &(c_out as u32));
            batch.set_bytes(9, &(kernel_size as u32));
            batch.set_bytes(10, &(stride as u32));
            batch.set_bytes(11, &has_bias);
            #[cfg(feature = "cuda")]
            batch.dispatch_threadgroups(
                (c_out.div_ceil(16), num_q.div_ceil(16), stride),
                (16, 16, 1),
            );
            #[cfg(not(feature = "cuda"))]
            batch.dispatch_threadgroups(
                (c_out.div_ceil(32), num_q.div_ceil(32), stride),
                (128, 1, 1),
            );
        } else {
            batch.set_pipeline(&self.conv_transpose1d_f32);
            batch.set_slice(0, x);
            batch.set_slice(1, w);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &(t_in as u32));
            batch.set_bytes(5, &(t_out_len as u32));
            batch.set_bytes(6, &(left_skip as u32));
            batch.set_bytes(7, &(c_in as u32));
            batch.set_bytes(8, &(c_out as u32));
            batch.set_bytes(9, &(kernel_size as u32));
            batch.set_bytes(10, &(stride as u32));
            batch.set_bytes(11, &has_bias);
            batch.dispatch_threads((c_out, t_out_len, 1), (c_out.min(32), t_out_len.min(8), 1));
        }
    }

    /// Single-pass fused BigVGAN `Activation1d(SnakeBeta)` in threadgroup SRAM.
    pub fn kaiser_act1d_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        w_up_even: BufferSlice<'_>,
        w_up_odd: BufferSlice<'_>,
        w_dn: BufferSlice<'_>,
        exp_alpha: BufferSlice<'_>,
        inv_beta: BufferSlice<'_>,
        y: BufferSlice<'_>,
        t_len: usize,
        channels: usize,
    ) {
        if t_len == 0 || channels == 0 {
            return;
        }
        batch.set_pipeline(&self.kaiser_act1d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, w_up_even);
        batch.set_slice(2, w_up_odd);
        batch.set_slice(3, w_dn);
        batch.set_slice(4, exp_alpha);
        batch.set_slice(5, inv_beta);
        batch.set_slice(6, y);
        batch.set_bytes(7, &(t_len as u32));
        batch.set_bytes(8, &(channels as u32));
        batch.dispatch_threadgroups((channels.div_ceil(32), t_len.div_ceil(32), 1), (32, 8, 1));
    }

    /// Accumulates `dst[i] += src[i] * scale` in FP32 via `tensa-ops` `add_scaled_f32`.
    pub fn add_scaled_f32(
        &self,
        batch: &ScopedBatch,
        dst: BufferSlice<'_>,
        src: BufferSlice<'_>,
        n_elem: usize,
        scale: f32,
    ) {
        if n_elem == 0 {
            return;
        }
        let params = AddScaledF32Params {
            count: n_elem as u32,
            alpha: 1.0,
            beta: scale,
        };
        batch.set_pipeline(&self.add_scaled_f32);
        batch.set_slice(0, dst);
        batch.set_slice(1, src);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &params);
        batch.dispatch_threads((n_elem, 1, 1), (n_elem.min(256), 1, 1));
    }

    /// Bounds final waveform samples in-place via `tanh` or `clamp(-1, 1)`.
    pub fn final_bound_f32(
        &self,
        batch: &ScopedBatch,
        data: BufferSlice<'_>,
        n_elem: usize,
        use_tanh: bool,
    ) {
        if n_elem == 0 {
            return;
        }
        let tanh_u = u32::from(use_tanh);
        batch.set_pipeline(&self.final_bound_f32);
        batch.set_slice(0, data);
        batch.set_bytes(1, &(n_elem as u32));
        batch.set_bytes(2, &tanh_u);
        batch.dispatch_threads((n_elem, 1, 1), (n_elem.min(256), 1, 1));
    }
}
