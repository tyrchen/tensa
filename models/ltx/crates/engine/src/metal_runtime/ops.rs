//! High-level safe Metal compute kernel dispatchers for LTX-2.5 (`clade:DES-419`).

use std::sync::Arc;

use half::bf16;
use tensa_ops::{AdaLnModulateParams, GatedResidualAddParams};

use crate::metal_runtime::{
    MetalError,
    context::{
        BufferSlice, CommandBatch, ComputePipeline, MetalBuffer, MetalContext, ScratchArena,
    },
    loader::LinearWeight,
};

type Pso = ComputePipeline;

const ZEROS_BF16_ELEMS: usize = 65_536;

#[repr(C)]
#[derive(Clone, Copy)]
struct Vbf16ActParams {
    count: u32,
    act_mode: u32,
    beta: f32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AddScaledF32Params {
    count: u32,
    alpha: f32,
    beta: f32,
}

/// Pre-compiled Metal compute pipelines and safe dispatchers for LTX-2.5 inference.
pub struct MetalOps {
    ctx: Arc<MetalContext>,
    dummy_buf: MetalBuffer,
    zeros_bf16: MetalBuffer,
    fwht_block_bf16: Pso,
    gelu_fwht_block_bf16: Pso,
    int8_gemv: Pso,
    int8_gemm_m3: Pso,
    int8_gemm_nax_32: Option<Pso>,
    int8_gemm_nax_64: Option<Pso>,
    rmsnorm_bf16: Pso,
    adaln_modulate_bf16: Pso,
    rmsnorm_adaln_fwht_bf16: Pso,
    affine_mod_bf16: Pso,
    bias_add_rows_bf16: Pso,
    gated_residual_add_bf16: Pso,
    gelu_approx_bf16: Pso,
    geglu_bf16: Pso,
    embed_lookup_bf16: Pso,
    vbf16_add_scaled: Pso,
    vbf16_add_scaled_vec8: Pso,
    apply_attn_gate_bf16: Pso,
    scatter_layer_rms_bf16: Pso,
    add_scaled_f32: Pso,
    apply_split_rope_bf16: Pso,
    apply_shared_rope_bf16: Pso,
    flash_sdpa_bf16_m3: Pso,
    flash_sdpa_bf16_nax: Option<Pso>,
}

impl std::fmt::Debug for MetalOps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalOps")
            .field("device", &self.ctx.device_name())
            .field("nax", &self.ctx.supports_nax())
            .finish()
    }
}

impl MetalOps {
    /// Compiles and caches all core compute pipelines from the embedded AOT `.metallib`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if any shader pipeline fails to compile.
    pub fn new(ctx: Arc<MetalContext>) -> Result<Self, MetalError> {
        let dummy_buf = ctx.alloc_buffer(64)?;
        let zeros_bf16 = ctx.buffer_from_slice(&vec![bf16::ZERO; ZEROS_BF16_ELEMS])?;
        let shared_ops = ctx.load_shared_ops_library()?;
        let use_nax = ctx.supports_nax();
        Ok(Self {
            fwht_block_bf16: ctx.pipeline("fwht_block_bf16")?,
            gelu_fwht_block_bf16: ctx.pipeline("gelu_fwht_block_bf16")?,
            int8_gemv: ctx.pipeline("int8_gemv")?,
            int8_gemm_m3: ctx.pipeline("int8_gemm_m3")?,
            int8_gemm_nax_32: if use_nax {
                Some(ctx.pipeline("int8_gemm_nax_32")?)
            } else {
                None
            },
            int8_gemm_nax_64: if use_nax {
                Some(ctx.pipeline("int8_gemm_nax_64")?)
            } else {
                None
            },
            rmsnorm_bf16: shared_ops.pipeline("rmsnorm_bf16")?,
            adaln_modulate_bf16: shared_ops.pipeline("adaln_modulate_bf16")?,
            rmsnorm_adaln_fwht_bf16: ctx.pipeline("rmsnorm_adaln_fwht_bf16")?,
            affine_mod_bf16: ctx.pipeline("affine_mod_bf16")?,
            bias_add_rows_bf16: shared_ops.pipeline("bias_add_rows_bf16")?,
            gated_residual_add_bf16: shared_ops.pipeline("gated_residual_add_bf16")?,
            gelu_approx_bf16: ctx.pipeline("gelu_approx_bf16")?,
            geglu_bf16: shared_ops.pipeline("geglu_bf16")?,
            embed_lookup_bf16: ctx.pipeline("embed_lookup_bf16")?,
            vbf16_add_scaled: shared_ops.pipeline("vbf16_add_scaled")?,
            vbf16_add_scaled_vec8: shared_ops.pipeline("vbf16_add_scaled_vec8")?,
            apply_attn_gate_bf16: ctx.pipeline("apply_attn_gate_bf16")?,
            scatter_layer_rms_bf16: ctx.pipeline("scatter_layer_rms_bf16")?,
            add_scaled_f32: shared_ops.pipeline("add_scaled_f32")?,
            apply_split_rope_bf16: ctx.pipeline("apply_split_rope_bf16")?,
            apply_shared_rope_bf16: ctx.pipeline("apply_shared_rope_bf16")?,
            flash_sdpa_bf16_m3: ctx.pipeline("flash_sdpa_bf16_m3")?,
            flash_sdpa_bf16_nax: if use_nax {
                Some(ctx.pipeline("flash_sdpa_bf16_nax")?)
            } else {
                None
            },
            ctx,
            dummy_buf,
            zeros_bf16,
        })
    }

    /// Underlying [`MetalContext`].
    #[must_use]
    pub fn ctx(&self) -> &Arc<MetalContext> {
        &self.ctx
    }

    /// No-op on serial `ScopedBatch` compute encoders (`MTLDispatchTypeSerial` on Metal and single
    /// CUDA stream already enforce strict dispatch-to-dispatch ordering without forcing L2 cache
    /// drains).
    pub fn barrier(&self, _batch: &CommandBatch) {}

    /// Encodes normalized block-wise Fast Walsh-Hadamard Transform (`1 / sqrt(group_size)`)
    /// along the inner dimension `k` of `x[m, k]` -> `y[m, k]` (BF16). Safe in-place (`x == y`).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `group_size` is invalid or does not divide `k`.
    pub fn fwht_block(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        group_size: usize,
    ) -> Result<(), MetalError> {
        if !group_size.is_power_of_two() || !(2..=1024).contains(&group_size) {
            return Err(MetalError::Shape(format!(
                "fwht_block: unsupported group_size {group_size}"
            )));
        }
        if !k.is_multiple_of(group_size) {
            return Err(MetalError::Shape(format!(
                "fwht_block: k={k} is not divisible by group_size={group_size}"
            )));
        }
        check_bf16_bounds("fwht_block.x", x, m, k)?;
        check_bf16_bounds("fwht_block.y", y, m, k)?;
        if m == 0 || k == 0 {
            return Ok(());
        }

        let m_u = to_u32("fwht_block.m", m)?;
        let k_u = to_u32("fwht_block.k", k)?;
        let g_u = to_u32("fwht_block.g", group_size)?;

        batch.set_pipeline(&self.fwht_block_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &m_u);
        batch.set_bytes(3, &k_u);
        batch.set_bytes(4, &g_u);

        let tg_x = (group_size / 2).clamp(32, 256);
        batch.dispatch_threadgroups((k / group_size, m, 1), (tg_x, 1, 1));
        Ok(())
    }

    /// Fused `gelu_approx` + block-wise normalized Regular Hadamard Transform (`clade:DES-421`
    /// P1.2). Eliminates the intermediate DRAM round-trip between FFN GELU and ConvRot `ff_out`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `group_size` is invalid or does not divide `k`.
    pub fn gelu_fwht_block(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        group_size: usize,
    ) -> Result<(), MetalError> {
        if !group_size.is_power_of_two() || !(2..=1024).contains(&group_size) {
            return Err(MetalError::Shape(format!(
                "gelu_fwht_block: unsupported group_size {group_size}"
            )));
        }
        if !k.is_multiple_of(group_size) {
            return Err(MetalError::Shape(format!(
                "gelu_fwht_block: k={k} is not divisible by group_size={group_size}"
            )));
        }
        check_bf16_bounds("gelu_fwht_block.x", x, m, k)?;
        check_bf16_bounds("gelu_fwht_block.y", y, m, k)?;
        if m == 0 || k == 0 {
            return Ok(());
        }

        let m_u = to_u32("gelu_fwht_block.m", m)?;
        let k_u = to_u32("gelu_fwht_block.k", k)?;
        let g_u = to_u32("gelu_fwht_block.g", group_size)?;

        batch.set_pipeline(&self.gelu_fwht_block_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &m_u);
        batch.set_bytes(3, &k_u);
        batch.set_bytes(4, &g_u);

        let tg_x = (group_size / 2).clamp(32, 256);
        batch.dispatch_threadgroups((k / group_size, m, 1), (tg_x, 1, 1));
        Ok(())
    }

    /// Encodes `y[m, n] = x[m, k] @ W[n, k]^T (+ bias)` supporting BF16, INT8 rowwise, and
    /// INT8-ConvRot (automatically fusing online Block-FWHT via `arena` when needed).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions or buffer capacities are invalid.
    pub fn linear(
        &self,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        w: &LinearWeight,
        y: BufferSlice<'_>,
        m: usize,
    ) -> Result<(), MetalError> {
        let k = w.in_features();
        if let Some(group_size) = w.convrot_group_size() {
            let x_rot = arena.alloc_elems::<half::bf16>(m * k)?;
            self.fwht_block(batch, x, x_rot, m, k, group_size)?;
            return self.linear_pre_rotated(batch, x_rot, w, y, m);
        }
        self.linear_pre_rotated(batch, x, w, y, m)
    }

    /// Encodes `y[m, n] = x_ready[m, k] @ W[n, k]^T (+ bias)` assuming `x_ready` has ALREADY
    /// been Block-FWHT rotated if `w` is an INT8-ConvRot layer (enables rotating once for Q/K/V).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions or buffer capacities are invalid.
    pub fn linear_pre_rotated(
        &self,
        batch: &CommandBatch,
        x_ready: BufferSlice<'_>,
        w: &LinearWeight,
        y: BufferSlice<'_>,
        m: usize,
    ) -> Result<(), MetalError> {
        let k = w.in_features();
        let n = w.out_features();
        check_bf16_bounds("linear.x", x_ready, m, k)?;
        check_bf16_bounds("linear.y", y, m, n)?;
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }

        let m_u = to_u32("linear.m", m)?;
        let k_u = to_u32("linear.k", k)?;
        let n_u = to_u32("linear.n", n)?;

        match w {
            LinearWeight::Bf16 { weight, bias, .. } => {
                self.ctx.shared_bf16().linear_bf16(
                    batch,
                    x_ready,
                    weight,
                    bias.as_ref(),
                    y,
                    m,
                    k,
                    n,
                    self.ctx.supports_nax(),
                )?;
            }
            LinearWeight::Int8 {
                weight,
                scale,
                bias,
                ..
            } => {
                let (bias_buf, has_bias) = match bias {
                    Some(b) => (b, 1u32),
                    None => (&self.dummy_buf, 0u32),
                };
                if m == 1 {
                    batch.set_pipeline(&self.int8_gemv);
                    batch.set_slice(0, x_ready);
                    batch.set_buffer(1, weight, 0);
                    batch.set_buffer(2, scale, 0);
                    batch.set_buffer(3, bias_buf, 0);
                    batch.set_slice(4, y);
                    batch.set_bytes(5, &k_u);
                    batch.set_bytes(6, &n_u);
                    batch.set_bytes(7, &has_bias);
                    batch.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
                } else if m >= 64
                    && n >= 64
                    && let Some(pso) = &self.int8_gemm_nax_64
                {
                    batch.set_pipeline(pso);
                    batch.set_slice(0, x_ready);
                    batch.set_buffer(1, weight, 0);
                    batch.set_buffer(2, scale, 0);
                    batch.set_buffer(3, bias_buf, 0);
                    batch.set_slice(4, y);
                    batch.set_bytes(5, &m_u);
                    batch.set_bytes(6, &k_u);
                    batch.set_bytes(7, &n_u);
                    batch.set_bytes(8, &has_bias);
                    batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
                } else if let Some(pso) = &self.int8_gemm_nax_32 {
                    batch.set_pipeline(pso);
                    batch.set_slice(0, x_ready);
                    batch.set_buffer(1, weight, 0);
                    batch.set_buffer(2, scale, 0);
                    batch.set_buffer(3, bias_buf, 0);
                    batch.set_slice(4, y);
                    batch.set_bytes(5, &m_u);
                    batch.set_bytes(6, &k_u);
                    batch.set_bytes(7, &n_u);
                    batch.set_bytes(8, &has_bias);
                    batch.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1));
                } else {
                    batch.set_pipeline(&self.int8_gemm_m3);
                    batch.set_slice(0, x_ready);
                    batch.set_buffer(1, weight, 0);
                    batch.set_buffer(2, scale, 0);
                    batch.set_buffer(3, bias_buf, 0);
                    batch.set_slice(4, y);
                    batch.set_bytes(5, &m_u);
                    batch.set_bytes(6, &k_u);
                    batch.set_bytes(7, &n_u);
                    batch.set_bytes(8, &has_bias);
                    batch.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1));
                }
            }
        }
        Ok(())
    }

    /// Row-wise RMSNorm over `[num_rows, dim]` BF16 with optional learned weight `[dim]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        weight: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        num_rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("rmsnorm.x", x, num_rows, dim)?;
        check_bf16_bounds("rmsnorm.y", y, num_rows, dim)?;
        if let Some(w) = weight {
            check_bf16_bounds("rmsnorm.weight", w, 1, dim)?;
        }
        if num_rows == 0 || dim == 0 {
            return Ok(());
        }
        let dim_u = to_u32("rmsnorm.dim", dim)?;
        if let Some(w) = weight {
            batch.set_pipeline(&self.rmsnorm_bf16);
            batch.set_slice(0, x);
            batch.set_slice(1, w);
            batch.set_slice(2, y);
            batch.set_bytes(3, &dim_u);
            batch.set_bytes(4, &eps);
            batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
        } else {
            let params = AdaLnModulateParams {
                num_tokens: to_u32("rmsnorm.num_rows", num_rows)?,
                hidden_dim: dim_u,
                broadcast_cond: 1,
                use_rmsnorm: 1,
                eps,
                pad0: 0,
            };
            let owned_zeros = if dim > ZEROS_BF16_ELEMS {
                Some(self.ctx.buffer_from_slice(&vec![bf16::ZERO; dim])?)
            } else {
                None
            };
            let zeros_buf = owned_zeros.as_ref().unwrap_or(&self.zeros_bf16);
            batch.set_pipeline(&self.adaln_modulate_bf16);
            batch.set_slice(0, x);
            batch.set_buffer(1, zeros_buf, 0);
            batch.set_buffer(2, zeros_buf, 0);
            batch.set_slice(3, y);
            batch.set_bytes(4, &params);
            batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
        }
        Ok(())
    }

    /// Fused `RMSNorm(x) * (1 + scale) + shift` over `[num_rows, dim]` BF16.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_adaln(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        y: BufferSlice<'_>,
        num_rows: usize,
        dim: usize,
        eps: f32,
        per_row_mod: bool,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("rmsnorm_adaln.x", x, num_rows, dim)?;
        check_bf16_bounds("rmsnorm_adaln.y", y, num_rows, dim)?;
        let mod_rows = if per_row_mod { num_rows } else { 1 };
        check_bf16_bounds("rmsnorm_adaln.scale", scale, mod_rows, dim)?;
        check_bf16_bounds("rmsnorm_adaln.shift", shift, mod_rows, dim)?;
        if num_rows == 0 || dim == 0 {
            return Ok(());
        }
        let params = AdaLnModulateParams {
            num_tokens: to_u32("rmsnorm_adaln.rows", num_rows)?,
            hidden_dim: to_u32("rmsnorm_adaln.dim", dim)?,
            broadcast_cond: u32::from(!per_row_mod),
            use_rmsnorm: 1,
            eps,
            pad0: 0,
        };
        batch.set_pipeline(&self.adaln_modulate_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, shift);
        batch.set_slice(2, scale);
        batch.set_slice(3, y);
        batch.set_bytes(4, &params);
        batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Fused `RMSNorm(x) * (1 + scale) + shift` + Block-wise Regular Hadamard Transform
    /// (`H_4^{\otimes k}`), optionally also writing un-rotated `y_norm` for gated attention.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `group_size` is invalid or buffer bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_adaln_fwht(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        y_rot: BufferSlice<'_>,
        y_norm: Option<BufferSlice<'_>>,
        num_rows: usize,
        dim: usize,
        eps: f32,
        group_size: usize,
        per_row_mod: bool,
    ) -> Result<(), MetalError> {
        if !group_size.is_power_of_two() || !(2..=1024).contains(&group_size) {
            return Err(MetalError::Shape(format!(
                "rmsnorm_adaln_fwht: unsupported group_size {group_size}"
            )));
        }
        if !dim.is_multiple_of(group_size) {
            return Err(MetalError::Shape(format!(
                "rmsnorm_adaln_fwht: dim={dim} not divisible by group_size={group_size}"
            )));
        }
        check_bf16_bounds("rmsnorm_adaln_fwht.x", x, num_rows, dim)?;
        check_bf16_bounds("rmsnorm_adaln_fwht.y_rot", y_rot, num_rows, dim)?;
        let (yn_slice, write_norm_u) = match y_norm {
            Some(yn) => {
                check_bf16_bounds("rmsnorm_adaln_fwht.y_norm", yn, num_rows, dim)?;
                (yn, 1u32)
            }
            None => (y_rot, 0u32),
        };
        let mod_rows = if per_row_mod { num_rows } else { 1 };
        check_bf16_bounds("rmsnorm_adaln_fwht.scale", scale, mod_rows, dim)?;
        check_bf16_bounds("rmsnorm_adaln_fwht.shift", shift, mod_rows, dim)?;
        if num_rows == 0 || dim == 0 {
            return Ok(());
        }
        let dim_u = to_u32("rmsnorm_adaln_fwht.dim", dim)?;
        let g_u = to_u32("rmsnorm_adaln_fwht.group_size", group_size)?;
        let per_row_u = u32::from(per_row_mod);
        batch.set_pipeline(&self.rmsnorm_adaln_fwht_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, scale);
        batch.set_slice(2, shift);
        batch.set_slice(3, y_rot);
        batch.set_slice(4, yn_slice);
        batch.set_bytes(5, &dim_u);
        batch.set_bytes(6, &eps);
        batch.set_bytes(7, &g_u);
        batch.set_bytes(8, &per_row_u);
        batch.set_bytes(9, &write_norm_u);
        batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Fused `LayerNorm(x) * (1 + scale) + shift` over `[num_rows, dim]` BF16
    /// (zero-mean `nn.LayerNorm(elementwise_affine=False)` matching LTX-2.5 DiT final `norm_out`).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_adaln(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        y: BufferSlice<'_>,
        num_rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("layernorm_adaln.x", x, num_rows, dim)?;
        check_bf16_bounds("layernorm_adaln.y", y, num_rows, dim)?;
        check_bf16_bounds("layernorm_adaln.scale", scale, 1, dim)?;
        check_bf16_bounds("layernorm_adaln.shift", shift, 1, dim)?;
        if num_rows == 0 || dim == 0 {
            return Ok(());
        }
        let params = AdaLnModulateParams {
            num_tokens: to_u32("layernorm_adaln.rows", num_rows)?,
            hidden_dim: to_u32("layernorm_adaln.dim", dim)?,
            broadcast_cond: 1,
            use_rmsnorm: 0,
            eps,
            pad0: 0,
        };
        batch.set_pipeline(&self.adaln_modulate_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, shift);
        batch.set_slice(2, scale);
        batch.set_slice(3, y);
        batch.set_bytes(4, &params);
        batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Pure affine AdaLN modulation WITHOUT normalization: `y = x * (1 + scale) + shift`
    /// (matching LTX-2.5 `apply_cross_attention_adaln` on text K/V context).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn affine_mod(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        y: BufferSlice<'_>,
        num_rows: usize,
        dim: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("affine_mod.x", x, num_rows, dim)?;
        check_bf16_bounds("affine_mod.y", y, num_rows, dim)?;
        check_bf16_bounds("affine_mod.scale", scale, 1, dim)?;
        check_bf16_bounds("affine_mod.shift", shift, 1, dim)?;
        if num_rows == 0 || dim == 0 {
            return Ok(());
        }
        let rows_u = to_u32("affine_mod.rows", num_rows)?;
        let dim_u = to_u32("affine_mod.dim", dim)?;
        batch.set_pipeline(&self.affine_mod_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, scale);
        batch.set_slice(2, shift);
        batch.set_slice(3, y);
        batch.set_bytes(4, &rows_u);
        batch.set_bytes(5, &dim_u);
        batch.dispatch_threads((dim, num_rows, 1), (dim.min(256), 1, 1));
        Ok(())
    }

    /// In-place broadcast row add: `x[r, d] += vec[d]` for `r in 0..num_rows`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    pub fn add_broadcast_row(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        vec: BufferSlice<'_>,
        num_rows: usize,
        dim: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("add_broadcast_row.x", x, num_rows, dim)?;
        check_bf16_bounds("add_broadcast_row.vec", vec, 1, dim)?;
        if num_rows == 0 || dim == 0 {
            return Ok(());
        }
        let rows_u = to_u32("add_broadcast_row.rows", num_rows)?;
        let dim_u = to_u32("add_broadcast_row.dim", dim)?;
        batch.set_pipeline(&self.bias_add_rows_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, vec);
        batch.set_bytes(2, &rows_u);
        batch.set_bytes(3, &dim_u);
        batch.dispatch_threads((dim, num_rows, 1), (dim.min(256), 1, 1));
        Ok(())
    }

    /// Fused gated residual connection: `out = x + gate * y` over `[num_rows, dim]` BF16.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_gate_add(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        out: BufferSlice<'_>,
        num_rows: usize,
        dim: usize,
        per_row_gate: bool,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("residual_gate_add.x", x, num_rows, dim)?;
        check_bf16_bounds("residual_gate_add.y", y, num_rows, dim)?;
        check_bf16_bounds("residual_gate_add.out", out, num_rows, dim)?;
        let g_rows = if per_row_gate { num_rows } else { 1 };
        check_bf16_bounds("residual_gate_add.gate", gate, g_rows, dim)?;
        if num_rows == 0 || dim == 0 {
            return Ok(());
        }
        let params = GatedResidualAddParams {
            num_tokens: to_u32("residual_gate_add.rows", num_rows)?,
            hidden_dim: to_u32("residual_gate_add.dim", dim)?,
            broadcast_gate: u32::from(!per_row_gate),
            pad0: 0,
        };
        batch.set_pipeline(&self.gated_residual_add_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_slice(2, gate);
        batch.set_slice(3, out);
        batch.set_bytes(4, &params);
        batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Tanh-approximate GELU over `n` BF16 elements (safe in-place).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    pub fn gelu_approx(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        n: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("gelu_approx.x", x, 1, n)?;
        check_bf16_bounds("gelu_approx.y", y, 1, n)?;
        if n == 0 {
            return Ok(());
        }
        let n_u = to_u32("gelu_approx.n", n)?;
        batch.set_pipeline(&self.gelu_approx_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &n_u);
        batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1));
        Ok(())
    }

    /// SiLU activation over `n` BF16 elements.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    pub fn silu(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        n: usize,
    ) -> Result<(), MetalError> {
        self.ctx.shared_bf16().silu_bf16(batch, x, y, n)?;
        Ok(())
    }

    /// Fused SwiGLU `silu(gate) * up` over `n` BF16 elements.
    ///
    /// # Errors
    /// Returns [`MetalError`] if bounds are invalid.
    pub fn swiglu(
        &self,
        batch: &CommandBatch,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        n: usize,
    ) -> Result<(), MetalError> {
        self.ctx
            .shared_bf16()
            .swiglu_bf16(batch, gate, up, out, n)?;
        Ok(())
    }

    /// Fused GeGLU (`gelu_approx(gate) * up`) over `n` BF16 elements (Gemma 4 MLP).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    pub fn geglu(
        &self,
        batch: &CommandBatch,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        n: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("geglu.gate", gate, 1, n)?;
        check_bf16_bounds("geglu.up", up, 1, n)?;
        check_bf16_bounds("geglu.out", out, 1, n)?;
        if n == 0 {
            return Ok(());
        }
        let n_u = to_u32("geglu.n", n)?;
        batch.set_pipeline(&self.geglu_bf16);
        batch.set_slice(0, gate);
        batch.set_slice(1, up);
        batch.set_slice(2, out);
        batch.set_bytes(3, &n_u);
        batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1));
        Ok(())
    }

    /// Embedding table lookup with scaling (`out[t, d] = table[ids[t], d] * scale`).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup(
        &self,
        batch: &CommandBatch,
        token_ids: BufferSlice<'_>,
        table: BufferSlice<'_>,
        out: BufferSlice<'_>,
        seq_len: usize,
        dim: usize,
        vocab_size: usize,
        scale: f32,
    ) -> Result<(), MetalError> {
        check_f32_bounds("embed_lookup.ids", token_ids, 1, seq_len)?;
        check_bf16_bounds("embed_lookup.table", table, vocab_size, dim)?;
        check_bf16_bounds("embed_lookup.out", out, seq_len, dim)?;
        if seq_len == 0 || dim == 0 {
            return Ok(());
        }
        let l_u = to_u32("embed_lookup.seq_len", seq_len)?;
        let d_u = to_u32("embed_lookup.dim", dim)?;
        let v_u = to_u32("embed_lookup.vocab", vocab_size)?;
        batch.set_pipeline(&self.embed_lookup_bf16);
        batch.set_slice(0, token_ids);
        batch.set_slice(1, table);
        batch.set_slice(2, out);
        batch.set_bytes(3, &l_u);
        batch.set_bytes(4, &d_u);
        batch.set_bytes(5, &v_u);
        batch.set_bytes(6, &scale);
        batch.dispatch_threads((dim, seq_len, 1), (dim.min(256), 1, 1));
        Ok(())
    }

    /// Vector add with scalar multiplier: `out = a + scalar * b`. Safe in-place.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    pub fn add_scaled(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        out: BufferSlice<'_>,
        n: usize,
        scalar: f32,
    ) -> Result<(), MetalError> {
        self.ctx
            .shared_bf16()
            .add_scaled_bf16(batch, a, b, out, scalar, n)?;
        Ok(())
    }

    /// Scalar multiply: `out = x * scalar`. Safe in-place.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    pub fn scale(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        n: usize,
        scalar: f32,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("scale.x", x, 1, n)?;
        check_bf16_bounds("scale.out", out, 1, n)?;
        if n == 0 {
            return Ok(());
        }
        let params = Vbf16ActParams {
            count: to_u32("scale.n", n)?,
            act_mode: 0,
            beta: 0.0,
            scale: scalar,
        };
        if n.is_multiple_of(8) && x.offset().is_multiple_of(16) && out.offset().is_multiple_of(16) {
            let n8 = n / 8;
            batch.set_pipeline(&self.vbf16_add_scaled_vec8);
            batch.set_slice(0, x);
            batch.set_slice(1, out);
            batch.set_bytes(2, &params);
            batch.dispatch_threads((n8, 1, 1), (n8.min(256), 1, 1));
        } else {
            batch.set_pipeline(&self.vbf16_add_scaled);
            batch.set_slice(0, x);
            batch.set_slice(1, out);
            batch.set_bytes(2, &params);
            batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1));
        }
        Ok(())
    }

    /// LTX-2.5 Gated Attention: `x[l, h, d] *= 2.0 * sigmoid(gate_logits[l, h])` in-place.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    pub fn apply_attn_gate(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        gate_logits: BufferSlice<'_>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("attn_gate.x", x, seq_len, num_heads * head_dim)?;
        check_bf16_bounds("attn_gate.logits", gate_logits, seq_len, num_heads)?;
        if seq_len == 0 || num_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let l_u = to_u32("attn_gate.l", seq_len)?;
        let h_u = to_u32("attn_gate.h", num_heads)?;
        let d_u = to_u32("attn_gate.d", head_dim)?;
        batch.set_pipeline(&self.apply_attn_gate_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, gate_logits);
        batch.set_bytes(2, &l_u);
        batch.set_bytes(3, &h_u);
        batch.set_bytes(4, &d_u);
        batch.dispatch_threads(
            (head_dim, num_heads, seq_len),
            (head_dim.min(64), num_heads.min(4), 1),
        );
        Ok(())
    }

    /// FeatureExtractorV2 scatter: RMSNorms `x[seq_len, dim]` per token, zeros masked rows, and
    /// writes into `out[seq_len, dim * num_layers]` at `(t, d * num_layers + layer_idx)`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_layer_rms(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        mask: BufferSlice<'_>,
        out: BufferSlice<'_>,
        seq_len: usize,
        dim: usize,
        num_layers: usize,
        layer_idx: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("scatter_rms.x", x, seq_len, dim)?;
        check_f32_bounds("scatter_rms.mask", mask, 1, seq_len)?;
        check_bf16_bounds("scatter_rms.out", out, seq_len, dim * num_layers)?;
        if seq_len == 0 || dim == 0 {
            return Ok(());
        }
        let d_u = to_u32("scatter_rms.dim", dim)?;
        let nl_u = to_u32("scatter_rms.num_layers", num_layers)?;
        let li_u = to_u32("scatter_rms.layer_idx", layer_idx)?;
        batch.set_pipeline(&self.scatter_layer_rms_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, mask);
        batch.set_slice(2, out);
        batch.set_bytes(3, &d_u);
        batch.set_bytes(4, &nl_u);
        batch.set_bytes(5, &li_u);
        batch.set_bytes(6, &eps);
        batch.dispatch_threadgroups((seq_len, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Casts `n` BF16 elements to FP32.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    pub fn cast_bf16_to_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        n: usize,
    ) -> Result<(), MetalError> {
        self.ctx.shared_bf16().bf16_to_f32(batch, src, dst, n)?;
        Ok(())
    }

    /// Casts `n` FP32 elements to BF16.
    ///
    /// # Errors
    /// Returns [`MetalError`] if bounds are invalid.
    pub fn cast_f32_to_bf16(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        n: usize,
    ) -> Result<(), MetalError> {
        self.ctx.shared_bf16().f32_to_bf16(batch, src, dst, n)?;
        Ok(())
    }

    /// On-GPU FP32 Ancestral Euler SDE step: `out = sample + dt * velocity + noise_coeff * noise`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn ancestral_euler_step_f32(
        &self,
        batch: &CommandBatch,
        sample: BufferSlice<'_>,
        velocity: BufferSlice<'_>,
        noise: BufferSlice<'_>,
        out: BufferSlice<'_>,
        n: usize,
        dt: f32,
        noise_coeff: f32,
    ) -> Result<(), MetalError> {
        check_f32_bounds("euler.sample", sample, 1, n)?;
        check_f32_bounds("euler.velocity", velocity, 1, n)?;
        check_f32_bounds("euler.noise", noise, 1, n)?;
        check_f32_bounds("euler.out", out, 1, n)?;
        if n == 0 {
            return Ok(());
        }
        let n_u = to_u32("euler.n", n)?;
        let step_params = AddScaledF32Params {
            count: n_u,
            alpha: dt,
            beta: 1.0,
        };
        batch.set_pipeline(&self.add_scaled_f32);
        batch.set_slice(0, velocity);
        batch.set_slice(1, sample);
        batch.set_slice(2, out);
        batch.set_bytes(3, &step_params);
        batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1));
        if noise_coeff != 0.0 {
            let noise_params = AddScaledF32Params {
                count: n_u,
                alpha: noise_coeff,
                beta: 1.0,
            };
            batch.set_pipeline(&self.add_scaled_f32);
            batch.set_slice(0, noise);
            batch.set_slice(1, out);
            batch.set_slice(2, out);
            batch.set_bytes(3, &noise_params);
            batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1));
        }
        Ok(())
    }

    /// Applies LTX-2.5 Split-RoPE in-place to `x[seq_len, num_heads, head_dim]` (BF16).
    /// `cos_table` / `sin_table` have shape `[seq_len, num_heads * (head_dim / 2)]` (FP32).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `head_dim` is odd or bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_split_rope(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        cos_table: BufferSlice<'_>,
        sin_table: BufferSlice<'_>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(MetalError::Shape(format!(
                "apply_split_rope: head_dim ({head_dim}) must be non-zero even"
            )));
        }
        let half_d = head_dim / 2;
        check_bf16_bounds("split_rope.x", x, seq_len, num_heads * head_dim)?;
        check_f32_bounds("split_rope.cos", cos_table, seq_len, num_heads * half_d)?;
        check_f32_bounds("split_rope.sin", sin_table, seq_len, num_heads * half_d)?;
        if seq_len == 0 || num_heads == 0 {
            return Ok(());
        }
        let l_u = to_u32("split_rope.seq_len", seq_len)?;
        let h_u = to_u32("split_rope.num_heads", num_heads)?;
        let d_u = to_u32("split_rope.head_dim", head_dim)?;

        batch.set_pipeline(&self.apply_split_rope_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, cos_table);
        batch.set_slice(2, sin_table);
        batch.set_bytes(3, &l_u);
        batch.set_bytes(4, &h_u);
        batch.set_bytes(5, &d_u);
        batch.dispatch_threads(
            (half_d, num_heads, seq_len),
            (half_d.min(64), num_heads.min(4), 1),
        );
        Ok(())
    }

    /// Applies broadcast-across-heads Split-RoPE (Gemma 4) in-place to `x[seq_len, num_heads,
    /// head_dim]`. `cos_table` / `sin_table` have shape `[seq_len, head_dim / 2]` (FP32).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `head_dim` is odd or bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_shared_rope(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        cos_table: BufferSlice<'_>,
        sin_table: BufferSlice<'_>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(MetalError::Shape(format!(
                "apply_shared_rope: head_dim ({head_dim}) must be non-zero even"
            )));
        }
        let half_d = head_dim / 2;
        check_bf16_bounds("shared_rope.x", x, seq_len, num_heads * head_dim)?;
        check_f32_bounds("shared_rope.cos", cos_table, seq_len, half_d)?;
        check_f32_bounds("shared_rope.sin", sin_table, seq_len, half_d)?;
        if seq_len == 0 || num_heads == 0 {
            return Ok(());
        }
        let l_u = to_u32("shared_rope.seq_len", seq_len)?;
        let h_u = to_u32("shared_rope.num_heads", num_heads)?;
        let d_u = to_u32("shared_rope.head_dim", head_dim)?;

        batch.set_pipeline(&self.apply_shared_rope_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, cos_table);
        batch.set_slice(2, sin_table);
        batch.set_bytes(3, &l_u);
        batch.set_bytes(4, &h_u);
        batch.set_bytes(5, &d_u);
        batch.dispatch_threads(
            (half_d, num_heads, seq_len),
            (half_d.min(64), num_heads.min(4), 1),
        );
        Ok(())
    }

    /// Tiled Online-Softmax FlashAttention supporting Self-Attention (`l_q == l_k`),
    /// Cross-Attention (`l_q != l_k`), GQA/MHA (`num_heads % num_kv_heads == 0`), and
    /// optional causal masking. Automatically dispatches Metal 4 NAX when available.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions or buffer bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        l_q: usize,
        l_k: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        is_causal: bool,
    ) -> Result<(), MetalError> {
        self.flash_sdpa_windowed(
            batch,
            q,
            k,
            v,
            out,
            l_q,
            l_k,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            is_causal,
            0,
        )
    }

    /// FlashAttention with optional `sliding_window` (0 disables windowing), optional
    /// `first_valid_k` (masks left-padded tokens `[0..first_valid_k)`), and `head_dim <= 512`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions or buffer bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa_windowed(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        l_q: usize,
        l_k: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        is_causal: bool,
        sliding_window: usize,
    ) -> Result<(), MetalError> {
        self.flash_sdpa_masked(
            batch,
            q,
            k,
            v,
            out,
            l_q,
            l_k,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            is_causal,
            sliding_window,
            0,
        )
    }

    /// FlashAttention with optional `sliding_window` and left-padding mask (`first_valid_k`).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions or buffer bounds are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa_masked(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        l_q: usize,
        l_k: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        is_causal: bool,
        sliding_window: usize,
        first_valid_k: usize,
    ) -> Result<(), MetalError> {
        if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(MetalError::Shape(format!(
                "flash_sdpa: num_heads ({num_heads}) not divisible by num_kv_heads \
                 ({num_kv_heads})"
            )));
        }
        if head_dim == 0 || head_dim > 512 {
            return Err(MetalError::Shape(format!(
                "flash_sdpa: unsupported head_dim {head_dim} (expected 1..=512)"
            )));
        }
        check_bf16_bounds("flash_sdpa.q", q, l_q, num_heads * head_dim)?;
        check_bf16_bounds("flash_sdpa.k", k, l_k, num_kv_heads * head_dim)?;
        check_bf16_bounds("flash_sdpa.v", v, l_k, num_kv_heads * head_dim)?;
        check_bf16_bounds("flash_sdpa.out", out, l_q, num_heads * head_dim)?;
        if l_q == 0 || l_k == 0 || num_heads == 0 {
            return Ok(());
        }

        let lq_u = to_u32("flash_sdpa.l_q", l_q)?;
        let lk_u = to_u32("flash_sdpa.l_k", l_k)?;
        let h_u = to_u32("flash_sdpa.num_heads", num_heads)?;
        let hkv_u = to_u32("flash_sdpa.num_kv_heads", num_kv_heads)?;
        let d_u = to_u32("flash_sdpa.head_dim", head_dim)?;
        let causal_u = u32::from(is_causal);
        let win_u = to_u32("flash_sdpa.sliding_window", sliding_window)?;
        let fvk_u = to_u32("flash_sdpa.first_valid_k", first_valid_k)?;

        if sliding_window == 0
            && first_valid_k == 0
            && (head_dim == 64 || head_dim == 128)
            && l_q >= 8
            && let Some(pso) = &self.flash_sdpa_bf16_nax
        {
            batch.set_pipeline(pso);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_bytes(4, &lq_u);
            batch.set_bytes(5, &lk_u);
            batch.set_bytes(6, &h_u);
            batch.set_bytes(7, &hkv_u);
            batch.set_bytes(8, &d_u);
            batch.set_bytes(9, &scale);
            batch.set_bytes(10, &causal_u);
            batch.dispatch_threadgroups((num_heads, l_q.div_ceil(32), 1), (128, 1, 1));
        } else {
            batch.set_pipeline(&self.flash_sdpa_bf16_m3);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_bytes(4, &lq_u);
            batch.set_bytes(5, &lk_u);
            batch.set_bytes(6, &h_u);
            batch.set_bytes(7, &hkv_u);
            batch.set_bytes(8, &d_u);
            batch.set_bytes(9, &scale);
            batch.set_bytes(10, &causal_u);
            batch.set_bytes(11, &win_u);
            batch.set_bytes(12, &fvk_u);
            batch.dispatch_threadgroups((num_heads, l_q, 1), (32, 1, 1));
        }
        Ok(())
    }
}

fn to_u32(label: &str, v: usize) -> Result<u32, MetalError> {
    u32::try_from(v).map_err(|_| MetalError::Shape(format!("{label}={v} overflows u32")))
}

fn check_bf16_bounds(
    label: &str,
    slice: BufferSlice<'_>,
    rows: usize,
    cols: usize,
) -> Result<(), MetalError> {
    let need = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| MetalError::Shape(format!("{label} byte size overflow")))?;
    if slice.byte_len() < need {
        return Err(MetalError::Shape(format!(
            "{label} buffer too small: need {need}B for [{rows}, {cols}] BF16, got {}B",
            slice.byte_len()
        )));
    }
    Ok(())
}

fn check_f32_bounds(
    label: &str,
    slice: BufferSlice<'_>,
    rows: usize,
    cols: usize,
) -> Result<(), MetalError> {
    let need = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| MetalError::Shape(format!("{label} byte size overflow")))?;
    if slice.byte_len() < need {
        return Err(MetalError::Shape(format!(
            "{label} buffer too small: need {need}B for [{rows}, {cols}] F32, got {}B",
            slice.byte_len()
        )));
    }
    Ok(())
}
