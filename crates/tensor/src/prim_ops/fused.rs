//! Fused training super-op parameter structs and backend-neutral kernel encoders
//! (`AdamW`, `RMSNorm`, `LayerNorm`, `SwiGLU`, and FlashAttention-2 `SDPA`) (`clade:DES-504`).
#![forbid(unsafe_code)]

use tensa_core::{Backend, KernelEncoder, KernelLibrary};

use super::{PrimOps, QueuedPrim};
use crate::error::Result;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct AdamWParams {
    pub(crate) count: u32,
    pub(crate) beta1: f32,
    pub(crate) beta2: f32,
    pub(crate) one_minus_beta1: f32,
    pub(crate) one_minus_beta2: f32,
    pub(crate) inv_bc2: f32,
    pub(crate) step_size: f32,
    pub(crate) decay_factor: f32,
    pub(crate) eps: f32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct NormParams {
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) eps: f32,
    pub(crate) flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SwiGluParams {
    pub(crate) count: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SdpaParams {
    pub(crate) batch: u32,
    pub(crate) h_q: u32,
    pub(crate) h_kv: u32,
    pub(crate) s_q: u32,
    pub(crate) s_kv: u32,
    pub(crate) d: u32,
    pub(crate) is_causal: u32,
    pub(crate) scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CausalSoftmaxParams {
    pub(crate) batch_heads: u32,
    pub(crate) s_q: u32,
    pub(crate) s_kv: u32,
    pub(crate) is_causal: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SoftmaxBwdParams {
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) scale: f32,
    pub(crate) _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct AdaLnParams {
    pub(crate) batch: u32,
    pub(crate) seq: u32,
    pub(crate) dim: u32,
    pub(crate) mod_stride: u32,
    pub(crate) shift_off: u32,
    pub(crate) scale_off: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct RopeBshdParams {
    pub(crate) batch: u32,
    pub(crate) seq: u32,
    pub(crate) heads: u32,
    pub(crate) half_dim: u32,
    pub(crate) sin_sign: f32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GroupedConv1dParams {
    pub(crate) batch: u32,
    pub(crate) seq: u32,
    pub(crate) dim: u32,
    pub(crate) groups: u32,
    pub(crate) g_dim: u32,
    pub(crate) kernel_size: u32,
    pub(crate) pad: u32,
    pub(crate) act_mish: u32,
}

/// Cached fused super-op kernels loaded alongside [`PrimOps`].
#[derive(Debug)]
pub(crate) struct FusedOps<B: Backend> {
    pub(crate) adamw_f32: B::Kernel,
    pub(crate) adamw_foreach_f32: Option<B::Kernel>,
    pub(crate) rms_norm_fwd_f32: B::Kernel,
    pub(crate) rms_norm_bwd_dx_f32: B::Kernel,
    pub(crate) rms_norm_bwd_dw_f32: B::Kernel,
    pub(crate) layer_norm_fwd_f32: B::Kernel,
    pub(crate) layer_norm_bwd_dx_f32: B::Kernel,
    pub(crate) layer_norm_bwd_dw_db_f32: B::Kernel,
    pub(crate) swiglu_fwd_f32: B::Kernel,
    pub(crate) swiglu_bwd_f32: B::Kernel,
    pub(crate) sdpa_fwd_f32: B::Kernel,
    pub(crate) sdpa_bwd_dq_f32: B::Kernel,
    pub(crate) sdpa_bwd_dkv_f32: B::Kernel,
    pub(crate) sdpa_bshd_fwd_f32: Option<B::Kernel>,
    pub(crate) sdpa_bshd_bwd_f32: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_fwd32_f32: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_fwd64_f32: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_fwd128_f32: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_fwd32_bf16: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_fwd64_bf16: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_fwd128_bf16: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_bwd_dq32_f32: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_bwd_dq64_f32: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_bwd_dq128_f32: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_bwd_dkv32_f32: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_bwd_dkv64_f32: Option<B::Kernel>,
    pub(crate) sdpa_bshd_nax_bwd_dkv128_f32: Option<B::Kernel>,
    pub(crate) causal_softmax_f32: B::Kernel,
    pub(crate) softmax_bwd_f32: B::Kernel,
    pub(crate) adaln_mod_fwd_f32: B::Kernel,
    pub(crate) adaln_mod_bwd_dx_f32: B::Kernel,
    pub(crate) adaln_mod_bwd_dmod_f32: B::Kernel,
    pub(crate) gate_add_fwd_f32: B::Kernel,
    pub(crate) gate_add_bwd_dx_f32: B::Kernel,
    pub(crate) gate_add_bwd_dmod_f32: B::Kernel,
    pub(crate) rope_interleaved_bshd_f32: B::Kernel,
    pub(crate) grouped_conv1d_f32: B::Kernel,
    pub(crate) grouped_conv1d_nax64_bf16_f32: Option<B::Kernel>,
}

impl<B: Backend> FusedOps<B> {
    pub(crate) fn from_library(lib: &impl KernelLibrary<B>) -> Result<Self> {
        Ok(Self {
            adamw_f32: lib.kernel("prim_adamw_f32")?,
            adamw_foreach_f32: lib.kernel("prim_adamw_foreach_f32").ok(),
            rms_norm_fwd_f32: lib.kernel("prim_rms_norm_fwd_f32")?,
            rms_norm_bwd_dx_f32: lib.kernel("prim_rms_norm_bwd_dx_f32")?,
            rms_norm_bwd_dw_f32: lib.kernel("prim_rms_norm_bwd_dw_f32")?,
            layer_norm_fwd_f32: lib.kernel("prim_layer_norm_fwd_f32")?,
            layer_norm_bwd_dx_f32: lib.kernel("prim_layer_norm_bwd_dx_f32")?,
            layer_norm_bwd_dw_db_f32: lib.kernel("prim_layer_norm_bwd_dw_db_f32")?,
            swiglu_fwd_f32: lib.kernel("prim_swiglu_fwd_f32")?,
            swiglu_bwd_f32: lib.kernel("prim_swiglu_bwd_f32")?,
            sdpa_fwd_f32: lib.kernel("prim_sdpa_fwd_f32")?,
            sdpa_bwd_dq_f32: lib.kernel("prim_sdpa_bwd_dq_f32")?,
            sdpa_bwd_dkv_f32: lib.kernel("prim_sdpa_bwd_dkv_f32")?,
            sdpa_bshd_fwd_f32: lib.kernel("prim_sdpa_bshd_fwd_f32").ok(),
            sdpa_bshd_bwd_f32: lib.kernel("prim_sdpa_bshd_bwd_f32").ok(),
            sdpa_bshd_nax_fwd32_f32: lib.kernel("prim_sdpa_bshd_nax_fwd32_f32").ok(),
            sdpa_bshd_nax_fwd64_f32: lib.kernel("prim_sdpa_bshd_nax_fwd64_f32").ok(),
            sdpa_bshd_nax_fwd128_f32: lib.kernel("prim_sdpa_bshd_nax_fwd128_f32").ok(),
            sdpa_bshd_nax_fwd32_bf16: lib.kernel("prim_sdpa_bshd_nax_fwd32_bf16").ok(),
            sdpa_bshd_nax_fwd64_bf16: lib.kernel("prim_sdpa_bshd_nax_fwd64_bf16").ok(),
            sdpa_bshd_nax_fwd128_bf16: lib.kernel("prim_sdpa_bshd_nax_fwd128_bf16").ok(),
            sdpa_bshd_nax_bwd_dq32_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dq32_f32").ok(),
            sdpa_bshd_nax_bwd_dq64_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dq64_f32").ok(),
            sdpa_bshd_nax_bwd_dq128_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dq128_f32").ok(),
            sdpa_bshd_nax_bwd_dkv32_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dkv32_f32").ok(),
            sdpa_bshd_nax_bwd_dkv64_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dkv64_f32").ok(),
            sdpa_bshd_nax_bwd_dkv128_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dkv128_f32").ok(),
            causal_softmax_f32: lib.kernel("prim_causal_softmax_f32")?,
            softmax_bwd_f32: lib.kernel("prim_softmax_bwd_f32")?,
            adaln_mod_fwd_f32: lib.kernel("prim_adaln_mod_fwd_f32")?,
            adaln_mod_bwd_dx_f32: lib.kernel("prim_adaln_mod_bwd_dx_f32")?,
            adaln_mod_bwd_dmod_f32: lib.kernel("prim_adaln_mod_bwd_dmod_f32")?,
            gate_add_fwd_f32: lib.kernel("prim_gate_add_fwd_f32")?,
            gate_add_bwd_dx_f32: lib.kernel("prim_gate_add_bwd_dx_f32")?,
            gate_add_bwd_dmod_f32: lib.kernel("prim_gate_add_bwd_dmod_f32")?,
            rope_interleaved_bshd_f32: lib.kernel("prim_rope_interleaved_bshd_f32")?,
            grouped_conv1d_f32: lib.kernel("prim_grouped_conv1d_f32")?,
            grouped_conv1d_nax64_bf16_f32: lib.kernel("prim_grouped_conv1d_nax64_bf16_f32").ok(),
        })
    }
}

impl<B: Backend> PrimOps<B> {
    pub(crate) fn encode_fused_queued(&self, cmd: &mut B::Batch, op: &QueuedPrim<B>) -> Result<()> {
        match op {
            QueuedPrim::AdamW {
                param,
                grad,
                m,
                v,
                params,
            } => self.encode_adamw_f32(
                cmd,
                param.view()?,
                grad.view()?,
                m.view()?,
                v.view()?,
                *params,
            ),
            QueuedPrim::AdamWForeach {
                table,
                params_bufs,
                grads_bufs,
                m_bufs,
                v_bufs,
                params,
            } => self.encode_adamw_foreach_f32(
                cmd,
                table.view()?,
                params_bufs,
                grads_bufs,
                m_bufs,
                v_bufs,
                *params,
            ),
            QueuedPrim::RmsNormFwd {
                x,
                w,
                y,
                rstd,
                params,
            } => self.encode_rms_norm_fwd_f32(
                cmd,
                x.view()?,
                w.view()?,
                y.view()?,
                rstd.view()?,
                *params,
            ),
            QueuedPrim::RmsNormBwdDx {
                dy,
                x,
                w,
                rstd,
                dx,
                params,
            } => self.encode_rms_norm_bwd_dx_f32(
                cmd,
                dy.view()?,
                x.view()?,
                w.view()?,
                rstd.view()?,
                dx.view()?,
                *params,
            ),
            QueuedPrim::RmsNormBwdDw {
                dy,
                x,
                rstd,
                dw,
                params,
            } => self.encode_rms_norm_bwd_dw_f32(
                cmd,
                dy.view()?,
                x.view()?,
                rstd.view()?,
                dw.view()?,
                *params,
            ),
            QueuedPrim::LayerNormFwd {
                x,
                w,
                b,
                y,
                mean,
                rstd,
                params,
            } => self.encode_layer_norm_fwd_f32(
                cmd,
                x.view()?,
                w.view()?,
                b.view()?,
                y.view()?,
                mean.view()?,
                rstd.view()?,
                *params,
            ),
            QueuedPrim::LayerNormBwdDx {
                dy,
                x,
                w,
                mean,
                rstd,
                dx,
                params,
            } => self.encode_layer_norm_bwd_dx_f32(
                cmd,
                dy.view()?,
                x.view()?,
                w.view()?,
                mean.view()?,
                rstd.view()?,
                dx.view()?,
                *params,
            ),
            QueuedPrim::LayerNormBwdDwDb {
                dy,
                x,
                mean,
                rstd,
                dw,
                db,
                params,
            } => self.encode_layer_norm_bwd_dw_db_f32(
                cmd,
                dy.view()?,
                x.view()?,
                mean.view()?,
                rstd.view()?,
                dw.view()?,
                db.view()?,
                *params,
            ),
            QueuedPrim::SwiGluFwd {
                gate,
                up,
                out,
                params,
            } => self.encode_swiglu_fwd_f32(cmd, gate.view()?, up.view()?, out.view()?, *params),
            QueuedPrim::SwiGluBwd {
                dy,
                gate,
                up,
                dgate,
                dup,
                params,
            } => self.encode_swiglu_bwd_f32(
                cmd,
                dy.view()?,
                gate.view()?,
                up.view()?,
                dgate.view()?,
                dup.view()?,
                *params,
            ),
            QueuedPrim::SdpaFwd {
                q,
                k,
                v,
                o,
                lse,
                params,
            } => self.encode_sdpa_fwd_f32(
                cmd,
                q.view()?,
                k.view()?,
                v.view()?,
                o.view()?,
                lse.view()?,
                *params,
            ),
            QueuedPrim::SdpaBwdDq {
                q,
                k,
                v,
                o,
                d_o,
                lse,
                dq,
                delta,
                params,
            } => self.encode_sdpa_bwd_dq_f32(
                cmd,
                q.view()?,
                k.view()?,
                v.view()?,
                o.view()?,
                d_o.view()?,
                lse.view()?,
                dq.view()?,
                delta.view()?,
                *params,
            ),
            QueuedPrim::SdpaBwdDkv {
                q,
                k,
                v,
                d_o,
                lse,
                delta,
                dk,
                dv,
                params,
            } => self.encode_sdpa_bwd_dkv_f32(
                cmd,
                q.view()?,
                k.view()?,
                v.view()?,
                d_o.view()?,
                lse.view()?,
                delta.view()?,
                dk.view()?,
                dv.view()?,
                *params,
            ),
            QueuedPrim::SdpaBshdFwd {
                q,
                k,
                v,
                o,
                lse,
                params,
            } => self.encode_sdpa_bshd_fwd_f32(
                cmd,
                q.view()?,
                k.view()?,
                v.view()?,
                o.view()?,
                lse.view()?,
                *params,
            ),
            QueuedPrim::SdpaBshdBwd {
                q,
                k,
                v,
                o,
                d_o,
                lse,
                dq,
                dk,
                dv,
                params,
            } => self.encode_sdpa_bshd_bwd_f32(
                cmd,
                q.view()?,
                k.view()?,
                v.view()?,
                o.view()?,
                d_o.view()?,
                lse.view()?,
                dq.view()?,
                dk.view()?,
                dv.view()?,
                *params,
            ),
            QueuedPrim::SdpaBshdNaxFwd {
                q,
                k,
                v,
                o,
                lse,
                params,
            } => self.encode_sdpa_bshd_nax_fwd_f32(
                cmd,
                q.view()?,
                k.view()?,
                v.view()?,
                o.view()?,
                lse.view()?,
                *params,
            ),
            QueuedPrim::SdpaBshdNaxFwdBf16 {
                q,
                k,
                v,
                o,
                lse,
                params,
            } => self.encode_sdpa_bshd_nax_fwd_bf16(
                cmd,
                q.view()?,
                k.view()?,
                v.view()?,
                o.view()?,
                lse.view()?,
                *params,
            ),
            QueuedPrim::SdpaBshdNaxBwdDq {
                q,
                k,
                v,
                o,
                d_o,
                lse,
                dq,
                delta,
                params,
            } => self.encode_sdpa_bshd_nax_bwd_dq_f32(
                cmd,
                q.view()?,
                k.view()?,
                v.view()?,
                o.view()?,
                d_o.view()?,
                lse.view()?,
                dq.view()?,
                delta.view()?,
                *params,
            ),
            QueuedPrim::SdpaBshdNaxBwdDkv {
                q,
                k,
                v,
                d_o,
                lse,
                delta,
                dk,
                dv,
                params,
            } => self.encode_sdpa_bshd_nax_bwd_dkv_f32(
                cmd,
                q.view()?,
                k.view()?,
                v.view()?,
                d_o.view()?,
                lse.view()?,
                delta.view()?,
                dk.view()?,
                dv.view()?,
                *params,
            ),
            QueuedPrim::CausalSoftmax { src, dst, params } => {
                self.encode_causal_softmax_f32(cmd, src.view()?, dst.view()?, *params)
            }
            QueuedPrim::SoftmaxBwd {
                dp,
                probs,
                ds,
                params,
            } => self.encode_softmax_bwd_f32(cmd, dp.view()?, probs.view()?, ds.view()?, *params),
            QueuedPrim::AdaLnModFwd {
                x,
                mod_all,
                y,
                params,
            } => self.encode_adaln_elem_3buf(
                cmd,
                &self.fused.adaln_mod_fwd_f32,
                x.view()?,
                mod_all.view()?,
                y.view()?,
                *params,
            ),
            QueuedPrim::AdaLnModBwdDx {
                dy,
                mod_all,
                dx,
                params,
            } => self.encode_adaln_elem_3buf(
                cmd,
                &self.fused.adaln_mod_bwd_dx_f32,
                dy.view()?,
                mod_all.view()?,
                dx.view()?,
                *params,
            ),
            QueuedPrim::AdaLnModBwdDmod {
                dy,
                x,
                d_mod_all,
                params,
            } => self.encode_adaln_reduce_3buf(
                cmd,
                &self.fused.adaln_mod_bwd_dmod_f32,
                dy.view()?,
                x.view()?,
                d_mod_all.view()?,
                *params,
            ),
            QueuedPrim::GateAddFwd {
                res,
                x,
                mod_all,
                out,
                params,
            } => {
                let total = (params.batch as usize) * (params.seq as usize) * (params.dim as usize);
                if total == 0 {
                    return Ok(());
                }
                let mut p = *params;
                let use_vec4 =
                    (p.dim & 3) == 0 && (p.shift_off & 3) == 0 && (p.mod_stride & 3) == 0;
                p._pad0 = u32::from(use_vec4);
                let n_threads = if use_vec4 { total >> 2 } else { total };
                cmd.set_kernel(&self.fused.gate_add_fwd_f32)?;
                cmd.set_buffer(0, res.view()?)?;
                cmd.set_buffer(1, x.view()?)?;
                cmd.set_buffer(2, mod_all.view()?)?;
                cmd.set_buffer(3, out.view()?)?;
                cmd.set_bytes(4, &p)?;
                cmd.dispatch_threads((n_threads, 1, 1), (256.min(n_threads), 1, 1))?;
                Ok(())
            }
            QueuedPrim::GateAddBwdDx {
                dy,
                mod_all,
                dx,
                params,
            } => self.encode_adaln_elem_3buf(
                cmd,
                &self.fused.gate_add_bwd_dx_f32,
                dy.view()?,
                mod_all.view()?,
                dx.view()?,
                *params,
            ),
            QueuedPrim::GateAddBwdDmod {
                dy,
                x,
                d_mod_all,
                params,
            } => self.encode_adaln_reduce_3buf(
                cmd,
                &self.fused.gate_add_bwd_dmod_f32,
                dy.view()?,
                x.view()?,
                d_mod_all.view()?,
                *params,
            ),
            QueuedPrim::RopeInterleavedBshd {
                x,
                cos,
                sin,
                y,
                params,
            } => self.encode_rope_interleaved_bshd_f32(
                cmd,
                x.view()?,
                cos.view()?,
                sin.view()?,
                y.view()?,
                *params,
            ),
            QueuedPrim::GroupedConv1d {
                x,
                w,
                bias,
                y,
                params,
            } => self.encode_grouped_conv1d_f32(
                cmd,
                x.view()?,
                w.view()?,
                bias.view()?,
                y.view()?,
                *params,
            ),
            QueuedPrim::GroupedConv1dNax64Bf16 {
                x,
                w,
                bias,
                y,
                params,
            } => self.encode_grouped_conv1d_nax64_bf16_f32(
                cmd,
                x.view()?,
                w.view()?,
                bias.view()?,
                y.view()?,
                *params,
            ),
            QueuedPrim::BmmNtBiasBf16 {
                a,
                b,
                bias,
                c,
                m,
                n,
                k,
            } => self.encode_bmm_nt_bias_bf16_f32(
                cmd,
                a.view()?,
                b.view()?,
                bias.view()?,
                c.view()?,
                *m,
                *n,
                *k,
            ),
            QueuedPrim::BmmNtBiasGeluBf16 {
                a,
                b,
                bias,
                pre,
                act,
                m,
                n,
                k,
            } => self.encode_bmm_nt_bias_gelu_bf16_f32(
                cmd,
                a.view()?,
                b.view()?,
                bias.view()?,
                pre.view()?,
                act.view()?,
                *m,
                *n,
                *k,
            ),
            _ => unreachable!("non-fused op dispatched to encode_fused_queued"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_adamw_f32(
        &self,
        cmd: &mut B::Batch,
        param: B::View<'_>,
        grad: B::View<'_>,
        m: B::View<'_>,
        v: B::View<'_>,
        params: AdamWParams,
    ) -> Result<()> {
        let count = params.count as usize;
        if count == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.adamw_f32)?;
        cmd.set_buffer(0, param)?;
        cmd.set_buffer(1, grad)?;
        cmd.set_buffer(2, m)?;
        cmd.set_buffer(3, v)?;
        cmd.set_bytes(4, &params)?;
        let n_threads = count.div_ceil(4);
        cmd.dispatch_threads((n_threads, 1, 1), (256.min(n_threads), 1, 1))?;
        Ok(())
    }

    pub(crate) fn encode_rms_norm_fwd_f32(
        &self,
        cmd: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        y: B::View<'_>,
        rstd: B::View<'_>,
        params: NormParams,
    ) -> Result<()> {
        let rows = params.rows as usize;
        if rows == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.rms_norm_fwd_f32)?;
        cmd.set_buffer(0, x)?;
        cmd.set_buffer(1, w)?;
        cmd.set_buffer(2, y)?;
        cmd.set_buffer(3, rstd)?;
        cmd.set_bytes(4, &params)?;
        cmd.dispatch_threadgroups((rows.div_ceil(4), 1, 1), (128, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_rms_norm_bwd_dx_f32(
        &self,
        cmd: &mut B::Batch,
        dy: B::View<'_>,
        x: B::View<'_>,
        w: B::View<'_>,
        rstd: B::View<'_>,
        dx: B::View<'_>,
        params: NormParams,
    ) -> Result<()> {
        let rows = params.rows as usize;
        if rows == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.rms_norm_bwd_dx_f32)?;
        cmd.set_buffer(0, dy)?;
        cmd.set_buffer(1, x)?;
        cmd.set_buffer(2, w)?;
        cmd.set_buffer(3, rstd)?;
        cmd.set_buffer(4, dx)?;
        cmd.set_bytes(5, &params)?;
        cmd.dispatch_threadgroups((rows.div_ceil(4), 1, 1), (128, 1, 1))?;
        Ok(())
    }

    pub(crate) fn encode_rms_norm_bwd_dw_f32(
        &self,
        cmd: &mut B::Batch,
        dy: B::View<'_>,
        x: B::View<'_>,
        rstd: B::View<'_>,
        dw: B::View<'_>,
        params: NormParams,
    ) -> Result<()> {
        let cols = params.cols as usize;
        if cols == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.rms_norm_bwd_dw_f32)?;
        cmd.set_buffer(0, dy)?;
        cmd.set_buffer(1, x)?;
        cmd.set_buffer(2, rstd)?;
        cmd.set_buffer(3, dw)?;
        cmd.set_bytes(4, &params)?;
        cmd.dispatch_threadgroups((cols.div_ceil(16), 1, 1), (128, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_layer_norm_fwd_f32(
        &self,
        cmd: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        mean: B::View<'_>,
        rstd: B::View<'_>,
        params: NormParams,
    ) -> Result<()> {
        let rows = params.rows as usize;
        if rows == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.layer_norm_fwd_f32)?;
        cmd.set_buffer(0, x)?;
        cmd.set_buffer(1, w)?;
        cmd.set_buffer(2, b)?;
        cmd.set_buffer(3, y)?;
        cmd.set_buffer(4, mean)?;
        cmd.set_buffer(5, rstd)?;
        cmd.set_bytes(6, &params)?;
        cmd.dispatch_threadgroups((rows.div_ceil(4), 1, 1), (128, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_layer_norm_bwd_dx_f32(
        &self,
        cmd: &mut B::Batch,
        dy: B::View<'_>,
        x: B::View<'_>,
        w: B::View<'_>,
        mean: B::View<'_>,
        rstd: B::View<'_>,
        dx: B::View<'_>,
        params: NormParams,
    ) -> Result<()> {
        let rows = params.rows as usize;
        if rows == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.layer_norm_bwd_dx_f32)?;
        cmd.set_buffer(0, dy)?;
        cmd.set_buffer(1, x)?;
        cmd.set_buffer(2, w)?;
        cmd.set_buffer(3, mean)?;
        cmd.set_buffer(4, rstd)?;
        cmd.set_buffer(5, dx)?;
        cmd.set_bytes(6, &params)?;
        cmd.dispatch_threadgroups((rows.div_ceil(4), 1, 1), (128, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_layer_norm_bwd_dw_db_f32(
        &self,
        cmd: &mut B::Batch,
        dy: B::View<'_>,
        x: B::View<'_>,
        mean: B::View<'_>,
        rstd: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        params: NormParams,
    ) -> Result<()> {
        let cols = params.cols as usize;
        if cols == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.layer_norm_bwd_dw_db_f32)?;
        cmd.set_buffer(0, dy)?;
        cmd.set_buffer(1, x)?;
        cmd.set_buffer(2, mean)?;
        cmd.set_buffer(3, rstd)?;
        cmd.set_buffer(4, dw)?;
        cmd.set_buffer(5, db)?;
        cmd.set_bytes(6, &params)?;
        cmd.dispatch_threadgroups((cols.div_ceil(16), 1, 1), (128, 1, 1))?;
        Ok(())
    }

    pub(crate) fn encode_swiglu_fwd_f32(
        &self,
        cmd: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        params: SwiGluParams,
    ) -> Result<()> {
        let count = params.count as usize;
        if count == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.swiglu_fwd_f32)?;
        cmd.set_buffer(0, gate)?;
        cmd.set_buffer(1, up)?;
        cmd.set_buffer(2, out)?;
        cmd.set_bytes(3, &params)?;
        let n_threads = count.div_ceil(4);
        cmd.dispatch_threads((n_threads, 1, 1), (256.min(n_threads), 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_swiglu_bwd_f32(
        &self,
        cmd: &mut B::Batch,
        dy: B::View<'_>,
        gate: B::View<'_>,
        up: B::View<'_>,
        dgate: B::View<'_>,
        dup: B::View<'_>,
        params: SwiGluParams,
    ) -> Result<()> {
        let count = params.count as usize;
        if count == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.swiglu_bwd_f32)?;
        cmd.set_buffer(0, dy)?;
        cmd.set_buffer(1, gate)?;
        cmd.set_buffer(2, up)?;
        cmd.set_buffer(3, dgate)?;
        cmd.set_buffer(4, dup)?;
        cmd.set_bytes(5, &params)?;
        let n_threads = count.div_ceil(4);
        cmd.dispatch_threads((n_threads, 1, 1), (256.min(n_threads), 1, 1))?;
        Ok(())
    }

    pub(crate) fn encode_causal_softmax_f32(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        params: CausalSoftmaxParams,
    ) -> Result<()> {
        if params.batch_heads == 0 || params.s_q == 0 || params.s_kv == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.causal_softmax_f32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &params)?;
        cmd.dispatch_threadgroups(
            (
                (params.s_q as usize).div_ceil(4),
                params.batch_heads as usize,
                1,
            ),
            (128, 1, 1),
        )?;
        Ok(())
    }

    pub(crate) fn encode_softmax_bwd_f32(
        &self,
        cmd: &mut B::Batch,
        dp: B::View<'_>,
        probs: B::View<'_>,
        ds: B::View<'_>,
        params: SoftmaxBwdParams,
    ) -> Result<()> {
        if params.rows == 0 || params.cols == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.softmax_bwd_f32)?;
        cmd.set_buffer(0, dp)?;
        cmd.set_buffer(1, probs)?;
        cmd.set_buffer(2, ds)?;
        cmd.set_bytes(3, &params)?;
        cmd.dispatch_threadgroups(((params.rows as usize).div_ceil(4), 1, 1), (128, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_adaln_elem_3buf(
        &self,
        cmd: &mut B::Batch,
        kernel: &B::Kernel,
        b0: B::View<'_>,
        b1: B::View<'_>,
        b2: B::View<'_>,
        mut params: AdaLnParams,
    ) -> Result<()> {
        let total = (params.batch as usize) * (params.seq as usize) * (params.dim as usize);
        if total == 0 {
            return Ok(());
        }
        let use_vec4 = (params.dim & 3) == 0
            && (params.shift_off & 3) == 0
            && (params.scale_off & 3) == 0
            && (params.mod_stride & 3) == 0;
        params._pad0 = u32::from(use_vec4);
        let n_threads = if use_vec4 { total >> 2 } else { total };
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, b0)?;
        cmd.set_buffer(1, b1)?;
        cmd.set_buffer(2, b2)?;
        cmd.set_bytes(3, &params)?;
        cmd.dispatch_threads((n_threads, 1, 1), (256.min(n_threads), 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_adaln_reduce_3buf(
        &self,
        cmd: &mut B::Batch,
        kernel: &B::Kernel,
        b0: B::View<'_>,
        b1: B::View<'_>,
        b2: B::View<'_>,
        params: AdaLnParams,
    ) -> Result<()> {
        let dim = params.dim as usize;
        let batch = params.batch as usize;
        if dim == 0 || batch == 0 {
            return Ok(());
        }
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, b0)?;
        cmd.set_buffer(1, b1)?;
        cmd.set_buffer(2, b2)?;
        cmd.set_bytes(3, &params)?;
        cmd.dispatch_threadgroups((dim.div_ceil(16), batch, 1), (128, 1, 1))?;
        Ok(())
    }

    pub(crate) fn encode_rope_interleaved_bshd_f32(
        &self,
        cmd: &mut B::Batch,
        x: B::View<'_>,
        cos: B::View<'_>,
        sin: B::View<'_>,
        y: B::View<'_>,
        params: RopeBshdParams,
    ) -> Result<()> {
        let total_pairs = (params.batch as usize)
            * (params.seq as usize)
            * (params.heads as usize)
            * (params.half_dim as usize);
        if total_pairs == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.rope_interleaved_bshd_f32)?;
        cmd.set_buffer(0, x)?;
        cmd.set_buffer(1, cos)?;
        cmd.set_buffer(2, sin)?;
        cmd.set_buffer(3, y)?;
        cmd.set_bytes(4, &params)?;
        cmd.dispatch_threads((total_pairs, 1, 1), (256.min(total_pairs), 1, 1))?;
        Ok(())
    }

    pub(crate) fn encode_grouped_conv1d_f32(
        &self,
        cmd: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        y: B::View<'_>,
        params: GroupedConv1dParams,
    ) -> Result<()> {
        let total = (params.batch as usize) * (params.seq as usize) * (params.dim as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.grouped_conv1d_f32)?;
        cmd.set_buffer(0, x)?;
        cmd.set_buffer(1, w)?;
        cmd.set_buffer(2, bias)?;
        cmd.set_buffer(3, y)?;
        cmd.set_bytes(4, &params)?;
        cmd.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }
}
