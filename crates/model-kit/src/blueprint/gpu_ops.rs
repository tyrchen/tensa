//! Pre-compiled `tensa-ops` compute pipeline wrapper (`BlueprintGpuOps<B>`) for
//! [`super::BlueprintDecoderModel`].
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, DeviceBuffer, DeviceKind, DeviceView, KernelEncoder, KernelLibrary, Placement,
};
use tensa_ops::{
    ActivationDType, SharedDenseBf16Ops, SharedDiffusionOps, SharedInferOps, SharedLinearWeight,
    SharedMoeRouterOps, SharedQuantOps, SharedSwiGluMoeOps, SoftcapParams,
};

use super::{
    spec::{ChannelMixerSpec, DecoderBlueprint, MoeRouterSpec},
    weights::{DenseFfnWeights, ProjWeight},
};
use crate::error::{ModelKitError, Result};

/// Pre-compiled `tensa-ops` compute pipelines for [`super::BlueprintDecoderModel`].
pub(crate) struct BlueprintGpuOps<B: Backend> {
    pub(crate) is_cuda: bool,
    pub(crate) dense: SharedDenseBf16Ops<B>,
    pub(crate) quant: SharedQuantOps<B>,
    pub(crate) infer: SharedInferOps<B>,
    pub(crate) diffusion: SharedDiffusionOps<B>,
    pub(crate) geglu_bf16: B::Kernel,
    pub(crate) softcap_bf16: B::Kernel,
    pub(crate) moe_swiglu: Option<SharedSwiGluMoeOps<B>>,
    pub(crate) moe_router_sigmoid: Option<SharedMoeRouterOps<B>>,
    pub(crate) moe_router_softmax: Option<B::Kernel>,
    pub(crate) dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for BlueprintGpuOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintGpuOps")
            .field("is_cuda", &self.is_cuda)
            .field("has_moe_swiglu", &self.moe_swiglu.is_some())
            .field("has_moe_router_softmax", &self.moe_router_softmax.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> BlueprintGpuOps<B> {
    pub(crate) fn from_library(dev: &B, lib: &B::Library, bp: &DecoderBlueprint) -> Result<Self> {
        let is_cuda = dev.caps().kind == DeviceKind::Cuda;
        let has_moe = bp.has_moe_layers();
        let has_sigmoid_router = bp.layers.iter().any(|l| {
            matches!(
                l.channel_mixer,
                ChannelMixerSpec::SparseMoe {
                    router: MoeRouterSpec::Sigmoid { .. },
                    ..
                }
            )
        });
        Ok(Self {
            is_cuda,
            dense: SharedDenseBf16Ops::from_library(dev, lib)?,
            quant: SharedQuantOps::from_library(dev, lib)?,
            infer: SharedInferOps::from_library(lib, ActivationDType::Bf16)?,
            diffusion: SharedDiffusionOps::from_library(lib)?,
            geglu_bf16: lib.kernel("geglu_bf16")?,
            softcap_bf16: lib.kernel("softcap_bf16")?,
            moe_swiglu: if has_moe {
                Some(SharedSwiGluMoeOps::from_library(dev, lib)?)
            } else {
                None
            },
            moe_router_sigmoid: if has_sigmoid_router {
                Some(SharedMoeRouterOps::from_library(dev, lib)?)
            } else {
                None
            },
            moe_router_softmax: if has_moe {
                lib.kernel("moe_router_topk_softmax_fwd_f32").ok()
            } else {
                None
            },
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    pub(crate) fn linear_proj(
        &self,
        batch: &mut B::Batch,
        proj: &ProjWeight<B>,
        x: B::View<'_>,
        y: B::View<'_>,
        ones: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        let (out_dim, in_dim) = proj.weight.dims();
        match &proj.weight {
            SharedLinearWeight::Bf16 { buf, .. } => {
                self.dense.linear_bf16(
                    batch,
                    x,
                    buf.view(),
                    proj.bias.as_ref().map(DeviceBuffer::view),
                    y,
                    m,
                    in_dim,
                    out_dim,
                    true,
                )?;
            }
            SharedLinearWeight::Quant(_)
            | SharedLinearWeight::Marlin(_)
            | SharedLinearWeight::BlockFp8 { .. }
            | SharedLinearWeight::NvFp4 { .. }
            | SharedLinearWeight::Gguf { .. } => {
                proj.weight.linear_bf16_with(
                    batch,
                    &self.quant,
                    x,
                    y,
                    m,
                    |enc, xv, wv, yv, mm, kk, nn| {
                        self.dense
                            .linear_bf16(enc, xv, wv, None, yv, mm, kk, nn, true)
                    },
                )?;
                if let Some(ref b) = proj.bias {
                    let ones_bytes = m.saturating_mul(out_dim).saturating_mul(2);
                    self.diffusion.gated_residual_add_bf16(
                        batch,
                        y,
                        ones.subslice(0, ones_bytes)?,
                        b.view(),
                        y,
                        m,
                        out_dim,
                        true,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn geglu_dispatch(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let n_u = u32::try_from(count)
            .map_err(|_| ModelKitError::InvalidInput("geglu count exceeds u32".to_owned()))?;
        batch.set_kernel(&self.geglu_bf16)?;
        batch.set_buffer(0, gate)?;
        batch.set_buffer(1, up)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &n_u)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))?;
        Ok(())
    }

    pub(crate) fn softcap_dispatch(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        count: usize,
        beta: f32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let p = SoftcapParams {
            count: u32::try_from(count)
                .map_err(|_| ModelKitError::InvalidInput("softcap count exceeds u32".to_owned()))?,
            beta,
            pad0: 0,
            pad1: 0,
        };
        batch.set_kernel(&self.softcap_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, y)?;
        batch.set_bytes(2, &p)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_dense_ffn(
        &self,
        batch: &mut B::Batch,
        ffn: &DenseFfnWeights<B>,
        x: B::View<'_>,
        gate_buf: B::View<'_>,
        up_buf: B::View<'_>,
        out: B::View<'_>,
        ones: B::View<'_>,
        m: usize,
        inter: usize,
        is_geglu: bool,
    ) -> Result<()> {
        self.linear_proj(batch, &ffn.gate_proj, x, gate_buf, ones, m)?;
        self.linear_proj(batch, &ffn.up_proj, x, up_buf, ones, m)?;
        let count = m.saturating_mul(inter);
        if is_geglu {
            self.geglu_dispatch(batch, gate_buf, up_buf, gate_buf, count)?;
        } else {
            self.dense
                .swiglu_bf16(batch, gate_buf, up_buf, gate_buf, count)?;
        }
        self.linear_proj(batch, &ffn.down_proj, gate_buf, out, ones, m)?;
        Ok(())
    }
}
