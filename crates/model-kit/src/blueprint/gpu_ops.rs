//! Pre-compiled `tensa-ops` compute pipeline wrapper (`BlueprintGpuOps<B>`) for
//! [`super::BlueprintDecoderModel`].
#![forbid(unsafe_code)]

use std::{fmt, path::Path, sync::Arc};

use half::bf16;
use tensa_core::{
    Backend, BatchOptions, CommandList, DeviceBuffer, DeviceKind, DeviceView, KernelEncoder,
    KernelLibrary, Placement,
};
use tensa_ops::{
    ActivationDType, InferArgmaxParams, InferEmbedParams, LoadTimeQuantBits, RuntimeLoraOverlay,
    SharedDenseBf16Ops, SharedDiffusionOps, SharedGgufOps, SharedInferOps, SharedKvRotOps,
    SharedLinearWeight, SharedMRoPeOps, SharedMoeRouterOps, SharedNopeAttnOps, SharedNvfpOps,
    SharedPagedInferOps, SharedQuantOps, SharedSwiGluMoeOps, SoftcapParams, UnifiedLinearOps,
};

use super::{
    BlueprintDecoderModel, BlueprintOutput, BlueprintReadout,
    lora::LayerLoraOverlay,
    scratch::BlueprintScratch,
    spec::{ChannelMixerSpec, DecoderBlueprint, MoeRouterSpec},
    weights::{BlueprintEmbedWeights, BlueprintWeights, DenseFfnWeights, ProjWeight},
};
use crate::{
    error::{ModelKitError, Result},
    weight_loader::ModelWeightLoader,
};

/// Pre-compiled `tensa-ops` compute pipelines for [`super::BlueprintDecoderModel`].
pub(crate) struct BlueprintGpuOps<B: Backend> {
    pub(crate) is_cuda: bool,
    pub(crate) dense: SharedDenseBf16Ops<B>,
    pub(crate) quant: SharedQuantOps<B>,
    pub(crate) infer: SharedInferOps<B>,
    pub(crate) diffusion: SharedDiffusionOps<B>,
    pub(crate) mrope: Option<SharedMRoPeOps<B>>,
    pub(crate) paged_infer: Option<SharedPagedInferOps<B>>,
    pub(crate) kv_rot: Option<SharedKvRotOps<B>>,
    pub(crate) nope_attn: Option<SharedNopeAttnOps<B>>,
    pub(crate) gguf: Option<SharedGgufOps<B>>,
    pub(crate) nvfp: Option<SharedNvfpOps<B>>,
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
            .field("has_mrope", &self.mrope.is_some())
            .field("has_paged_infer", &self.paged_infer.is_some())
            .field("has_kv_rot", &self.kv_rot.is_some())
            .field("has_nope_attn", &self.nope_attn.is_some())
            .field("has_gguf", &self.gguf.is_some())
            .field("has_nvfp", &self.nvfp.is_some())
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
            mrope: SharedMRoPeOps::from_library(lib).ok(),
            paged_infer: SharedPagedInferOps::from_library(lib).ok(),
            kv_rot: SharedKvRotOps::from_library(dev, lib).ok(),
            nope_attn: SharedNopeAttnOps::from_library(lib).ok(),
            gguf: SharedGgufOps::from_library(lib).ok(),
            nvfp: SharedNvfpOps::from_library(dev, lib).ok(),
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

    #[inline]
    pub(crate) fn unified_linear_ops(&self) -> UnifiedLinearOps<'_, B> {
        let mut uops = UnifiedLinearOps::new(&self.dense, &self.quant).with_infer(&self.infer);
        if let Some(ref g) = self.gguf {
            uops = uops.with_gguf(g);
        }
        if let Some(ref n) = self.nvfp {
            uops = uops.with_nvfp(n);
        }
        uops
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_proj(
        &self,
        batch: &mut B::Batch,
        proj: &ProjWeight<B>,
        x: B::View<'_>,
        y: B::View<'_>,
        ones: B::View<'_>,
        m: usize,
        lora: Option<&RuntimeLoraOverlay<B>>,
        lora_scratch: Option<B::View<'_>>,
    ) -> Result<()> {
        let (out_dim, in_dim) = proj.weight.dims();
        // Preserve single-kernel fused BF16 bias epilogue when BF16 + bias + no LoRA.
        if lora.is_none()
            && let (SharedLinearWeight::Bf16 { buf, .. }, Some(bias)) = (&proj.weight, &proj.bias)
        {
            self.dense.linear_bf16(
                batch,
                x,
                buf.view(),
                Some(bias.view()),
                y,
                m,
                in_dim,
                out_dim,
                true,
            )?;
            return Ok(());
        }
        let uops = self.unified_linear_ops();
        proj.weight.encode_forward_bf16_with_lora(
            batch,
            &uops,
            x,
            B::reborrow(y),
            m,
            lora,
            lora_scratch,
        )?;
        if let Some(ref b) = proj.bias {
            let ones_bytes = m.saturating_mul(out_dim).saturating_mul(2);
            self.diffusion.gated_residual_add_bf16(
                batch,
                B::reborrow(y),
                ones.subslice(0, ones_bytes)?,
                b.view(),
                y,
                m,
                out_dim,
                true,
            )?;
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
        layer_lora: Option<&LayerLoraOverlay<B>>,
        lora_scratch: Option<B::View<'_>>,
    ) -> Result<()> {
        let g_lora = layer_lora.and_then(|l| l.gate_proj.as_ref());
        let u_lora = layer_lora.and_then(|l| l.up_proj.as_ref());
        let d_lora = layer_lora.and_then(|l| l.down_proj.as_ref());
        self.linear_proj(
            batch,
            &ffn.gate_proj,
            B::reborrow(x),
            B::reborrow(gate_buf),
            B::reborrow(ones),
            m,
            g_lora,
            lora_scratch.map(B::reborrow),
        )?;
        self.linear_proj(
            batch,
            &ffn.up_proj,
            x,
            B::reborrow(up_buf),
            B::reborrow(ones),
            m,
            u_lora,
            lora_scratch.map(B::reborrow),
        )?;
        let count = m.saturating_mul(inter);
        if is_geglu {
            self.geglu_dispatch(
                batch,
                B::reborrow(gate_buf),
                up_buf,
                B::reborrow(gate_buf),
                count,
            )?;
        } else {
            self.dense.swiglu_bf16(
                batch,
                B::reborrow(gate_buf),
                up_buf,
                B::reborrow(gate_buf),
                count,
            )?;
        }
        self.linear_proj(
            batch,
            &ffn.down_proj,
            gate_buf,
            out,
            ones,
            m,
            d_lora,
            lora_scratch,
        )?;
        Ok(())
    }

    pub(crate) fn encode_visual_splices(
        &self,
        batch: &mut B::Batch,
        bp: &DecoderBlueprint,
        scratch: &BlueprintScratch<B>,
        visual_buf: &B::Buffer,
        spans: &[(usize, usize, usize)],
    ) -> Result<()> {
        let d = bp.hidden_size;
        for &(dst_tok, src_vis, n_tok) in spans {
            if n_tok == 0 {
                continue;
            }
            let elems = n_tok.saturating_mul(d);
            let bytes = elems.saturating_mul(2);
            let src_off = src_vis.saturating_mul(d).saturating_mul(2);
            let dst_off = dst_tok.saturating_mul(d).saturating_mul(2);
            let count = u32::try_from(elems)
                .map_err(|_| ModelKitError::InvalidInput("visual splice exceeds u32".into()))?;
            self.infer.copy(
                batch,
                visual_buf.slice(src_off, bytes)?,
                scratch.h.slice(dst_off, bytes)?,
                count,
            )?;
        }
        if !spans.is_empty() {
            batch.barrier()?;
        }
        Ok(())
    }

    pub(crate) fn encode_embed(
        &self,
        batch: &mut B::Batch,
        bp: &DecoderBlueprint,
        weights: &BlueprintWeights<B>,
        scratch: &BlueprintScratch<B>,
        m: usize,
    ) -> Result<()> {
        let (d, h_bytes) = (
            bp.hidden_size,
            m.saturating_mul(bp.hidden_size).saturating_mul(2),
        );
        match &weights.embed_tokens {
            BlueprintEmbedWeights::Bf16(buf) => self.dense.embed_lookup_bf16(
                batch,
                scratch.token_ids.slice(0, m * 4)?,
                buf.view(),
                scratch.h.slice(0, h_bytes)?,
                m,
                d,
                bp.vocab_size,
                bp.embed_scale,
            )?,
            BlueprintEmbedWeights::MlxQuant(SharedLinearWeight::Quant(qw)) => {
                self.infer.embed_lookup_quant(
                    batch,
                    scratch.token_ids.slice(0, m * 4)?,
                    qw.w_q.view(),
                    qw.scales.view(),
                    qw.biases.view(),
                    scratch.h.slice(0, h_bytes)?,
                    qw.bits,
                    InferEmbedParams {
                        m: u32::try_from(m).unwrap_or(1),
                        hidden: u32::try_from(d).unwrap_or(1),
                        g: qw.group_size,
                        vocab_size: u32::try_from(bp.vocab_size).unwrap_or(1),
                    },
                )?
            }
            BlueprintEmbedWeights::MlxQuant(_) => {
                return Err(ModelKitError::InvalidConfig(
                    "quantized embed must be Quant".into(),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn encode_lm_head(
        &self,
        batch: &mut B::Batch,
        bp: &DecoderBlueprint,
        weights: &BlueprintWeights<B>,
        x_bf16: B::View<'_>,
        logits_bf16: B::View<'_>,
        rows: usize,
    ) -> Result<()> {
        let (d, v) = (bp.hidden_size, bp.vocab_size);
        match (&weights.lm_head, &weights.embed_tokens) {
            (Some(w), _) | (None, BlueprintEmbedWeights::MlxQuant(w)) => {
                w.encode_forward_bf16(
                    batch,
                    &self.unified_linear_ops(),
                    x_bf16,
                    B::reborrow(logits_bf16),
                    rows,
                )?;
            }
            (None, BlueprintEmbedWeights::Bf16(buf)) => {
                self.dense.linear_bf16(
                    batch,
                    x_bf16,
                    buf.view(),
                    None,
                    B::reborrow(logits_bf16),
                    rows,
                    d,
                    v,
                    true,
                )?;
            }
        }
        if let Some(cap) = bp.final_logit_softcap {
            self.softcap_dispatch(
                batch,
                B::reborrow(logits_bf16),
                logits_bf16,
                rows.saturating_mul(v),
                cap,
            )?;
        }
        Ok(())
    }

    pub(crate) fn encode_readout(
        &self,
        batch: &mut B::Batch,
        bp: &DecoderBlueprint,
        weights: &BlueprintWeights<B>,
        scratch: &BlueprintScratch<B>,
        m: usize,
        readout: BlueprintReadout,
    ) -> Result<()> {
        if readout == BlueprintReadout::KvOnly {
            return Ok(());
        }
        let (d, v, eps) = (bp.hidden_size, bp.vocab_size, bp.final_norm.eps());
        let last_only = matches!(
            readout,
            BlueprintReadout::LastLogits | BlueprintReadout::LastHidden
        );
        let (rows, src_off) = if last_only {
            (1, (m - 1).saturating_mul(d).saturating_mul(2))
        } else {
            (m, 0)
        };
        let elems = rows.saturating_mul(d);
        let norm_dst = if last_only {
            scratch.last_h.slice(0, d * 2)?
        } else {
            scratch.norm_buf.slice(0, elems * 2)?
        };
        self.dense.rmsnorm_bf16(
            batch,
            scratch.h.slice(src_off, elems * 2)?,
            weights.final_norm.view(),
            B::reborrow(norm_dst),
            rows,
            d,
            eps,
        )?;
        match readout {
            BlueprintReadout::KvOnly => Ok(()),
            BlueprintReadout::LastHidden | BlueprintReadout::AllHidden => {
                self.dense.bf16_to_f32(
                    batch,
                    norm_dst,
                    scratch.hidden_f32.slice(0, elems * 4)?,
                    elems,
                )?;
                Ok(())
            }
            BlueprintReadout::LastLogits => {
                self.encode_lm_head(
                    batch,
                    bp,
                    weights,
                    norm_dst,
                    scratch.logits_bf16.slice(0, v * 2)?,
                    1,
                )?;
                self.dense.bf16_to_f32(
                    batch,
                    scratch.logits_bf16.slice(0, v * 2)?,
                    scratch.logits_f32.slice(0, v * 4)?,
                    v,
                )?;
                Ok(())
            }
            BlueprintReadout::AllArgmax => {
                let (Some(lg), Some(pv), Some(pi), Some(out_ids)) = (
                    &scratch.argmax_logits_bf16,
                    &scratch.argmax_partial_vals,
                    &scratch.argmax_partial_idxs,
                    &scratch.argmax_out_ids,
                ) else {
                    return Err(ModelKitError::InvalidConfig(
                        "argmax scratch missing".into(),
                    ));
                };
                self.encode_lm_head(batch, bp, weights, norm_dst, lg.slice(0, m * v * 2)?, m)?;
                self.infer.argmax_two_stage(
                    batch,
                    lg.slice(0, m * v * 2)?,
                    pv.slice(0, m * 256 * 4)?,
                    pi.slice(0, m * 256 * 4)?,
                    out_ids.slice(0, m * 4)?,
                    InferArgmaxParams {
                        m: u32::try_from(m).unwrap_or(1),
                        n: u32::try_from(v).unwrap_or(1),
                        num_blocks: 256,
                    },
                )?;
                Ok(())
            }
        }
    }
}

/// Looks up scaled BF16 token embeddings `[tokens.len(), hidden_size]` without transferring the
/// full `[vocab_size, hidden_size]` embedding table to the host.
pub(crate) fn embed_tokens_bf16_fast<B: Backend>(
    dev: &B,
    ops: Option<&BlueprintGpuOps<B>>,
    bp: &DecoderBlueprint,
    weights: &BlueprintWeights<B>,
    tokens: &[u32],
) -> Result<Vec<bf16>> {
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let (d, v_size, scale) = (bp.hidden_size, bp.vocab_size, bp.embed_scale);
    let m = tokens.len();
    let out_bytes = m
        .checked_mul(d)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| ModelKitError::InvalidInput("embed_tokens output overflow".into()))?;

    if let Some(gpu_ops) = ops {
        let tok_buf = dev.device_buffer_from_slice(tokens)?;
        let out_buf = dev.alloc_buffer(out_bytes.max(64), Placement::Device)?;
        let mut batch = dev.begin(BatchOptions::default())?;
        match &weights.embed_tokens {
            BlueprintEmbedWeights::Bf16(buf) => gpu_ops.dense.embed_lookup_bf16(
                &mut batch,
                tok_buf.slice(0, m * 4)?,
                buf.view(),
                out_buf.slice(0, out_bytes)?,
                m,
                d,
                v_size,
                scale,
            )?,
            BlueprintEmbedWeights::MlxQuant(SharedLinearWeight::Quant(qw)) => {
                gpu_ops.infer.embed_lookup_quant(
                    &mut batch,
                    tok_buf.slice(0, m * 4)?,
                    qw.w_q.view(),
                    qw.scales.view(),
                    qw.biases.view(),
                    out_buf.slice(0, out_bytes)?,
                    qw.bits,
                    InferEmbedParams {
                        m: u32::try_from(m).unwrap_or(1),
                        hidden: u32::try_from(d).unwrap_or(1),
                        g: qw.group_size,
                        vocab_size: u32::try_from(v_size).unwrap_or(1),
                    },
                )?;
            }
            BlueprintEmbedWeights::MlxQuant(_) => {
                return Err(ModelKitError::InvalidConfig(
                    "quantized embed must be Quant".into(),
                ));
            }
        }
        batch.commit_and_wait()?;
        let mut raw = vec![0_u8; out_bytes];
        dev.read_device_bytes_at(&out_buf, 0, &mut raw)?;
        let scale_needed = matches!(weights.embed_tokens, BlueprintEmbedWeights::MlxQuant(_))
            && (scale - 1.0).abs() > 1e-6;
        return Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| {
                let v = bf16::from_le_bytes(c);
                if scale_needed {
                    bf16::from_f32(v.to_f32() * scale)
                } else {
                    v
                }
            })
            .collect());
    }

    // CPU path: read ONLY the requested rows for BF16 tables instead of copying the whole vocab.
    match &weights.embed_tokens {
        BlueprintEmbedWeights::Bf16(buf) => {
            let row_bytes = d.saturating_mul(2);
            let mut row_raw = vec![0_u8; row_bytes];
            let mut out = Vec::with_capacity(m.saturating_mul(d));
            let need_scale = (scale - 1.0).abs() > 1e-6;
            for &tok in tokens {
                let tid = (tok as usize).min(v_size.saturating_sub(1));
                dev.read_device_bytes_at(buf, tid.saturating_mul(row_bytes), &mut row_raw)?;
                if need_scale {
                    for &c in row_raw.as_chunks::<2>().0 {
                        out.push(bf16::from_f32(bf16::from_le_bytes(c).to_f32() * scale));
                    }
                } else {
                    for &c in row_raw.as_chunks::<2>().0 {
                        out.push(bf16::from_le_bytes(c));
                    }
                }
            }
            Ok(out)
        }
        BlueprintEmbedWeights::MlxQuant(_) => {
            let tbl = super::cpu_exec::read_embed_table_f32(dev, &weights.embed_tokens, v_size, d)?;
            let mut out = Vec::with_capacity(m.saturating_mul(d));
            for &tok in tokens {
                let tid = (tok as usize).min(v_size.saturating_sub(1));
                for &val in &tbl[tid * d..(tid + 1) * d] {
                    out.push(bf16::from_f32(val * scale));
                }
            }
            Ok(out)
        }
    }
}

pub(crate) fn read_blueprint_output<B: Backend>(
    dev: &B,
    bp: &DecoderBlueprint,
    scratch: &BlueprintScratch<B>,
    m: usize,
    readout: BlueprintReadout,
) -> Result<BlueprintOutput> {
    let read_f32 = |buf: &B::Buffer, count: usize| -> Result<Vec<f32>> {
        let mut raw = vec![0_u8; count.saturating_mul(4)];
        dev.read_device_bytes_at(buf, 0, &mut raw)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    };
    match readout {
        BlueprintReadout::KvOnly => Ok(BlueprintOutput::None),
        BlueprintReadout::LastLogits => Ok(BlueprintOutput::Floats(read_f32(
            &scratch.logits_f32,
            bp.vocab_size,
        )?)),
        BlueprintReadout::LastHidden => Ok(BlueprintOutput::Floats(read_f32(
            &scratch.hidden_f32,
            bp.hidden_size,
        )?)),
        BlueprintReadout::AllHidden => Ok(BlueprintOutput::Floats(read_f32(
            &scratch.hidden_f32,
            m.saturating_mul(bp.hidden_size),
        )?)),
        BlueprintReadout::AllArgmax => {
            let out_buf = scratch
                .argmax_out_ids
                .as_ref()
                .ok_or_else(|| ModelKitError::InvalidConfig("argmax_out_ids missing".into()))?;
            let mut raw = vec![0_u8; m.saturating_mul(4)];
            dev.read_device_bytes_at(out_buf, 0, &mut raw)?;
            Ok(BlueprintOutput::Tokens(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| u32::from_le_bytes(c))
                    .collect(),
            ))
        }
    }
}

/// Backend extension resolving the shared `tensa-ops` kernel library for
/// [`BlueprintDecoderModel::load_from_dir`] and [`BlueprintDecoderModel::load_with_spec`].
pub trait BlueprintOpsBackend: Backend {
    /// Loads a [`BlueprintDecoderModel<Self>`] from `dir`.
    ///
    /// # Errors
    ///
    /// Propagates library loading, config parsing, or weight loading errors.
    fn load_blueprint_decoder(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BlueprintDecoderModel<Self>>;

    /// Loads a [`BlueprintDecoderModel<Self>`] from an explicit [`DecoderBlueprint`] and
    /// [`ModelWeightLoader<Self>`].
    ///
    /// # Errors
    ///
    /// Propagates library loading, blueprint validation, or weight loading errors.
    fn load_blueprint_decoder_with_spec(
        dev: Arc<Self>,
        blueprint: DecoderBlueprint,
        loader: ModelWeightLoader<Self>,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BlueprintDecoderModel<Self>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl BlueprintOpsBackend for tensa_metal::MetalContext {
    fn load_blueprint_decoder(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BlueprintDecoderModel<Self>> {
        let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev))?;
        BlueprintDecoderModel::load_from_dir_with_library(
            dev,
            Some(lib.library()),
            dir,
            default_quant,
        )
    }

    fn load_blueprint_decoder_with_spec(
        dev: Arc<Self>,
        blueprint: DecoderBlueprint,
        loader: ModelWeightLoader<Self>,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BlueprintDecoderModel<Self>> {
        let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev))?;
        BlueprintDecoderModel::from_blueprint_and_loader(
            dev,
            Some(lib.library()),
            blueprint,
            loader,
            default_quant,
        )
    }
}

#[cfg(feature = "cuda")]
impl BlueprintOpsBackend for tensa_cuda::CudaContext {
    fn load_blueprint_decoder(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BlueprintDecoderModel<Self>> {
        let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev))?;
        BlueprintDecoderModel::load_from_dir_with_library(
            dev,
            Some(lib.library()),
            dir,
            default_quant,
        )
    }

    fn load_blueprint_decoder_with_spec(
        dev: Arc<Self>,
        blueprint: DecoderBlueprint,
        loader: ModelWeightLoader<Self>,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BlueprintDecoderModel<Self>> {
        let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev))?;
        BlueprintDecoderModel::from_blueprint_and_loader(
            dev,
            Some(lib.library()),
            blueprint,
            loader,
            default_quant,
        )
    }
}
