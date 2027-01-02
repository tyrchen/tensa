//! Precision-aware VLM Causal LM linear layer (`Bf16`, `Q4`/`Q8` QLoRA, `Fp8Delayed`, Group-STE
//! QAT).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_autograd::{Fp8LinearState, Fp8LinearStats, FusedGroupQatSteFn, Variable, linear_fp8};
use tensa_core::DType;
use tensa_nn::Parameter;
use tensa_ops::{QatScheme, SharedQatOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{NamedOptimParam, map_ag, map_t, vlm_policy::LlmTrainPolicy};
use crate::{error::Result, fp8_delayed::TrainPrecision};

/// Checkpoint-safe replay handle for [`VlmLinear`] inside `tensa_graph::checkpoint`.
#[derive(Debug, Clone)]
pub(super) struct VlmLinearSpec<B: PrimBackend> {
    has_bias: bool,
    has_lora: bool,
    lora_scale: f32,
    fp8_state: Option<Arc<Fp8LinearState<B>>>,
    qat_bits: u32,
    qat_group_size: u32,
    qat_ops: Option<Arc<SharedQatOps<B>>>,
    qat_active: bool,
}

#[allow(clippy::too_many_arguments)]
fn vlm_linear_apply<B: PrimBackend + TrainBackend>(
    x: &Variable<B>,
    w: &Variable<B>,
    b: Option<&Variable<B>>,
    lora_a: Option<&Variable<B>>,
    lora_b: Option<&Variable<B>>,
    lora_scale: f32,
    fp8_state: Option<&Arc<Fp8LinearState<B>>>,
    qat_bits: u32,
    qat_group_size: u32,
    qat_ops: Option<&Arc<SharedQatOps<B>>>,
    qat_active: bool,
) -> tensa_autograd::Result<Variable<B>> {
    let base = if let Some(fp8) = fp8_state {
        linear_fp8(x, w, b, fp8)?
    } else if qat_bits > 0
        && qat_active
        && w.dims()
            .last()
            .is_some_and(|&d| d > 0 && d.is_multiple_of(qat_group_size as usize))
    {
        let ops = qat_ops.ok_or_else(|| {
            tensa_autograd::AutogradError::InvalidGrad("VlmLinear QAT ops missing".to_owned())
        })?;
        let w_eff = FusedGroupQatSteFn::apply(
            Arc::clone(ops),
            w,
            qat_bits,
            qat_group_size,
            QatScheme::MlxAffine,
            true,
        )?;
        x.linear(&w_eff, b)?
    } else {
        x.linear(w, b)?
    };
    if let (Some(a), Some(bm)) = (lora_a, lora_b) {
        let delta = x
            .linear(a, None)?
            .linear(bm, None)?
            .mul_scalar(lora_scale)?;
        base.add(&delta)
    } else {
        Ok(base)
    }
}

impl<B: PrimBackend + TrainBackend> VlmLinearSpec<B> {
    pub(super) fn forward_from_slice(
        &self,
        x: &Variable<B>,
        vars: &[Variable<B>],
        cursor: &mut usize,
    ) -> tensa_autograd::Result<Variable<B>> {
        let w = &vars[*cursor];
        *cursor += 1;
        let b = if self.has_bias {
            let v = &vars[*cursor];
            *cursor += 1;
            Some(v)
        } else {
            None
        };
        let (la, lb) = if self.has_lora {
            let a = &vars[*cursor];
            let bm = &vars[*cursor + 1];
            *cursor += 2;
            (Some(a), Some(bm))
        } else {
            (None, None)
        };
        vlm_linear_apply(
            x,
            w,
            b,
            la,
            lb,
            self.lora_scale,
            self.fp8_state.as_ref(),
            self.qat_bits,
            self.qat_group_size,
            self.qat_ops.as_ref(),
            self.qat_active,
        )
    }
}

/// Precision-aware linear layer for the VLM Causal LM decoder supporting `Bf16`, `Q4`/`Q8` QLoRA,
/// `Fp8Delayed`, and optional Group-STE QAT.
#[derive(Debug, Clone)]
pub(super) struct VlmLinear<B: PrimBackend> {
    name: String,
    weight: Parameter<B>,
    bias: Option<Parameter<B>>,
    lora_a: Option<Parameter<B>>,
    lora_b: Option<Parameter<B>>,
    lora_scale: f32,
    fp8_state: Option<Arc<Fp8LinearState<B>>>,
    qat_bits: u32,
    qat_group_size: u32,
    qat_ops: Option<Arc<SharedQatOps<B>>>,
    qat_active: Arc<AtomicBool>,
}

impl<B: PrimBackend + TrainBackend> VlmLinear<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        dev: &Device<B>,
        name: String,
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
        llm_policy: LlmTrainPolicy,
        precision: TrainPrecision,
        qat_bits: Option<u32>,
        qat_group_size: u32,
        allow_fp8: bool,
    ) -> Result<Self> {
        let w_scale = (1.0 / (in_dim.max(1) as f32)).sqrt() * 0.5;
        let mut w_t = Tensor::randn(dev, [out_dim, in_dim])
            .map_err(map_t)?
            .mul_scalar(w_scale)
            .map_err(map_t)?;

        let (train_base, lora_cfg, quant_base, fp8_cfg_opt) = match (llm_policy, precision) {
            (
                LlmTrainPolicy::QLora {
                    rank,
                    alpha,
                    bits,
                    group_size,
                },
                _,
            ) => (false, Some((rank, alpha)), Some((bits, group_size)), None),
            (LlmTrainPolicy::Lora { rank, alpha }, TrainPrecision::Q4 { group_size })
            | (LlmTrainPolicy::Lora { rank, alpha }, TrainPrecision::DynamicQ4 { group_size }) => {
                (false, Some((rank, alpha)), Some((4, group_size)), None)
            }
            (LlmTrainPolicy::Lora { rank, alpha }, TrainPrecision::Q8 { group_size }) => {
                (false, Some((rank, alpha)), Some((8, group_size)), None)
            }
            (LlmTrainPolicy::Lora { rank, alpha }, TrainPrecision::Fp8Delayed(fp8)) => {
                (false, Some((rank, alpha)), None, allow_fp8.then_some(fp8))
            }
            (LlmTrainPolicy::Lora { rank, alpha }, TrainPrecision::Bf16) => {
                (false, Some((rank, alpha)), None, None)
            }
            (LlmTrainPolicy::Fp8Delayed { config }, _) => {
                (true, None, None, allow_fp8.then_some(config))
            }
            (LlmTrainPolicy::Full, TrainPrecision::Fp8Delayed(fp8)) => {
                (true, None, None, allow_fp8.then_some(fp8))
            }
            (LlmTrainPolicy::Full, TrainPrecision::Q4 { group_size })
            | (LlmTrainPolicy::Full, TrainPrecision::DynamicQ4 { group_size }) => {
                // Full policy with Q4 precision falls back to Q4 QLoRA adapters cleanly.
                (false, Some((16, 32.0)), Some((4, group_size)), None)
            }
            (LlmTrainPolicy::Full, TrainPrecision::Q8 { group_size }) => {
                (false, Some((16, 32.0)), Some((8, group_size)), None)
            }
            (LlmTrainPolicy::Full, TrainPrecision::Bf16) => (true, None, None, None),
        };

        // Quantize frozen base weights in Q4/Q8 QLoRA mode with per-group affine quantization.
        if let Some((bits, group_size)) = quant_base {
            w_t = quantize_dequantize_group_tensor(&w_t, bits, group_size)?;
        }

        let weight = Parameter::with_requires_grad(w_t, train_base);
        let bias = if has_bias {
            Some(Parameter::with_requires_grad(
                Tensor::zeros(dev, [out_dim], DType::F32).map_err(map_t)?,
                train_base,
            ))
        } else {
            None
        };

        let (lora_a, lora_b, lora_scale) = if let Some((rank, alpha)) = lora_cfg {
            let r = rank.max(1);
            let a = Parameter::new(
                Tensor::randn(dev, [r, in_dim])
                    .map_err(map_t)?
                    .mul_scalar((1.0 / (in_dim.max(1) as f32)).sqrt() * 0.1)
                    .map_err(map_t)?,
            );
            let b = Parameter::new(Tensor::zeros(dev, [out_dim, r], DType::F32).map_err(map_t)?);
            (Some(a), Some(b), alpha / (r as f32))
        } else {
            (None, None, 1.0)
        };

        let fp8_state = if let Some(fp8) = fp8_cfg_opt {
            fp8.validate()?;
            Some(
                Fp8LinearState::new(Arc::clone(dev.backend()), fp8.to_linear_config())
                    .map_err(map_ag)?,
            )
        } else {
            None
        };

        let eff_qat_bits = if train_base && fp8_state.is_none() {
            qat_bits.unwrap_or(0)
        } else {
            0
        };
        let qat_ops = if eff_qat_bits > 0 {
            Some(Arc::new(dev.backend().load_qat_ops()?))
        } else {
            None
        };

        Ok(Self {
            name,
            weight,
            bias,
            lora_a,
            lora_b,
            lora_scale,
            fp8_state,
            qat_bits: eff_qat_bits,
            qat_group_size,
            qat_ops,
            qat_active: Arc::new(AtomicBool::new(true)),
        })
    }

    pub(super) fn set_qat_active(&self, active: bool) {
        self.qat_active.store(active, Ordering::Relaxed);
    }

    pub(super) fn push_checkpoint_vars(&self, out: &mut Vec<Variable<B>>) -> VlmLinearSpec<B> {
        out.push(self.weight.var());
        let has_bias = if let Some(ref b) = self.bias {
            out.push(b.var());
            true
        } else {
            false
        };
        let has_lora = if let (Some(a), Some(bm)) = (&self.lora_a, &self.lora_b) {
            out.push(a.var());
            out.push(bm.var());
            true
        } else {
            false
        };
        VlmLinearSpec {
            has_bias,
            has_lora,
            lora_scale: self.lora_scale,
            fp8_state: self.fp8_state.clone(),
            qat_bits: self.qat_bits,
            qat_group_size: self.qat_group_size,
            qat_ops: self.qat_ops.clone(),
            qat_active: self.qat_active.load(Ordering::Relaxed),
        }
    }

    pub(super) fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let w = self.weight.var();
        let b = self.bias.as_ref().map(Parameter::var);
        let la = self.lora_a.as_ref().map(Parameter::var);
        let lb = self.lora_b.as_ref().map(Parameter::var);
        vlm_linear_apply(
            x,
            &w,
            b.as_ref(),
            la.as_ref(),
            lb.as_ref(),
            self.lora_scale,
            self.fp8_state.as_ref(),
            self.qat_bits,
            self.qat_group_size,
            self.qat_ops.as_ref(),
            self.qat_active.load(Ordering::Relaxed),
        )
        .map_err(map_ag)
    }

    pub(super) fn collect_optim_params(&self, lr_scale: f32, out: &mut Vec<NamedOptimParam<B>>) {
        if self.weight.requires_grad() {
            out.push(NamedOptimParam {
                name: format!("{}.weight", self.name),
                param: self.weight.clone(),
                lr_scale,
                apply_weight_decay: true,
            });
        }
        if let Some(ref b) = self.bias
            && b.requires_grad()
        {
            out.push(NamedOptimParam {
                name: format!("{}.bias", self.name),
                param: b.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
        if let Some(ref a) = self.lora_a {
            out.push(NamedOptimParam {
                name: format!("{}.lora_a", self.name),
                param: a.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
        if let Some(ref bm) = self.lora_b {
            out.push(NamedOptimParam {
                name: format!("{}.lora_b", self.name),
                param: bm.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
    }

    pub(super) fn collect_all_parameters(&self, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(format!("{}.weight", self.name), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(format!("{}.bias", self.name), b.clone());
        }
        if let Some(ref a) = self.lora_a {
            out.insert(format!("{}.lora_a", self.name), a.clone());
        }
        if let Some(ref bm) = self.lora_b {
            out.insert(format!("{}.lora_b", self.name), bm.clone());
        }
    }

    pub(super) fn accumulate_fp8_stats(&self, acc: &mut Fp8LinearStats) {
        if let Some(ref s) = self.fp8_state {
            let st = s.stats();
            acc.hardware_fp8_supported |= st.hardware_fp8_supported;
            acc.hw_fp8_gemms = acc.hw_fp8_gemms.saturating_add(st.hw_fp8_gemms);
            acc.emulated_fp8_gemms = acc.emulated_fp8_gemms.saturating_add(st.emulated_fp8_gemms);
            acc.bf16_fallback_calls = acc
                .bf16_fallback_calls
                .saturating_add(st.bf16_fallback_calls);
        }
    }
}

/// Applies deterministic per-group affine Q4/Q8 quantization to frozen QLoRA base weights.
#[allow(clippy::cast_precision_loss)]
fn quantize_dequantize_group_tensor<B: PrimBackend>(
    weight: &Tensor<B>,
    bits: u32,
    group_size: u32,
) -> Result<Tensor<B>> {
    let dims = weight.dims().to_vec();
    let vals = weight.to_vec_f32().map_err(map_t)?;
    let gs = (group_size as usize).max(1);
    let qmax = ((1_u32 << bits) - 1) as f32;
    let mut out = vec![0.0_f32; vals.len()];

    for (chunk_in, chunk_out) in vals.chunks(gs).zip(out.chunks_mut(gs)) {
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in chunk_in {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let span = (mx - mn).max(1e-8);
        let scale = span / qmax;
        let inv_scale = 1.0 / scale;
        for (&v, dst) in chunk_in.iter().zip(chunk_out.iter_mut()) {
            let q = ((v - mn) * inv_scale).round().clamp(0.0, qmax);
            *dst = mn + q * scale;
        }
    }
    Tensor::from_slice_f32(weight.device(), &out, dims).map_err(map_t)
}
