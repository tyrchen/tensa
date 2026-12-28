//! Decoupled Weight-Decay [`AdamW`] (FP32 and block-quantized 8-bit state) (`clade:DES-504`).
#![forbid(unsafe_code)]

use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use super::{Optimizer, ParamGroup};
use crate::error::Result;

// ================================================================================================
// 1. AdamW (FP32 exact + 8-bit blockwise quantized state mode for 3.94x VRAM reduction)
// ================================================================================================

/// Blockwise 8-bit quantized moment buffer (`BLOCK_SIZE = 256`, ~3.94× smaller than FP32).
#[derive(Debug, Clone)]
struct Q8State {
    q: Vec<i8>,
    scales: Vec<f32>,
}

impl Q8State {
    const BLOCK: usize = 256;

    fn quantize(vals: &[f32]) -> Self {
        let n_blocks = vals.len().div_ceil(Self::BLOCK);
        let mut q = vec![0_i8; vals.len()];
        let mut scales = vec![0.0_f32; n_blocks];
        for (bi, chunk) in vals.chunks(Self::BLOCK).enumerate() {
            let amax = chunk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            scales[bi] = scale;
            let inv = 1.0 / scale;
            let base = bi * Self::BLOCK;
            for (i, &v) in chunk.iter().enumerate() {
                q[base + i] = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Self { q, scales }
    }

    fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.q.len()];
        for (bi, chunk) in self.q.chunks(Self::BLOCK).enumerate() {
            let scale = self.scales[bi];
            let base = bi * Self::BLOCK;
            for (i, &qv) in chunk.iter().enumerate() {
                out[base + i] = f32::from(qv) * scale;
            }
        }
        out
    }
}

/// Blockwise 8-bit quantized second-moment buffer (`BLOCK_SIZE = 256`, ~3.94× smaller than FP32).
///
/// Stores `sqrt(v)` in unsigned `u8` (`0..=255`) rather than quantizing `v = g^2` linearly in `i8`:
/// linear `v` quantization underflows small entries (`|g_i| < |g_max| / 16`) to exact zero while
/// `m_i` remains non-zero, triggering `m_hat / eps` weight explosions. Storing `sqrt(v)` preserves
/// linear dynamic range matching `m` at identical 1 byte/element memory cost.
#[derive(Debug, Clone)]
struct Q8SqrtState {
    q: Vec<u8>,
    scales: Vec<f32>,
}

impl Q8SqrtState {
    const BLOCK: usize = 256;

    fn quantize(vals: &[f32]) -> Self {
        let n_blocks = vals.len().div_ceil(Self::BLOCK);
        let mut q = vec![0_u8; vals.len()];
        let mut scales = vec![0.0_f32; n_blocks];
        for (bi, chunk) in vals.chunks(Self::BLOCK).enumerate() {
            let amax_sqrt = chunk
                .iter()
                .fold(0.0_f32, |acc, &v| acc.max(v.max(0.0).sqrt()));
            let scale = if amax_sqrt > 0.0 {
                amax_sqrt / 255.0
            } else {
                1.0
            };
            scales[bi] = scale;
            let inv = 1.0 / scale;
            let base = bi * Self::BLOCK;
            for (i, &v) in chunk.iter().enumerate() {
                let s = v.max(0.0).sqrt();
                q[base + i] = (s * inv).round().clamp(0.0, 255.0) as u8;
            }
        }
        Self { q, scales }
    }

    fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.q.len()];
        for (bi, chunk) in self.q.chunks(Self::BLOCK).enumerate() {
            let scale = self.scales[bi];
            let base = bi * Self::BLOCK;
            for (i, &qv) in chunk.iter().enumerate() {
                let s = f32::from(qv) * scale;
                out[base + i] = s * s;
            }
        }
        out
    }
}

#[derive(Debug)]
enum AdamMoment<B: PrimBackend> {
    Fp32 { m: Tensor<B>, v: Tensor<B> },
    Q8 { m: Q8State, v: Q8SqrtState },
}

/// Decoupled Weight Decay AdamW optimizer supporting both exact FP32 moments and 8-bit blockwise
/// quantized moments (`quantized_8bit = true`).
#[derive(Debug)]
pub struct AdamW<B: PrimBackend> {
    groups: Vec<ParamGroup<B>>,
    beta1: f32,
    beta2: f32,
    eps: f32,
    quantized_8bit: bool,
    step_count: u64,
    states: Vec<Vec<Option<AdamMoment<B>>>>,
}

impl<B: PrimBackend> AdamW<B> {
    /// Creates an FP32 [`AdamW`] optimizer (`beta1 = 0.9, beta2 = 0.999, eps = 1e-8`).
    #[must_use]
    pub fn new(groups: Vec<ParamGroup<B>>) -> Self {
        let states = groups
            .iter()
            .map(|g| (0..g.params.len()).map(|_| None).collect())
            .collect();
        Self {
            groups,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            quantized_8bit: false,
            step_count: 0,
            states,
        }
    }

    /// Configures `(beta1, beta2)` exponential decay rates.
    #[must_use]
    pub const fn with_betas(mut self, beta1: f32, beta2: f32) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Configures numerical stability `eps`.
    #[must_use]
    pub const fn with_eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// Enables 8-bit blockwise quantized optimizer states (`~3.94×` optimizer VRAM compression).
    #[must_use]
    pub const fn with_8bit_state(mut self, enabled: bool) -> Self {
        self.quantized_8bit = enabled;
        self
    }
}

impl<B: PrimBackend> Optimizer<B> for AdamW<B> {
    fn step(&mut self) -> Result<()> {
        self.step_count += 1;
        let t = self.step_count as i32;
        let bc1 = 1.0 - self.beta1.powi(t);
        let bc2 = 1.0 - self.beta2.powi(t);

        for (gi, group) in self.groups.iter().enumerate() {
            let lr = group.lr;
            let wd = group.weight_decay;
            if self.quantized_8bit {
                for (pi, param) in group.params.iter().enumerate() {
                    if !param.requires_grad() {
                        continue;
                    }
                    let Some(grad) = param.grad() else {
                        continue;
                    };
                    let p_data = param.data();
                    let orig_dtype = p_data.dtype();
                    let p_f32 = if orig_dtype == DType::F32 {
                        p_data
                    } else {
                        p_data.to_dtype(DType::F32)?
                    };
                    let g_f32 = if grad.dtype() == DType::F32 {
                        grad
                    } else {
                        grad.to_dtype(DType::F32)?
                    };
                    let pv = p_f32.to_vec_f32()?;
                    let gv = g_f32.to_vec_f32()?;
                    let (mut mv, mut vv) = match &self.states[gi][pi] {
                        Some(AdamMoment::Q8 { m, v }) => (m.dequantize(), v.dequantize()),
                        _ => (vec![0.0_f32; pv.len()], vec![0.0_f32; pv.len()]),
                    };
                    let mut out_p = vec![0.0_f32; pv.len()];
                    for i in 0..pv.len() {
                        mv[i] = self.beta1 * mv[i] + (1.0 - self.beta1) * gv[i];
                        vv[i] = self.beta2 * vv[i] + (1.0 - self.beta2) * gv[i] * gv[i];
                        let m_hat = mv[i] / bc1;
                        let v_hat = vv[i] / bc2;
                        out_p[i] = pv[i] * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + self.eps);
                    }
                    self.states[gi][pi] = Some(AdamMoment::Q8 {
                        m: Q8State::quantize(&mv),
                        v: Q8SqrtState::quantize(&vv),
                    });
                    let updated =
                        Tensor::from_slice_f32(p_f32.device(), &out_p, p_f32.shape().clone())?;
                    let final_p = if orig_dtype == DType::F32 {
                        updated
                    } else {
                        updated.to_dtype(orig_dtype)?
                    };
                    param.set_data(final_p);
                }
                continue;
            }

            // Collect all eligible FP32 parameter updates in this group and launch them in one
            // multi-tensor foreach kernel (`clade:DES-539` §2B/§2C).
            let mut prepared: Vec<(usize, Tensor<B>, Tensor<B>, DType)> =
                Vec::with_capacity(group.params.len());
            for (pi, param) in group.params.iter().enumerate() {
                if !param.requires_grad() {
                    continue;
                }
                let Some(grad) = param.grad() else {
                    continue;
                };
                let p_data = param.data();
                let orig_dtype = p_data.dtype();
                let p_f32 = if orig_dtype == DType::F32 {
                    p_data
                } else {
                    p_data.to_dtype(DType::F32)?
                };
                let g_f32 = if grad.dtype() == DType::F32 {
                    grad
                } else {
                    grad.to_dtype(DType::F32)?
                };
                if self.states[gi][pi].is_none() {
                    self.states[gi][pi] = Some(AdamMoment::Fp32 {
                        m: p_f32.zeros_like()?,
                        v: p_f32.zeros_like()?,
                    });
                }
                // Copy-on-write when another external handle (e.g., EMA shadow, state_dict
                // snapshot, or retained autograd graph) shares the backing storage so in-place
                // AdamW never corrupts aliased tensors. Queue-internal references from earlier
                // forward/backward dispatches strictly precede this update on the same stream,
                // and `Parameter::exclusive_storage_refs()` accounts for both `Parameter::data`
                // and an unshared `active_var` leaf (whose `grad_fn` graph was already released by
                // `backward()`), enabling true zero-copy in-place updates (`clade:DES-539` §2B).
                let allowed_refs = 1 + param.exclusive_storage_refs();
                let p_contig = if p_f32.storage_external_strong_count() > allowed_refs {
                    p_f32.deep_copy()?
                } else {
                    p_f32.contiguous()?
                };
                prepared.push((pi, p_contig, g_f32, orig_dtype));
            }

            {
                let mut foreach_items = Vec::with_capacity(prepared.len());
                for (pi, p_contig, g_f32, _) in &prepared {
                    if let Some(AdamMoment::Fp32 { m, v }) = &self.states[gi][*pi] {
                        foreach_items.push((p_contig, g_f32, m, v));
                    }
                }
                Tensor::adamw_foreach_inplace(
                    &foreach_items,
                    lr,
                    self.beta1,
                    self.beta2,
                    self.eps,
                    wd,
                    bc1,
                    bc2,
                )?;
            }

            for (pi, p_contig, _, orig_dtype) in prepared {
                let final_p = if orig_dtype == DType::F32 {
                    p_contig
                } else {
                    p_contig.to_dtype(orig_dtype)?
                };
                group.params[pi].set_data(final_p);
            }
        }
        Ok(())
    }

    fn zero_grad(&self) {
        for g in &self.groups {
            for p in &g.params {
                p.zero_grad();
            }
        }
    }

    fn set_lr(&mut self, lr: f32) {
        for g in &mut self.groups {
            g.lr = lr;
        }
    }

    fn lr(&self) -> f32 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }
}
