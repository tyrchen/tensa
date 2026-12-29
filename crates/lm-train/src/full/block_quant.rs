//! Blackwell SM100/SM120 Microscaling FP8 (`MXFP8` block-32 E4M3/E5M2 + UE8M0) & `NVFP4`
//! (block-16 E2M1 + two-level F8E4M3/FP32 scaling) training integration for [`CausalFullTrainer`]
//! (`clade:DES-561` §1, `clade:PLAN-132` Phase 4.2).
#![forbid(unsafe_code)]

use std::str::FromStr;

use half::bf16;
use serde::{Deserialize, Serialize};
use tensa_core::{
    Backend, CommandList, DeviceBuffer, F8E4M3_MAX, F8E5M2_MAX, FP4_E2M1_MAX, f8e4m3_to_f32,
    f8e5m2_to_f32, f32_to_f8e4m3, f32_to_f8e5m2_sat, f32_to_fp4_e2m1, f32_to_ue8m0_ceil,
    fp4_e2m1_to_f32, ue8m0_to_f32,
};
use tensa_ops::{SharedQatOps, TrainBackend};

use super::CausalFullTrainer;
use crate::{
    error::{LmTrainError, Result},
    lora::SplitMix64,
};

/// Block-32 element count for OCP Microscaling FP8 (`MXFP8`).
pub const MXFP8_BLOCK_SIZE: usize = 32;
/// Block-16 element count for NVIDIA Blackwell `NVFP4`.
pub const NVFP4_BLOCK_SIZE: usize = 16;

/// Compute/storage microscaling precision mode for [`super::CausalFullConfig`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockPrecisionMode {
    /// Standard native BF16 weights & activations (default).
    #[default]
    Bf16,
    /// OCP Microscaling FP8 (`block-32 UE8M0`, `F8E4M3` forward weights, `F8E5M2` backward grads).
    MxFp8,
    /// NVIDIA Blackwell NVFP4 (`block-16 E2M1` + `F8E4M3` block scale + FP32 tensor scale).
    NvFp4,
}

impl BlockPrecisionMode {
    /// Lowercase CLI / API string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::MxFp8 => "mxfp8",
            Self::NvFp4 => "nvfp4",
        }
    }
}

impl FromStr for BlockPrecisionMode {
    type Err = LmTrainError;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "mxfp8" | "fp8" => Ok(Self::MxFp8),
            "nvfp4" | "fp4" => Ok(Self::NvFp4),
            other => Err(LmTrainError::Config(format!(
                "invalid precision mode `{other}`: expected `bf16`, `mxfp8`, or `nvfp4`"
            ))),
        }
    }
}

/// Telemetry returned by [`CausalFullTrainer::apply_block_precision_weights`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlockQuantStats {
    /// Active block precision mode.
    pub mode: BlockPrecisionMode,
    /// Number of 2D linear projections quantized via microscaling STE.
    pub tensors_quantized: usize,
    /// Number of sensitive/1D/non-aligned tensors kept in native BF16/FP32.
    pub tensors_skipped: usize,
    /// Maximum per-tensor relative RMS quantization error observed.
    pub max_rel_rms_err: f64,
}

/// Applies OCP Microscaling FP8 (`block-32 UE8M0`) quantize-dequantize straight-through projection
/// onto `src`:
/// - `backward_e5m2 == false`: `F8E4M3` (`max = 448.0`, forward weights & activations).
/// - `backward_e5m2 == true`: `F8E5M2` (`max = 57344.0`, wide-range backward gradients).
#[must_use]
pub fn quantize_dequantize_mxfp8_block32(src: &[f32], backward_e5m2: bool) -> Vec<f32> {
    let mut out = Vec::with_capacity(src.len());
    let fp8_max = if backward_e5m2 {
        F8E5M2_MAX
    } else {
        F8E4M3_MAX
    };

    for blk in src.chunks(MXFP8_BLOCK_SIZE) {
        let mut amax = 0.0_f32;
        for &v in blk {
            let a = v.abs();
            if a.is_finite() && a > amax {
                amax = a;
            }
        }
        if amax == 0.0 {
            out.resize(out.len() + blk.len(), 0.0);
            continue;
        }
        let ue8m0 = f32_to_ue8m0_ceil(amax / fp8_max);
        let scale = ue8m0_to_f32(ue8m0);
        let inv_scale = if scale > 0.0 && scale.is_finite() {
            1.0 / scale
        } else {
            0.0
        };
        for &v in blk {
            let scaled = v * inv_scale;
            let raw_dq = if backward_e5m2 {
                f8e5m2_to_f32(f32_to_f8e5m2_sat(scaled)) * scale
            } else {
                f8e4m3_to_f32(f32_to_f8e4m3(scaled)) * scale
            };
            let dq = if v.is_finite() {
                raw_dq.clamp(-f32::MAX, f32::MAX)
            } else {
                raw_dq
            };
            out.push(dq);
        }
    }
    out
}

/// Applies NVIDIA Blackwell `NVFP4` (`block-16 E2M1` + per-block `F8E4M3` scale + per-tensor FP32
/// scale) quantize-dequantize straight-through projection onto `src`, with optional deterministic
/// stochastic rounding (`stochastic_seed = Some(seed)`) to prevent 4-bit gradient stagnation.
#[must_use]
pub fn quantize_dequantize_nvfp4_block16(src: &[f32], stochastic_seed: Option<u64>) -> Vec<f32> {
    let mut out = Vec::with_capacity(src.len());
    let mut global_amax = 0.0_f32;
    for &v in src {
        let a = v.abs();
        if a.is_finite() && a > global_amax {
            global_amax = a;
        }
    }
    if global_amax == 0.0 {
        out.resize(src.len(), 0.0);
        return out;
    }

    // Tensor-level FP32 scale places the largest block scale cleanly near `F8E4M3_MAX`.
    let tensor_scale = (global_amax / (F8E4M3_MAX * FP4_E2M1_MAX)).max(1.0e-30);
    let mut rng = stochastic_seed.map(SplitMix64::new);

    for blk in src.chunks(NVFP4_BLOCK_SIZE) {
        let mut blk_amax = 0.0_f32;
        for &v in blk {
            let a = v.abs();
            if a.is_finite() && a > blk_amax {
                blk_amax = a;
            }
        }
        if blk_amax == 0.0 {
            out.resize(out.len() + blk.len(), 0.0);
            continue;
        }
        let raw_blk_scale = blk_amax / (tensor_scale * FP4_E2M1_MAX);
        let blk_scale_bits = f32_to_f8e4m3(raw_blk_scale.clamp(0.001_953_125, F8E4M3_MAX));
        let eff_scale = f8e4m3_to_f32(blk_scale_bits) * tensor_scale;
        let inv_scale = if eff_scale > 0.0 && eff_scale.is_finite() {
            1.0 / eff_scale
        } else {
            0.0
        };

        for &v in blk {
            let norm_v = (v * inv_scale).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX);
            let q_val = if let Some(ref mut prng) = rng {
                // Exact unbiased piecewise-linear stochastic rounding on the FP4 E2M1 magnitude
                // grid (`E[Q(x)] == x` identically everywhere on `[-6, 6]`, zero dead zones).
                const E2M1_GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                let abs_v = norm_v.abs().min(FP4_E2M1_MAX);
                let mut lo = 0.0_f32;
                let mut hi = 0.5_f32;
                for w in E2M1_GRID.windows(2) {
                    if abs_v <= w[1] {
                        lo = w[0];
                        hi = w[1];
                        break;
                    }
                }
                let u = ((prng.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32);
                let p_hi = if hi > lo {
                    (abs_v - lo) / (hi - lo)
                } else {
                    0.0
                };
                let mag = if u < p_hi { hi } else { lo };
                mag.copysign(norm_v)
            } else {
                let code = f32_to_fp4_e2m1(norm_v);
                fp4_e2m1_to_f32(code)
            };
            out.push(q_val * eff_scale);
        }
    }
    out
}

fn rel_rms_err(orig: &[f32], quant: &[f32]) -> f64 {
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&a, &b) in orig.iter().zip(quant) {
        let d = f64::from(a) - f64::from(b);
        err_sq += d * d;
        ref_sq += f64::from(a) * f64::from(a);
    }
    if ref_sq <= 1e-24 {
        0.0
    } else {
        (err_sq / ref_sq).sqrt()
    }
}

impl<B: Backend> CausalFullTrainer<B> {
    /// Applies block-scaled microscaling weight projection (`MXFP8` block-32 E4M3 or `NVFP4`
    /// block-16 E2M1) from FP32 master weights onto active BF16 model linear layers while keeping
    /// 1D norms, embeddings, and `lm_head` in native BF16 (`clade:DES-561` §1).
    ///
    /// # Errors
    /// Propagates GPU readback or upload errors.
    pub fn apply_block_precision_weights(&mut self) -> Result<BlockQuantStats> {
        let mode = self.config.precision_mode;
        if mode == BlockPrecisionMode::Bf16 {
            return Ok(BlockQuantStats {
                mode,
                tensors_quantized: 0,
                tensors_skipped: 0,
                max_rel_rms_err: 0.0,
            });
        }
        let dev = self.model.dev.clone();
        let stochastic = self.config.stochastic_rounding;
        let step_seed = self
            .step
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(1);
        let block_align = match mode {
            BlockPrecisionMode::MxFp8 => MXFP8_BLOCK_SIZE,
            BlockPrecisionMode::NvFp4 => NVFP4_BLOCK_SIZE,
            BlockPrecisionMode::Bf16 => 1,
        };

        let mut tensors_quantized = 0_usize;
        let mut tensors_skipped = 0_usize;
        let mut max_rel_rms_err = 0.0_f64;
        let mut err: Option<LmTrainError> = None;

        self.visit_params_mut(|p, bf16_buf| {
            if err.is_some() {
                return;
            }
            let is_sensitive = p.shape.len() != 2
                || p.is_rmsnorm_weight
                || p.name.contains("embed_tokens")
                || p.name.contains("lm_head")
                || !p
                    .shape
                    .last()
                    .copied()
                    .unwrap_or(0)
                    .is_multiple_of(block_align);
            if is_sensitive {
                tensors_skipped += 1;
                return;
            }
            let mut raw_f32 = vec![0_u8; p.count.saturating_mul(4)];
            if let Err(e) = dev.read_device_bytes_at(&p.param_f32, 0, &mut raw_f32) {
                err = Some(e.into());
                return;
            }
            let master: Vec<f32> = raw_f32
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            let proj = match mode {
                BlockPrecisionMode::MxFp8 => quantize_dequantize_mxfp8_block32(&master, false),
                BlockPrecisionMode::NvFp4 => {
                    let seed = stochastic.then_some(step_seed ^ (tensors_quantized as u64));
                    quantize_dequantize_nvfp4_block16(&master, seed)
                }
                BlockPrecisionMode::Bf16 => master.clone(),
            };
            let rms = rel_rms_err(&master, &proj);
            if rms > max_rel_rms_err {
                max_rel_rms_err = rms;
            }
            let bf16_bytes: Vec<u8> = proj
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect();
            if let Err(e) = dev.write_device_bytes_at(bf16_buf, 0, &bf16_bytes) {
                err = Some(e.into());
                return;
            }
            tensors_quantized += 1;
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(BlockQuantStats {
            mode,
            tensors_quantized,
            tensors_skipped,
            max_rel_rms_err,
        })
    }
}

impl<B: Backend + TrainBackend> CausalFullTrainer<B> {
    /// Applies block-scaled microscaling weight projection (`MXFP8` / `NVFP4`) using fused
    /// zero-D2H-sync GPU kernels when available on CUDA (`clade:DES-563` Phase 2), falling back
    /// transparently to [`Self::apply_block_precision_weights`] on CPU/Metal.
    ///
    /// # Errors
    /// Propagates kernel load, GPU dispatch, or host fallback errors.
    pub fn apply_block_precision_weights_auto(&mut self) -> Result<BlockQuantStats> {
        let mode = self.config.precision_mode;
        if mode == BlockPrecisionMode::Bf16 {
            return Ok(BlockQuantStats {
                mode,
                tensors_quantized: 0,
                tensors_skipped: 0,
                max_rel_rms_err: 0.0,
            });
        }
        if self.qat_ops.is_none() {
            let ops = self.model.dev.load_qat_ops()?;
            self.qat_ops = Some(ops);
        }
        let has_gpu = self
            .qat_ops
            .as_ref()
            .is_some_and(SharedQatOps::has_block_precision_kernels);
        if !has_gpu {
            return self.apply_block_precision_weights();
        }
        let qat_ops = self
            .qat_ops
            .take()
            .ok_or_else(|| LmTrainError::Config("qat_ops uninitialized".to_owned()))?;
        let res = self.apply_block_precision_weights_gpu(&qat_ops);
        self.qat_ops = Some(qat_ops);
        res
    }

    fn apply_block_precision_weights_gpu(
        &mut self,
        qat_ops: &SharedQatOps<B>,
    ) -> Result<BlockQuantStats> {
        let mode = self.config.precision_mode;
        let stochastic = self.config.stochastic_rounding;
        let step_seed = self
            .step
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(1);
        let block_align = match mode {
            BlockPrecisionMode::MxFp8 => MXFP8_BLOCK_SIZE,
            BlockPrecisionMode::NvFp4 => NVFP4_BLOCK_SIZE,
            BlockPrecisionMode::Bf16 => 1,
        };
        let dev = self.model.dev.as_ref();
        let ops = &self.model.ops;
        let mut tensors_quantized = 0_usize;
        let mut tensors_skipped = 0_usize;
        let mut err: Option<LmTrainError> = None;

        let mut batch = dev.begin_batch()?;
        self.visit_params(|p, bf16_buf| {
            if err.is_some() {
                return;
            }
            let is_sensitive = p.shape.len() != 2
                || p.is_rmsnorm_weight
                || p.name.contains("embed_tokens")
                || p.name.contains("lm_head")
                || !p
                    .shape
                    .last()
                    .copied()
                    .unwrap_or(0)
                    .is_multiple_of(block_align);
            if is_sensitive {
                tensors_skipped += 1;
                return;
            }
            let r = match mode {
                BlockPrecisionMode::MxFp8 => qat_ops.mxfp8_block32_project_f32_to_bf16(
                    &mut batch,
                    p.param_f32.view(),
                    bf16_buf.view(),
                    p.count,
                ),
                BlockPrecisionMode::NvFp4 => {
                    let amax_buf = self.scratch.qat_dummy_mask.view();
                    let seed = step_seed ^ (tensors_quantized as u64);
                    ops.zero_u32(&mut batch, amax_buf, 1)
                        .and_then(|()| batch.barrier())
                        .and_then(|()| {
                            qat_ops.nvfp4_tensor_amax_f32(
                                &mut batch,
                                p.param_f32.view(),
                                self.scratch.qat_dummy_mask.view(),
                                p.count,
                            )
                        })
                        .and_then(|()| batch.barrier())
                        .and_then(|()| {
                            qat_ops.nvfp4_block16_project_f32_to_bf16(
                                &mut batch,
                                p.param_f32.view(),
                                self.scratch.qat_dummy_mask.view(),
                                bf16_buf.view(),
                                p.count,
                                stochastic,
                                seed,
                            )
                        })
                        .and_then(|()| batch.barrier())
                }
                BlockPrecisionMode::Bf16 => Ok(()),
            };
            if let Err(e) = r {
                err = Some(e.into());
                return;
            }
            tensors_quantized += 1;
        });
        if let Some(e) = err {
            return Err(e);
        }
        batch.commit_and_wait()?;
        Ok(BlockQuantStats {
            mode,
            tensors_quantized,
            tensors_skipped,
            max_rel_rms_err: 0.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mxfp8_and_nvfp4_block_scaling_accuracy_and_zero_safety() {
        // 1. All-zero safety (no NaN / div-by-zero).
        let zeros = vec![0.0_f32; 64];
        assert_eq!(quantize_dequantize_mxfp8_block32(&zeros, false), zeros);
        assert_eq!(quantize_dequantize_mxfp8_block32(&zeros, true), zeros);
        assert_eq!(quantize_dequantize_nvfp4_block16(&zeros, Some(42)), zeros);

        // 2. Non-trivial weight distribution across 2 blocks (64 elements).
        let weights: Vec<f32> = (0..64)
            .map(|i| (((i as f32) * 0.37).sin()) * 0.8 + if i >= 32 { 0.15 } else { -0.05 })
            .collect();

        let mx_fwd = quantize_dequantize_mxfp8_block32(&weights, false);
        let err_fwd = rel_rms_err(&weights, &mx_fwd);
        assert!(
            err_fwd < 0.04,
            "MXFP8 E4M3 rel RMS error too high: {err_fwd}"
        );

        let mx_bwd = quantize_dequantize_mxfp8_block32(&weights, true);
        let err_bwd = rel_rms_err(&weights, &mx_bwd);
        assert!(
            err_bwd < 0.08,
            "MXFP8 E5M2 rel RMS error too high: {err_bwd}"
        );

        let nv_det = quantize_dequantize_nvfp4_block16(&weights, None);
        let err_nv = rel_rms_err(&weights, &nv_det);
        assert!(
            err_nv < 0.22,
            "NVFP4 deterministic rel RMS error too high: {err_nv}"
        );

        let nv_sr = quantize_dequantize_nvfp4_block16(&weights, Some(99));
        let err_sr = rel_rms_err(&weights, &nv_sr);
        assert!(
            err_sr < 0.25,
            "NVFP4 stochastic rel RMS error too high: {err_sr}"
        );

        assert_eq!(
            BlockPrecisionMode::from_str("mxfp8").expect("mxfp8"),
            BlockPrecisionMode::MxFp8
        );
        assert_eq!(
            BlockPrecisionMode::from_str("nvfp4").expect("nvfp4"),
            BlockPrecisionMode::NvFp4
        );
        assert!(BlockPrecisionMode::from_str("int3").is_err());

        // 3. Unbiased stochastic rounding expectation check (`E[Q(x)] == x` at non-grid points).
        for &target in &[0.10_f32, 2.20, 3.80] {
            let block = [
                6.0, target, target, target, target, target, target, target, target, target,
                target, target, target, target, target, target,
            ];
            let mut sum = 0.0_f64;
            let trials = 400_u64;
            for seed in 1..=trials {
                let q = quantize_dequantize_nvfp4_block16(&block, Some(seed));
                for &v in &q[1..] {
                    sum += f64::from(v);
                }
            }
            let mean = sum / ((trials as f64) * 15.0);
            assert!(
                (mean - f64::from(target)).abs() < 0.04,
                "NVFP4 stochastic rounding biased at {target}: E[Q]={mean:.4}"
            );
        }
    }
}
