//! High-performance CPU kernel library implementing [`crate::TrainBackend`] for
//! [`tensa_cpu::CpuContext`] (`clade:DES-497`).
//!
//! Every kernel executes with zero `unsafe` code using `tensa-cpu`'s adaptive AMX / `faer` GEMM
//! engine, `pulp` runtime SIMD primitives, and `rayon` multi-core parallelism.
#![forbid(unsafe_code)]

mod attention;
mod gemm_norm;
mod loss_optim;

use std::sync::Arc;

use half::bf16;
use tensa_core::{BackendError, Result};
use tensa_cpu::{CpuContext, CpuLibrary};

use crate::{SharedTrainOps, TrainBackend};

/// Loaded `tensa-ops` CPU kernel library bound to a [`CpuContext`].
#[derive(Debug)]
pub struct CpuOpsLibrary {
    library: CpuLibrary,
}

impl CpuOpsLibrary {
    /// Builds the complete `tensa-ops` CPU training & forward kernel library.
    #[must_use]
    pub fn load() -> Self {
        Self {
            library: build_cpu_train_library(),
        }
    }

    /// Underlying [`CpuLibrary`] implementing [`tensa_core::KernelLibrary`].
    #[must_use]
    pub const fn library(&self) -> &CpuLibrary {
        &self.library
    }
}

pub(crate) fn shared_cpu_library() -> &'static CpuLibrary {
    shared_cpu_train_library()
}

fn shared_cpu_train_library() -> &'static CpuLibrary {
    static LIB: std::sync::OnceLock<CpuLibrary> = std::sync::OnceLock::new();
    LIB.get_or_init(build_cpu_train_library)
}

impl TrainBackend for CpuContext {
    fn load_train_ops(self: &Arc<Self>) -> Result<SharedTrainOps<Self>> {
        SharedTrainOps::from_library_autotuned(self.as_ref(), shared_cpu_train_library())
    }

    fn load_audio_ops(self: &Arc<Self>) -> Result<crate::SharedAudioOps<Self>> {
        Err(BackendError::Pipeline {
            name: "audio_ops".into(),
            reason: "CPU backend does not implement GPU audio training kernels".into(),
        })
    }

    fn load_qat_ops(self: &Arc<Self>) -> Result<crate::SharedQatOps<Self>> {
        crate::SharedQatOps::from_library(shared_cpu_train_library())
    }

    fn load_optim_fused_ops(self: &Arc<Self>) -> Result<crate::SharedOptimFusedOps<Self>> {
        crate::SharedOptimFusedOps::from_library(shared_cpu_train_library())
    }

    fn load_distill_ops(self: &Arc<Self>) -> Result<crate::SharedDistillOps<Self>> {
        crate::SharedDistillOps::from_library(shared_cpu_train_library())
    }

    fn load_audio_tower_bwd_ops(self: &Arc<Self>) -> Result<crate::AudioTowerBwdOps<Self>> {
        crate::AudioTowerBwdOps::from_library(shared_cpu_train_library())
    }

    fn load_moe_train_ops(self: &Arc<Self>) -> Result<crate::SharedMoeTrainOps<Self>> {
        crate::SharedMoeTrainOps::from_library(shared_cpu_train_library())
    }

    fn load_gemma4_bwd_ops(self: &Arc<Self>) -> Result<crate::SharedGemma4BwdOps<Self>> {
        crate::SharedGemma4BwdOps::from_library(shared_cpu_train_library())
    }

    fn load_mamba2_bwd_ops(self: &Arc<Self>) -> Result<crate::SharedMamba2BwdOps<Self>> {
        crate::SharedMamba2BwdOps::from_library(shared_cpu_train_library())
    }

    fn load_gdn_bwd_ops(self: &Arc<Self>) -> Result<crate::SharedGdnBwdOps<Self>> {
        crate::SharedGdnBwdOps::from_library(shared_cpu_train_library())
    }

    fn load_fp8_train_ops(self: &Arc<Self>) -> Result<crate::SharedFp8TrainOps<Self>> {
        crate::SharedFp8TrainOps::from_library(shared_cpu_train_library())
    }

    fn load_seq_loss_ops(self: &Arc<Self>) -> Result<crate::SharedSeqLossOps<Self>> {
        crate::SharedSeqLossOps::from_library(shared_cpu_train_library())
    }

    fn load_seq_block_ops(self: &Arc<Self>) -> Result<crate::SharedSeqBlockOps<Self>> {
        crate::SharedSeqBlockOps::from_library(shared_cpu_train_library())
    }
}

#[inline(always)]
pub(super) fn bf16_f32(v: bf16) -> f32 {
    f32::from_bits(u32::from(v.to_bits()) << 16)
}

#[inline(always)]
pub(super) fn apply_softcap(x: f32, softcap: f32) -> f32 {
    if softcap > 0.0 {
        softcap * (x / softcap).tanh()
    } else {
        x
    }
}

#[inline(always)]
pub(super) fn softcap_deriv(x: f32, softcap: f32) -> f32 {
    if softcap > 0.0 {
        let t = (x / softcap).tanh();
        1.0 - t * t
    } else {
        1.0
    }
}

#[inline(always)]
pub(super) fn gelu_tanh_val_and_grad(g: f32) -> (f32, f32) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const K: f32 = 0.044_715;
    let g2 = g * g;
    let inner_raw = K.mul_add(g2 * g, g) * SQRT_2_OVER_PI;
    let inner = inner_raw.clamp(-15.0, 15.0);
    let t = inner.tanh();
    let val = 0.5 * g * (1.0 + t);
    let sech2 = if inner_raw > -15.0 && inner_raw < 15.0 {
        1.0 - t * t
    } else {
        0.0
    };
    let d_inner = SQRT_2_OVER_PI * (3.0 * K).mul_add(g2, 1.0);
    let grad = 0.5 * (1.0 + t) + 0.5 * g * sech2 * d_inner;
    (val, grad)
}

#[inline(always)]
pub(super) fn silu_val_and_grad(g: f32) -> (f32, f32) {
    let sig = if g >= -80.0 {
        1.0 / (1.0 + (-g).exp())
    } else {
        0.0
    };
    (g * sig, sig * (1.0 + g * (1.0 - sig)))
}

/// Builds the complete `tensa-ops` CPU kernel registry backing [`SharedTrainOps<CpuContext>`].
#[must_use]
pub fn build_cpu_train_library() -> CpuLibrary {
    let mut b = CpuLibrary::builder("tensa_ops_cpu");

    gemm_norm::register_gemm_norm_kernels(&mut b);
    attention::register_attention_kernels(&mut b);
    loss_optim::register_loss_optim_kernels(&mut b);

    crate::cpu_qat::register_qat_kernels(&mut b);
    crate::cpu_seq_loss::register_seq_loss_kernels(&mut b);
    crate::cpu_seq_block::register_seq_block_kernels(&mut b);
    crate::cpu_optim_fused::register_optim_fused_kernels(&mut b);
    crate::cpu_distill::register_distill_kernels(&mut b);
    crate::cpu_moe_train::register_moe_train_kernels(&mut b);
    crate::cpu_gemma4_bwd::register_gemma4_bwd_kernels(&mut b);
    crate::cpu_mamba2_bwd::register_mamba2_bwd_kernels(&mut b);
    crate::cpu_gdn_bwd::register_gdn_bwd_kernels(&mut b);
    crate::cpu_fp8_train::register_cpu_fp8_train_kernels(&mut b);
    crate::cpu_paged_infer::register_cpu_paged_infer_kernels(&mut b);
    crate::cpu_gguf::register_cpu_gguf_kernels(&mut b);
    crate::cpu_sparse_attn::register_cpu_sparse_attn_kernels(&mut b);
    crate::cpu_diffusion::register_cpu_diffusion_kernels(&mut b);
    b.register("mrope_bf16", |args| {
        const K: &str = "cpu::mrope_bf16";
        let p = args.bytes_as::<crate::mrope::MRoPeParams>(3)?;
        let th = (p.num_tokens as usize)
            .checked_mul(p.num_heads as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens * num_heads overflow".to_owned(),
            })?;
        let total =
            th.checked_mul(p.head_dim as usize)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "tensor element count overflow".to_owned(),
                })?;
        let pos_len =
            (p.num_tokens as usize)
                .checked_mul(3)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "pos_ids length overflow".to_owned(),
                })?;
        let x: Vec<bf16> = args.buffer_slice::<bf16>(0, total)?.to_vec();
        let pos_ids: Vec<i32> = args.buffer_slice::<i32>(1, pos_len)?.to_vec();
        let y = args.buffer_mut_slice::<bf16>(2, total)?;
        crate::mrope::mrope_bf16_cpu(&x, &pos_ids, y, &p)
    });

    b.build()
}
