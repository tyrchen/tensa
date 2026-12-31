//! CPU kernel registrations for [`crate::SharedDiffusionOps`] (`clade:RFC-176`, `clade:DES-603`).
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::BackendError;
use tensa_cpu::CpuLibraryBuilder;

use crate::diffusion_ops::{
    AdaLnModulateParams, GatedResidualAddParams, RopeNdParams, TimestepSinusoidalParams,
    adaln_modulate_bf16_cpu, gated_residual_add_bf16_cpu, rope_nd_bf16_cpu,
    timestep_sinusoidal_embed_f32_cpu,
};

fn checked_mul(kernel: &'static str, a: usize, b: usize) -> tensa_core::Result<usize> {
    a.checked_mul(b).ok_or_else(|| BackendError::InvalidArgs {
        kernel,
        reason: "buffer element count overflow".to_owned(),
    })
}

pub(crate) fn register_cpu_diffusion_kernels(b: &mut CpuLibraryBuilder) {
    b.register("adaln_modulate_bf16", |args| {
        const K: &str = "cpu::adaln_modulate_bf16";
        let p = args.bytes_as::<AdaLnModulateParams>(4)?;
        let total = checked_mul(K, p.num_tokens as usize, p.hidden_dim as usize)?;
        let cond_len = if p.broadcast_cond != 0 {
            p.hidden_dim as usize
        } else {
            total
        };
        let x: Vec<bf16> = args.buffer_slice::<bf16>(0, total)?.to_vec();
        let shift: Vec<bf16> = args.buffer_slice::<bf16>(1, cond_len)?.to_vec();
        let scale: Vec<bf16> = args.buffer_slice::<bf16>(2, cond_len)?.to_vec();
        let y = args.buffer_mut_slice::<bf16>(3, total)?;
        adaln_modulate_bf16_cpu(&x, &shift, &scale, y, &p)
    });

    b.register("gated_residual_add_bf16", |args| {
        const K: &str = "cpu::gated_residual_add_bf16";
        let p = args.bytes_as::<GatedResidualAddParams>(4)?;
        let total = checked_mul(K, p.num_tokens as usize, p.hidden_dim as usize)?;
        let gate_len = if p.broadcast_gate != 0 {
            p.hidden_dim as usize
        } else {
            total
        };
        let residual: Vec<bf16> = args.buffer_slice::<bf16>(0, total)?.to_vec();
        let x: Vec<bf16> = args.buffer_slice::<bf16>(1, total)?.to_vec();
        let gate: Vec<bf16> = args.buffer_slice::<bf16>(2, gate_len)?.to_vec();
        let out = args.buffer_mut_slice::<bf16>(3, total)?;
        gated_residual_add_bf16_cpu(&residual, &x, &gate, out, &p)
    });

    b.register("rope_nd_bf16", |args| {
        const K: &str = "cpu::rope_nd_bf16";
        let p = args.bytes_as::<RopeNdParams>(3)?;
        let th = checked_mul(K, p.num_tokens as usize, p.num_heads as usize)?;
        let total = checked_mul(K, th, p.head_dim as usize)?;
        let pos_len = checked_mul(K, p.num_tokens as usize, 3)?;
        let x: Vec<bf16> = args.buffer_slice::<bf16>(0, total)?.to_vec();
        let pos_ids: Vec<i32> = args.buffer_slice::<i32>(1, pos_len)?.to_vec();
        let y = args.buffer_mut_slice::<bf16>(2, total)?;
        rope_nd_bf16_cpu(&x, &pos_ids, y, &p)
    });

    b.register("timestep_sinusoidal_embed_f32", |args| {
        const K: &str = "cpu::timestep_sinusoidal_embed_f32";
        let p = args.bytes_as::<TimestepSinusoidalParams>(2)?;
        let b_sz = p.batch_size as usize;
        let total = checked_mul(K, b_sz, p.dim as usize)?;
        let timesteps: Vec<f32> = args.buffer_slice::<f32>(0, b_sz)?.to_vec();
        let out = args.buffer_mut_slice::<f32>(1, total)?;
        timestep_sinusoidal_embed_f32_cpu(&timesteps, out, &p)
    });
}
