//! CPU reference implementation of [`crate::fp8_train::SharedFp8TrainOps`] with 1:1 parity
//! against `cuda/fp8_train.cu`, `shaders/fp8_train.metal`, and `tensa_core::fp8`
//! (`clade:PLAN-125` PR-6.2).
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::{f8e4m3_to_f32, f8e5m2_to_f32, f32_to_f8e4m3, f32_to_f8e5m2_sat};
use tensa_cpu::{CpuDispatchArgs, CpuLibraryBuilder};

use crate::fp8_train::{Fp8DelayedUpdateParams, Fp8QuantParams, Fp8TransposeQuantParams};

#[inline]
fn abs_order_bits(v: f32) -> u32 {
    let u = v.to_bits() & 0x7FFF_FFFF;
    if u > 0x7F80_0000 { 0x7FC0_0000 } else { u }
}

#[inline]
fn quant_scalar(v: f32, format: u32) -> u8 {
    if format == 0 {
        f32_to_f8e4m3(v)
    } else {
        f32_to_f8e5m2_sat(v)
    }
}

#[inline]
fn dequant_scalar(bits: u8, format: u32) -> f32 {
    if format == 0 {
        f8e4m3_to_f32(bits)
    } else {
        f8e5m2_to_f32(bits)
    }
}

pub(crate) fn register_cpu_fp8_train_kernels(lib: &mut CpuLibraryBuilder) {
    lib.register("fp8_quant_amax_f32", |args: &CpuDispatchArgs<'_>| {
        let p: Fp8QuantParams = args.bytes_as(4)?;
        let n = p.count as usize;
        let src = args.buffer_slice::<f32>(0, n)?;
        let scale = args.buffer_slice::<f32>(2, 1)?[0];
        let mut max_bits = args.buffer_slice::<u32>(3, 1)?[0];
        let mut out_tmp = vec![0_u8; n];
        for (i, &x) in src.iter().enumerate() {
            let ab = abs_order_bits(x);
            if ab > max_bits {
                max_bits = ab;
            }
            out_tmp[i] = quant_scalar(x * scale, p.format);
        }
        args.buffer_mut_slice::<u8>(1, n)?.copy_from_slice(&out_tmp);
        args.buffer_mut_slice::<u32>(3, 1)?[0] = max_bits;
        Ok(())
    });

    lib.register("fp8_quant_amax_bf16", |args: &CpuDispatchArgs<'_>| {
        let p: Fp8QuantParams = args.bytes_as(4)?;
        let n = p.count as usize;
        let src = args.buffer_slice::<u16>(0, n)?;
        let scale = args.buffer_slice::<f32>(2, 1)?[0];
        let mut max_bits = args.buffer_slice::<u32>(3, 1)?[0];
        let mut out_tmp = vec![0_u8; n];
        for (i, &bits) in src.iter().enumerate() {
            let x = bf16::from_bits(bits).to_f32();
            let ab = abs_order_bits(x);
            if ab > max_bits {
                max_bits = ab;
            }
            out_tmp[i] = quant_scalar(x * scale, p.format);
        }
        args.buffer_mut_slice::<u8>(1, n)?.copy_from_slice(&out_tmp);
        args.buffer_mut_slice::<u32>(3, 1)?[0] = max_bits;
        Ok(())
    });

    lib.register(
        "fp8_quant_transpose_amax_f32",
        |args: &CpuDispatchArgs<'_>| {
            let p: Fp8TransposeQuantParams = args.bytes_as(4)?;
            let rows = p.rows as usize;
            let cols = p.cols as usize;
            let n = rows * cols;
            let src = args.buffer_slice::<f32>(0, n)?;
            let scale = args.buffer_slice::<f32>(2, 1)?[0];
            let mut max_bits = args.buffer_slice::<u32>(3, 1)?[0];
            let mut out_tmp = vec![0_u8; n];
            for r in 0..rows {
                for c in 0..cols {
                    let x = src[r * cols + c];
                    let ab = abs_order_bits(x);
                    if ab > max_bits {
                        max_bits = ab;
                    }
                    out_tmp[c * rows + r] = quant_scalar(x * scale, p.format);
                }
            }
            args.buffer_mut_slice::<u8>(1, n)?.copy_from_slice(&out_tmp);
            args.buffer_mut_slice::<u32>(3, 1)?[0] = max_bits;
            Ok(())
        },
    );

    lib.register(
        "fp8_quant_transpose_amax_bf16",
        |args: &CpuDispatchArgs<'_>| {
            let p: Fp8TransposeQuantParams = args.bytes_as(4)?;
            let rows = p.rows as usize;
            let cols = p.cols as usize;
            let n = rows * cols;
            let src = args.buffer_slice::<u16>(0, n)?;
            let scale = args.buffer_slice::<f32>(2, 1)?[0];
            let mut max_bits = args.buffer_slice::<u32>(3, 1)?[0];
            let mut out_tmp = vec![0_u8; n];
            for r in 0..rows {
                for c in 0..cols {
                    let x = bf16::from_bits(src[r * cols + c]).to_f32();
                    let ab = abs_order_bits(x);
                    if ab > max_bits {
                        max_bits = ab;
                    }
                    out_tmp[c * rows + r] = quant_scalar(x * scale, p.format);
                }
            }
            args.buffer_mut_slice::<u8>(1, n)?.copy_from_slice(&out_tmp);
            args.buffer_mut_slice::<u32>(3, 1)?[0] = max_bits;
            Ok(())
        },
    );

    lib.register("fp8_dequant_to_f32", |args: &CpuDispatchArgs<'_>| {
        let p: Fp8QuantParams = args.bytes_as(3)?;
        let n = p.count as usize;
        let src = args.buffer_slice::<u8>(0, n)?;
        let inv_scale = args.buffer_slice::<f32>(2, 1)?[0];
        let mut out_tmp = vec![0.0_f32; n];
        for (i, &b) in src.iter().enumerate() {
            out_tmp[i] = dequant_scalar(b, p.format) * inv_scale;
        }
        args.buffer_mut_slice::<f32>(1, n)?
            .copy_from_slice(&out_tmp);
        Ok(())
    });

    lib.register("fp8_dequant_to_bf16", |args: &CpuDispatchArgs<'_>| {
        let p: Fp8QuantParams = args.bytes_as(3)?;
        let n = p.count as usize;
        let src = args.buffer_slice::<u8>(0, n)?;
        let inv_scale = args.buffer_slice::<f32>(2, 1)?[0];
        let mut out_tmp = vec![0_u16; n];
        for (i, &b) in src.iter().enumerate() {
            out_tmp[i] = bf16::from_f32(dequant_scalar(b, p.format) * inv_scale).to_bits();
        }
        args.buffer_mut_slice::<u16>(1, n)?
            .copy_from_slice(&out_tmp);
        Ok(())
    });

    lib.register(
        "fp8_update_delayed_scale_f32",
        |args: &CpuDispatchArgs<'_>| {
            let p: Fp8DelayedUpdateParams = args.bytes_as(4)?;
            let hlen = (p.history_len as usize).max(1);
            let cur_bits = args.buffer_slice::<u32>(0, 1)?[0];
            args.buffer_mut_slice::<u32>(0, 1)?[0] = 0;

            let mut state = [0_u32; 4];
            state.copy_from_slice(args.buffer_slice::<u32>(3, 4)?);

            if cur_bits >= 0x7F80_0000 {
                state[1] = state[1].saturating_add(1);
                state[2] = 1;
                if p.max_nan_strikes > 0 && state[1] >= p.max_nan_strikes {
                    state[3] = 1;
                }
                args.buffer_mut_slice::<u32>(3, 4)?.copy_from_slice(&state);
                return Ok(());
            }

            state[1] = 0;
            state[2] = 0;
            let cur_amax = f32::from_bits(cur_bits);
            let mut hist = args.buffer_slice::<f32>(1, hlen)?.to_vec();
            let cursor = (state[0] as usize) % hlen;
            if cur_amax > 0.0 {
                hist[cursor] = cur_amax;
                state[0] = ((cursor + 1) % hlen) as u32;
            }
            let max_hist = hist.iter().copied().fold(0.0_f32, f32::max);
            args.buffer_mut_slice::<f32>(1, hlen)?
                .copy_from_slice(&hist);
            args.buffer_mut_slice::<u32>(3, 4)?.copy_from_slice(&state);

            if max_hist > 0.0 {
                let margin_mult = 2.0_f32.powi(p.margin);
                let raw_scale = p.fp8_max / (max_hist * margin_mult).max(1e-12);
                let clamped = raw_scale.clamp(1e-6, 1e6);
                let sc = args.buffer_mut_slice::<f32>(2, 2)?;
                sc[0] = clamped;
                sc[1] = 1.0 / clamped;
            }
            Ok(())
        },
    );
}
