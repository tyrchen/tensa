//! Cross-backend parity & circuit-breaker tests for [`SharedFp8TrainOps`] (`clade:PLAN-125`
//! PR-6.2): bit-exact E4M3/E5M2 quantization, 32×33 tiled fused transpose, atomicMax amax,
//! dequantization, and zero-D2H device-side delayed scaling + `max_nan_strikes` fallback.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{
    Backend, CommandList, DeviceBuffer, Placement, SyncAuditGuard, SyncAuditMode, f8e4m3_to_f32,
    f8e5m2_to_f32, f32_to_f8e4m3, f32_to_f8e5m2_sat,
};
use tensa_ops::{Fp8DelayedUpdateParams, Fp8Format, TrainBackend};

fn deterministic_data(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i as f32) * 0.37).sin() * 11.5 + ((i as f32) * 0.13).cos() * 3.25;
            if i % 97 == 0 { 0.0 } else { x }
        })
        .collect()
}

fn run_fp8_parity<B: Backend + TrainBackend>(backend: &Arc<B>) {
    let ops = backend.load_fp8_train_ops().expect("load_fp8_train_ops");

    // 1. F32 & BF16 quant_amax bit-exact parity for both E4M3 and E5M2.
    let n = 4099usize; // intentionally non-multiple of 256
    let data = deterministic_data(n);
    let data_bf16: Vec<u16> = data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let scale_val = 2.5_f32;
    let inv_scale_val = 1.0_f32 / scale_val;
    let expected_amax = data.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);

    let src_f32 = backend.device_buffer_from_slice(&data).unwrap();
    let src_bf16 = backend.device_buffer_from_slice(&data_bf16).unwrap();
    let scale_buf = backend
        .device_buffer_from_slice(&[scale_val, inv_scale_val])
        .unwrap();

    for fmt in [Fp8Format::E4m3, Fp8Format::E5m2] {
        let dst_fp8 = backend.alloc_zeroed_buffer(n, Placement::Device).unwrap();
        let amax_buf = backend.alloc_zeroed_buffer(4, Placement::Device).unwrap();
        let dq_f32 = backend
            .alloc_zeroed_buffer(n * 4, Placement::Device)
            .unwrap();
        let dq_bf16 = backend
            .alloc_zeroed_buffer(n * 2, Placement::Device)
            .unwrap();

        {
            let _audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let mut b = backend.begin_batch().unwrap();
            ops.quant_amax_f32(
                &mut b,
                src_f32.slice(0, n * 4).unwrap(),
                dst_fp8.slice(0, n).unwrap(),
                scale_buf.slice(0, 4).unwrap(),
                amax_buf.slice(0, 4).unwrap(),
                n,
                fmt,
            )
            .unwrap();
            b.barrier().unwrap();
            ops.dequant_to_f32(
                &mut b,
                dst_fp8.slice(0, n).unwrap(),
                dq_f32.slice(0, n * 4).unwrap(),
                scale_buf.slice(4, 4).unwrap(),
                n,
                fmt,
            )
            .unwrap();
            ops.dequant_to_bf16(
                &mut b,
                dst_fp8.slice(0, n).unwrap(),
                dq_bf16.slice(0, n * 2).unwrap(),
                scale_buf.slice(4, 4).unwrap(),
                n,
                fmt,
            )
            .unwrap();
            b.commit_and_wait().unwrap();
        }

        let mut got_fp8 = vec![0_u8; n];
        backend
            .read_device_bytes_at(&dst_fp8, 0, &mut got_fp8)
            .unwrap();
        let mut amax_raw = [0_u8; 4];
        backend
            .read_device_bytes_at(&amax_buf, 0, &mut amax_raw)
            .unwrap();
        let got_amax = f32::from_ne_bytes(amax_raw);
        assert!(
            (got_amax - expected_amax).abs() <= 1e-6,
            "amax mismatch for {fmt:?}: got={got_amax}, expected={expected_amax}"
        );

        let mut dq_bytes = vec![0_u8; n * 4];
        backend
            .read_device_bytes_at(&dq_f32, 0, &mut dq_bytes)
            .unwrap();
        for (i, &x) in data.iter().enumerate() {
            let exp_q = match fmt {
                Fp8Format::E4m3 => f32_to_f8e4m3(x * scale_val),
                Fp8Format::E5m2 => f32_to_f8e5m2_sat(x * scale_val),
            };
            assert_eq!(
                got_fp8[i], exp_q,
                "fp8 byte mismatch at i={i} for {fmt:?}: x={x}"
            );
            let exp_dq = match fmt {
                Fp8Format::E4m3 => f8e4m3_to_f32(exp_q) * inv_scale_val,
                Fp8Format::E5m2 => f8e5m2_to_f32(exp_q) * inv_scale_val,
            };
            let got_dq = f32::from_ne_bytes(dq_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
            assert!(
                (got_dq - exp_dq).abs() <= 1e-5,
                "dequant mismatch at i={i} for {fmt:?}: got={got_dq}, exp={exp_dq}"
            );
        }

        // BF16 quant_amax parity
        let dst_fp8_b = backend.alloc_zeroed_buffer(n, Placement::Device).unwrap();
        let amax_b = backend.alloc_zeroed_buffer(4, Placement::Device).unwrap();
        {
            let mut b = backend.begin_batch().unwrap();
            ops.quant_amax_bf16(
                &mut b,
                src_bf16.slice(0, n * 2).unwrap(),
                dst_fp8_b.slice(0, n).unwrap(),
                scale_buf.slice(0, 4).unwrap(),
                amax_b.slice(0, 4).unwrap(),
                n,
                fmt,
            )
            .unwrap();
            b.commit_and_wait().unwrap();
        }
        let mut got_fp8_b = vec![0_u8; n];
        backend
            .read_device_bytes_at(&dst_fp8_b, 0, &mut got_fp8_b)
            .unwrap();
        for (i, &bits) in data_bf16.iter().enumerate() {
            let x = bf16::from_bits(bits).to_f32();
            let exp_q = match fmt {
                Fp8Format::E4m3 => f32_to_f8e4m3(x * scale_val),
                Fp8Format::E5m2 => f32_to_f8e5m2_sat(x * scale_val),
            };
            assert_eq!(
                got_fp8_b[i], exp_q,
                "bf16 fp8 mismatch at i={i} for {fmt:?}"
            );
        }
    }

    // 2. Fused 32x33 tiled transpose + quant + amax on non-tile-aligned geometry (37 x 53).
    let (rows, cols) = (37usize, 53usize);
    let mat = deterministic_data(rows * cols);
    let mat_bf16: Vec<u16> = mat.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let src_m = backend.device_buffer_from_slice(&mat).unwrap();
    let src_mb = backend.device_buffer_from_slice(&mat_bf16).unwrap();
    let dst_t = backend
        .alloc_zeroed_buffer(rows * cols, Placement::Device)
        .unwrap();
    let dst_tb = backend
        .alloc_zeroed_buffer(rows * cols, Placement::Device)
        .unwrap();
    let amax_t = backend.alloc_zeroed_buffer(4, Placement::Device).unwrap();
    let amax_tb = backend.alloc_zeroed_buffer(4, Placement::Device).unwrap();
    {
        let _audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let mut b = backend.begin_batch().unwrap();
        ops.quant_transpose_amax_f32(
            &mut b,
            src_m.slice(0, rows * cols * 4).unwrap(),
            dst_t.slice(0, rows * cols).unwrap(),
            scale_buf.slice(0, 4).unwrap(),
            amax_t.slice(0, 4).unwrap(),
            rows,
            cols,
            Fp8Format::E4m3,
        )
        .unwrap();
        ops.quant_transpose_amax_bf16(
            &mut b,
            src_mb.slice(0, rows * cols * 2).unwrap(),
            dst_tb.slice(0, rows * cols).unwrap(),
            scale_buf.slice(0, 4).unwrap(),
            amax_tb.slice(0, 4).unwrap(),
            rows,
            cols,
            Fp8Format::E5m2,
        )
        .unwrap();
        b.commit_and_wait().unwrap();
    }
    let mut got_t = vec![0_u8; rows * cols];
    let mut got_tb = vec![0_u8; rows * cols];
    backend.read_device_bytes_at(&dst_t, 0, &mut got_t).unwrap();
    backend
        .read_device_bytes_at(&dst_tb, 0, &mut got_tb)
        .unwrap();
    for r in 0..rows {
        for c in 0..cols {
            let x = mat[r * cols + c];
            assert_eq!(
                got_t[c * rows + r],
                f32_to_f8e4m3(x * scale_val),
                "transpose f32 mismatch at ({r},{c})"
            );
            let xb = bf16::from_bits(mat_bf16[r * cols + c]).to_f32();
            assert_eq!(
                got_tb[c * rows + r],
                f32_to_f8e5m2_sat(xb * scale_val),
                "transpose bf16 mismatch at ({r},{c})"
            );
        }
    }

    // 3. Zero-D2H device-side delayed scaling update + Inf injection + max_nan_strikes fallback.
    let hlen = 4usize;
    let mut amax_cur = backend.alloc_zeroed_buffer(4, Placement::Device).unwrap();
    let hist = backend
        .alloc_zeroed_buffer(hlen * 4, Placement::Device)
        .unwrap();
    let sc = backend
        .device_buffer_from_slice(&[1.0_f32, 1.0_f32])
        .unwrap();
    let state = backend.alloc_zeroed_buffer(16, Placement::Device).unwrap();
    let params = Fp8DelayedUpdateParams {
        fp8_max: 448.0,
        margin: 1,
        history_len: hlen as u32,
        max_nan_strikes: 2,
    };

    // Normal finite step: amax = 8.0 -> scale = 448 / (8 * 2) = 28.0
    backend
        .write_device_slice(&mut amax_cur, &[8.0_f32.to_bits()])
        .unwrap();
    {
        let _audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let mut b = backend.begin_batch().unwrap();
        ops.update_delayed_scale_f32(
            &mut b,
            amax_cur.slice(0, 4).unwrap(),
            hist.slice(0, hlen * 4).unwrap(),
            sc.slice(0, 8).unwrap(),
            state.slice(0, 16).unwrap(),
            params,
        )
        .unwrap();
        b.commit_and_wait().unwrap();
    }
    let mut sc_bytes = [0_u8; 8];
    backend.read_device_bytes_at(&sc, 0, &mut sc_bytes).unwrap();
    let s0 = f32::from_ne_bytes(sc_bytes[0..4].try_into().unwrap());
    let is0 = f32::from_ne_bytes(sc_bytes[4..8].try_into().unwrap());
    assert!((s0 - 28.0).abs() < 1e-4, "expected scale 28.0, got {s0}");
    assert!((is0 - (1.0 / 28.0)).abs() < 1e-5);

    // Inject two Inf strikes -> strike 1 skips step; strike 2 trips fallen_back_bf16 = 1!
    for expected_strike in 1..=2_u32 {
        backend
            .write_device_slice(&mut amax_cur, &[f32::INFINITY.to_bits()])
            .unwrap();
        let mut b = backend.begin_batch().unwrap();
        ops.update_delayed_scale_f32(
            &mut b,
            amax_cur.slice(0, 4).unwrap(),
            hist.slice(0, hlen * 4).unwrap(),
            sc.slice(0, 8).unwrap(),
            state.slice(0, 16).unwrap(),
            params,
        )
        .unwrap();
        b.commit_and_wait().unwrap();
        let mut st_raw = [0_u8; 16];
        backend
            .read_device_bytes_at(&state, 0, &mut st_raw)
            .unwrap();
        let strikes = u32::from_ne_bytes(st_raw[4..8].try_into().unwrap());
        let skipped = u32::from_ne_bytes(st_raw[8..12].try_into().unwrap());
        let fallen = u32::from_ne_bytes(st_raw[12..16].try_into().unwrap());
        assert_eq!(strikes, expected_strike);
        assert_eq!(skipped, 1);
        assert_eq!(fallen, u32::from(expected_strike >= 2));
    }
}

#[cfg(feature = "cpu")]
#[test]
fn test_should_pass_fp8_train_ops_parity_on_cpu() {
    let cpu = Arc::new(tensa_cpu::CpuContext::open().expect("open CPU"));
    run_fp8_parity(&cpu);
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_fp8_train_ops_parity_on_metal() {
    let Ok(metal) = tensa_metal::MetalContext::open() else {
        return;
    };
    run_fp8_parity(&Arc::new(metal));
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_pass_fp8_train_ops_parity_on_cuda() {
    let Ok(cuda) = tensa_cuda::CudaContext::open() else {
        return;
    };
    run_fp8_parity(&Arc::new(cuda));
}
