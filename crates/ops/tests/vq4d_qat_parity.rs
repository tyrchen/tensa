//! CPU vs Metal parity and zero-D2H-sync conformance tests for 4D-VQ / 4D-RVQ STE QAT
//! (`SharedQatOps::vq4d_ste_fwd_f32` and `SharedQatOps::vq4d_ste_bwd_codebook_f32`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SyncAuditGuard, SyncAuditMode};
use tensa_cpu::CpuContext;
use tensa_ops::{SharedQatOps, TrainBackend, Vq4dQatParams};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn lcg_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn read_f32<B: Backend>(backend: &B, buf: &B::Buffer, len: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; len * 4];
    backend.read_device_bytes_at(buf, 0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect())
}

fn read_u32<B: Backend>(backend: &B, buf: &B::Buffer, len: usize) -> Result<Vec<u32>> {
    let mut bytes = vec![0u8; len * 4];
    backend.read_device_bytes_at(buf, 0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_ne_bytes(c))
        .collect())
}

#[allow(clippy::type_complexity)]
fn run_vq4d_fwd_bwd<B: Backend + TrainBackend>(
    backend: &Arc<B>,
    ops: &SharedQatOps<B>,
    w: &[f32],
    c1: &[f32],
    c2: &[f32],
    dy: &[f32],
    params: Vq4dQatParams,
) -> Result<(Vec<f32>, Vec<f32>, Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>)> {
    let rows = params.rows as usize;
    let cols = params.cols as usize;
    let eff_gs = if params.group_size == 0 {
        cols
    } else {
        params.group_size as usize
    };
    let num_groups = rows * (cols / eff_gs);
    let n_vecs = rows * (cols / 4);
    let k1 = params.k1 as usize;
    let k2 = params.k2 as usize;

    let w_buf = backend.device_buffer_from_slice(w)?;
    let c1_buf = backend.device_buffer_from_slice(c1)?;
    let c2_buf = if k2 > 0 {
        backend.device_buffer_from_slice(c2)?
    } else {
        backend.alloc_zeroed_buffer(16, Placement::Device)?
    };
    let dy_buf = backend.device_buffer_from_slice(dy)?;
    let wq_buf = backend.alloc_buffer(w.len() * 4, Placement::Device)?;
    let sc_buf = backend.alloc_buffer(num_groups * 4, Placement::Device)?;
    let idx1_buf = backend.alloc_buffer(n_vecs * 4, Placement::Device)?;
    let idx2_buf =
        backend.alloc_buffer((if k2 > 0 { n_vecs } else { 1 }) * 4, Placement::Device)?;
    let dc1_buf = backend.alloc_buffer(k1 * 16, Placement::Device)?;
    let dc2_buf = backend.alloc_buffer((k2.max(1)) * 16, Placement::Device)?;

    {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let mut batch = backend.begin_batch()?;
        ops.vq4d_ste_fwd_f32(
            &mut batch,
            w_buf.view(),
            c1_buf.view(),
            c2_buf.view(),
            wq_buf.view(),
            sc_buf.view(),
            idx1_buf.view(),
            idx2_buf.view(),
            params,
        )?;
        batch.barrier()?;
        ops.vq4d_ste_bwd_codebook_f32(
            &mut batch,
            dy_buf.view(),
            sc_buf.view(),
            idx1_buf.view(),
            idx2_buf.view(),
            dc1_buf.view(),
            dc2_buf.view(),
            params,
        )?;
        batch.commit_and_wait()?;
        audit.assert_zero_syncs()?;
    }

    let wq = read_f32(backend.as_ref(), &wq_buf, w.len())?;
    let sc = read_f32(backend.as_ref(), &sc_buf, num_groups)?;
    let idx1 = read_u32(backend.as_ref(), &idx1_buf, n_vecs)?;
    let idx2 = if k2 > 0 {
        read_u32(backend.as_ref(), &idx2_buf, n_vecs)?
    } else {
        Vec::new()
    };
    let dc1 = read_f32(backend.as_ref(), &dc1_buf, k1 * 4)?;
    let dc2 = if k2 > 0 {
        read_f32(backend.as_ref(), &dc2_buf, k2 * 4)?
    } else {
        Vec::new()
    };
    Ok((wq, sc, idx1, idx2, dc1, dc2))
}

#[cfg(target_os = "macos")]
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn test_should_run_vq4d_and_rvq4d_on_cpu_with_zero_centroid() -> Result<()> {
    let cpu = Arc::new(CpuContext::new());
    let ops = cpu.load_qat_ops()?;
    let rows = 16;
    let cols = 128;
    let k1 = 64;
    let k2 = 32;
    let w = lcg_vec(0xF001, rows * cols, 1.2);
    let c1 = lcg_vec(0xF002, k1 * 4, 0.8);
    let c2 = lcg_vec(0xF003, k2 * 4, 0.3);
    let dy = lcg_vec(0xF004, rows * cols, 0.5);
    let params = Vq4dQatParams {
        rows: rows as u32,
        cols: cols as u32,
        group_size: 32,
        k1: k1 as u32,
        k2: k2 as u32,
        zero_centroid: 1,
        _pad0: 0,
        _pad1: 0,
    };
    let (wq, sc, idx1, idx2, dc1, dc2) = run_vq4d_fwd_bwd(&cpu, &ops, &w, &c1, &c2, &dy, params)?;
    assert!(wq.iter().all(|v| v.is_finite()));
    assert!(sc.iter().all(|v| *v >= 1e-7));
    assert!(idx1.iter().all(|&i| (i as usize) < k1));
    assert!(idx2.iter().all(|&i| (i as usize) < k2));
    assert_eq!(&dc1[..4], &[0.0, 0.0, 0.0, 0.0]);
    assert_eq!(&dc2[..4], &[0.0, 0.0, 0.0, 0.0]);
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_cpu_and_metal_parity_for_vq4d_and_rvq4d() -> Result<()> {
    let cpu = Arc::new(CpuContext::new());
    let metal = Arc::new(tensa_metal::MetalContext::new()?);
    let cpu_ops = cpu.load_qat_ops()?;
    let mtl_ops = metal.load_qat_ops()?;

    let rows = 12;
    let cols = 128;
    let w = lcg_vec(0xE001, rows * cols, 1.5);
    let dy = lcg_vec(0xE002, rows * cols, 0.7);

    for &(k1, k2) in &[(64usize, 0usize), (128usize, 64usize)] {
        let c1 = lcg_vec(0xE100 + k1 as u64, k1 * 4, 0.9);
        let c2 = if k2 > 0 {
            lcg_vec(0xE200 + k2 as u64, k2 * 4, 0.3)
        } else {
            Vec::new()
        };
        for &group_size in &[0u32, 32u32] {
            for &zero_centroid in &[0u32, 1u32] {
                let params = Vq4dQatParams {
                    rows: rows as u32,
                    cols: cols as u32,
                    group_size,
                    k1: k1 as u32,
                    k2: k2 as u32,
                    zero_centroid,
                    _pad0: 0,
                    _pad1: 0,
                };
                let (cwq, csc, ci1, ci2, cdc1, cdc2) =
                    run_vq4d_fwd_bwd(&cpu, &cpu_ops, &w, &c1, &c2, &dy, params)?;
                let (mwq, msc, mi1, mi2, mdc1, mdc2) =
                    run_vq4d_fwd_bwd(&metal, &mtl_ops, &w, &c1, &c2, &dy, params)?;

                assert_eq!(ci1, mi1, "idx1 mismatch k1={k1} k2={k2} gs={group_size}");
                assert_eq!(ci2, mi2, "idx2 mismatch k1={k1} k2={k2} gs={group_size}");
                assert!(max_abs_diff(&csc, &msc) < 1e-6, "scales mismatch");
                assert!(max_abs_diff(&cwq, &mwq) < 1e-5, "w_q mismatch");
                assert!(max_abs_diff(&cdc1, &mdc1) < 1e-4, "dc1 mismatch");
                assert!(max_abs_diff(&cdc2, &mdc2) < 1e-4, "dc2 mismatch");
            }
        }
    }
    Ok(())
}
