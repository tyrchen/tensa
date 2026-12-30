//! CPU vs Metal parity, edge-case, long-sequence checkpointing, and zero-D2H-sync conformance
//! tests for [`SharedSeqLossOps`] (CTC + unpruned/pruned RNN-T & TDT).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SyncAuditGuard, SyncAuditMode};
use tensa_cpu::CpuContext;
#[cfg(target_os = "macos")]
use tensa_ops::TdtLossParams;
use tensa_ops::{CtcLossParams, SharedSeqLossOps, TrainBackend};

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

fn read_f32_buf<B: Backend>(backend: &B, buf: &B::Buffer, len: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; len * 4];
    backend.read_device_bytes_at(buf, 0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect())
}

fn run_ctc<B: Backend + TrainBackend>(
    backend: &Arc<B>,
    ops: &SharedSeqLossOps<B>,
    logits: &[f32],
    targets: &[u32],
    in_lens: &[u32],
    tgt_lens: &[u32],
    params: CtcLossParams,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let b = params.batch as usize;
    let logits_buf = backend.device_buffer_from_slice(logits)?;
    let targets_buf = if targets.is_empty() {
        backend.alloc_filled_u32_buffer(1, 0, Placement::Device)?
    } else {
        backend.device_buffer_from_slice(targets)?
    };
    let in_buf = backend.device_buffer_from_slice(in_lens)?;
    let tgt_buf = backend.device_buffer_from_slice(tgt_lens)?;
    let losses_buf = backend.alloc_buffer(b * 4, Placement::Device)?;
    let grad_buf = backend.alloc_buffer(logits.len() * 4, Placement::Device)?;

    {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let mut batch = backend.begin_batch()?;
        ops.ctc_loss_fwd_bwd_f32(
            &mut batch,
            logits_buf.view(),
            targets_buf.view(),
            in_buf.view(),
            tgt_buf.view(),
            losses_buf.view(),
            grad_buf.view(),
            params,
        )?;
        batch.commit_and_wait()?;
        audit.assert_zero_syncs()?;
    }

    let losses = read_f32_buf(backend.as_ref(), &losses_buf, b)?;
    let grads = read_f32_buf(backend.as_ref(), &grad_buf, logits.len())?;
    Ok((losses, grads))
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn run_tdt<B: Backend + TrainBackend>(
    backend: &Arc<B>,
    ops: &SharedSeqLossOps<B>,
    tok_logits: &[f32],
    dur_logits: &[f32],
    targets: &[u32],
    in_lens: &[u32],
    tgt_lens: &[u32],
    offsets: &[u32],
    params: TdtLossParams,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let b = params.batch as usize;
    let tok_buf = backend.device_buffer_from_slice(tok_logits)?;
    let dur_buf = if dur_logits.is_empty() {
        backend.alloc_zeroed_buffer(16, Placement::Device)?
    } else {
        backend.device_buffer_from_slice(dur_logits)?
    };
    let targets_buf = if targets.is_empty() {
        backend.alloc_filled_u32_buffer(1, 0, Placement::Device)?
    } else {
        backend.device_buffer_from_slice(targets)?
    };
    let in_buf = backend.device_buffer_from_slice(in_lens)?;
    let tgt_buf = backend.device_buffer_from_slice(tgt_lens)?;
    let off_buf = backend.device_buffer_from_slice(offsets)?;
    let losses_buf = backend.alloc_buffer(b * 4, Placement::Device)?;
    let gtok_buf = backend.alloc_buffer(tok_logits.len() * 4, Placement::Device)?;
    let gdur_buf = backend.alloc_buffer((dur_logits.len() * 4).max(16), Placement::Device)?;

    {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let mut batch = backend.begin_batch()?;
        ops.tdt_loss_fwd_bwd_f32(
            &mut batch,
            tok_buf.view(),
            dur_buf.view(),
            targets_buf.view(),
            in_buf.view(),
            tgt_buf.view(),
            off_buf.view(),
            losses_buf.view(),
            gtok_buf.view(),
            gdur_buf.view(),
            params,
        )?;
        batch.commit_and_wait()?;
        audit.assert_zero_syncs()?;
    }

    let losses = read_f32_buf(backend.as_ref(), &losses_buf, b)?;
    let gtok = read_f32_buf(backend.as_ref(), &gtok_buf, tok_logits.len())?;
    let gdur = if dur_logits.is_empty() {
        Vec::new()
    } else {
        read_f32_buf(backend.as_ref(), &gdur_buf, dur_logits.len())?
    };
    Ok((losses, gtok, gdur))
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
fn test_should_validate_seq_loss_params_and_handle_cpu_long_ctc() -> Result<()> {
    let cpu = Arc::new(CpuContext::new());
    let ops = cpu.load_seq_loss_ops()?;

    // Exercise longer CTC sequence (T=180, U=64 -> S=129, triggers 2-level checkpointing on GPU).
    let b = 2;
    let max_t = 180;
    let max_u = 64;
    let vocab = 32;
    let logits = lcg_vec(0x7001_0001, b * max_t * vocab, 0.5);
    let targets: Vec<u32> = (0..b * max_u)
        .map(|i| 1 + ((i * 7) % (vocab - 1)) as u32)
        .collect();
    let in_lens = [180u32, 150u32];
    let tgt_lens = [64u32, 50u32];
    let params = CtcLossParams {
        batch: b as u32,
        max_t: max_t as u32,
        max_u: max_u as u32,
        vocab: vocab as u32,
        blank: 0,
        zero_infinity: 1,
        _pad0: 0,
        _pad1: 0,
    };
    let (losses, grads) = run_ctc(&cpu, &ops, &logits, &targets, &in_lens, &tgt_lens, params)?;
    assert!(losses.iter().all(|l| l.is_finite() && *l > 0.0));
    assert!(grads.iter().all(|g| g.is_finite()));
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_cpu_and_metal_parity_for_ctc_and_tdt() -> Result<()> {
    let cpu = Arc::new(CpuContext::new());
    let metal = Arc::new(tensa_metal::MetalContext::new()?);
    let cpu_ops = cpu.load_seq_loss_ops()?;
    let mtl_ops = metal.load_seq_loss_ops()?;

    // 1. CTC parity: long sequence (T=180, U=64 -> triggers 2-level checkpointing in Metal SMEM)
    //    plus repeated characters, variable lengths, and zero_infinity item.
    {
        let b = 3;
        let max_t = 180;
        let max_u = 64;
        let vocab = 24;
        let logits = lcg_vec(0xC001_BEEF, b * max_t * vocab, 0.4);
        let mut targets: Vec<u32> = (0..b * max_u)
            .map(|i| 1 + ((i / 2) % (vocab - 1)) as u32) // consecutive repeats!
            .collect();
        targets[0] = 3;
        targets[1] = 3;
        let in_lens = [180u32, 120u32, 20u32];
        let tgt_lens = [64u32, 40u32, 50u32]; // b=2 unreachable -> zero_infinity
        let params = CtcLossParams {
            batch: b as u32,
            max_t: max_t as u32,
            max_u: max_u as u32,
            vocab: vocab as u32,
            blank: 0,
            zero_infinity: 1,
            _pad0: 0,
            _pad1: 0,
        };
        let (cl, cg) = run_ctc(
            &cpu, &cpu_ops, &logits, &targets, &in_lens, &tgt_lens, params,
        )?;
        let (ml, mg) = run_ctc(
            &metal, &mtl_ops, &logits, &targets, &in_lens, &tgt_lens, params,
        )?;
        assert!(
            max_abs_diff(&cl, &ml) < 1e-4,
            "CTC loss parity mismatch: cpu={cl:?}, mtl={ml:?}"
        );
        assert!(
            max_abs_diff(&cg, &mg) < 1e-4,
            "CTC grad parity mismatch: max_err={}",
            max_abs_diff(&cg, &mg)
        );
        assert_eq!(cl[2], 0.0);
        assert_eq!(ml[2], 0.0);
    }

    // 2. Standard RNN-T parity across vocab sizes V in {2, 3, 16} (exercises all 3 slot layouts).
    for &vocab in &[2usize, 3usize, 16usize] {
        let b = 2;
        let max_t = 12;
        let max_u = 6;
        let s_range = max_u + 1;
        let tok = lcg_vec(0xA000 + vocab as u64, b * max_t * s_range * vocab, 0.5);
        let targets: Vec<u32> = (0..b * max_u)
            .map(|i| 1 + (i % (vocab - 1)) as u32)
            .collect();
        let in_lens = [12u32, 9u32];
        let tgt_lens = [6u32, 4u32];
        let offsets = vec![0u32; b * max_t];
        let params = TdtLossParams {
            batch: b as u32,
            max_t: max_t as u32,
            max_u: max_u as u32,
            s_range: s_range as u32,
            vocab: vocab as u32,
            num_durations: 0,
            blank: 0,
            _pad0: 0,
            fastemit_lambda: 0.03,
            sigma: 0.02,
            durations: [0; 8],
        };
        let (cl, cgt, _) = run_tdt(
            &cpu,
            &cpu_ops,
            &tok,
            &[],
            &targets,
            &in_lens,
            &tgt_lens,
            &offsets,
            params,
        )?;
        let (ml, mgt, _) = run_tdt(
            &metal,
            &mtl_ops,
            &tok,
            &[],
            &targets,
            &in_lens,
            &tgt_lens,
            &offsets,
            params,
        )?;
        assert!(
            max_abs_diff(&cl, &ml) < 1e-4,
            "RNN-T (V={vocab}) loss parity mismatch: cpu={cl:?}, mtl={ml:?}"
        );
        assert!(
            max_abs_diff(&cgt, &mgt) < 1e-4,
            "RNN-T (V={vocab}) grad parity mismatch: max_err={}",
            max_abs_diff(&cgt, &mgt)
        );
    }

    // 3. Full TDT parity (durations = [0, 1, 2, 3, 4], sigma > 0, fastemit_lambda > 0).
    {
        let b = 2;
        let max_t = 16;
        let max_u = 8;
        let s_range = max_u + 1;
        let vocab = 12;
        let nd = 5;
        let tok = lcg_vec(0xB001, b * max_t * s_range * vocab, 0.5);
        let dur = lcg_vec(0xB002, b * max_t * s_range * nd, 0.5);
        let targets: Vec<u32> = (0..b * max_u)
            .map(|i| 1 + ((i * 3) % (vocab - 1)) as u32)
            .collect();
        let in_lens = [16u32, 13u32];
        let tgt_lens = [8u32, 5u32];
        let offsets = vec![0u32; b * max_t];
        let params = TdtLossParams {
            batch: b as u32,
            max_t: max_t as u32,
            max_u: max_u as u32,
            s_range: s_range as u32,
            vocab: vocab as u32,
            num_durations: nd as u32,
            blank: 0,
            _pad0: 0,
            fastemit_lambda: 0.05,
            sigma: 0.04,
            durations: [0, 1, 2, 3, 4, 0, 0, 0],
        };
        let (cl, cgt, cgd) = run_tdt(
            &cpu, &cpu_ops, &tok, &dur, &targets, &in_lens, &tgt_lens, &offsets, params,
        )?;
        let (ml, mgt, mgd) = run_tdt(
            &metal, &mtl_ops, &tok, &dur, &targets, &in_lens, &tgt_lens, &offsets, params,
        )?;
        assert!(max_abs_diff(&cl, &ml) < 1e-4, "Full TDT loss mismatch");
        assert!(
            max_abs_diff(&cgt, &mgt) < 1e-4,
            "Full TDT tok grad mismatch"
        );
        assert!(
            max_abs_diff(&cgd, &mgd) < 1e-4,
            "Full TDT dur grad mismatch"
        );
    }

    // 4. Pruned TDT parity (`s_range = 4 < max_u + 1 = 11`, non-zero per-frame offsets).
    {
        let b = 2;
        let max_t = 14;
        let max_u = 10;
        let s_range = 4;
        let vocab = 16;
        let nd = 5;
        let tok = lcg_vec(0xD001, b * max_t * s_range * vocab, 0.5);
        let dur = lcg_vec(0xD002, b * max_t * s_range * nd, 0.5);
        let targets: Vec<u32> = (0..b * max_u)
            .map(|i| 1 + ((i * 5) % (vocab - 1)) as u32)
            .collect();
        let in_lens = [14u32, 11u32];
        let tgt_lens = [10u32, 7u32];
        let mut offsets = vec![0u32; b * max_t];
        for t in 0..max_t {
            offsets[t] = ((t * 8) / max_t).min(max_u + 1 - s_range) as u32;
            offsets[max_t + t] = ((t * 5) / max_t).min(7 + 1 - s_range) as u32;
        }
        let params = TdtLossParams {
            batch: b as u32,
            max_t: max_t as u32,
            max_u: max_u as u32,
            s_range: s_range as u32,
            vocab: vocab as u32,
            num_durations: nd as u32,
            blank: 0,
            _pad0: 0,
            fastemit_lambda: 0.04,
            sigma: 0.03,
            durations: [0, 1, 2, 3, 4, 0, 0, 0],
        };
        let (cl, cgt, cgd) = run_tdt(
            &cpu, &cpu_ops, &tok, &dur, &targets, &in_lens, &tgt_lens, &offsets, params,
        )?;
        let (ml, mgt, mgd) = run_tdt(
            &metal, &mtl_ops, &tok, &dur, &targets, &in_lens, &tgt_lens, &offsets, params,
        )?;
        assert!(max_abs_diff(&cl, &ml) < 1e-4, "Pruned TDT loss mismatch");
        assert!(
            max_abs_diff(&cgt, &mgt) < 1e-4,
            "Pruned TDT tok grad mismatch"
        );
        assert!(
            max_abs_diff(&cgd, &mgd) < 1e-4,
            "Pruned TDT dur grad mismatch"
        );
    }

    Ok(())
}
