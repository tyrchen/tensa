//! Exhaustive exact parity tests for block-parallel `prim_topk_row_f32` (3-pass MSB radix select,
//! chunk-ordered tie gather, and 256-element bitonic sort) and `I32 -> F32` cast across CPU and
//! Metal GPU.
#![forbid(unsafe_code)]

use std::sync::Arc;

use anyhow::Result;
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, PrimBackend, Tensor};

fn cpu_ref_topk(
    rows: &[f32],
    outer: usize,
    len: usize,
    k: usize,
    largest: bool,
) -> (Vec<f32>, Vec<i32>) {
    let mut out_v = Vec::with_capacity(outer * k);
    let mut out_i = Vec::with_capacity(outer * k);
    let mut lane = Vec::with_capacity(len);
    for o in 0..outer {
        lane.clear();
        let base = o * len;
        for r in 0..len {
            lane.push((rows[base + r], r));
        }
        if largest {
            lane.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        } else {
            lane.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }
        for &(v, idx) in lane.iter().take(k) {
            out_v.push(v);
            out_i.push(idx as i32);
        }
    }
    (out_v, out_i)
}

fn assert_topk_exact<B: PrimBackend>(
    dev: &Device<B>,
    data: &[f32],
    outer: usize,
    len: usize,
    k: usize,
    largest: bool,
    label: &str,
) -> Result<()> {
    let t = Tensor::from_slice_f32(dev, data, [outer, len])?;
    let (vals, idxs) = t.topk(k, -1, largest)?;
    let got_v = vals.to_vec_f32()?;
    let got_i = idxs.to_vec_i32()?;
    let (exp_v, exp_i) = cpu_ref_topk(data, outer, len, k, largest);
    assert_eq!(
        got_i, exp_i,
        "[{label}] index mismatch (largest={largest}, k={k}, len={len})"
    );
    for (pos, (&gv, &ev)) in got_v.iter().zip(&exp_v).enumerate() {
        assert_eq!(
            gv.to_bits(),
            ev.to_bits(),
            "[{label}] bitwise float mismatch at {pos}: got={gv} (0x{:08x}) vs exp={ev} (0x{:08x})",
            gv.to_bits(),
            ev.to_bits()
        );
    }
    Ok(())
}

fn run_topk_suite<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    // 1. Random deterministic floats across multiple k values including k=1, 7, 64, 128, 256.
    let (outer, len) = (6_usize, 1024_usize);
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((state >> 32) as u32) as f32 / (u32::MAX as f32);
        (u - 0.5) * 20.0
    };
    let rand_data: Vec<f32> = (0..outer * len).map(|_| next_f32()).collect();
    for k in [1_usize, 7, 64, 128, 256] {
        for largest in [true, false] {
            assert_topk_exact(dev, &rand_data, outer, len, k, largest, "random_1024")?;
        }
    }

    // 2. Full sort boundary: len = 256, k = 256.
    let full256: Vec<f32> = (0..512).map(|_| next_f32()).collect();
    for largest in [true, false] {
        assert_topk_exact(dev, &full256, 2, 256, 256, largest, "full_256")?;
    }

    // 3. All-zeros and all-equal negative rows (massive threshold tie bucket).
    let zeros = vec![0.0_f32; 2 * 512];
    let neg_const = vec![-3.5_f32; 2 * 512];
    for largest in [true, false] {
        assert_topk_exact(dev, &zeros, 2, 512, 64, largest, "all_zeros")?;
        assert_topk_exact(dev, &neg_const, 2, 512, 64, largest, "all_neg_const")?;
    }

    // 4. Signed zeros (-0.0 vs +0.0) + IEEE-754 extremes (-inf, +inf, -NaN, +NaN, subnormals).
    let mut special = vec![-0.0_f32; 512];
    for i in (0..512).step_by(7) {
        special[i] = 0.0_f32;
    }
    special[5] = f32::INFINITY;
    special[19] = f32::NEG_INFINITY;
    special[255] = f32::from_bits(0x7FC0_0001); // +qNaN
    special[256] = f32::from_bits(0xFFC0_0002); // -qNaN
    special[300] = f32::MIN_POSITIVE * 0.25; // subnormal +
    special[301] = -f32::MIN_POSITIVE * 0.25; // subnormal -
    special[400] = f32::MAX;
    special[401] = f32::MIN;
    for largest in [true, false] {
        assert_topk_exact(dev, &special, 1, 512, 64, largest, "ieee_special")?;
    }

    // 5. Scattered ties crossing multiple 256-element chunks (testing Pass 4 chunk-ordered gather).
    let mut scattered = vec![-10.0_f32; 1536];
    // 5 strictly better elements (for largest=true) scattered across chunks:
    for &idx in &[10_usize, 300, 700, 1100, 1500] {
        scattered[idx] = 5.0 + (idx as f32) * 1e-4;
    }
    // 20 tied elements at threshold 2.0 across all 6 chunks (only first 11 should win for k=16):
    for &idx in &[
        17_usize, 128, 255, 256, 257, 400, 511, 512, 600, 767, 768, 900, 1024, 1150, 1280, 1400,
        1535,
    ] {
        scattered[idx] = 2.0;
    }
    assert_topk_exact(dev, &scattered, 1, 1536, 16, true, "scattered_ties_max")?;
    // Mirror for largest=false:
    let neg_scattered: Vec<f32> = scattered.iter().map(|&v| -v).collect();
    assert_topk_exact(
        dev,
        &neg_scattered,
        1,
        1536,
        16,
        false,
        "scattered_ties_min",
    )?;

    // 6. Real ASR vocabulary shape: [4, 151_936], k = 64.
    let vocab = 151_936_usize;
    let rows = 4_usize;
    let mut logits = Vec::with_capacity(rows * vocab);
    for r in 0..rows {
        for v in 0..vocab {
            let x = ((r * 131 + v) as f32 * 0.0173).sin() * 6.0;
            logits.push(x);
        }
        // Inject sharp peaks and exact ties across the vocabulary.
        logits[r * vocab + 42] = 18.25;
        logits[r * vocab + 50_000] = 18.25;
        logits[r * vocab + 151_935] = 19.5;
    }
    for largest in [true, false] {
        assert_topk_exact(dev, &logits, rows, vocab, 64, largest, "asr_vocab_151936")?;
    }

    // 7. Verify I32 -> F32 cast parity.
    let ids = [-1_i32, 0, 1, 42, 151_935, 151_936, i32::MAX];
    let t_i32 = Tensor::from_slice_i32(dev, &ids, [ids.len()])?;
    let got_f32 = t_i32.to_dtype(DType::F32)?.to_vec_f32()?;
    for (&g, &orig) in got_f32.iter().zip(&ids) {
        assert_eq!(g, orig as f32);
    }

    Ok(())
}

#[test]
fn test_should_match_topk_and_i32_cast_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    run_topk_suite(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_topk_and_i32_cast_on_metal_block_parallel_radix() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    run_topk_suite(&dev)
}
