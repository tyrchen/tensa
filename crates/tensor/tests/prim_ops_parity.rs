//! Full parity & conformance test suite for `tensa-tensor` across CPU and Apple Metal
//! (`clade:DES-497`, M1-PR1).
#![forbid(unsafe_code)]

use std::sync::Arc;

use anyhow::Result;
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, PrimBackend, Tensor};

fn run_full_suite<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    // 1. Creation & views
    let a = Tensor::arange(dev, 0.0, 24.0, 1.0)?.reshape([2, 3, 4])?;
    let a_t = a.transpose(1, 2)?;
    assert!(!a_t.is_contiguous());
    assert_eq!(a_t.dims(), &[2, 4, 3]);
    let a_tc = a_t.contiguous()?;
    let a_tc_v = a_tc.to_vec_f32()?;
    assert_eq!(a_tc_v[0], 0.0);
    assert_eq!(a_tc_v[1], 4.0);
    assert_eq!(a_tc_v[2], 8.0);
    assert_eq!(a_tc_v[3], 1.0);

    let narrowed = a.narrow(2, 1, 2)?.contiguous()?;
    assert_eq!(narrowed.dims(), &[2, 3, 2]);
    assert_eq!(narrowed.to_vec_f32()?[..4], [1.0, 2.0, 5.0, 6.0]);

    let ls = Tensor::linspace(dev, -1.0, 1.0, 5)?;
    assert_parity(
        &format!("{label}:linspace"),
        &ls.to_vec_f32()?,
        &[-1.0, -0.5, 0.0, 0.5, 1.0],
        ParityTolerance::FP32_STRICT,
    )?;

    // 2. Structural ops: cat, stack, split, chunk, pad, tril, triu
    let parts = a.split(2, 2)?;
    assert_eq!(parts.len(), 2);
    let recat = Tensor::cat(&[&parts[0], &parts[1]], 2)?;
    assert_parity(
        &format!("{label}:split_cat"),
        &recat.to_vec_f32()?,
        &a.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    let stacked = Tensor::stack(&[&parts[0], &parts[1]], 0)?;
    assert_eq!(stacked.dims(), &[2, 2, 3, 2]);

    let eye3 = Tensor::eye(dev, 3)?;
    let padded = eye3.pad(&[(1, 1), (0, 2)], -1.0)?;
    assert_eq!(padded.dims(), &[5, 5]);
    assert_eq!(padded.to_vec_f32()?[0], -1.0);
    assert_eq!(padded.to_vec_f32()?[5], 1.0);

    let ones3 = Tensor::ones(dev, [3, 3], DType::F32)?;
    let lo = ones3.tril(0)?.to_vec_f32()?;
    assert_eq!(lo, [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]);
    let hi = ones3.triu(1)?.to_vec_f32()?;
    assert_eq!(hi, [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);

    // 3. Unary ops vs FP64 reference
    let xs_pos: Vec<f32> = (1..=16).map(|i| i as f32 * 0.25).collect();
    let xs_signed: Vec<f32> = (-8..8).map(|i| i as f32 * 0.35).collect();
    let t_pos = Tensor::from_slice_f32(dev, &xs_pos, [4, 4])?;
    let t_sgn = Tensor::from_slice_f32(dev, &xs_signed, [4, 4])?;

    let exp_ref: Vec<f32> = xs_signed
        .iter()
        .map(|&x| f64::from(x).exp() as f32)
        .collect();
    assert_parity(
        &format!("{label}:exp"),
        &t_sgn.exp()?.to_vec_f32()?,
        &exp_ref,
        ParityTolerance::FP32_STRICT,
    )?;

    let log_ref: Vec<f32> = xs_pos.iter().map(|&x| f64::from(x).ln() as f32).collect();
    assert_parity(
        &format!("{label}:log"),
        &t_pos.log()?.to_vec_f32()?,
        &log_ref,
        ParityTolerance::FP32_STRICT,
    )?;

    let silu_ref: Vec<f32> = xs_signed
        .iter()
        .map(|&x| {
            let xd = f64::from(x);
            (xd / (1.0 + (-xd).exp())) as f32
        })
        .collect();
    assert_parity(
        &format!("{label}:silu"),
        &t_sgn.silu()?.to_vec_f32()?,
        &silu_ref,
        ParityTolerance::FP32_STRICT,
    )?;

    let gelu_ref: Vec<f32> = xs_signed
        .iter()
        .map(|&x| {
            let xd = f64::from(x);
            let inner = 0.797_884_560_8_f64 * (xd + 0.044_715 * xd * xd * xd);
            (0.5 * xd * (1.0 + inner.tanh())) as f32
        })
        .collect();
    assert_parity(
        &format!("{label}:gelu"),
        &t_sgn.gelu()?.to_vec_f32()?,
        &gelu_ref,
        ParityTolerance::FP32_STRICT,
    )?;

    let clamp_ref: Vec<f32> = xs_signed.iter().map(|&x| x.clamp(-1.0, 1.0)).collect();
    assert_parity(
        &format!("{label}:clamp"),
        &t_sgn.clamp(-1.0, 1.0)?.to_vec_f32()?,
        &clamp_ref,
        ParityTolerance::FP32_STRICT,
    )?;

    // 4. 4D broadcasted binary & comparison ops + where_cond / masked_fill
    let lhs_v: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 - 2.0).collect();
    let rhs_v: Vec<f32> = (0..9).map(|i| (i as f32) * 0.5 + 1.0).collect();
    let lhs = Tensor::from_slice_f32(dev, &lhs_v, [2, 1, 4, 3])?;
    let rhs = Tensor::from_slice_f32(dev, &rhs_v, [1, 3, 1, 3])?;
    let sum_t = lhs.add(&rhs)?;
    assert_eq!(sum_t.dims(), &[2, 3, 4, 3]);
    let mut sum_ref = Vec::with_capacity(72);
    for b in 0..2 {
        for c in 0..3 {
            for h in 0..4 {
                for w in 0..3 {
                    sum_ref.push(lhs_v[(b * 4 + h) * 3 + w] + rhs_v[c * 3 + w]);
                }
            }
        }
    }
    assert_parity(
        &format!("{label}:broadcast_add_4d"),
        &sum_t.to_vec_f32()?,
        &sum_ref,
        ParityTolerance::FP32_STRICT,
    )?;

    let mask = lhs.gt(&Tensor::zeros(dev, [1], DType::F32)?)?;
    let mf = lhs.masked_fill(&mask, 99.0)?.to_vec_f32()?;
    for (&orig, &out) in lhs_v.iter().zip(&mf) {
        assert_eq!(out, if orig > 0.0 { 99.0 } else { orig });
    }

    // 5. Indexing: index_select, zero-atomic deterministic index_add (duplicate indices!), gather
    let tbl = Tensor::arange(dev, 0.0, 12.0, 1.0)?.reshape([4, 3])?;
    let idx = Tensor::from_slice_i32(dev, &[2, 0, 2], [3])?;
    let sel = tbl.index_select(0, &idx)?;
    assert_eq!(
        sel.to_vec_f32()?,
        [6.0, 7.0, 8.0, 0.0, 1.0, 2.0, 6.0, 7.0, 8.0]
    );
    let zeros_tbl = Tensor::zeros(dev, [4, 3], DType::F32)?;
    let scattered = zeros_tbl.index_add(0, &idx, &sel)?;
    // Row 0 gets [0,1,2]; row 2 gets 2 * [6,7,8] = [12,14,16]
    assert_eq!(
        scattered.to_vec_f32()?,
        [
            0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 12.0, 14.0, 16.0, 0.0, 0.0, 0.0
        ]
    );

    let g_idx = Tensor::from_slice_i32(dev, &[2, 0, 1, 2, 0, 1, 2, 0], [4, 2])?;
    let gathered = tbl.gather(1, &g_idx)?;
    assert_eq!(
        gathered.to_vec_f32()?,
        [2.0, 0.0, 4.0, 5.0, 6.0, 7.0, 11.0, 9.0]
    );

    // 6. Reductions, softmax, log_softmax, cumsum, topk
    let mat_v: Vec<f32> = (0..20).map(|i| (i as f32) * 0.3 - 2.5).collect();
    let mat = Tensor::from_slice_f32(dev, &mat_v, [4, 5])?;
    let sm = mat.softmax(-1)?;
    let lsm = mat.log_softmax(-1)?;
    let sm_sum = sm.sum_dim(-1, false)?;
    assert_parity(
        &format!("{label}:softmax_row_sum"),
        &sm_sum.to_vec_f32()?,
        &[1.0, 1.0, 1.0, 1.0],
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:log_softmax_exp"),
        &lsm.exp()?.to_vec_f32()?,
        &sm.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    let lse = mat.logsumexp(-1, true)?;
    let lsm_via_lse = mat.sub(&lse)?;
    assert_parity(
        &format!("{label}:logsumexp"),
        &lsm_via_lse.to_vec_f32()?,
        &lsm.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    let cs = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0, 4.0], [2, 2])?.cumsum(1)?;
    assert_eq!(cs.to_vec_f32()?, [1.0, 3.0, 3.0, 7.0]);

    let (top_v, top_i) =
        Tensor::from_slice_f32(dev, &[1.0, 9.0, 3.0, 7.0, 5.0], [1, 5])?.topk(3, -1, true)?;
    assert_eq!(top_v.to_vec_f32()?, [9.0, 7.0, 5.0]);
    assert_eq!(top_i.to_vec_i32()?, [1, 3, 4]);

    // 7. Linear algebra: matmul, bmm, matmul_transposed, einsum, cholesky, solve
    let m_a_v: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.17).sin()).collect();
    let m_b_v: Vec<f32> = (0..30).map(|i| ((i as f32) * 0.23).cos()).collect();
    let m_a = Tensor::from_slice_f32(dev, &m_a_v, [4, 6])?;
    let m_b = Tensor::from_slice_f32(dev, &m_b_v, [6, 5])?;
    let m_c = m_a.matmul(&m_b)?;
    let mut ref_c = vec![0.0_f32; 20];
    for i in 0..4 {
        for j in 0..5 {
            let mut s = 0.0_f64;
            for k in 0..6 {
                s += f64::from(m_a_v[i * 6 + k]) * f64::from(m_b_v[k * 5 + j]);
            }
            ref_c[i * 5 + j] = s as f32;
        }
    }
    assert_parity(
        &format!("{label}:matmul_2d"),
        &m_c.to_vec_f32()?,
        &ref_c,
        ParityTolerance::FP32_STRICT,
    )?;

    // Attention-style 4D einsum "bhqd,bhkd->bhqk"
    let q = Tensor::from_slice_f32(
        dev,
        &(0..2 * 3 * 4 * 5)
            .map(|i| (i as f32) * 0.03 - 0.5)
            .collect::<Vec<_>>(),
        [2, 3, 4, 5],
    )?;
    let k = Tensor::from_slice_f32(
        dev,
        &(0..2 * 3 * 6 * 5)
            .map(|i| (i as f32) * 0.02 + 0.1)
            .collect::<Vec<_>>(),
        [2, 3, 6, 5],
    )?;
    let scores_einsum = Tensor::einsum("bhqd,bhkd->bhqk", &[&q, &k])?;
    let scores_mm = q.matmul_transposed(&k, false, true)?;
    assert_parity(
        &format!("{label}:einsum_attn"),
        &scores_einsum.to_vec_f32()?,
        &scores_mm.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // Cholesky & Solve on SPD matrix A = M @ M^T + 2*I
    let m_sq = Tensor::from_slice_f32(
        dev,
        &[
            1.0, 0.2, -0.3, 0.4, 0.5, 1.1, 0.2, -0.1, -0.2, 0.3, 0.9, 0.5, 0.1, -0.4, 0.2, 1.2,
        ],
        [4, 4],
    )?;
    let spd = m_sq
        .matmul_transposed(&m_sq, false, true)?
        .add(&Tensor::eye(dev, 4)?.mul_scalar(2.0)?)?;
    let chol = spd.cholesky()?;
    let recon = chol.matmul_transposed(&chol, false, true)?;
    assert_parity(
        &format!("{label}:cholesky"),
        &recon.to_vec_f32()?,
        &spd.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    let rhs_b = Tensor::from_slice_f32(dev, &[1.0, -2.0, 3.0, 0.5, -1.0, 2.0, 0.0, 4.0], [4, 2])?;
    let sol = spd.solve(&rhs_b)?;
    let check_b = spd.matmul(&sol)?;
    assert_parity(
        &format!("{label}:solve"),
        &check_b.to_vec_f32()?,
        &rhs_b.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // 8. Spectral ops: rfft/irfft & stft/istft roundtrip
    let sig_v: Vec<f32> = (0..128)
        .map(|i| {
            let t = (i as f32) / 128.0;
            (std::f32::consts::TAU * 5.0 * t).sin() + 0.4 * (std::f32::consts::TAU * 13.0 * t).cos()
        })
        .collect();
    let sig = Tensor::from_slice_f32(dev, &sig_v, [128])?;
    let spec = sig.rfft()?;
    assert_eq!(spec.dims(), &[65, 2]);
    let rec_fft = spec.irfft(Some(128))?;
    assert_parity(
        &format!("{label}:rfft_irfft"),
        &rec_fft.to_vec_f32()?,
        &sig_v,
        ParityTolerance::FP32_STRICT,
    )?;

    let stft = sig.stft(32, 8, None)?;
    let rec_stft = stft.istft(32, 8, None, Some(128))?;
    // Interior samples away from window edges reconstruct exactly (COLAs for Hann with hop=n/4)
    let rec_s = rec_stft.to_vec_f32()?;
    assert_parity(
        &format!("{label}:stft_istft_interior"),
        &rec_s[24..104],
        &sig_v[24..104],
        ParityTolerance::FP32_STRICT,
    )?;

    // 9. Dtype casts (F32 <-> BF16 and F32 <-> F16)
    let bf = t_sgn.to_dtype(DType::BF16)?;
    assert_eq!(bf.dtype(), DType::BF16);
    assert_parity(
        &format!("{label}:cast_bf16"),
        &bf.to_dtype(DType::F32)?.to_vec_f32()?,
        &xs_signed,
        ParityTolerance::BF16_TRAIN,
    )?;
    let f16_t = t_sgn.to_dtype(DType::F16)?;
    assert_eq!(f16_t.dtype(), DType::F16);
    assert_parity(
        &format!("{label}:cast_f16"),
        &f16_t.to_dtype(DType::F32)?.to_vec_f32()?,
        &xs_signed,
        ParityTolerance::BF16_TRAIN,
    )?;

    // 10. Safetensors roundtrip
    let tmp = std::env::temp_dir().join(format!("tensa_tensor_test_{label}.safetensors"));
    Tensor::save_safetensors(&tmp, &[("w_f32", &m_a), ("w_bf16", &bf), ("idx", &idx)])?;
    let loaded = Tensor::load_safetensors(dev, &tmp)?;
    #[allow(clippy::disallowed_methods)]
    let _ = std::fs::remove_file(&tmp);
    assert_parity(
        &format!("{label}:safetensors_f32"),
        &loaded["w_f32"].to_vec_f32()?,
        &m_a_v,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_eq!(loaded["w_bf16"].dtype(), DType::BF16);
    assert_eq!(loaded["idx"].to_vec_i32()?, [2, 0, 2]);

    Ok(())
}

#[test]
fn test_should_pass_full_prim_ops_parity_on_cpu() -> Result<()> {
    let ctx = Arc::new(CpuContext::new());
    let dev = Device::new(ctx)?;
    run_full_suite(&dev, "cpu")
}

#[test]
fn test_should_reuse_buffers_with_zero_leak_in_caching_allocator() -> Result<()> {
    let ctx = Arc::new(CpuContext::new());
    let dev = Device::new(ctx)?;
    for _ in 0..50 {
        let a = Tensor::zeros(&dev, [32, 64], DType::F32)?;
        let b = a.add_scalar(1.5)?;
        let _ = b.sum_all()?.item_f32()?;
    }
    let stats = dev.allocator_stats();
    assert_eq!(stats.live_bytes, 0, "all tensors dropped -> zero live leak");
    assert!(
        stats.cache_hits > stats.cache_misses * 5,
        "expected high cache hit ratio, got {stats:?}"
    );
    dev.trim_cache();
    assert_eq!(dev.allocator_stats().cached_bytes, 0);
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_full_prim_ops_parity_on_metal_and_match_cpu_philox_bit_exact() -> Result<()> {
    let cpu_dev = Device::new(Arc::new(CpuContext::new()))?;
    let metal_dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;

    run_full_suite(&metal_dev, "metal")?;

    // Bit-exact Philox-4x32-10 RNG parity between CPU and Metal + checkpoint replay
    cpu_dev.manual_seed(0xCAFE_BABE_1234_5678);
    metal_dev.manual_seed(0xCAFE_BABE_1234_5678);

    let u_cpu = Tensor::rand(&cpu_dev, [17, 19])?.to_vec_f32()?;
    let u_mtl = Tensor::rand(&metal_dev, [17, 19])?.to_vec_f32()?;
    assert_eq!(
        u_cpu, u_mtl,
        "Philox uniform stream must be bit-identical between CPU and Metal"
    );

    let (d_cpu, state_cpu) = Tensor::dropout_mask(&cpu_dev, [13, 29], 0.25)?;
    let (d_mtl, state_mtl) = Tensor::dropout_mask(&metal_dev, [13, 29], 0.25)?;
    assert_eq!(state_cpu, state_mtl);
    assert_eq!(
        d_cpu.to_vec_f32()?,
        d_mtl.to_vec_f32()?,
        "Philox dropout mask must be bit-identical between CPU and Metal"
    );
    let replay_mtl = Tensor::dropout_mask_with_state(&metal_dev, [13, 29], 0.25, state_mtl)?;
    assert_eq!(
        d_mtl.to_vec_f32()?,
        replay_mtl.to_vec_f32()?,
        "Philox dropout mask replay from 16-byte state must be bit-exact"
    );

    // Gaussian normal stream parity (allow 1 ULP for cos/sin/log transcendental differences)
    let n_cpu = Tensor::randn(&cpu_dev, [128, 32])?.to_vec_f32()?;
    let n_mtl = Tensor::randn(&metal_dev, [128, 32])?.to_vec_f32()?;
    assert_parity(
        "philox_randn_cpu_vs_metal",
        &n_mtl,
        &n_cpu,
        ParityTolerance::FP32_STRICT,
    )?;

    Ok(())
}

#[test]
fn test_should_keep_cuda_prim_ops_kernel_symbols_in_sync() {
    let cu_src = include_str!("../cuda/prim_ops.cu");
    let msl_src = include_str!("../shaders/prim_ops.metal");
    let required = [
        "prim_strided_copy_f32",
        "prim_unary_f32",
        "prim_binary_f32",
        "prim_reduce_f32",
        "prim_softmax_f32",
        "prim_where_f32",
        "prim_cast_f32_to_bf16",
        "prim_cast_bf16_to_f32",
        "prim_cast_f32_to_f16",
        "prim_cast_f16_to_f32",
        "prim_philox_rng_f32",
        "prim_index_select_f32",
        "prim_scatter_add_f32",
        "prim_gather_f32",
        "prim_bmm_f32",
    ];
    for sym in required {
        assert!(
            cu_src.contains(&format!("TENSA_KERNEL {sym}(")),
            "missing CUDA kernel symbol {sym} in cuda/prim_ops.cu"
        );
        assert!(
            msl_src.contains(&format!("kernel void {sym}(")),
            "missing Metal kernel symbol {sym} in shaders/prim_ops.metal"
        );
    }
}

#[test]
fn test_should_keep_cuda_audio_train_kernels_with_grid_param_abi() {
    let cu_src = include_str!("../../ops/cuda/audio_train.cu");
    let marker = "extern \"C\" __global__ void ";
    let mut kernel_count = 0usize;
    let mut offset = 0usize;
    while let Some(rel) = cu_src[offset..].find(marker) {
        let start = offset + rel;
        let sig_end = cu_src[start..]
            .find(')')
            .map_or(cu_src.len(), |idx| start + idx + 1);
        let sig = &cu_src[start..sig_end];
        kernel_count += 1;
        assert!(
            sig.contains("TENSA_GRID_PARAM"),
            "CUDA kernel missing required TENSA_GRID_PARAM ABI prefix: {sig}"
        );
        offset = sig_end;
    }
    assert_eq!(
        kernel_count, 119,
        "expected all 119 CUDA audio_train kernels to carry TENSA_GRID_PARAM"
    );
}

#[test]
fn test_should_cat_and_pad_zero_sync_across_axes_and_special_values() -> Result<()> {
    fn check_on<B: tensa_tensor::PrimBackend>(dev: &Device<B>) -> Result<()> {
        let a = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let b = Tensor::from_slice_f32(dev, &[7.0, 8.0, 9.0, 10.0], [2, 2])?;
        let c = Tensor::cat(&[&a, &b], 1)?;
        assert_eq!(c.dims(), &[2, 5]);
        assert_eq!(
            c.to_vec_f32()?,
            vec![1.0, 2.0, 3.0, 7.0, 8.0, 4.0, 5.0, 6.0, 9.0, 10.0]
        );

        // Non-contiguous transposed inputs
        let at = a.transpose(0, 1)?;
        let bt = Tensor::from_slice_f32(dev, &[11.0, 12.0, 13.0], [3, 1])?;
        let ct = Tensor::cat(&[&at, &bt], 1)?;
        assert_eq!(ct.dims(), &[3, 3]);
        assert_eq!(
            ct.to_vec_f32()?,
            vec![1.0, 4.0, 11.0, 2.0, 5.0, 12.0, 3.0, 6.0, 13.0]
        );

        // I32 cat path
        let ia = Tensor::from_slice_i32(dev, &[10, 20], [1, 2])?;
        let ib = Tensor::from_slice_i32(dev, &[30, 40, 50], [1, 3])?;
        assert_eq!(
            Tensor::cat(&[&ia, &ib], 1)?.to_vec_i32()?,
            vec![10, 20, 30, 40, 50]
        );

        // Zero, finite constant, and -inf padding across multiple axes
        let p0 = a.pad(&[(1, 0), (0, 1)], 0.0)?;
        assert_eq!(p0.dims(), &[3, 4]);
        assert_eq!(
            p0.to_vec_f32()?,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0]
        );

        let pval = b.pad(&[(0, 1), (1, 0)], -2.5)?;
        assert_eq!(pval.dims(), &[3, 3]);
        assert_eq!(
            pval.to_vec_f32()?,
            vec![-2.5, 7.0, 8.0, -2.5, 9.0, 10.0, -2.5, -2.5, -2.5]
        );

        // Large finite padding constant must preserve interior values bit-exact (no `(x - v) + v`
        // rounding)
        let small = Tensor::from_slice_f32(dev, &[1.0, -0.25], [1, 2])?;
        let plarge = small.pad(&[(0, 0), (1, 1)], 1e8_f32)?;
        assert_eq!(plarge.to_vec_f32()?, vec![1e8_f32, 1.0, -0.25, 1e8_f32]);

        let pinf = b.pad(&[(0, 0), (1, 1)], f32::NEG_INFINITY)?;
        assert_eq!(pinf.dims(), &[2, 4]);
        let pv = pinf.to_vec_f32()?;
        assert!(pv[0].is_infinite() && pv[0].is_sign_negative());
        assert_eq!(pv[1], 7.0);
        assert_eq!(pv[2], 8.0);
        assert!(pv[3].is_infinite() && pv[3].is_sign_negative());
        assert!(pv[4].is_infinite() && pv[4].is_sign_negative());
        assert_eq!(pv[5], 9.0);
        assert_eq!(pv[6], 10.0);
        assert!(pv[7].is_infinite() && pv[7].is_sign_negative());
        Ok(())
    }

    let cpu_dev = Device::new(Arc::new(CpuContext::new()))?;
    check_on(&cpu_dev)?;

    #[cfg(target_os = "macos")]
    {
        let metal_ctx = Arc::new(tensa_metal::MetalContext::new()?);
        let metal_dev = Device::new(Arc::clone(&metal_ctx))?;
        check_on(&metal_dev)?;

        // Cross-queue cat on the same Metal backend must flush the second device's lazy queue.
        let metal_dev2 = Device::new(Arc::clone(&metal_ctx))?;
        let t1 = Tensor::full(&metal_dev, [2, 3], 1.5)?;
        let t2 = Tensor::full(&metal_dev2, [2, 2], 4.25)?;
        let merged = Tensor::cat(&[&t1, &t2], 1)?;
        assert_eq!(
            merged.to_vec_f32()?,
            vec![1.5, 1.5, 1.5, 4.25, 4.25, 1.5, 1.5, 1.5, 4.25, 4.25]
        );
    }
    Ok(())
}

#[test]
fn test_rope_interleaved_grouped_conv1d_and_bf16_linear_parity() -> anyhow::Result<()> {
    let cpu_dev = Device::new(Arc::new(CpuContext::new()))?;

    // 1. Fused interleaved RoPE [B, S, H, D] forward + exact orthogonal inverse
    let (b, s, h, d) = (2usize, 7usize, 4usize, 16usize);
    let half = d / 2;
    let x_v: Vec<f32> = (0..(b * s * h * d))
        .map(|i| ((i as f32) * 0.17).sin())
        .collect();
    let mut cos_v = Vec::with_capacity(s * half);
    let mut sin_v = Vec::with_capacity(s * half);
    for p in 0..s {
        for k in 0..half {
            let ang = (p as f32) * 0.3 / ((k + 1) as f32);
            cos_v.push(ang.cos());
            sin_v.push(ang.sin());
        }
    }
    let cpu_x = Tensor::from_slice_f32(&cpu_dev, &x_v, [b, s, h, d])?;
    let cpu_cos = Tensor::from_slice_f32(&cpu_dev, &cos_v, [s, half])?;
    let cpu_sin = Tensor::from_slice_f32(&cpu_dev, &sin_v, [s, half])?;
    let cpu_y = cpu_x.rope_interleaved_bshd(&cpu_cos, &cpu_sin, false)?;
    let cpu_back = cpu_y.rope_interleaved_bshd(&cpu_cos, &cpu_sin, true)?;
    let cpu_y_v = cpu_y.to_vec_f32()?;
    assert!(
        cpu_y_v.iter().all(|v| v.is_finite()),
        "CPU rope_interleaved_bshd produced non-finite output"
    );
    for (a, bv) in x_v.iter().zip(cpu_back.to_vec_f32()?.iter()) {
        assert!((a - bv).abs() < 1e-5, "RoPE inverse mismatch: {a} vs {bv}");
    }

    // 2. Fused grouped_conv1d_btc (including large-magnitude values guarding against
    //    tanh(Inf/Inf)=NaN)
    let (cb, cs, cd, groups, ks) = (2usize, 12usize, 32usize, 4usize, 5usize);
    let gd = cd / groups;
    let mut cx_v: Vec<f32> = (0..(cb * cs * cd))
        .map(|i| ((i as f32) * 0.11).sin())
        .collect();
    cx_v[0] = 80.0; // forces softplus > 50 to guard Metal/CUDA mish saturation
    let cw_v: Vec<f32> = (0..(cd * ks * gd))
        .map(|i| ((i as f32) * 0.07).cos() * 0.2)
        .collect();
    let cb_v: Vec<f32> = (0..cd).map(|i| (i as f32) * 0.01).collect();
    let cpu_cx = Tensor::from_slice_f32(&cpu_dev, &cx_v, [cb, cs, cd])?;
    let cpu_cw = Tensor::from_slice_f32(&cpu_dev, &cw_v, [cd, ks, gd])?;
    let cpu_cb = Tensor::from_slice_f32(&cpu_dev, &cb_v, [cd])?;
    let cpu_conv = cpu_cx.grouped_conv1d_btc(&cpu_cw, &cpu_cb, groups, ks / 2, true)?;
    let cpu_conv_v = cpu_conv.to_vec_f32()?;
    assert!(
        cpu_conv_v.iter().all(|v| v.is_finite()),
        "CPU grouped_conv1d_btc produced non-finite output"
    );

    // BF16 inputs must safely upcast to F32 (never read half-width buffers as float*) and
    // integer inputs must be rejected explicitly.
    let cpu_x_bf16 = cpu_x.to_dtype(DType::BF16)?;
    let cpu_y_from_bf16 = cpu_x_bf16
        .rope_interleaved_bshd(&cpu_cos.to_dtype(DType::BF16)?, &cpu_sin, false)?
        .to_vec_f32()?;
    for (a, bv) in cpu_y_v.iter().zip(cpu_y_from_bf16.iter()) {
        assert!((a - bv).abs() < 2e-2, "BF16 RoPE mismatch: {a} vs {bv}");
    }
    let cpu_conv_from_bf16 = cpu_cx
        .to_dtype(DType::BF16)?
        .grouped_conv1d_btc(
            &cpu_cw.to_dtype(DType::BF16)?,
            &cpu_cb,
            groups,
            ks / 2,
            true,
        )?
        .to_vec_f32()?;
    assert!(cpu_conv_from_bf16.iter().all(|v| v.is_finite()));
    let cpu_i32 = Tensor::from_slice_i32(&cpu_dev, &vec![0i32; b * s * h * d], [b, s, h, d])?;
    assert!(
        cpu_i32
            .rope_interleaved_bshd(&cpu_cos, &cpu_sin, false)
            .is_err(),
        "rope_interleaved_bshd must reject non-floating dtypes"
    );
    let cpu_ci32 = Tensor::from_slice_i32(&cpu_dev, &vec![0i32; cb * cs * cd], [cb, cs, cd])?;
    assert!(
        cpu_ci32
            .grouped_conv1d_btc(&cpu_cw, &cpu_cb, groups, ks / 2, false)
            .is_err(),
        "grouped_conv1d_btc must reject non-floating dtypes"
    );

    #[cfg(target_os = "macos")]
    {
        let metal_dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;

        let mx = Tensor::from_slice_f32(&metal_dev, &x_v, [b, s, h, d])?;
        let mcos = Tensor::from_slice_f32(&metal_dev, &cos_v, [s, half])?;
        let msin = Tensor::from_slice_f32(&metal_dev, &sin_v, [s, half])?;
        let my_v = mx
            .rope_interleaved_bshd(&mcos, &msin, false)?
            .to_vec_f32()?;
        for (a, bv) in cpu_y_v.iter().zip(my_v.iter()) {
            assert!((a - bv).abs() < 1e-5, "Metal RoPE mismatch: {a} vs {bv}");
        }

        let mcx = Tensor::from_slice_f32(&metal_dev, &cx_v, [cb, cs, cd])?;
        let mcw = Tensor::from_slice_f32(&metal_dev, &cw_v, [cd, ks, gd])?;
        let mcb = Tensor::from_slice_f32(&metal_dev, &cb_v, [cd])?;
        let mconv_v = mcx
            .grouped_conv1d_btc(&mcw, &mcb, groups, ks / 2, true)?
            .to_vec_f32()?;
        assert!(
            mconv_v.iter().all(|v| v.is_finite()),
            "Metal grouped_conv1d_btc produced non-finite output"
        );
        for (a, bv) in cpu_conv_v.iter().zip(mconv_v.iter()) {
            assert!(
                (a - bv).abs() < 2e-4,
                "Metal grouped_conv1d_btc mismatch: {a} vs {bv}"
            );
        }

        // 3. Native Metal 4 NAX BF16-weight linear_nt_bias & linear_nt_bias_gelu vs FP32 reference
        let (m, k, n) = (128usize, 128usize, 128usize);
        let a_v: Vec<f32> = (0..(m * k))
            .map(|i| ((i as f32) * 0.03).sin() * 0.5)
            .collect();
        let w_v: Vec<f32> = (0..(n * k))
            .map(|i| ((i as f32) * 0.05).cos() * 0.25)
            .collect();
        let bias_v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.02).sin()).collect();
        let ma = Tensor::from_slice_f32(&metal_dev, &a_v, [m, k])?;
        let mw_f32 = Tensor::from_slice_f32(&metal_dev, &w_v, [n, k])?;
        let mw_bf16 = mw_f32.to_dtype(tensa_core::DType::BF16)?;
        let mb = Tensor::from_slice_f32(&metal_dev, &bias_v, [n])?;

        let y_f32 = ma.linear_nt_bias(&mw_f32, &mb)?.to_vec_f32()?;
        let y_bf16 = ma.linear_nt_bias(&mw_bf16, &mb)?.to_vec_f32()?;
        for (a, bv) in y_f32.iter().zip(y_bf16.iter()) {
            assert!(bv.is_finite());
            assert!(
                (a - bv).abs() < 5e-2,
                "BF16 linear_nt_bias drift: {a} vs {bv}"
            );
        }

        let (_, g_f32) = ma.linear_nt_bias_gelu(&mw_f32, &mb)?;
        let (_, g_bf16) = ma.linear_nt_bias_gelu(&mw_bf16, &mb)?;
        for (a, bv) in g_f32.to_vec_f32()?.iter().zip(g_bf16.to_vec_f32()?.iter()) {
            assert!(bv.is_finite());
            assert!(
                (a - bv).abs() < 5e-2,
                "BF16 linear_nt_bias_gelu drift: {a} vs {bv}"
            );
        }

        // 4. Native Metal 4 NAX BF16 GroupedConv1d (g_dim == 64, boundary + interior tiles + Mish
        //    overflow guard) vs F32 Metal/CPU reference.
        let (gb, gs, gd_full, g_groups, g_ks) = (2usize, 137usize, 128usize, 2usize, 15usize);
        let g_gd = gd_full / g_groups; // 64
        let mut gx_v: Vec<f32> = (0..(gb * gs * gd_full))
            .map(|i| ((i as f32) * 0.037).sin() * 0.4)
            .collect();
        gx_v[0] = 80.0; // Mish softplus overflow guard test
        let gw_v: Vec<f32> = (0..(gd_full * g_ks * g_gd))
            .map(|i| ((i as f32) * 0.019).cos() * 0.08)
            .collect();
        let gb_v: Vec<f32> = (0..gd_full)
            .map(|i| ((i as f32) * 0.03).sin() * 0.1)
            .collect();
        let m_gx = Tensor::from_slice_f32(&metal_dev, &gx_v, [gb, gs, gd_full])?;
        let m_gw_f32 = Tensor::from_slice_f32(&metal_dev, &gw_v, [gd_full, g_ks, g_gd])?;
        let m_gw_bf16 = m_gw_f32.to_dtype(tensa_core::DType::BF16)?;
        let m_gb = Tensor::from_slice_f32(&metal_dev, &gb_v, [gd_full])?;
        let g_ref = m_gx
            .grouped_conv1d_btc(&m_gw_f32, &m_gb, g_groups, g_ks / 2, true)?
            .to_vec_f32()?;
        let g_bf16_out = m_gx
            .grouped_conv1d_btc(&m_gw_bf16, &m_gb, g_groups, g_ks / 2, true)?
            .to_vec_f32()?;
        assert!(
            g_bf16_out.iter().all(|v| v.is_finite()),
            "BF16 NAX grouped_conv1d produced non-finite output"
        );
        for (idx, (a, bv)) in g_ref.iter().zip(g_bf16_out.iter()).enumerate() {
            let tol = 3e-2_f32.max(a.abs() * 3e-2);
            assert!(
                (a - bv).abs() <= tol,
                "BF16 NAX grouped_conv1d drift at {idx}: {a} vs {bv} (tol={tol})"
            );
        }

        // 5. Native Metal 4 NAX BF16 FlashAttention-2 forward (`D = 64`) vs F32 NAX reference.
        if metal_dev.prim_ops().has_sdpa_bshd_nax_bf16(64) {
            let (sb, ss, sh, sd) = (2usize, 137usize, 4usize, 64usize);
            let sq_v: Vec<f32> = (0..(sb * ss * sh * sd))
                .map(|i| ((i as f32) * 0.023).sin() * 0.6)
                .collect();
            let sk_v: Vec<f32> = (0..(sb * ss * sh * sd))
                .map(|i| ((i as f32) * 0.031).cos() * 0.6)
                .collect();
            let sv_v: Vec<f32> = (0..(sb * ss * sh * sd))
                .map(|i| ((i as f32) * 0.017).sin() * 0.5)
                .collect();
            let mq = Tensor::from_slice_f32(&metal_dev, &sq_v, [sb, ss, sh, sd])?;
            let mk = Tensor::from_slice_f32(&metal_dev, &sk_v, [sb, ss, sh, sd])?;
            let mv = Tensor::from_slice_f32(&metal_dev, &sv_v, [sb, ss, sh, sd])?;
            let scale = 1.0_f32 / (sd as f32).sqrt();
            let (o_f32, lse_f32) = Tensor::sdpa_bshd_nax_fwd(&mq, &mk, &mv, false, scale)?;
            let (o_bf16, lse_bf16) = Tensor::sdpa_bshd_nax_fwd(
                &mq.to_dtype(tensa_core::DType::BF16)?,
                &mk.to_dtype(tensa_core::DType::BF16)?,
                &mv.to_dtype(tensa_core::DType::BF16)?,
                false,
                scale,
            )?;
            for (a, bv) in o_f32.to_vec_f32()?.iter().zip(o_bf16.to_vec_f32()?.iter()) {
                assert!(bv.is_finite());
                assert!(
                    (a - bv).abs() < 2e-2,
                    "BF16 NAX SDPA output drift: {a} vs {bv}"
                );
            }
            for (a, bv) in lse_f32
                .to_vec_f32()?
                .iter()
                .zip(lse_bf16.to_vec_f32()?.iter())
            {
                assert!(bv.is_finite());
                assert!(
                    (a - bv).abs() < 3e-2,
                    "BF16 NAX SDPA lse drift: {a} vs {bv}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_match_cpu_for_cuda_tc_sdpa_bshd_fwd_bwd_causal_and_gqa() -> Result<()> {
    let cpu = Device::new(Arc::new(CpuContext::new()))?;
    let cuda_ctx = match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(ctx) => ctx,
        Err(tensa_core::BackendError::NoDevice) => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    let cuda = Device::new(Arc::new(cuda_ctx))?;
    for &(b, s_q, s_kv, h_q, h_kv, d, is_causal) in &[
        (2usize, 137usize, 137usize, 4usize, 4usize, 64usize, false),
        (2, 193, 193, 4, 4, 64, true),
        (1, 131, 131, 8, 2, 128, true),
        (2, 97, 113, 4, 4, 32, false),
    ] {
        assert!(
            cuda.prim_ops().has_sdpa_bshd_tc(d),
            "expected SM80+ TC SDPA kernel for d={d}"
        );
        let q_v: Vec<f32> = (0..(b * s_q * h_q * d))
            .map(|i| ((i as f32) * 0.019).sin() * 0.5)
            .collect();
        let k_v: Vec<f32> = (0..(b * s_kv * h_kv * d))
            .map(|i| ((i as f32) * 0.029).cos() * 0.5)
            .collect();
        let v_v: Vec<f32> = (0..(b * s_kv * h_kv * d))
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let do_v: Vec<f32> = (0..(b * s_q * h_q * d))
            .map(|i| ((i as f32) * 0.037).cos() * 0.4)
            .collect();
        let scale = 1.0_f32 / (d as f32).sqrt();

        let cq = Tensor::from_slice_f32(&cpu, &q_v, [b, s_q, h_q, d])?.transpose(1, 2)?;
        let ck = Tensor::from_slice_f32(&cpu, &k_v, [b, s_kv, h_kv, d])?.transpose(1, 2)?;
        let cv = Tensor::from_slice_f32(&cpu, &v_v, [b, s_kv, h_kv, d])?.transpose(1, 2)?;
        let cdo = Tensor::from_slice_f32(&cpu, &do_v, [b, s_q, h_q, d])?.transpose(1, 2)?;
        let (co, clse) = Tensor::sdpa_fwd(&cq, &ck, &cv, is_causal, scale)?;
        let (cdq, cdk, cdv) = Tensor::sdpa_bwd(&cq, &ck, &cv, &co, &cdo, &clse, is_causal, scale)?;
        let ref_o = co.transpose(1, 2)?.contiguous()?.to_vec_f32()?;
        let ref_dq = cdq.transpose(1, 2)?.contiguous()?.to_vec_f32()?;
        let ref_dk = cdk.transpose(1, 2)?.contiguous()?.to_vec_f32()?;
        let ref_dv = cdv.transpose(1, 2)?.contiguous()?.to_vec_f32()?;

        let gq = Tensor::from_slice_f32(&cuda, &q_v, [b, s_q, h_q, d])?;
        let gk = Tensor::from_slice_f32(&cuda, &k_v, [b, s_kv, h_kv, d])?;
        let gv = Tensor::from_slice_f32(&cuda, &v_v, [b, s_kv, h_kv, d])?;
        let gdo = Tensor::from_slice_f32(&cuda, &do_v, [b, s_q, h_q, d])?;
        let (go, glse) = Tensor::sdpa_bshd_nax_fwd(&gq, &gk, &gv, is_causal, scale)?;
        let (gdq, gdk, gdv) =
            Tensor::sdpa_bshd_nax_bwd(&gq, &gk, &gv, &go, &gdo, &glse, is_causal, scale)?;

        let check = |tag: &str, got: &[f32], want: &[f32]| -> Result<()> {
            let max_err = got
                .iter()
                .zip(want.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 2.5e-2,
                "CUDA TC FA2 {tag} (d={d}, causal={is_causal}, gqa={h_q}/{h_kv}) max_err={max_err}"
            );
            Ok(())
        };
        check("out", &go.to_vec_f32()?, &ref_o)?;
        check("dq", &gdq.to_vec_f32()?, &ref_dq)?;
        check("dk", &gdk.to_vec_f32()?, &ref_dk)?;
        check("dv", &gdv.to_vec_f32()?, &ref_dv)?;
    }
    Ok(())
}

#[test]
fn test_native_bf16_f16_cat_pad_and_parallel_atomic_scatter_add_parity() -> Result<()> {
    fn check_on<B: PrimBackend>(dev: &Device<B>, cpu: &Device<CpuContext>) -> Result<()> {
        for dt in [DType::F32, DType::BF16, DType::F16] {
            let a_vals: Vec<f32> = (0..24).map(|i| (i as f32 - 10.0) * 0.25).collect();
            let b_vals: Vec<f32> = (0..36).map(|i| (i as f32 - 15.0) * 0.5).collect();
            let a_d = Tensor::from_slice_f32(dev, &a_vals, [2, 3, 4])?.to_dtype(dt)?;
            let b_d = Tensor::from_slice_f32(dev, &b_vals, [2, 3, 6])?.to_dtype(dt)?;
            let cat_d = Tensor::cat(&[&a_d, &b_d], 2)?;
            assert_eq!(cat_d.dtype(), dt);
            assert_eq!(cat_d.dims(), &[2, 3, 10]);

            let a_c = Tensor::from_slice_f32(cpu, &a_vals, [2, 3, 4])?.to_dtype(dt)?;
            let b_c = Tensor::from_slice_f32(cpu, &b_vals, [2, 3, 6])?.to_dtype(dt)?;
            let cat_c = Tensor::cat(&[&a_c, &b_c], 2)?;
            assert_eq!(
                cat_d.to_dtype(DType::F32)?.to_vec_f32()?,
                cat_c.to_dtype(DType::F32)?.to_vec_f32()?,
                "cat parity mismatch for {dt:?}"
            );

            let pad0_d = a_d.pad(&[(0, 0), (1, 2), (2, 1)], 0.0)?;
            assert_eq!(pad0_d.dtype(), dt);
            let pad0_c = a_c.pad(&[(0, 0), (1, 2), (2, 1)], 0.0)?;
            assert_eq!(
                pad0_d.to_dtype(DType::F32)?.to_vec_f32()?,
                pad0_c.to_dtype(DType::F32)?.to_vec_f32()?,
                "zero pad parity mismatch for {dt:?}"
            );

            let padv_d = a_d.pad(&[(0, 0), (0, 0), (1, 1)], -2.5)?;
            assert_eq!(padv_d.dtype(), dt);
            let padv_c = a_c.pad(&[(0, 0), (0, 0), (1, 1)], -2.5)?;
            assert_eq!(
                padv_d.to_dtype(DType::F32)?.to_vec_f32()?,
                padv_c.to_dtype(DType::F32)?.to_vec_f32()?,
                "const pad parity mismatch for {dt:?}"
            );
        }

        // Narrow-lane deep scatter-add (`outer=1, inner=64, idx_len=512` with duplicate collisions)
        // exercises `prim_scatter_add_atomic_f32` on Metal/CUDA and must match CPU within 1e-4.
        let dst_dim = 32usize;
        let idx_len = 512usize;
        let inner = 64usize;
        let idx_vals: Vec<i32> = (0..idx_len)
            .map(|i| ((i * 7 + 3) % dst_dim) as i32)
            .collect();
        let src_vals: Vec<f32> = (0..idx_len * inner)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let dst_c = Tensor::zeros(cpu, [dst_dim, inner], DType::F32)?;
        let idx_c = Tensor::from_slice_i32(cpu, &idx_vals, [idx_len])?;
        let src_c = Tensor::from_slice_f32(cpu, &src_vals, [idx_len, inner])?;
        let ref_out = dst_c.index_add(0, &idx_c, &src_c)?.to_vec_f32()?;

        let dst_d = Tensor::zeros(dev, [dst_dim, inner], DType::F32)?;
        let idx_d = Tensor::from_slice_i32(dev, &idx_vals, [idx_len])?;
        let src_d = Tensor::from_slice_f32(dev, &src_vals, [idx_len, inner])?;
        let got_out = dst_d.index_add(0, &idx_d, &src_d)?.to_vec_f32()?;
        let max_err = got_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-4,
            "parallel atomic scatter_add parity mismatch: max_err={max_err}"
        );

        // U32 narrow + contiguous must succeed (regression for FusedLinearTdtLossFn).
        let u32_t = Tensor::zeros(dev, [4, 8], DType::U32)?;
        let u32_c = u32_t.narrow(0, 1, 2)?.contiguous()?;
        assert_eq!(u32_c.dtype(), DType::U32);
        assert_eq!(u32_c.dims(), &[2, 8]);
        Ok(())
    }

    let cpu = Device::new(Arc::new(CpuContext::new()))?;
    check_on(&cpu, &cpu)?;

    #[cfg(target_os = "macos")]
    {
        let metal = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
        check_on(&metal, &cpu)?;
    }
    #[cfg(feature = "cuda")]
    {
        if let Ok(ctx) = tensa_cuda::CudaContext::with_ordinal(0) {
            let cuda = Device::new(Arc::new(ctx))?;
            check_on(&cuda, &cpu)?;
        }
    }
    Ok(())
}
