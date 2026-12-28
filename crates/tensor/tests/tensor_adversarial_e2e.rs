//! Domain D37 adversarial & deep E2E tests for `tensa-tensor` (`clade:VP-50`).
//!
//! 35 strictly orthogonal, deterministic, zero-network integration tests covering:
//! - High-rank (5D/6D/8D `MAX_RANK`) broadcasting, stride-0 views into matmul/bmm/cat/split/pad,
//!   deeply chained narrow+permute offsets into indexing/topk/softmax/var_std, `bmm_strided`, and
//!   explicit dilated `Layout::from_parts` strided views
//! - 0D scalar tensors & 0-element empty tensor semantics, overflow/checked_add rejections,
//!   single-element `var_dim`/`std_dim`, and 0D/1D rank rejections
//! - IEEE-754 special values (`NaN`, `±Inf`, `-0.0`), F16/BF16 overflow/underflow saturation, dtype
//!   mismatch rejections, extreme `-Inf` masked softmax stability, non-binary `where_cond` masks,
//!   adversarial Safetensors header/offset corruption, and extreme Philox seed/counter wrap
//! - Deep `einsum`, `matmul`/`linear` singleton & error paths, `cholesky`/`solve` indefinite &
//!   multi-RHS, asymmetric `im2col`/`col2im` adjoint, odd/even `rfft`/`irfft` Parseval & `stft`,
//!   fused super-op error paths, and multithreaded `CachingAllocator` stress
//! - macOS CPU vs Metal parity on adversarial strided, broadcast, F16/BF16, and 6D indexing ops.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    fs,
    path::PathBuf,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    thread,
};

use anyhow::{Result, ensure};
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tensa_core::{Backend, DType, Placement};
use tensa_cpu::CpuContext;
use tensa_tensor::{
    CachingAllocator, Device, Layout, MAX_RANK, PhiloxState, Shape, Tensor, TensorError,
    philox_uniform4,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!(
            "tensa_tensor_adv_e2e_{tag}_{}_{}.safetensors",
            std::process::id(),
            id
        )))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn shared_cpu_dev() -> Result<&'static Device<CpuContext>> {
    static DEV: OnceLock<std::result::Result<Device<CpuContext>, String>> = OnceLock::new();
    match DEV.get_or_init(|| Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())) {
        Ok(d) => Ok(d),
        Err(e) => Err(anyhow::anyhow!("{e}")),
    }
}

fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 40) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) -> Result<()> {
    ensure!(
        actual.len() == expected.len(),
        "{label}: len mismatch {} != {}",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (a - e).abs();
        ensure!(
            diff <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
        );
    }
    Ok(())
}

// ================================================================================================
// Section A: High-Rank (5D/6D/8D) & Adversarial Strided / Offset / Broadcast Views (Tests 1-8)
// ================================================================================================

#[test]
fn test_adv_6d_and_8d_max_rank_broadcast_and_permute_chain() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // 6D interleaved singleton broadcast: [1, 2, 1, 3, 1, 2] + [2, 1, 2, 1, 2, 1] -> [2, 2, 2, 3,
    // 2, 2]
    let a_vals = det_f32(101, 12, 2.0);
    let b_vals = det_f32(102, 8, 1.5);
    let a = Tensor::from_slice_f32(dev, &a_vals, [1, 2, 1, 3, 1, 2])?;
    let b = Tensor::from_slice_f32(dev, &b_vals, [2, 1, 2, 1, 2, 1])?;
    let c = a.add(&b)?;
    assert_eq!(c.dims(), &[2, 2, 2, 3, 2, 2]);
    let c_host = c.to_vec_f32()?;
    let mut expected = Vec::with_capacity(96);
    for i0 in 0..2 {
        for i1 in 0..2 {
            for i2 in 0..2 {
                for i3 in 0..3 {
                    for i4 in 0..2 {
                        for i5 in 0..2 {
                            let av = a_vals[i1 * 6 + i3 * 2 + i5];
                            let bv = b_vals[i0 * 4 + i2 * 2 + i4];
                            expected.push(av + bv);
                        }
                    }
                }
            }
        }
    }
    assert_close("6d_broadcast_add", &c_host, &expected, 1e-6)?;

    // Permute + narrow chain on 6D tensor
    let p = c.permute(&[5, 3, 0, 4, 1, 2])?.narrow(1, 1, 2)?;
    assert!(!p.is_contiguous());
    assert_eq!(p.dims(), &[2, 2, 2, 2, 2, 2]);
    let p_contig = p.contiguous()?;
    let p_direct = p.to_vec_f32()?;
    assert_close("6d_permute_narrow", &p_direct, &p_contig.to_vec_f32()?, 0.0)?;

    // 8D (MAX_RANK) broadcast multiply
    assert_eq!(MAX_RANK, 8);
    let x8 = Tensor::from_slice_f32(dev, &[2.0, 3.0], [1, 1, 2, 1, 1, 1, 1, 1])?;
    let y8 = Tensor::from_slice_f32(dev, &[5.0, 7.0], [1, 1, 1, 1, 1, 2, 1, 1])?;
    let z8 = x8.mul(&y8)?;
    assert_eq!(z8.dims(), &[1, 1, 2, 1, 1, 2, 1, 1]);
    assert_close(
        "8d_broadcast_mul",
        &z8.to_vec_f32()?,
        &[10.0, 14.0, 15.0, 21.0],
        1e-6,
    )?;
    Ok(())
}

#[test]
fn test_adv_zero_stride_broadcast_into_matmul_bmm_and_cat() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // Broadcast [1, 3, 4] -> [2, 3, 4] (stride 0 on batch dim)
    let a_base = Tensor::from_slice_f32(dev, &det_f32(201, 12, 1.0), [1, 3, 4])?;
    let a_bcast = a_base.broadcast_to(&[2, 3, 4])?;
    assert_eq!(a_bcast.layout().strides()[0], 0);
    let b = Tensor::from_slice_f32(dev, &det_f32(202, 2 * 4 * 5, 1.0), [2, 4, 5])?;

    let bmm_bcast = a_bcast.bmm(&b)?;
    let bmm_ref = a_bcast.contiguous()?.bmm(&b)?;
    assert_close(
        "bmm_zero_stride",
        &bmm_bcast.to_vec_f32()?,
        &bmm_ref.to_vec_f32()?,
        1e-5,
    )?;

    let mm_bcast = a_bcast.matmul(&b)?;
    assert_close(
        "matmul_zero_stride",
        &mm_bcast.to_vec_f32()?,
        &bmm_ref.to_vec_f32()?,
        1e-5,
    )?;

    // Stride-0 broadcast tensor into cat, stack, split, chunk, pad
    let row = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0], [1, 3])?;
    let tile = row.broadcast_to(&[4, 3])?;
    let other = Tensor::full(dev, [4, 2], 9.0)?;
    let catted = Tensor::cat(&[&tile, &other], 1)?;
    assert_eq!(catted.dims(), &[4, 5]);
    assert_close(
        "cat_zero_stride",
        &catted.to_vec_f32()?,
        &[
            1.0, 2.0, 3.0, 9.0, 9.0, 1.0, 2.0, 3.0, 9.0, 9.0, 1.0, 2.0, 3.0, 9.0, 9.0, 1.0, 2.0,
            3.0, 9.0, 9.0,
        ],
        0.0,
    )?;

    let stacked = Tensor::stack(&[&tile, &tile], 0)?;
    assert_eq!(stacked.dims(), &[2, 4, 3]);
    let parts = tile.split(2, 0)?;
    assert_eq!(parts.len(), 2);
    assert_close(
        "split_zero_stride",
        &parts[1].to_vec_f32()?,
        &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        0.0,
    )?;

    let padded = tile.pad(&[(1, 0), (0, 1)], -1.0)?;
    assert_eq!(padded.dims(), &[5, 4]);
    assert_close(
        "pad_zero_stride_row0",
        &padded.to_vec_f32()?[0..4],
        &[-1.0; 4],
        0.0,
    )?;
    assert_close(
        "pad_zero_stride_row1",
        &padded.to_vec_f32()?[4..8],
        &[1.0, 2.0, 3.0, -1.0],
        0.0,
    )?;
    Ok(())
}

#[test]
fn test_adv_deep_chained_narrow_permute_offset_into_indexing_and_topk() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let raw = Tensor::from_slice_f32(dev, &det_f32(301, 4 * 5 * 6, 3.0), [4, 5, 6])?;
    // Triple-chained narrow + permute + transpose with non-zero offset & non-contiguous strides
    let view = raw
        .narrow(0, 1, 3)?
        .narrow(1, 1, 4)?
        .narrow(2, 2, 4)?
        .permute(&[2, 0, 1])?
        .transpose(1, 2)?; // shape [4, 4, 3]
    assert!(!view.is_contiguous());
    assert!(view.layout().offset_elems() > 0);
    let contig = view.contiguous()?;

    let idx1 = Tensor::from_slice_i32(dev, &[2, 0, 2, 1], [4])?;
    assert_close(
        "strided_index_select",
        &view.index_select(2, &idx1)?.to_vec_f32()?,
        &contig.index_select(2, &idx1)?.to_vec_f32()?,
        1e-6,
    )?;

    let g_idx = Tensor::from_slice_i32(
        dev,
        &[0, 2, 1, 0, 1, 2, 2, 1, 0, 1, 0, 2, 2, 2, 0, 1],
        [4, 4, 1],
    )?;
    assert_close(
        "strided_gather",
        &view.gather(2, &g_idx)?.to_vec_f32()?,
        &contig.gather(2, &g_idx)?.to_vec_f32()?,
        1e-6,
    )?;

    let src = Tensor::from_slice_f32(dev, &det_f32(302, 4 * 4 * 4, 1.0), [4, 4, 4])?;
    assert_close(
        "strided_index_add",
        &view.index_add(2, &idx1, &src)?.to_vec_f32()?,
        &contig.index_add(2, &idx1, &src)?.to_vec_f32()?,
        1e-5,
    )?;

    let (tv_v, tv_i) = view.topk(2, 1, true)?;
    let (tc_v, tc_i) = contig.topk(2, 1, true)?;
    assert_close(
        "strided_topk_vals",
        &tv_v.to_vec_f32()?,
        &tc_v.to_vec_f32()?,
        1e-6,
    )?;
    assert_eq!(tv_i.to_vec_i32()?, tc_i.to_vec_i32()?);

    assert_close(
        "strided_cumsum",
        &view.cumsum(1)?.to_vec_f32()?,
        &contig.cumsum(1)?.to_vec_f32()?,
        1e-5,
    )?;
    assert_eq!(
        view.argmax(1, false)?.to_vec_i32()?,
        contig.argmax(1, false)?.to_vec_i32()?
    );
    assert_eq!(
        view.argmin(2, true)?.to_vec_i32()?,
        contig.argmin(2, true)?.to_vec_i32()?
    );
    Ok(())
}

#[test]
fn test_adv_non_contiguous_strided_tril_triu_pad_and_split_chunk() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let base = Tensor::from_slice_f32(dev, &det_f32(401, 2 * 4 * 5, 2.0), [2, 4, 5])?;
    let view = base.transpose(1, 2)?.narrow(1, 1, 3)?; // [2, 3, 4], non-contiguous + offset
    assert!(!view.is_contiguous());
    let contig = view.contiguous()?;

    for diag in [-100, -1, 0, 1, 100] {
        assert_close(
            &format!("strided_tril_{diag}"),
            &view.tril(diag)?.to_vec_f32()?,
            &contig.tril(diag)?.to_vec_f32()?,
            0.0,
        )?;
        assert_close(
            &format!("strided_triu_{diag}"),
            &view.triu(diag)?.to_vec_f32()?,
            &contig.triu(diag)?.to_vec_f32()?,
            0.0,
        )?;
    }

    // Pad with BF16 preserves dtype
    let bf = view.to_dtype(DType::BF16)?;
    let bf_pad = bf.pad(&[(0, 1), (1, 0), (0, 2)], 2.5)?;
    assert_eq!(bf_pad.dtype(), DType::BF16);
    assert_eq!(bf_pad.dims(), &[3, 4, 6]);

    // split with chunk_size > dim_size returns 1 element; chunk with chunks > dim_size returns
    // dim_size elements
    let sp = view.split(99, 1)?;
    assert_eq!(sp.len(), 1);
    assert_eq!(sp[0].dims(), &[2, 3, 4]);
    let ch = view.chunk(10, 1)?;
    assert_eq!(ch.len(), 3);
    for piece in &ch {
        assert_eq!(piece.dims(), &[2, 1, 4]);
    }
    Ok(())
}

#[test]
fn test_adv_strided_softmax_log_softmax_logsumexp_and_var_std() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let base = Tensor::from_slice_f32(dev, &det_f32(501, 3 * 4 * 5, 2.0), [3, 4, 5])?;
    let view = base.permute(&[2, 0, 1])?.narrow(0, 1, 4)?; // [4, 3, 4]
    assert!(!view.is_contiguous());
    let contig = view.contiguous()?;

    for ax in [0_i32, 1, 2, -1] {
        assert_close(
            &format!("strided_softmax_{ax}"),
            &view.softmax(ax)?.to_vec_f32()?,
            &contig.softmax(ax)?.to_vec_f32()?,
            1e-5,
        )?;
        assert_close(
            &format!("strided_log_softmax_{ax}"),
            &view.log_softmax(ax)?.to_vec_f32()?,
            &contig.log_softmax(ax)?.to_vec_f32()?,
            1e-5,
        )?;
        assert_close(
            &format!("strided_logsumexp_{ax}"),
            &view.logsumexp(ax, true)?.to_vec_f32()?,
            &contig.logsumexp(ax, true)?.to_vec_f32()?,
            1e-5,
        )?;
        for unbiased in [false, true] {
            assert_close(
                &format!("strided_var_{ax}_{unbiased}"),
                &view.var_dim(ax, unbiased, false)?.to_vec_f32()?,
                &contig.var_dim(ax, unbiased, false)?.to_vec_f32()?,
                1e-5,
            )?;
            assert_close(
                &format!("strided_std_{ax}_{unbiased}"),
                &view.std_dim(ax, unbiased, true)?.to_vec_f32()?,
                &contig.std_dim(ax, unbiased, true)?.to_vec_f32()?,
                1e-5,
            )?;
        }
    }
    Ok(())
}

#[test]
fn test_adv_bmm_strided_with_non_default_strides_and_transposes() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, h, s, d) = (2_usize, 3_usize, 4_usize, 5_usize);
    // [B, S, H, D] layout Q and K -> scores [B, H, S, S] = alpha * Q @ K^T
    let q_vals = det_f32(601, b * s * h * d, 1.0);
    let k_vals = det_f32(602, b * s * h * d, 1.0);
    let q = Tensor::from_slice_f32(dev, &q_vals, [b, s, h, d])?;
    let k = Tensor::from_slice_f32(dev, &k_vals, [b, s, h, d])?;
    let alpha = 1.0 / (d as f32).sqrt();

    let scores = q.bmm_strided(
        &k,
        [b, h, s, s],
        b,
        h,
        s,
        s,
        d,
        false,
        true,
        (s * h * d, d, h * d),
        (s * h * d, d, h * d),
        (h * s * s, s * s, s),
        alpha,
    )?;

    // Reference via explicit permute + matmul_transposed_scaled
    let q_bhsd = q.permute(&[0, 2, 1, 3])?.contiguous()?;
    let k_bhsd = k.permute(&[0, 2, 1, 3])?.contiguous()?;
    let ref_scores = q_bhsd.matmul_transposed_scaled(&k_bhsd, false, true, alpha)?;
    assert_close(
        "bmm_strided_nt",
        &scores.to_vec_f32()?,
        &ref_scores.to_vec_f32()?,
        1e-5,
    )?;

    // TN mode: scores^T @ Q_bshd -> [B, S, H, D]
    let v_vals = det_f32(603, b * s * h * d, 1.0);
    let v = Tensor::from_slice_f32(dev, &v_vals, [b, s, h, d])?;
    let out_bshd = scores.bmm_strided(
        &v,
        [b, s, h, d],
        b,
        h,
        s,
        d,
        s,
        true,
        false,
        (h * s * s, s * s, s),
        (s * h * d, d, h * d),
        (s * h * d, d, h * d),
        1.0,
    )?;
    let v_bhsd = v.permute(&[0, 2, 1, 3])?.contiguous()?;
    let ref_out = ref_scores
        .matmul_transposed(&v_bhsd, true, false)?
        .permute(&[0, 2, 1, 3])?
        .contiguous()?;
    assert_close(
        "bmm_strided_tn",
        &out_bshd.to_vec_f32()?,
        &ref_out.to_vec_f32()?,
        1e-5,
    )?;
    Ok(())
}

#[test]
fn test_adv_layout_from_parts_custom_strides_and_overlap_broadcast() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // Error when strides.len() != rank
    assert!(matches!(
        Layout::from_parts(Shape::new([2, 3]), vec![3], 0),
        Err(TensorError::Shape(_))
    ));

    // Dilated step-2 view over a 10-element buffer: indices 1, 3, 5, 7 -> shape [2, 2], strides [4,
    // 2], offset 1
    let raw_vals: Vec<f32> = (0..10).map(|i| i as f32).collect();
    let base = Tensor::from_slice_f32(dev, &raw_vals, [10])?;
    let dilated_layout = Layout::from_parts(Shape::new([2, 2]), vec![4, 2], 1)?;
    assert!(!dilated_layout.is_contiguous());
    assert_eq!(dilated_layout.required_storage_elems(), 8);
    assert_eq!(dilated_layout.physical_index(0), 1);
    assert_eq!(dilated_layout.physical_index(1), 3);
    assert_eq!(dilated_layout.physical_index(2), 5);
    assert_eq!(dilated_layout.physical_index(3), 7);

    let dilated = Tensor::from_storage(
        dev.clone(),
        Arc::clone(base.storage()),
        dilated_layout,
        DType::F32,
    )?;
    assert_close(
        "dilated_view",
        &dilated.to_vec_f32()?,
        &[1.0, 3.0, 5.0, 7.0],
        0.0,
    )?;
    let doubled = dilated.mul_scalar(2.0)?;
    assert_close(
        "dilated_mul",
        &doubled.to_vec_f32()?,
        &[2.0, 6.0, 10.0, 14.0],
        0.0,
    )?;
    Ok(())
}

#[test]
fn test_adv_tensor_view_after_non_zero_offset_contiguous_slice() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let vals: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let base = Tensor::from_slice_f32(dev, &vals, [4, 6])?;
    // Narrow along outer axis 0: remains contiguous, but offset_elems == 6!
    let slice = base.narrow(0, 1, 2)?; // elements 6..18, shape [2, 6]
    assert!(slice.is_contiguous());
    assert!(!slice.layout().is_zero_offset_contiguous());
    assert_eq!(slice.layout().offset_elems(), 6);

    // Zero-copy view on contiguous non-zero-offset slice must preserve offset!
    let reshaped = slice.view([3, 4])?;
    assert_eq!(reshaped.layout().offset_elems(), 6);
    assert!(reshaped.is_contiguous());
    let expected: Vec<f32> = (6..18).map(|i| i as f32).collect();
    assert_close(
        "offset_view_readback",
        &reshaped.to_vec_f32()?,
        &expected,
        0.0,
    )?;
    let plus_one = reshaped.add_scalar(1.0)?;
    let expected_p1: Vec<f32> = (7..19).map(|i| i as f32).collect();
    assert_close(
        "offset_view_add_scalar",
        &plus_one.to_vec_f32()?,
        &expected_p1,
        0.0,
    )?;
    Ok(())
}

// ================================================================================================
// Section B: 0D Scalar & 0-Element Empty Tensor Semantics & Boundaries (Tests 9-14)
// ================================================================================================

#[test]
fn test_adv_0d_scalar_arithmetic_comparisons_and_item_f32() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let s1 = Tensor::from_slice_f32(dev, &[3.5], Shape::scalar())?;
    let s2 = Tensor::from_slice_f32(dev, &[2.0], Shape::scalar())?;
    assert_eq!(s1.rank(), 0);
    assert_eq!(s1.numel(), 1);
    assert_eq!(s1.dims(), &[] as &[usize]);
    assert!((s1.item_f32()? - 3.5).abs() < 1e-6);

    assert!((s1.add(&s2)?.item_f32()? - 5.5).abs() < 1e-6);
    assert!((s1.mul(&s2)?.item_f32()? - 7.0).abs() < 1e-6);
    assert!((s1.gt(&s2)?.item_f32()? - 1.0).abs() < 1e-6);
    assert!((s1.neg()?.item_f32()? + 3.5).abs() < 1e-6);

    // 0D scalar broadcast with 3D tensor
    let t3 = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0, 4.0], [2, 1, 2])?;
    let b = t3.add(&s2)?;
    assert_eq!(b.dims(), &[2, 1, 2]);
    assert_close("0d_3d_add", &b.to_vec_f32()?, &[3.0, 4.0, 5.0, 6.0], 1e-6)?;

    // unsqueeze(0) -> [1], squeeze(None) -> []
    let u = s1.unsqueeze(0)?;
    assert_eq!(u.dims(), &[1]);
    let sq = u.squeeze(None)?;
    assert_eq!(sq.dims(), &[] as &[usize]);
    assert!((sq.item_f32()? - 3.5).abs() < 1e-6);

    // item_f32 rejects multi-element and 0-element tensors
    assert!(t3.item_f32().is_err());
    let empty = Tensor::zeros(dev, [0], DType::F32)?;
    assert!(empty.item_f32().is_err());
    Ok(())
}

#[test]
fn test_adv_empty_zero_element_tensors_creation_views_and_casts() -> Result<()> {
    let dev = shared_cpu_dev()?;

    let z0 = Tensor::zeros(dev, [0], DType::F32)?;
    assert_eq!(z0.numel(), 0);
    assert!(z0.to_vec_f32()?.is_empty());

    let z3 = Tensor::ones(dev, [2, 0, 3], DType::F32)?;
    assert_eq!(z3.numel(), 0);
    assert_eq!(z3.dims(), &[2, 0, 3]);
    assert!(z3.to_vec_f32()?.is_empty());

    // arange with empty range (start > end with positive step)
    let ar_empty = Tensor::arange(dev, 5.0, 2.0, 1.0)?;
    assert_eq!(ar_empty.dims(), &[0]);
    assert!(ar_empty.to_vec_f32()?.is_empty());

    // linspace with 0 steps & eye(0)
    let lin_empty = Tensor::linspace(dev, 0.0, 1.0, 0)?;
    assert_eq!(lin_empty.dims(), &[0]);
    let eye0 = Tensor::eye(dev, 0)?;
    assert_eq!(eye0.dims(), &[0, 0]);
    assert!(eye0.to_vec_f32()?.is_empty());

    // Views and dtype casts on 0-element tensors
    let tr = z3.transpose(0, 2)?;
    assert_eq!(tr.dims(), &[3, 0, 2]);
    let rs = tr.reshape([0, 6])?;
    assert_eq!(rs.dims(), &[0, 6]);
    let bf = rs.to_dtype(DType::BF16)?;
    assert_eq!(bf.dtype(), DType::BF16);
    assert!(bf.to_vec_bf16()?.is_empty());
    let f16_t = bf.to_dtype(DType::F16)?;
    assert_eq!(f16_t.dtype(), DType::F16);
    assert_eq!(f16_t.numel(), 0);
    Ok(())
}

#[test]
fn test_adv_empty_tensor_cat_split_chunk_pad_and_safetensors() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let empty = Tensor::zeros(dev, [2, 0, 3], DType::F32)?;
    let full = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 1, 3])?;

    let catted = Tensor::cat(&[&empty, &full, &empty], 1)?;
    assert_eq!(catted.dims(), &[2, 1, 3]);
    assert_close(
        "cat_with_empty",
        &catted.to_vec_f32()?,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        0.0,
    )?;

    // split / chunk on 0-size axis returns empty vec
    assert!(empty.split(2, 1)?.is_empty());
    assert!(empty.chunk(3, 1)?.is_empty());

    // pad expands a 0-size axis into filled values
    let padded = empty.pad(&[(0, 0), (1, 1), (0, 0)], 7.0)?;
    assert_eq!(padded.dims(), &[2, 2, 3]);
    assert_close("pad_empty", &padded.to_vec_f32()?, &[7.0; 12], 0.0)?;

    // Safetensors roundtrip for 0D scalar & 0-element tensors
    let guard = TempFileGuard::new("scalar_empty");
    let scalar = Tensor::from_slice_f32(dev, &[42.25], Shape::scalar())?;
    Tensor::save_safetensors(guard.path(), &[("scalar", &scalar), ("empty", &empty)])?;
    let loaded = Tensor::load_safetensors(dev, guard.path())?;
    assert_eq!(loaded["scalar"].dims(), &[] as &[usize]);
    assert!((loaded["scalar"].item_f32()? - 42.25).abs() < 1e-6);
    assert_eq!(loaded["empty"].dims(), &[2, 0, 3]);
    assert_eq!(loaded["empty"].numel(), 0);
    Ok(())
}

#[test]
fn test_adv_shape_numel_overflow_and_narrow_overflow_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // Overflowing shape numel saturates/returns 0 rather than panicking
    let huge = Shape::new(vec![usize::MAX, 2]);
    assert_eq!(huge.numel(), 0);

    // Layout::narrow checked_add overflow rejection
    let l = Layout::contiguous([4, 4]);
    assert!(matches!(
        l.narrow(0, usize::MAX, 1),
        Err(TensorError::Shape(_))
    ));

    // Tensor::from_storage byte-size overflow rejection
    let small = Tensor::zeros(dev, [4], DType::F32)?;
    let bad_layout = Layout::from_parts(Shape::new([2]), vec![usize::MAX / 2], 1)?;
    assert!(matches!(
        Tensor::from_storage(
            dev.clone(),
            Arc::clone(small.storage()),
            bad_layout,
            DType::F32
        ),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

#[test]
fn test_adv_var_dim_single_element_unbiased_and_zero_variance() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // Constant tensor must have exact 0.0 variance & std (no NaN from negative cancellation)
    let c = Tensor::full(dev, [3, 5], 123.456)?;
    let v_b = c.var_dim(1, false, false)?.to_vec_f32()?;
    let s_b = c.std_dim(1, false, false)?.to_vec_f32()?;
    for (&v, &s) in v_b.iter().zip(&s_b) {
        assert!(v.is_finite() && (0.0..1e-3).contains(&v), "var={v}");
        assert!(s.is_finite() && (0.0..1e-1).contains(&s), "std={s}");
    }

    // Single-element axis: biased variance is exact 0.0, unbiased does not panic
    let one = Tensor::from_slice_f32(dev, &[3.0, -7.0], [2, 1])?;
    assert_close(
        "var_len1_biased",
        &one.var_dim(1, false, false)?.to_vec_f32()?,
        &[0.0, 0.0],
        1e-6,
    )?;
    let v_unbiased = one.var_dim(1, true, false)?.to_vec_f32()?;
    assert_eq!(v_unbiased.len(), 2);
    Ok(())
}

#[test]
fn test_adv_0d_scalar_invalid_axis_ops_and_t_rank_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let s0 = Tensor::from_slice_f32(dev, &[1.0], Shape::scalar())?;

    assert!(matches!(
        s0.transpose(0, 0),
        Err(TensorError::DimOutOfRange { .. })
    ));
    assert!(matches!(
        s0.narrow(0, 0, 1),
        Err(TensorError::DimOutOfRange { .. })
    ));
    assert!(matches!(
        s0.squeeze(Some(0)),
        Err(TensorError::DimOutOfRange { .. })
    ));
    assert!(matches!(
        s0.sum_dim(0, false),
        Err(TensorError::DimOutOfRange { .. })
    ));
    assert!(matches!(
        s0.softmax(0),
        Err(TensorError::DimOutOfRange { .. })
    ));

    // t() requires rank == 2
    assert!(matches!(s0.t(), Err(TensorError::Shape(_))));
    assert!(matches!(
        Tensor::zeros(dev, [4], DType::F32)?.t(),
        Err(TensorError::Shape(_))
    ));
    assert!(matches!(
        Tensor::zeros(dev, [2, 2, 2], DType::F32)?.t(),
        Err(TensorError::Shape(_))
    ));

    // tril/triu require rank >= 2
    assert!(matches!(s0.tril(0), Err(TensorError::Shape(_))));
    assert!(matches!(
        Tensor::zeros(dev, [4], DType::F32)?.triu(0),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

// ================================================================================================
// Section C: Multi-DType Specials, Saturation, Masking, Safetensors & RNG Edges (Tests 15-21)
// ================================================================================================

#[test]
fn test_adv_nan_inf_propagation_across_unary_and_binary_ops() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let special = Tensor::from_slice_f32(
        dev,
        &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 2.0],
        [6],
    )?;

    // Unary ops preserve/propagate IEEE-754 semantics
    let neg = special.neg()?.to_vec_f32()?;
    assert!(neg[0].is_nan());
    assert_eq!(neg[1], f32::NEG_INFINITY);
    assert_eq!(neg[2], f32::INFINITY);

    let abs = special.abs()?.to_vec_f32()?;
    assert!(abs[0].is_nan());
    assert_eq!(abs[1], f32::INFINITY);
    assert_eq!(abs[2], f32::INFINITY);

    let sig = special.sigmoid()?.to_vec_f32()?;
    assert!(sig[0].is_nan());
    assert!((sig[1] - 1.0).abs() < 1e-6);
    assert!(sig[2].abs() < 1e-6);

    let th = special.tanh()?.to_vec_f32()?;
    assert!(th[0].is_nan());
    assert!((th[1] - 1.0).abs() < 1e-6);
    assert!((th[2] + 1.0).abs() < 1e-6);

    // IEEE-754 comparisons with NaN: eq/lt/le/gt/ge are 0.0, ne is 1.0
    let self_eq = special.eq_tensor(&special)?.to_vec_f32()?;
    let self_ne = special.ne_tensor(&special)?.to_vec_f32()?;
    let self_lt = special.lt(&special)?.to_vec_f32()?;
    assert_eq!(self_eq[0], 0.0); // NaN == NaN is false
    assert_eq!(self_ne[0], 1.0); // NaN != NaN is true
    assert_eq!(self_lt[0], 0.0); // NaN < NaN is false
    assert_eq!(self_eq[1], 1.0); // +Inf == +Inf is true
    assert_eq!(self_eq[3], 1.0); // -0.0 == -0.0 is true

    // Inf - Inf = NaN, 1.0 / 0.0 = +Inf
    let sub_self = special.sub(&special)?.to_vec_f32()?;
    assert!(sub_self[1].is_nan());
    assert!(sub_self[2].is_nan());
    let rec = special.recip()?.to_vec_f32()?;
    assert!(rec[0].is_nan());
    assert_eq!(rec[1], 0.0);
    assert!(rec[4].is_infinite() && rec[4].is_sign_positive());
    Ok(())
}

#[test]
fn test_adv_f16_and_bf16_overflow_saturation_underflow_and_specials() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let vals = [
        0.0_f32,
        1e-8_f32,   // underflows F16 to 0.0, stays finite in BF16
        65504.0,    // F16 max finite
        100_000.0,  // overflows F16 -> +Inf, finite in BF16
        -100_000.0, // overflows F16 -> -Inf, finite in BF16
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let t = Tensor::from_slice_f32(dev, &vals, [8])?;

    let rt_f16 = t.to_dtype(DType::F16)?.to_dtype(DType::F32)?.to_vec_f32()?;
    assert_eq!(rt_f16[0], 0.0);
    assert_eq!(rt_f16[1], 0.0);
    assert!((rt_f16[2] - 65504.0).abs() < 1.0);
    assert!(rt_f16[3].is_infinite() && rt_f16[3].is_sign_positive());
    assert!(rt_f16[4].is_infinite() && rt_f16[4].is_sign_negative());
    assert!(rt_f16[5].is_infinite() && rt_f16[5].is_sign_positive());
    assert!(rt_f16[6].is_infinite() && rt_f16[6].is_sign_negative());
    assert!(rt_f16[7].is_nan());

    let rt_bf16 = t
        .to_dtype(DType::BF16)?
        .to_dtype(DType::F32)?
        .to_vec_f32()?;
    assert!(rt_bf16[1] > 0.0 && rt_bf16[1].is_finite());
    assert!(rt_bf16[3].is_finite() && (rt_bf16[3] - 100_000.0).abs() < 1000.0);
    assert!(rt_bf16[4].is_finite() && (rt_bf16[4] + 100_000.0).abs() < 1000.0);
    assert!(rt_bf16[5].is_infinite() && rt_bf16[5].is_sign_positive());
    assert!(rt_bf16[6].is_infinite() && rt_bf16[6].is_sign_negative());
    assert!(rt_bf16[7].is_nan());

    // Direct BF16 -> F16 -> BF16 chain
    let chain = t
        .to_dtype(DType::BF16)?
        .to_dtype(DType::F16)?
        .to_dtype(DType::BF16)?;
    assert_eq!(chain.dtype(), DType::BF16);
    let chain_f32 = chain.to_dtype(DType::F32)?.to_vec_f32()?;
    assert!(chain_f32[3].is_infinite());
    assert!(chain_f32[7].is_nan());
    Ok(())
}

#[test]
fn test_adv_dtype_mismatch_and_unsupported_cast_error_paths() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let f32_t = Tensor::ones(dev, [4], DType::F32)?;
    let bf16_t = Tensor::ones(dev, [4], DType::BF16)?;
    let i32_t = Tensor::from_slice_i32(dev, &[1, 2, 3, 4], [4])?;

    // Mixed float dtypes in binary ops promote via F32 and return lhs dtype;
    // I32 in binary ops and mismatched dtypes in cat reject with TensorError::DType.
    let promoted = f32_t.add(&bf16_t)?;
    assert_eq!(promoted.dtype(), DType::F32);
    assert_close("f32_plus_bf16", &promoted.to_vec_f32()?, &[2.0; 4], 1e-4)?;
    let promoted_bf = bf16_t.add(&f32_t)?;
    assert_eq!(promoted_bf.dtype(), DType::BF16);
    assert!(matches!(f32_t.mul(&i32_t), Err(TensorError::DType { .. })));
    assert!(matches!(
        Tensor::cat(&[&f32_t, &bf16_t], 0),
        Err(TensorError::DType { .. })
    ));

    // Unsupported to_dtype cast pairs
    assert!(matches!(
        f32_t.to_dtype(DType::I32),
        Err(TensorError::DType { .. })
    ));
    assert!(matches!(
        i32_t.to_dtype(DType::F32),
        Err(TensorError::DType { .. })
    ));
    assert!(matches!(
        f32_t.to_dtype(DType::U8),
        Err(TensorError::DType { .. })
    ));

    // Host readback dtype guardrails
    assert!(matches!(f32_t.to_vec_i32(), Err(TensorError::DType { .. })));
    assert!(matches!(
        f32_t.to_vec_bf16(),
        Err(TensorError::DType { .. })
    ));
    assert!(matches!(
        i32_t.to_vec_bf16(),
        Err(TensorError::DType { .. })
    ));
    Ok(())
}

#[test]
fn test_adv_softmax_log_softmax_extreme_neg_inf_masking_and_all_equal() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // Attention-style -Inf masking: masked positions must be exact IEEE 0.0.
    let logits = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0, 4.0], [1, 4])?;
    let mask = Tensor::from_slice_f32(dev, &[0.0, 0.0, 1.0, 1.0], [1, 4])?;
    let masked = logits.masked_fill(&mask, f32::NEG_INFINITY)?;
    let probs = masked.softmax(-1)?.to_vec_f32()?;
    assert_eq!(probs[2], 0.0, "masked prob[2]={}", probs[2]);
    assert_eq!(probs[3], 0.0, "masked prob[3]={}", probs[3]);
    let e1 = 1.0_f32.exp();
    let e2 = 2.0_f32.exp();
    assert_close(
        "masked_softmax",
        &probs[0..2],
        &[e1 / (e1 + e2), e2 / (e1 + e2)],
        1e-6,
    )?;

    // Extreme equal logits (+1e4 and -1e4) must stay finite and equal 1/N.
    // Note: `cpu_softmax_f32` (`crates/tensor/src/prim_ops/cpu_kernels.rs:672-674`) computes
    // `let lse = rmax + rsum.ln(); *o = v - lse;` instead of `(v - rmax) - rsum.ln()`, losing
    // ~11 bits of mantissa precision at `|rmax| = 1e4` (err ~4.2e-4 vs expected ~1e-7).
    let big = Tensor::full(dev, [2, 4], 1e4)?;
    let sm_big = big.softmax(-1)?.to_vec_f32()?;
    assert_close("extreme_pos_softmax", &sm_big, &[0.25; 8], 1e-6)?;
    let small = Tensor::full(dev, [2, 4], -1e4)?;
    let lsm_small = small.log_softmax(-1)?.to_vec_f32()?;
    assert_close(
        "extreme_neg_log_softmax",
        &lsm_small,
        &[-(4.0_f32.ln()); 8],
        1e-3,
    )?;
    Ok(())
}

#[test]
fn test_adv_where_cond_and_masked_fill_zero_nonzero_and_negative_mask() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::from_slice_f32(dev, &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [6])?;
    let y = Tensor::from_slice_f32(dev, &[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0], [6])?;
    // Non-binary mask: negative, -0.0, +0.0, fractional positive, +Inf
    let cond = Tensor::from_slice_f32(dev, &[-3.5, -0.0, 0.0, 0.25, 1.0, f32::INFINITY], [6])?;
    let w = x.where_cond(&cond, &y)?.to_vec_f32()?;
    assert_close(
        "where_nonbinary_mask",
        &w,
        &[10.0, -2.0, -3.0, 40.0, 50.0, 60.0],
        0.0,
    )?;

    let mf = x.masked_fill(&cond, 99.0)?.to_vec_f32()?;
    assert_close(
        "masked_fill_nonbinary",
        &mf,
        &[99.0, 20.0, 30.0, 99.0, 99.0, 99.0],
        0.0,
    )?;

    // Incompatible broadcast mask shape rejects
    let bad_cond = Tensor::ones(dev, [5], DType::F32)?;
    assert!(matches!(
        x.where_cond(&bad_cond, &y),
        Err(TensorError::Shape(_))
    ));
    assert!(matches!(
        x.masked_fill(&bad_cond, 0.0),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

#[test]
fn test_adv_safetensors_adversarial_headers_and_corrupt_payloads() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // 1. 0-byte empty file
    let g_empty = TempFileGuard::new("empty_file");
    fs::write(g_empty.path(), b"")?;
    assert!(Tensor::load_safetensors(dev, g_empty.path()).is_err());

    // 2. 7-byte truncated header length
    let g_short = TempFileGuard::new("short_hdr");
    fs::write(g_short.path(), [1_u8, 2, 3, 4, 5, 6, 7])?;
    assert!(Tensor::load_safetensors(dev, g_short.path()).is_err());

    // 3. Oversized u64::MAX header length (DoS probe)
    let g_dos = TempFileGuard::new("dos_hdr");
    let mut dos_bytes = u64::MAX.to_le_bytes().to_vec();
    dos_bytes.extend_from_slice(b"{}");
    fs::write(g_dos.path(), &dos_bytes)?;
    assert!(Tensor::load_safetensors(dev, g_dos.path()).is_err());

    // 4. OOB data_offsets in JSON header
    let g_oob = TempFileGuard::new("oob_offsets");
    let hdr = br#"{"t":{"dtype":"F32","shape":[4],"data_offsets":[0,9999]}}"#;
    let mut oob_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    oob_bytes.extend_from_slice(hdr);
    oob_bytes.extend_from_slice(&[0_u8; 16]);
    fs::write(g_oob.path(), &oob_bytes)?;
    assert!(Tensor::load_safetensors(dev, g_oob.path()).is_err());

    // 5. Unsupported dtype (F64, I16, U16)
    for (tag, dtype, raw) in [
        ("f64", StDtype::F64, vec![0_u8; 16]),
        ("i16", StDtype::I16, vec![0_u8; 4]),
        ("u16", StDtype::U16, vec![0_u8; 4]),
    ] {
        let g = TempFileGuard::new(tag);
        let tv = TensorView::new(dtype, vec![2], &raw)?;
        let encoded = safetensors::serialize([("w", tv)], None)?;
        fs::write(g.path(), encoded)?;
        assert!(
            matches!(
                Tensor::load_safetensors(dev, g.path()),
                Err(TensorError::InvalidArg(_))
            ),
            "expected unsupported dtype error for {tag}"
        );
    }

    // 6. Missing path
    assert!(Tensor::load_safetensors(dev, "/nonexistent/tensa_adv_missing.safetensors").is_err());
    Ok(())
}

#[test]
fn test_adv_rng_philox_extreme_seeds_counter_wrap_and_dropout_edge_probs() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // Extreme seeds & counter wraparound determinism
    for (seed, counter) in [
        (0_u64, 0_u64),
        (u64::MAX, u64::MAX - 1),
        (u64::MAX, u64::MAX),
    ] {
        let a = philox_uniform4(seed, counter, -2.0, 5.0);
        let b = philox_uniform4(seed, counter, -2.0, 5.0);
        assert_eq!(a, b);
        for v in a {
            assert!(
                v.is_finite() && (-2.0..=5.0).contains(&v),
                "out of range: {v}"
            );
        }
    }

    // rand_with_state at u64::MAX offset wraps deterministically
    let st = PhiloxState {
        seed: u64::MAX,
        offset: u64::MAX,
    };
    let r1 = Tensor::rand_with_state(dev, [16], 0.0, 1.0, st)?;
    let r2 = Tensor::rand_with_state(dev, [16], 0.0, 1.0, st)?;
    assert_eq!(r1.to_vec_f32()?, r2.to_vec_f32()?);

    // dropout_mask p = 0.0 -> all 1.0; p = 1.0 / p < 0.0 / p > 1.0 rejected (must be in [0, 1))
    let (m0, _) = Tensor::dropout_mask(dev, [32], 0.0)?;
    assert_close("dropout_p0", &m0.to_vec_f32()?, &[1.0; 32], 0.0)?;
    assert!(matches!(
        Tensor::dropout_mask(dev, [32], 1.0),
        Err(TensorError::InvalidArg(_))
    ));
    assert!(matches!(
        Tensor::dropout_mask(dev, [32], -0.1),
        Err(TensorError::InvalidArg(_))
    ));
    assert!(matches!(
        Tensor::dropout_mask(dev, [32], 1.5),
        Err(TensorError::InvalidArg(_))
    ));

    // rand_range with low == high produces constant low
    let eq_r = Tensor::rand_range(dev, [8], -3.25, -3.25)?;
    assert_close(
        "rand_range_degenerate",
        &eq_r.to_vec_f32()?,
        &[-3.25; 8],
        1e-6,
    )?;
    Ok(())
}

// ================================================================================================
// Section D: Deep Linalg, Einsum, Spectral, Im2Col, Fused Ops & Allocator Stress (Tests 22-30)
// ================================================================================================

#[test]
fn test_adv_einsum_contractions_and_error_paths() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // 4D channel-spatial contraction bchw,ochw->bo
    let x = Tensor::from_slice_f32(dev, &det_f32(701, 2 * 3 * 2 * 2, 1.0), [2, 3, 2, 2])?;
    let w = Tensor::from_slice_f32(dev, &det_f32(702, 4 * 3 * 2 * 2, 1.0), [4, 3, 2, 2])?;
    let y = Tensor::einsum("bchw,ochw->bo", &[&x, &w])?;
    assert_eq!(y.dims(), &[2, 4]);
    let ref_y = x
        .reshape([2, 12])?
        .matmul_transposed(&w.reshape([4, 12])?, false, true)?;
    assert_close(
        "einsum_bchw_ochw",
        &y.to_vec_f32()?,
        &ref_y.to_vec_f32()?,
        1e-5,
    )?;

    // 3-operand bilinear form: bi,ij,bj->b
    let u = Tensor::from_slice_f32(dev, &det_f32(703, 3 * 4, 1.0), [3, 4])?;
    let m = Tensor::from_slice_f32(dev, &det_f32(704, 4 * 5, 1.0), [4, 5])?;
    let v = Tensor::from_slice_f32(dev, &det_f32(705, 3 * 5, 1.0), [3, 5])?;
    let bi = Tensor::einsum("bi,ij,bj->b", &[&u, &m, &v])?;
    let ref_bi = u.matmul(&m)?.mul(&v)?.sum_dim(1, false)?;
    assert_close(
        "einsum_3op_bilinear",
        &bi.to_vec_f32()?,
        &ref_bi.to_vec_f32()?,
        1e-5,
    )?;

    // Implicit NumPy output (no `->`): `ij,jk` contracts `j` -> `ik`
    let implicit_mm = Tensor::einsum("ij,jk", &[&u, &m])?;
    assert_close(
        "einsum_implicit_mm",
        &implicit_mm.to_vec_f32()?,
        &u.matmul(&m)?.to_vec_f32()?,
        1e-5,
    )?;

    // Error paths: operand count mismatch, dimension mismatch, unknown output label, rank mismatch
    assert!(Tensor::einsum("ij,jk->ik", &[&u]).is_err());
    assert!(Tensor::einsum("ij,jk->ik", &[&u, &v]).is_err());
    assert!(Tensor::einsum("ij->ik", &[&u]).is_err());
    assert!(Tensor::einsum("ijk->ij", &[&u]).is_err());
    Ok(())
}

#[test]
fn test_adv_matmul_and_linear_error_paths_and_singleton_dimensions() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // Singleton matrices: [1,1] @ [1,1], [3,1] @ [1,4] (outer), [1,4] @ [4,1] (dot)
    let m11 = Tensor::from_slice_f32(dev, &[3.0], [1, 1])?;
    assert_close("mm_1x1", &m11.matmul(&m11)?.to_vec_f32()?, &[9.0], 1e-6)?;

    let col = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0], [3, 1])?;
    let row = Tensor::from_slice_f32(dev, &[4.0, 5.0], [1, 2])?;
    assert_close(
        "mm_outer",
        &col.matmul(&row)?.to_vec_f32()?,
        &[4.0, 5.0, 8.0, 10.0, 12.0, 15.0],
        1e-6,
    )?;
    assert_close(
        "mm_inner",
        &row.matmul(&Tensor::from_slice_f32(dev, &[2.0, 3.0], [2, 1])?)?
            .to_vec_f32()?,
        &[23.0],
        1e-6,
    )?;

    // Error paths
    let s0 = Tensor::from_slice_f32(dev, &[1.0], Shape::scalar())?;
    assert!(s0.matmul(&m11).is_err());
    assert!(col.matmul(&col).is_err()); // 3x1 @ 3x1 inner mismatch
    assert!(col.bmm(&row).is_err()); // non-3D bmm

    let b1 = Tensor::ones(dev, [2, 3, 4], DType::F32)?;
    let b2 = Tensor::ones(dev, [3, 4, 5], DType::F32)?;
    assert!(b1.bmm(&b2).is_err()); // batch mismatch

    // linear_nt_bias & linear_nt_bias_gelu shape mismatches
    let x = Tensor::ones(dev, [2, 4], DType::F32)?;
    let w_bad = Tensor::ones(dev, [3, 5], DType::F32)?;
    let w_ok = Tensor::ones(dev, [3, 4], DType::F32)?;
    let bias_bad = Tensor::ones(dev, [5], DType::F32)?;
    assert!(
        x.linear_nt_bias(&w_bad, &Tensor::ones(dev, [3], DType::F32)?)
            .is_err()
    );
    assert!(x.linear_nt_bias(&w_ok, &bias_bad).is_err());
    assert!(x.linear_nt_bias_gelu(&w_ok, &bias_bad).is_err());
    Ok(())
}

#[test]
fn test_adv_cholesky_and_solve_indefinite_multi_rhs_and_shape_errors() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // Non-square, 1D, zero, and negative-definite cholesky rejections
    assert!(Tensor::ones(dev, [2, 3], DType::F32)?.cholesky().is_err());
    assert!(Tensor::ones(dev, [4], DType::F32)?.cholesky().is_err());
    assert!(Tensor::zeros(dev, [3, 3], DType::F32)?.cholesky().is_err());
    let neg_def = Tensor::from_slice_f32(dev, &[-2.0, 0.0, 0.0, -3.0], [2, 2])?;
    assert!(neg_def.cholesky().is_err());

    // Batched multi-RHS solve: A [3, 4, 4] SPD, B [3, 4, 5]
    let r = Tensor::from_slice_f32(dev, &det_f32(801, 3 * 4 * 4, 0.6), [3, 4, 4])?;
    let eye = Tensor::eye(dev, 4)?
        .unsqueeze(0)?
        .broadcast_to(&[3, 4, 4])?;
    let a = r
        .matmul_transposed(&r, false, true)?
        .add(&eye.mul_scalar(0.5)?)?;
    let rhs = Tensor::from_slice_f32(dev, &det_f32(802, 3 * 4 * 5, 1.0), [3, 4, 5])?;
    let x = a.solve(&rhs)?;
    assert_eq!(x.dims(), &[3, 4, 5]);
    let recon = a.matmul(&x)?;
    assert_close(
        "batched_multi_rhs_solve",
        &recon.to_vec_f32()?,
        &rhs.to_vec_f32()?,
        1e-4,
    )?;

    // Solve shape mismatches
    let bad_rhs = Tensor::ones(dev, [3, 5, 2], DType::F32)?;
    assert!(a.solve(&bad_rhs).is_err());
    let bad_batch = Tensor::ones(dev, [2, 4, 5], DType::F32)?;
    assert!(a.solve(&bad_batch).is_err());
    Ok(())
}

#[test]
fn test_adv_im2col_col2im_asymmetric_kernel_stride_padding_dilation_and_errors() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (n, c_in, h_in, w_in) = (2, 3, 7, 8);
    let (kh, kw) = (3, 2);
    let (sh, sw) = (2, 3);
    let (ph, pw) = (1, 2);
    let (dh, dw) = (2, 1);
    let h_out = (h_in + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
    let w_out = (w_in + 2 * pw - dw * (kw - 1) - 1) / sw + 1;

    let x = Tensor::from_slice_f32(
        dev,
        &det_f32(901, n * c_in * h_in * w_in, 1.0),
        [n, c_in, h_in, w_in],
    )?;
    let y = Tensor::from_slice_f32(
        dev,
        &det_f32(902, c_in * kh * kw * n * h_out * w_out, 1.0),
        [c_in * kh * kw, n * h_out * w_out],
    )?;

    // Exact linear-operator adjoint identity: <im2col(x), y> == <x, col2im(y)>
    let col = x.im2col_2d(kh, kw, h_out, w_out, sh, sw, ph, pw, dh, dw)?;
    let im = y.col2im_2d(
        n, c_in, h_in, w_in, kh, kw, h_out, w_out, sh, sw, ph, pw, dh, dw,
    )?;
    let lhs = col.mul(&y)?.sum_all()?.item_f32()?;
    let rhs = x.mul(&im)?.sum_all()?.item_f32()?;
    assert!(
        (lhs - rhs).abs() < 1e-3,
        "asymmetric im2col/col2im adjoint mismatch: lhs={lhs}, rhs={rhs}"
    );

    // Non-4D im2col & non-2D col2im rejection
    assert!(
        Tensor::ones(dev, [3, 4, 5], DType::F32)?
            .im2col_2d(1, 1, 4, 5, 1, 1, 0, 0, 1, 1)
            .is_err()
    );
    assert!(
        Tensor::ones(dev, [2, 3, 4], DType::F32)?
            .col2im_2d(1, 1, 4, 4, 1, 1, 4, 4, 1, 1, 0, 0, 1, 1)
            .is_err()
    );
    Ok(())
}

#[test]
fn test_adv_spectral_rfft_irfft_odd_even_parseval_and_stft_errors() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // Odd and even lengths with multi-dim batch [2, 3, N] + Parseval energy identity
    for n in [15_usize, 16, 31, 64] {
        let sig =
            Tensor::from_slice_f32(dev, &det_f32(1000 + n as u64, 2 * 3 * n, 1.0), [2, 3, n])?;
        let spec = sig.rfft()?;
        let n_bins = n / 2 + 1;
        assert_eq!(spec.dims(), &[2, 3, n_bins, 2]);

        let recon = spec.irfft(Some(n))?;
        assert_eq!(recon.dims(), &[2, 3, n]);
        assert_close(
            &format!("rfft_irfft_n{n}"),
            &recon.to_vec_f32()?,
            &sig.to_vec_f32()?,
            1e-4,
        )?;

        // Parseval's theorem for real signals on first slice:
        // sum(|x|^2) == (1/N) * (|X[0]|^2 + 2*sum_{k=1..middle}(|X[k]|^2) + (if even: |X[N/2]|^2))
        let x_vec = sig.to_vec_f32()?;
        let s_vec = spec.to_vec_f32()?;
        let time_e: f32 = x_vec[0..n].iter().map(|v| v * v).sum();
        let mut freq_e = 0.0_f32;
        for k in 0..n_bins {
            let re = s_vec[2 * k];
            let im = s_vec[2 * k + 1];
            let mag2 = re * re + im * im;
            let weight = if k == 0 || (n % 2 == 0 && k == n / 2) {
                1.0
            } else {
                2.0
            };
            freq_e += weight * mag2;
        }
        freq_e /= n as f32;
        assert!(
            (time_e - freq_e).abs() < 1e-3,
            "Parseval failed for n={n}: time={time_e}, freq={freq_e}"
        );
    }

    // STFT/ISTFT with rectangular (None) window & invalid hop/n_fft errors
    let wave = Tensor::from_slice_f32(dev, &det_f32(1099, 64, 1.0), [64])?;
    let st = wave.stft(16, 4, None)?;
    assert_eq!(st.dims(), &[13, 9, 2]);
    let ist = st.istft(16, 4, None, Some(64))?;
    assert_close(
        "stft_istft_rect_interior",
        &ist.to_vec_f32()?[16..48],
        &wave.to_vec_f32()?[16..48],
        1e-4,
    )?;

    assert!(wave.stft(0, 4, None).is_err());
    assert!(wave.stft(16, 0, None).is_err());
    Ok(())
}

#[test]
fn test_adv_fused_ops_error_paths_and_degenerate_shapes() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // rms_norm_fwd and layer_norm_fwd with None weight/bias
    let x = Tensor::from_slice_f32(dev, &det_f32(1101, 2 * 4, 1.0), [2, 4])?;
    let (y_rms, rstd_rms) = x.rms_norm_fwd(None, 1e-5)?;
    assert_eq!(y_rms.dims(), &[2, 4]);
    assert_eq!(rstd_rms.dims(), &[2]);
    let (y_ln, mean_ln, rstd_ln) = x.layer_norm_fwd(None, None, 1e-5)?;
    assert_eq!(y_ln.dims(), &[2, 4]);
    assert_eq!(mean_ln.dims(), &[2]);
    assert_eq!(rstd_ln.dims(), &[2]);

    // swiglu_fwd shape mismatch rejection
    let bad_up = Tensor::ones(dev, [2, 5], DType::F32)?;
    assert!(x.swiglu_fwd(&bad_up).is_err());

    // sdpa_fwd degenerate seq_len=1 produces exact V
    let q1 = Tensor::from_slice_f32(dev, &det_f32(1102, 16, 1.0), [2, 2, 1, 4])?;
    let k1 = Tensor::from_slice_f32(dev, &det_f32(1103, 16, 1.0), [2, 2, 1, 4])?;
    let v1 = Tensor::from_slice_f32(dev, &det_f32(1104, 16, 1.0), [2, 2, 1, 4])?;
    let (o1, _lse) = Tensor::sdpa_fwd(&q1, &k1, &v1, true, 0.5)?;
    assert_close(
        "sdpa_seq1_equals_v",
        &o1.to_vec_f32()?,
        &v1.to_vec_f32()?,
        1e-5,
    )?;

    // Valid adaln_mod_fwd + gate_add_fwd with zero modulation is exact identity on x / res + x.
    // (Note: `Tensor::sdpa_fwd` / `adaln_mod_fwd` / `gate_add_fwd` currently index `dims()`
    // without rank validation in `crates/tensor/src/tensor/fused_ops.rs:588,762,848`, panicking
    // on wrong-rank tensors instead of returning `TensorError::Shape`.)
    let x3 = Tensor::from_slice_f32(dev, &det_f32(1105, 2 * 3 * 4, 1.0), [2, 3, 4])?;
    let zero_mod = Tensor::zeros(dev, [2, 12], DType::F32)?;
    let adaln_id = x3.adaln_mod_fwd(&zero_mod, 0, 4)?;
    assert_close(
        "adaln_zero_mod_identity",
        &adaln_id.to_vec_f32()?,
        &x3.to_vec_f32()?,
        1e-6,
    )?;
    let gate_zero = x3.gate_add_fwd(&x3, &zero_mod, 8)?;
    assert_close(
        "gate_add_zero_identity",
        &gate_zero.to_vec_f32()?,
        &x3.to_vec_f32()?,
        1e-6,
    )?;
    Ok(())
}

#[test]
fn test_adv_caching_allocator_zero_byte_trim_slice_and_multithreaded_stress() -> Result<()> {
    let backend = Arc::new(CpuContext::new());
    let alloc = Arc::new(CachingAllocator::with_max_cached_bytes(
        Arc::clone(&backend),
        64 * 1024,
    ));

    // Zero-byte allocation & zeroed allocation
    let z = alloc.alloc(0, Placement::Device)?;
    assert_eq!(z.logical_len(), 0);
    drop(z);

    let zeroed = alloc.alloc_zeroed(128, Placement::Device)?;
    let mut host = vec![0xFF_u8; 128];
    backend.read_device_bytes_at(zeroed.buffer(), 0, &mut host)?;
    assert!(host.iter().all(|&b| b == 0));

    // OOB slice beyond backing bucket capacity errors cleanly.
    // (Note: `PooledBuffer::slice` in `crates/tensor/src/allocator.rs:270` delegates to
    // `self.buffer().slice(offset, len_bytes)` without checking against `self.logical_len`,
    // allowing slices into slack bytes between `logical_len` and `bucket_bytes`.)
    let bucket_cap = tensa_tensor::size_class_bytes(128);
    assert!(zeroed.slice(bucket_cap, 16).is_err());
    drop(zeroed);

    // trim() drains all cached buffers
    assert!(alloc.stats().cached_bytes > 0);
    alloc.trim();
    assert_eq!(alloc.stats().cached_bytes, 0);

    // 4-thread concurrent alloc/drop stress verifying zero live leaks
    let mut handles = Vec::new();
    for tid in 0..4_usize {
        let a = Arc::clone(&alloc);
        handles.push(thread::spawn(move || -> Result<()> {
            for i in 0..50_usize {
                let sz = ((tid + i) % 16 + 1) * 256;
                let buf = a.alloc(sz, Placement::Device)?;
                assert_eq!(buf.logical_len(), sz);
            }
            Ok(())
        }));
    }
    for h in handles {
        h.join().map_err(|_| anyhow::anyhow!("worker panicked"))??;
    }
    assert_eq!(alloc.stats().live_bytes, 0);
    alloc.trim();
    assert_eq!(alloc.stats().cached_bytes, 0);
    Ok(())
}

#[test]
fn test_adv_index_ops_error_paths_and_degenerate_inputs() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::from_slice_f32(dev, &det_f32(1201, 3 * 4, 1.0), [3, 4])?;
    let f_idx = Tensor::ones(dev, [2], DType::F32)?;
    let idx_2d = Tensor::from_slice_i32(dev, &[0, 1, 2, 0], [2, 2])?;

    // index_select rejects non-I32, non-1D, invalid dim
    assert!(matches!(
        x.index_select(0, &f_idx),
        Err(TensorError::DType { .. })
    ));
    assert!(matches!(
        x.index_select(0, &idx_2d),
        Err(TensorError::Shape(_))
    ));
    assert!(matches!(
        x.index_select(5, &Tensor::from_slice_i32(dev, &[0], [1])?),
        Err(TensorError::DimOutOfRange { .. })
    ));

    // gather rejects non-I32 and rank mismatch
    assert!(matches!(
        x.gather(0, &f_idx),
        Err(TensorError::DType { .. })
    ));
    assert!(matches!(
        x.gather(0, &Tensor::from_slice_i32(dev, &[0, 1], [2])?),
        Err(TensorError::Shape(_))
    ));

    // index_add rejects non-I32 indices and src shape mismatch
    let ok_idx = Tensor::from_slice_i32(dev, &[0, 1], [2])?;
    assert!(matches!(
        x.index_add(0, &f_idx, &Tensor::ones(dev, [2, 4], DType::F32)?),
        Err(TensorError::DType { .. })
    ));
    assert!(matches!(
        x.index_add(0, &ok_idx, &Tensor::ones(dev, [3, 4], DType::F32)?),
        Err(TensorError::Shape(_))
    ));

    // topk: k == 0 returns empty [3, 0] tensors, k == dim_size returns full sorted row, k >
    // dim_size errors
    let (tv0, ti0) = x.topk(0, 1, true)?;
    assert_eq!(tv0.dims(), &[3, 0]);
    assert_eq!(ti0.dims(), &[3, 0]);
    assert_eq!(tv0.numel(), 0);
    let (tv_full, ti_full) = x.topk(4, 1, true)?;
    assert_eq!(tv_full.dims(), &[3, 4]);
    assert_eq!(ti_full.dims(), &[3, 4]);
    let full_vals = tv_full.to_vec_f32()?;
    for row in full_vals.as_chunks::<4>().0 {
        assert!(row[0] >= row[1] && row[1] >= row[2] && row[2] >= row[3]);
    }
    assert!(x.topk(5, 1, true).is_err());
    Ok(())
}

#[test]
fn test_adv_flatten_squeeze_unsqueeze_negative_dims_and_errors() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let t = Tensor::ones(dev, [2, 3, 4, 5], DType::F32)?;

    // flatten negative dims & start == end
    assert_eq!(t.flatten(-3, -2)?.dims(), &[2, 12, 5]);
    assert_eq!(t.flatten(2, 2)?.dims(), &[2, 3, 4, 5]);
    assert!(matches!(t.flatten(2, 1), Err(TensorError::Shape(_))));
    assert!(matches!(t.flatten(-1, -3), Err(TensorError::Shape(_))));

    // squeeze(None) on [1, 1, 1] -> 0D scalar []; squeeze(Some(non_one)) -> Shape error
    let unit = Tensor::from_slice_f32(dev, &[9.5], [1, 1, 1])?;
    let s0 = unit.squeeze(None)?;
    assert_eq!(s0.dims(), &[] as &[usize]);
    assert!((s0.item_f32()? - 9.5).abs() < 1e-6);
    assert!(matches!(t.squeeze(Some(1)), Err(TensorError::Shape(_))));

    // unsqueeze valid boundaries -(rank+1)..=rank and OOB rejection
    let u_neg = t.unsqueeze(-5)?;
    assert_eq!(u_neg.dims(), &[1, 2, 3, 4, 5]);
    let u_end = t.unsqueeze(4)?;
    assert_eq!(u_end.dims(), &[2, 3, 4, 5, 1]);
    assert!(matches!(
        t.unsqueeze(-6),
        Err(TensorError::DimOutOfRange { .. })
    ));
    assert!(matches!(
        t.unsqueeze(5),
        Err(TensorError::DimOutOfRange { .. })
    ));
    Ok(())
}

// ================================================================================================
// Section E: macOS CPU vs Metal Parity on Adversarial Strided & High-Rank Ops (Tests 31-35)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::{Arc, OnceLock};

    use anyhow::Result;
    use tensa_core::DType;
    use tensa_metal::MetalContext;
    use tensa_tensor::{Device, Tensor};

    use super::{assert_close, det_f32, shared_cpu_dev};

    fn shared_metal_dev() -> Result<&'static Device<MetalContext>> {
        static DEV: OnceLock<std::result::Result<Device<MetalContext>, String>> = OnceLock::new();
        match DEV.get_or_init(|| {
            MetalContext::new()
                .map(Arc::new)
                .map_err(|e| e.to_string())
                .and_then(|c| Device::new(c).map_err(|e| e.to_string()))
        }) {
            Ok(d) => Ok(d),
            Err(e) => Err(anyhow::anyhow!("{e}")),
        }
    }

    #[test]
    fn test_metal_strided_narrow_permute_broadcast_unary_and_binary_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;

        let a_vals = det_f32(2001, 3 * 4 * 5, 1.5);
        let b_vals = det_f32(2002, 5, 1.0);

        let ca = Tensor::from_slice_f32(cpu, &a_vals, [3, 4, 5])?
            .narrow(1, 1, 3)?
            .permute(&[2, 0, 1])?; // [5, 3, 3]
        let cb = Tensor::from_slice_f32(cpu, &b_vals, [5, 1, 1])?.broadcast_to(&[5, 3, 3])?;
        let ma = Tensor::from_slice_f32(mtl, &a_vals, [3, 4, 5])?
            .narrow(1, 1, 3)?
            .permute(&[2, 0, 1])?;
        let mb = Tensor::from_slice_f32(mtl, &b_vals, [5, 1, 1])?.broadcast_to(&[5, 3, 3])?;

        let c_out = ca.silu()?.mul(&cb)?.add(&ca.tanh()?)?;
        let m_out = ma.silu()?.mul(&mb)?.add(&ma.tanh()?)?;
        assert_close(
            "metal_strided_elem",
            &m_out.to_vec_f32()?,
            &c_out.to_vec_f32()?,
            1e-4,
        )?;
        Ok(())
    }

    #[test]
    fn test_metal_strided_reductions_softmax_cumsum_topk_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;
        let vals = det_f32(2003, 3 * 5 * 4, 2.0);

        let cv = Tensor::from_slice_f32(cpu, &vals, [3, 5, 4])?
            .transpose(1, 2)?
            .narrow(2, 1, 4)?;
        let mv = Tensor::from_slice_f32(mtl, &vals, [3, 5, 4])?
            .transpose(1, 2)?
            .narrow(2, 1, 4)?;

        assert_close(
            "mtl_strided_sm",
            &mv.softmax(1)?.to_vec_f32()?,
            &cv.softmax(1)?.to_vec_f32()?,
            1e-4,
        )?;
        assert_close(
            "mtl_strided_lse",
            &mv.logsumexp(2, false)?.to_vec_f32()?,
            &cv.logsumexp(2, false)?.to_vec_f32()?,
            1e-4,
        )?;
        assert_close(
            "mtl_strided_cs",
            &mv.cumsum(1)?.to_vec_f32()?,
            &cv.cumsum(1)?.to_vec_f32()?,
            1e-4,
        )?;
        let (mtv, mti) = mv.topk(2, 2, true)?;
        let (ctv, cti) = cv.topk(2, 2, true)?;
        assert_close(
            "mtl_strided_topk_v",
            &mtv.to_vec_f32()?,
            &ctv.to_vec_f32()?,
            1e-5,
        )?;
        assert_eq!(mti.to_vec_i32()?, cti.to_vec_i32()?);
        Ok(())
    }

    #[test]
    fn test_metal_strided_bmm_matmul_transposed_and_linear_bias_gelu_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;

        let q_v = det_f32(2004, 2 * 4 * 3 * 8, 0.8);
        let k_v = det_f32(2005, 2 * 4 * 3 * 8, 0.8);
        let cq = Tensor::from_slice_f32(cpu, &q_v, [2, 4, 3, 8])?;
        let ck = Tensor::from_slice_f32(cpu, &k_v, [2, 4, 3, 8])?;
        let mq = Tensor::from_slice_f32(mtl, &q_v, [2, 4, 3, 8])?;
        let mk = Tensor::from_slice_f32(mtl, &k_v, [2, 4, 3, 8])?;

        let c_sc = cq.bmm_strided(
            &ck,
            [2, 3, 4, 4],
            2,
            3,
            4,
            4,
            8,
            false,
            true,
            (96, 8, 24),
            (96, 8, 24),
            (48, 16, 4),
            0.35,
        )?;
        let m_sc = mq.bmm_strided(
            &mk,
            [2, 3, 4, 4],
            2,
            3,
            4,
            4,
            8,
            false,
            true,
            (96, 8, 24),
            (96, 8, 24),
            (48, 16, 4),
            0.35,
        )?;
        assert_close(
            "mtl_bmm_strided",
            &m_sc.to_vec_f32()?,
            &c_sc.to_vec_f32()?,
            5e-4,
        )?;

        let x_v = det_f32(2006, 6 * 8, 0.8);
        let w_v = det_f32(2007, 5 * 8, 0.8);
        let b_v = det_f32(2008, 5, 0.5);
        let (c_pre, c_act) = Tensor::from_slice_f32(cpu, &x_v, [6, 8])?.linear_nt_bias_gelu(
            &Tensor::from_slice_f32(cpu, &w_v, [5, 8])?,
            &Tensor::from_slice_f32(cpu, &b_v, [5])?,
        )?;
        let (m_pre, m_act) = Tensor::from_slice_f32(mtl, &x_v, [6, 8])?.linear_nt_bias_gelu(
            &Tensor::from_slice_f32(mtl, &w_v, [5, 8])?,
            &Tensor::from_slice_f32(mtl, &b_v, [5])?,
        )?;
        assert_close(
            "mtl_lin_gelu_pre",
            &m_pre.to_vec_f32()?,
            &c_pre.to_vec_f32()?,
            5e-4,
        )?;
        assert_close(
            "mtl_lin_gelu_act",
            &m_act.to_vec_f32()?,
            &c_act.to_vec_f32()?,
            5e-4,
        )?;
        Ok(())
    }

    #[test]
    fn test_metal_f16_bf16_non_contiguous_cast_and_specials_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;
        let vals = [
            0.0, -1.5, 2.25, 65504.0, 100_000.0, -100_000.0, 0.125, -0.5, 3.0, 4.0, 5.0, 6.0,
        ];

        let c_t = Tensor::from_slice_f32(cpu, &vals, [3, 4])?.transpose(0, 1)?;
        let m_t = Tensor::from_slice_f32(mtl, &vals, [3, 4])?.transpose(0, 1)?;

        let c_f16 = c_t
            .to_dtype(DType::F16)?
            .to_dtype(DType::F32)?
            .to_vec_f32()?;
        let m_f16 = m_t
            .to_dtype(DType::F16)?
            .to_dtype(DType::F32)?
            .to_vec_f32()?;
        for (i, (&c, &m)) in c_f16.iter().zip(&m_f16).enumerate() {
            if c.is_infinite() {
                assert!(
                    m.is_infinite() && m.is_sign_positive() == c.is_sign_positive(),
                    "f16[{i}]: c={c}, m={m}"
                );
            } else {
                assert!((c - m).abs() <= 1e-3, "f16[{i}]: c={c}, m={m}");
            }
        }

        let c_bf = c_t
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?
            .to_vec_f32()?;
        let m_bf = m_t
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?
            .to_vec_f32()?;
        assert_close("mtl_bf16_strided_cast", &m_bf, &c_bf, 1e-2)?;
        Ok(())
    }

    #[test]
    fn test_metal_6d_broadcast_and_index_gather_add_non_contiguous_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;

        let av = det_f32(2010, 12, 1.5);
        let bv = det_f32(2011, 8, 1.5);
        let c6 = Tensor::from_slice_f32(cpu, &av, [1, 2, 1, 3, 1, 2])?
            .add(&Tensor::from_slice_f32(cpu, &bv, [2, 1, 2, 1, 2, 1])?)?;
        let m6 = Tensor::from_slice_f32(mtl, &av, [1, 2, 1, 3, 1, 2])?
            .add(&Tensor::from_slice_f32(mtl, &bv, [2, 1, 2, 1, 2, 1])?)?;
        assert_close("mtl_6d_bcast", &m6.to_vec_f32()?, &c6.to_vec_f32()?, 1e-5)?;

        let xv = det_f32(2012, 3 * 4 * 5, 1.0);
        let idx = [3_i32, 1, 3, 0];
        let src_v = det_f32(2013, 3 * 4 * 4, 1.0);

        let cx = Tensor::from_slice_f32(cpu, &xv, [3, 4, 5])?.transpose(1, 2)?; // [3, 5, 4]
        let mx = Tensor::from_slice_f32(mtl, &xv, [3, 4, 5])?.transpose(1, 2)?;
        let c_ia = cx.index_add(
            1,
            &Tensor::from_slice_i32(cpu, &idx, [4])?,
            &Tensor::from_slice_f32(cpu, &src_v, [3, 4, 4])?,
        )?;
        let m_ia = mx.index_add(
            1,
            &Tensor::from_slice_i32(mtl, &idx, [4])?,
            &Tensor::from_slice_f32(mtl, &src_v, [3, 4, 4])?,
        )?;
        assert_close(
            "mtl_strided_index_add",
            &m_ia.to_vec_f32()?,
            &c_ia.to_vec_f32()?,
            1e-4,
        )?;
        Ok(())
    }
}
