//! Standalone E2E test suite for `qwen4-rs-conformance` (`clade:VP-50` Domain D29).
//!
//! Exercises ALL conformance support helpers, weight transform checks, scratch arena checks,
//! quantized matmul / recurring batch / requantization conformance suites, and kernel error-
//! detection contracts against `tensa-cpu::CpuContext` (portable across macOS and Linux GPU-less
//! CI runners!) plus macOS Metal GPU conformance checks cleanly isolated inside
//! `#[cfg(target_os = "macos")] mod metal_e2e`.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use anyhow::Result;
use half::bf16 as HalfBf16;
use qwen4_rs_conformance::{kernels, quant, support, weights};
use qwen4_rs_reference::{
    AffineQuant, Rng, bf16 as ref_bf16,
    quant::{SUPPORTED_BITS, SUPPORTED_GROUP_SIZES},
};
use tensa_cpu::{
    CpuBuffer, CpuCommandBatch, CpuContext, CpuDispatchArgs, CpuKernel, CpuPendingWork,
    CpuResidencySet, CpuView,
};
use tensa_qwen4_backend::{
    ARENA_ALIGN, Backend, BackendError, BatchOptions, CommandList, DeviceBuffer, DeviceCaps,
    DeviceView, FP4_E2M1_LUT, KernelEncoder, KernelLibrary, LaunchTuning, MxfpFormat, PendingWork,
    Placement, PodElement, QuantWeight, Qwen4Backend, Qwen4Kernels, Qwen4QuantExt, RequantParams,
    ResidencySet, SafetensorsRepo, ScratchArena, SimdgroupRows, compute_full_vocab_kld,
    quantize_mxfp4_cpu, should_requantize_shared_tensor, ue8m0_to_f32,
};

// ---------------------------------------------------------------------------
// Portable `#![forbid(unsafe_code)]` CPU `Qwen4Backend` harness wrapping `CpuContext`
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct CpuQwen4Backend(CpuContext);

#[derive(Debug)]
struct CpuQwen4Buf(CpuBuffer);

#[derive(Debug, Clone, Copy, PartialEq)]
struct CpuQwen4View<'a>(CpuView<'a>);

#[derive(Debug)]
struct CpuQwen4Batch(CpuCommandBatch);

#[derive(Debug)]
struct CpuQwen4Pending(CpuPendingWork);

#[derive(Debug)]
struct CpuQwen4Res(CpuResidencySet);

#[derive(Debug)]
struct CpuQwen4Lib;

#[repr(C)]
#[derive(Clone, Copy)]
struct CpuQuantParams {
    m: u32,
    n: u32,
    k: u32,
    g: u32,
}

fn read_mlx_code(row: &[u8], index: usize, bits: u32) -> u32 {
    let start = index * bits as usize;
    (0..bits).fold(0_u32, |acc, b| {
        let bit = start + b as usize;
        acc | (u32::from((row[bit / 8] >> (bit % 8)) & 1) << b)
    })
}

fn cpu_affine_qmm_kernel(bits: u32) -> CpuKernel {
    CpuKernel::new(
        format!("cpu_qmm_{bits}b"),
        move |args: &CpuDispatchArgs<'_>| {
            let p: CpuQuantParams = args.bytes_as(5)?;
            let (m, n, k, g) = (p.m as usize, p.n as usize, p.k as usize, p.g as usize);
            let x_u16 = args.buffer_slice::<u16>(0, m * k)?;
            let w_bytes = args.buffer_bytes(1)?;
            let scales = args.buffer_slice::<u16>(2, n * (k / g))?;
            let biases = args.buffer_slice::<u16>(3, n * (k / g))?;
            let y_u16 = args.buffer_mut_slice::<u16>(4, m * n)?;

            let row_bytes = k * bits as usize / 8;
            let groups_per_row = k / g;

            let x_f32: Vec<f32> = x_u16
                .iter()
                .map(|&u| HalfBf16::from_bits(u).to_f32())
                .collect();

            // Dequantize one weight row at a time to keep cache footprint tiny and fast in debug
            // mode.
            let mut w_row_f32 = vec![0.0_f32; k];
            for row in 0..n {
                let codes = &w_bytes[row * row_bytes..(row + 1) * row_bytes];
                for grp in 0..groups_per_row {
                    let sg = row * groups_per_row + grp;
                    let scale = HalfBf16::from_bits(scales[sg]).to_f32();
                    let bias = HalfBf16::from_bits(biases[sg]).to_f32();
                    let base_col = grp * g;
                    for j in 0..g {
                        let col = base_col + j;
                        let q = read_mlx_code(codes, col, bits) as f32;
                        w_row_f32[col] = scale.mul_add(q, bias);
                    }
                }
                for mi in 0..m {
                    let x_row = &x_f32[mi * k..(mi + 1) * k];
                    let mut acc = 0.0_f64;
                    for col in 0..k {
                        acc += f64::from(x_row[col]) * f64::from(w_row_f32[col]);
                    }
                    y_u16[mi * n + row] = HalfBf16::from_f32(acc as f32).to_bits();
                }
            }
            Ok(())
        },
    )
}

fn cpu_requantize_g64_kernel() -> CpuKernel {
    CpuKernel::new("cpu_requantize_affine_g64", |args: &CpuDispatchArgs<'_>| {
        let p: RequantParams = args.bytes_as(6)?;
        let (n, k, src_bits, src_g, dst_bits) = (
            p.n as usize,
            p.k as usize,
            p.src_bits,
            p.src_g as usize,
            p.dst_bits,
        );
        let src_w = args.buffer_bytes(0)?;
        let src_s = args.buffer_slice::<u16>(1, n * (k / src_g))?;
        let src_b = args.buffer_slice::<u16>(2, n * (k / src_g))?;

        let src_row_bytes = k * src_bits as usize / 8;
        let src_groups = k / src_g;
        let mut deq = Vec::with_capacity(n * k);
        for row in 0..n {
            let codes = &src_w[row * src_row_bytes..(row + 1) * src_row_bytes];
            for col in 0..k {
                let g = row * src_groups + col / src_g;
                let s = HalfBf16::from_bits(src_s[g]).to_f32();
                let b = HalfBf16::from_bits(src_b[g]).to_f32();
                let q = read_mlx_code(codes, col, src_bits) as f32;
                deq.push(s.mul_add(q, b));
            }
        }

        let requanted = AffineQuant::quantize(&deq, n, k, dst_bits, 64).map_err(|e| {
            BackendError::InvalidArgs {
                kernel: "cpu_requantize_affine_g64",
                reason: e.to_string(),
            }
        })?;
        let dst_w = args.buffer_mut_bytes(3)?;
        dst_w[..requanted.packed().len()].copy_from_slice(requanted.packed());
        let dst_s = args.buffer_mut_slice::<u16>(4, requanted.scales_bits().len())?;
        dst_s.copy_from_slice(requanted.scales_bits());
        let dst_b = args.buffer_mut_slice::<u16>(5, requanted.biases_bits().len())?;
        dst_b.copy_from_slice(requanted.biases_bits());
        Ok(())
    })
}

impl KernelLibrary<CpuQwen4Backend> for CpuQwen4Lib {
    fn kernel(&self, name: &str) -> tensa_qwen4_backend::Result<CpuKernel> {
        if name.starts_with("qmv_") || name.starts_with("qmm_") {
            if name.ends_with("_8b") {
                return Ok(cpu_affine_qmm_kernel(8));
            }
            if name.ends_with("_6b") {
                return Ok(cpu_affine_qmm_kernel(6));
            }
            if name.ends_with("_4b") {
                return Ok(cpu_affine_qmm_kernel(4));
            }
            if name.ends_with("_3b") {
                return Ok(cpu_affine_qmm_kernel(3));
            }
        }
        if name == "requantize_affine_g64" || name.starts_with("requantize_affine_") {
            return Ok(cpu_requantize_g64_kernel());
        }
        Ok(CpuKernel::new(name.to_owned(), |_| Ok(())))
    }

    fn library_bytes(&self) -> usize {
        0
    }
}

impl DeviceView for CpuQwen4View<'_> {
    fn len_bytes(&self) -> usize {
        self.0.len_bytes()
    }

    fn subslice(&self, rel_offset: usize, len_bytes: usize) -> tensa_qwen4_backend::Result<Self> {
        Ok(Self(self.0.subslice(rel_offset, len_bytes)?))
    }

    fn as_host_bytes(&self) -> Option<&[u8]> {
        self.0.as_host_bytes()
    }
}

impl DeviceBuffer<CpuQwen4Backend> for CpuQwen4Buf {
    fn len_bytes(&self) -> usize {
        self.0.len_bytes()
    }

    fn placement(&self) -> Placement {
        self.0.placement()
    }

    fn view(&self) -> CpuQwen4View<'_> {
        CpuQwen4View(self.0.view())
    }

    fn slice(
        &self,
        offset: usize,
        len_bytes: usize,
    ) -> tensa_qwen4_backend::Result<CpuQwen4View<'_>> {
        Ok(CpuQwen4View(self.0.slice(offset, len_bytes)?))
    }

    fn slice_owned(&self, offset: usize, len_bytes: usize) -> tensa_qwen4_backend::Result<Self> {
        Ok(Self(self.0.slice_owned(offset, len_bytes)?))
    }

    fn as_bytes(&self) -> tensa_qwen4_backend::Result<&[u8]> {
        self.0.as_bytes()
    }

    fn as_mut_bytes(&mut self) -> tensa_qwen4_backend::Result<&mut [u8]> {
        self.0.as_mut_bytes()
    }

    fn to_vec<T: Copy + Default>(&self) -> tensa_qwen4_backend::Result<Vec<T>> {
        self.0.to_vec()
    }

    fn write_slice<T: Copy>(&mut self, data: &[T]) -> tensa_qwen4_backend::Result<()> {
        self.0.write_slice(data)
    }

    fn read_scalar<T: Copy + Default>(&self, index: usize) -> tensa_qwen4_backend::Result<T> {
        self.0.read_scalar(index)
    }

    fn as_typed_slice<T: PodElement>(&self, count: usize) -> tensa_qwen4_backend::Result<&[T]> {
        self.0.as_typed_slice(count)
    }

    fn read_into<T: Copy>(&self, dst: &mut [T]) -> tensa_qwen4_backend::Result<()> {
        self.0.read_into(dst)
    }
}

impl PendingWork for CpuQwen4Pending {
    fn wait(self) -> tensa_qwen4_backend::Result<()> {
        self.0.wait()
    }
}

impl CommandList for CpuQwen4Batch {
    type Pending = CpuQwen4Pending;

    fn barrier(&mut self) -> tensa_qwen4_backend::Result<()> {
        self.0.barrier()
    }

    fn dispatch_count(&self) -> usize {
        self.0.dispatch_count()
    }

    fn commit_async(self) -> Self::Pending {
        CpuQwen4Pending(self.0.commit_async())
    }

    fn commit_and_wait(self) -> tensa_qwen4_backend::Result<()> {
        self.0.commit_and_wait()
    }
}

impl KernelEncoder<CpuQwen4Backend> for CpuQwen4Batch {
    fn set_kernel(&mut self, kernel: &CpuKernel) -> tensa_qwen4_backend::Result<()> {
        self.0.set_kernel(kernel)
    }

    fn set_buffer(
        &mut self,
        index: usize,
        view: CpuQwen4View<'_>,
    ) -> tensa_qwen4_backend::Result<()> {
        self.0.set_buffer(index, view.0)
    }

    fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> tensa_qwen4_backend::Result<()> {
        self.0.set_bytes(index, value)
    }

    fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> tensa_qwen4_backend::Result<()> {
        self.0.dispatch_threads(grid, threadgroup)
    }

    fn dispatch_threadgroups(
        &mut self,
        threadgroups: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> tensa_qwen4_backend::Result<()> {
        self.0.dispatch_threadgroups(threadgroups, threadgroup)
    }
}

impl ResidencySet for CpuQwen4Res {
    fn allocated_bytes(&self) -> u64 {
        self.0.allocated_bytes()
    }

    fn buffer_count(&self) -> usize {
        self.0.buffer_count()
    }
}

impl Backend for CpuQwen4Backend {
    type Buffer = CpuQwen4Buf;
    type View<'a> = CpuQwen4View<'a>;
    type Batch = CpuQwen4Batch;
    type Kernel = CpuKernel;
    type Library = CpuQwen4Lib;
    type Residency = CpuQwen4Res;

    const NAME: &'static str = "CpuQwen4Test";

    fn open() -> tensa_qwen4_backend::Result<Self> {
        Ok(Self(CpuContext::open()?))
    }

    fn device_name(&self) -> &str {
        self.0.device_name()
    }

    fn caps(&self) -> DeviceCaps {
        self.0.caps()
    }

    fn current_allocated_bytes(&self) -> usize {
        self.0.current_allocated_bytes()
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.0.recommended_max_working_set_bytes()
    }

    fn alloc_buffer(
        &self,
        len_bytes: usize,
        placement: Placement,
    ) -> tensa_qwen4_backend::Result<Self::Buffer> {
        Ok(CpuQwen4Buf(self.0.alloc_buffer(len_bytes, placement)?))
    }

    fn alloc_zeroed_buffer(
        &self,
        len_bytes: usize,
        placement: Placement,
    ) -> tensa_qwen4_backend::Result<Self::Buffer> {
        Ok(CpuQwen4Buf(
            self.0.alloc_zeroed_buffer(len_bytes, placement)?,
        ))
    }

    fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> tensa_qwen4_backend::Result<Self::Buffer> {
        Ok(CpuQwen4Buf(self.0.buffer_from_slice(data)?))
    }

    fn begin(&self, opts: BatchOptions) -> tensa_qwen4_backend::Result<Self::Batch> {
        Ok(CpuQwen4Batch(self.0.begin(opts)?))
    }

    fn wire_buffers(
        &self,
        buffers: &[&Self::Buffer],
    ) -> tensa_qwen4_backend::Result<Self::Residency> {
        let inner: Vec<&CpuBuffer> = buffers.iter().map(|b| &b.0).collect();
        Ok(CpuQwen4Res(self.0.wire_buffers(&inner)?))
    }

    fn reborrow<'short, 'long: 'short>(view: Self::View<'long>) -> Self::View<'short> {
        CpuQwen4View(CpuContext::reborrow(view.0))
    }
}

fn cpu_test_launch_tuning() -> LaunchTuning {
    LaunchTuning {
        narrow_qmv_max_n: 512,
        narrow_qmv_min_k: 4096,
        qmv_split_k_warps: 1,
        rows: SimdgroupRows {
            moe_router: 4,
            moe_gate_up: 2,
            moe_down: 4,
            moe_shared: 2,
            hc_up: [4, 4, 4, 2],
        },
        concurrent_decode: false,
        fuse_hc_inject_norm_down: false,
        fuse_moe_router_topk: false,
        fuse_moe_shared_down: false,
        multiblock_argmax: false,
        fuse_lm_head_argmax: false,
        grouped_moe_min_s: 8,
        tiled_qmm_min_m: 9,
        tiled_qmm_min_n: 0,
        small_m_nr: 2,
        splitk_small_m_max_n: 0,
        grouped_moe_gate_up_bn: 64,
        grouped_moe_down_bn: 64,
        grouped_moe_compact_experts: false,
        grouped_moe_m_tile_splits: false,
        compact_moe_qmv_max_s: 0,
        small_m_fused_max_s: 0,
        nax_cb_qmm: false,
        tc_cb_qmm: false,
        batched_slot_tables: false,
        marlin_sm80: false,
        sm_count: 0,
    }
}

impl Qwen4Backend for CpuQwen4Backend {
    fn load_qwen4_library(&self) -> tensa_qwen4_backend::Result<Self::Library> {
        Ok(CpuQwen4Lib)
    }

    fn launch_tuning(&self) -> LaunchTuning {
        cpu_test_launch_tuning()
    }
}

// ---------------------------------------------------------------------------
// Cross-platform CPU conformance E2E tests (run on macOS AND GPU-less Linux CI!)
// ---------------------------------------------------------------------------

#[test]
fn test_conf_cpu_support_bf16_buffer_and_read_bf16_roundtrip() -> Result<()> {
    let ctx = CpuContext::open()?;
    let empty_buf = support::bf16_buffer(&ctx, &[])?;
    assert!(support::read_bf16::<CpuContext>(&empty_buf)?.is_empty());

    let vals = [0.0_f32, -0.0, 1.0, -3.5, 0.125, 1024.0, -65024.0];
    let buf = support::bf16_buffer(&ctx, &vals)?;
    assert_eq!(buf.len_bytes(), vals.len() * 2);
    let back = support::read_bf16::<CpuContext>(&buf)?;
    for (a, b) in vals.iter().zip(&back) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    Ok(())
}

#[test]
fn test_conf_cpu_support_bf16_buffer_precision_envelope() -> Result<()> {
    let ctx = CpuContext::open()?;
    let raw: Vec<f32> = (-128..128).map(|i| (i as f32) * 0.1337_f32).collect();
    let buf = support::bf16_buffer(&ctx, &raw)?;
    let got = support::read_bf16::<CpuContext>(&buf)?;
    for (&r, &g) in raw.iter().zip(&got) {
        assert_eq!(g.to_bits(), ref_bf16::round(r).to_bits());
    }
    Ok(())
}

#[test]
fn test_conf_cpu_support_upload_quant_all_bits_and_group_sizes() -> Result<()> {
    let ctx = CpuContext::open()?;
    let mut rng = Rng::new(0x5550_4C44);
    let (rows, cols) = (8_usize, 128_usize);
    let w = rng.normal(rows * cols, 0.2);

    for bits in SUPPORTED_BITS {
        for gs in SUPPORTED_GROUP_SIZES {
            let q = AffineQuant::quantize(&w, rows, cols, bits, gs)?;
            let uploaded = support::upload_quant(&ctx, &q)?;
            assert_eq!(uploaded.out_dim, rows as u32);
            assert_eq!(uploaded.in_dim, cols as u32);
            assert_eq!(uploaded.bits, bits);
            assert_eq!(uploaded.group_size, gs);
            assert_eq!(uploaded.w_q.as_bytes()?, q.packed());
            assert_eq!(uploaded.scales.to_vec::<u16>()?, q.scales_bits());
            assert_eq!(uploaded.biases.to_vec::<u16>()?, q.biases_bits());
            assert_eq!(
                uploaded.memory_bytes(),
                q.packed().len() + q.scales_bits().len() * 2 + q.biases_bits().len() * 2
            );
        }
    }
    Ok(())
}

#[test]
fn test_conf_cpu_quant_weight_slice_rows_view_valid_and_bounds() -> Result<()> {
    let ctx = CpuContext::open()?;
    let q = AffineQuant::random(&mut Rng::new(10), 16, 128, 4, 64, 0.2)?;
    let w = support::upload_quant(&ctx, &q)?;

    for prefix in [1_u32, 7, 16] {
        let view = w.slice_rows_view(prefix)?;
        assert_eq!(view.out_dim, prefix);
        assert_eq!(view.in_dim, 128);
        assert_eq!(view.w_q.len_bytes(), prefix as usize * 128 * 4 / 8);
        assert_eq!(view.scales.len_bytes(), prefix as usize * (128 / 64) * 2);
        assert_eq!(view.biases.len_bytes(), prefix as usize * (128 / 64) * 2);
    }

    assert!(matches!(
        w.slice_rows_view(0),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        w.slice_rows_view(17),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn test_conf_cpu_quant_weight_concat_rows_parity_and_mismatch_errors() -> Result<()> {
    let ctx = CpuContext::open()?;
    let mut rng = Rng::new(20);
    let q1 = AffineQuant::random(&mut rng, 4, 128, 4, 64, 0.2)?;
    let q2 = AffineQuant::random(&mut rng, 6, 128, 4, 64, 0.2)?;
    let q3 = AffineQuant::random(&mut rng, 2, 128, 4, 64, 0.2)?;
    let w1 = support::upload_quant(&ctx, &q1)?;
    let w2 = support::upload_quant(&ctx, &q2)?;
    let w3 = support::upload_quant(&ctx, &q3)?;

    let fused = QuantWeight::concat_rows(&ctx, &[&w1, &w2, &w3])?;
    assert_eq!(fused.out_dim, 12);
    assert_eq!(fused.in_dim, 128);
    let mut expected_w = Vec::new();
    expected_w.extend_from_slice(q1.packed());
    expected_w.extend_from_slice(q2.packed());
    expected_w.extend_from_slice(q3.packed());
    assert_eq!(fused.w_q.as_bytes()?, expected_w.as_slice());

    // Error paths: empty parts and mismatched bits/group_size/in_dim.
    assert!(matches!(
        QuantWeight::concat_rows(&ctx, &[]),
        Err(BackendError::InvalidArgs { .. })
    ));
    let w_diff_bits =
        support::upload_quant(&ctx, &AffineQuant::random(&mut rng, 4, 128, 6, 64, 0.2)?)?;
    assert!(matches!(
        QuantWeight::concat_rows(&ctx, &[&w1, &w_diff_bits]),
        Err(BackendError::InvalidArgs { .. })
    ));
    let w_diff_gs =
        support::upload_quant(&ctx, &AffineQuant::random(&mut rng, 4, 128, 4, 32, 0.2)?)?;
    assert!(matches!(
        QuantWeight::concat_rows(&ctx, &[&w1, &w_diff_gs]),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn test_conf_cpu_quant_weight_compact_rows_permutation_and_errors() -> Result<()> {
    let ctx = CpuContext::open()?;
    let q = AffineQuant::random(&mut Rng::new(30), 10, 128, 6, 64, 0.2)?;
    let w = support::upload_quant(&ctx, &q)?;

    let keep = [9_u32, 2, 2, 0, 5];
    let compacted = w.compact_rows(&ctx, &keep)?;
    assert_eq!(compacted.out_dim, keep.len() as u32);
    let row_bytes = 128 * 6 / 8;
    let src_bytes = q.packed();
    let got_bytes = compacted.w_q.as_bytes()?;
    for (dst_row, &src_row) in keep.iter().enumerate() {
        let s = src_row as usize * row_bytes;
        let d = dst_row * row_bytes;
        assert_eq!(&got_bytes[d..d + row_bytes], &src_bytes[s..s + row_bytes]);
    }

    assert!(matches!(
        w.compact_rows(&ctx, &[]),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        w.compact_rows(&ctx, &[0, 10]),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn test_conf_cpu_quant_weight_from_bf16_bytes_4b_8b_and_errors() -> Result<()> {
    let ctx = CpuContext::open()?;
    let mut rng = Rng::new(40);
    let (rows, cols) = (8_usize, 128_usize);
    let raw = rng.normal(rows * cols, 0.25);
    let bf16_u16 = ref_bf16::to_bits(&raw);
    let bf16_bytes: Vec<u8> = bf16_u16.iter().flat_map(|u| u.to_le_bytes()).collect();

    for bits in [4_u32, 8] {
        for gs in SUPPORTED_GROUP_SIZES {
            let qw = QuantWeight::from_bf16_bytes(&ctx, &bf16_bytes, rows, cols, bits, gs)?;
            assert_eq!(qw.out_dim, rows as u32);
            assert_eq!(qw.in_dim, cols as u32);
            assert_eq!(qw.bits, bits);
            assert_eq!(qw.group_size, gs);
            assert_eq!(qw.w_q.len_bytes(), rows * cols * bits as usize / 8);
        }
    }

    // Reject unsupported bits / group_size / truncated byte length.
    assert!(matches!(
        QuantWeight::from_bf16_bytes(&ctx, &bf16_bytes, rows, cols, 5, 64),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        QuantWeight::from_bf16_bytes(&ctx, &bf16_bytes[..16], rows, cols, 4, 64),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn test_conf_cpu_scratch_arena_alignment_checkpoint_rewind_and_exhaustion() -> Result<()> {
    let ctx = CpuContext::open()?;
    let mut arena = ScratchArena::new(&ctx, 1000, Placement::Host)?;
    assert_eq!(arena.capacity_bytes(), 1024);
    assert_eq!(arena.used_bytes(), 0);

    let s1 = arena.reserve(17)?;
    assert_eq!(s1.offset, 0);
    assert_eq!(s1.len_bytes, 17);
    assert_eq!(arena.checkpoint(), ARENA_ALIGN);

    let mark = arena.checkpoint();
    let s2 = arena.reserve(500)?;
    assert_eq!(s2.offset, ARENA_ALIGN);
    assert_eq!(arena.used_bytes(), 768);
    assert_eq!(arena.view(s2)?.len_bytes(), 500);

    // Rewind reuses slot space while keeping peak `used_bytes()`.
    arena.rewind_to(mark);
    let s3 = arena.reserve(100)?;
    assert_eq!(s3.offset, ARENA_ALIGN);
    assert_eq!(arena.used_bytes(), 768);

    // Exhaustion returns `BackendError::Allocation`.
    assert!(matches!(
        arena.reserve(1024),
        Err(BackendError::Allocation(_))
    ));

    arena.reset();
    assert_eq!(arena.used_bytes(), 0);
    assert_eq!(arena.checkpoint(), 0);
    Ok(())
}

#[test]
fn test_conf_cpu_device_buffer_slicing_fill_and_residency_lifecycle() -> Result<()> {
    let ctx = CpuContext::open()?;
    let mut buf = ctx.alloc_zeroed_buffer(64, Placement::Host)?;
    assert_eq!(buf.as_bytes()?, &[0_u8; 64]);

    ctx.fill_u32_buffer(&mut buf, 0xCAFE_BABE)?;
    assert_eq!(buf.to_vec::<u32>()?, vec![0xCAFE_BABE_u32; 16]);

    ctx.write_device_bytes_at(&mut buf, 8, &[1, 2, 3, 4])?;
    let mut rb = [0_u8; 4];
    ctx.read_device_bytes_at(&buf, 8, &mut rb)?;
    assert_eq!(rb, [1, 2, 3, 4]);

    // Out-of-bounds read/write/slice rejected cleanly.
    assert!(matches!(
        buf.slice(60, 8),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        ctx.write_device_bytes_at(&mut buf, 62, &[1, 2, 3, 4]),
        Err(BackendError::InvalidArgs { .. })
    ));

    let b2 = ctx.alloc_buffer(128, Placement::Host)?;
    let res = ctx.wire_buffers(&[&buf, &b2])?;
    assert_eq!(res.buffer_count(), 2);
    assert!(res.allocated_bytes() >= 192);
    drop(res);
    Ok(())
}

#[test]
fn test_conf_cpu_suite_arena_new_and_reserve_overflow() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    weights::should_return_allocation_error_on_arena_new_and_reserve_overflow(&ctx)
}

#[test]
fn test_conf_cpu_suite_reject_zero_group_size_and_overflow_in_slice_rows_view() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    weights::should_reject_zero_group_size_and_overflow_in_slice_rows_view(&ctx)
}

#[test]
fn test_conf_cpu_suite_reject_zero_compress_ratio_and_grid_overflow_in_ops() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    kernels::should_reject_zero_compress_ratio_and_grid_overflow_in_ops(&ctx)
}

#[test]
fn test_conf_cpu_suite_quantized_matmul_all_bits_groups_and_m_regimes() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    quant::should_match_reference_quantized_matmul_across_all_bits_groups_and_m_regimes(&ctx)
}

#[test]
fn test_conf_cpu_suite_replay_recurring_batch_new_inputs_and_bindings() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    quant::should_replay_recurring_batch_with_new_inputs_and_bindings(&ctx)
}

#[test]
fn test_conf_cpu_suite_requantize_8bit_to_6bit_4bit_3bit_accurately() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    weights::should_requantize_8bit_to_6bit_4bit_3bit_on_gpu_accurately(&ctx)
}

#[test]
fn test_conf_cpu_qmv_or_qmm_invalid_dims_and_undersized_buffers_rejected() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let q = AffineQuant::random(&mut Rng::new(60), 16, 128, 4, 64, 0.2)?;
    let w = support::upload_quant(&ctx, &q)?;
    let x = ctx.alloc_zeroed_buffer(128 * 2, Placement::Host)?;
    let y = ctx.alloc_zeroed_buffer(16 * 2, Placement::Host)?;
    let tiny = ctx.alloc_zeroed_buffer(4, Placement::Host)?;
    let mut batch = ctx.begin_batch()?;

    // m == 0
    assert!(matches!(
        pipes.qmv_or_qmm(&mut batch, x.view(), w.as_view(), y.view(), 0),
        Err(BackendError::InvalidArgs {
            kernel: "qmv_or_qmm",
            ..
        })
    ));
    // Unsupported bits == 5
    let mut bad_bits = w.as_view();
    bad_bits.bits = 5;
    assert!(matches!(
        pipes.qmv_or_qmm(&mut batch, x.view(), bad_bits, y.view(), 1),
        Err(BackendError::InvalidArgs { .. })
    ));
    // Unsupported group_size == 32 for Qwen4 linear qmv_or_qmm (requires 64 or 128)
    let mut bad_gs = w.as_view();
    bad_gs.group_size = 32;
    assert!(matches!(
        pipes.qmv_or_qmm(&mut batch, x.view(), bad_gs, y.view(), 1),
        Err(BackendError::InvalidArgs { .. })
    ));
    // Undersized x or y buffer
    assert!(matches!(
        pipes.qmv_or_qmm(&mut batch, tiny.view(), w.as_view(), y.view(), 1),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        pipes.qmv_or_qmm(&mut batch, x.view(), w.as_view(), tiny.view(), 1),
        Err(BackendError::InvalidArgs { .. })
    ));
    batch.commit_and_wait()?;
    Ok(())
}

#[test]
fn test_conf_cpu_requantize_rows_and_compress_batch_in_place_contracts() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(70);
    let mut w8 = support::upload_quant(&ctx, &AffineQuant::random(&mut rng, 16, 128, 8, 64, 0.2)?)?;
    let mut w4 = support::upload_quant(&ctx, &AffineQuant::random(&mut rng, 16, 128, 4, 64, 0.2)?)?;

    // Invalid bounds & target bits rejected.
    assert!(matches!(
        w8.requantize_rows(&ctx, &pipes, 4, 0),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        w8.requantize_rows(&ctx, &pipes, 4, 17),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        w8.requantize_rows(&ctx, &pipes, 5, 8),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Leading-rows partial requantize succeeds.
    let partial = w8.requantize_rows(&ctx, &pipes, 4, 8)?;
    assert_eq!(partial.out_dim, 8);
    assert_eq!(partial.bits, 4);

    // `compress_batch_in_place` updates only weights with `bits > target_bits`.
    let replaced = QuantWeight::compress_batch_in_place(&ctx, &pipes, &mut [&mut w8, &mut w4], 4)?;
    assert_eq!(replaced, 1);
    assert_eq!(w8.bits, 4);
    assert_eq!(w4.bits, 4);

    // Second pass replaces 0 weights.
    let replaced2 = QuantWeight::compress_batch_in_place(&ctx, &pipes, &mut [&mut w8, &mut w4], 4)?;
    assert_eq!(replaced2, 0);

    // Unsupported target_bits fails cleanly.
    assert!(matches!(
        QuantWeight::compress_batch_in_place(&ctx, &pipes, &mut [&mut w8], 2),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn test_conf_cpu_launch_tuning_prefer_narrow_qmv_boundaries() {
    let t = cpu_test_launch_tuning();
    assert!(t.prefer_narrow_qmv(512, 4096));
    assert!(t.prefer_narrow_qmv(1, 8192));
    assert!(!t.prefer_narrow_qmv(513, 4096));
    assert!(!t.prefer_narrow_qmv(512, 4095));

    let wide = LaunchTuning {
        narrow_qmv_max_n: 2048,
        narrow_qmv_min_k: 0,
        ..t
    };
    assert!(wide.prefer_narrow_qmv(2048, 0));
    assert!(!wide.prefer_narrow_qmv(2049, 4096));
}

#[test]
fn test_conf_cpu_mxfp_format_protection_policy_quantize_and_kld() -> Result<()> {
    assert_eq!(MxfpFormat::parse("native"), Some(MxfpFormat::Native));
    assert_eq!(MxfpFormat::parse("mxfp4"), Some(MxfpFormat::Mxfp4));
    assert_eq!(MxfpFormat::parse("mxfp8"), Some(MxfpFormat::Mxfp8));
    assert_eq!(MxfpFormat::parse("w4a8"), Some(MxfpFormat::Int4Row));
    assert_eq!(MxfpFormat::parse("bogus"), None);
    assert_eq!(MxfpFormat::Native.cols_alignment(), 1);
    assert_eq!(MxfpFormat::Mxfp4.cols_alignment(), 256);
    assert!(MxfpFormat::Mxfp4.is_4bit());
    assert!(MxfpFormat::Int4Row.is_4bit());
    assert!(!MxfpFormat::Mxfp8.is_4bit());

    // Protection policy
    assert!(!should_requantize_shared_tensor(
        "model.layers.0.self_attn.q_proj",
        512,
        2048,
        MxfpFormat::Native,
        false
    ));
    assert!(should_requantize_shared_tensor(
        "model.layers.0.self_attn.q_proj",
        512,
        2048,
        MxfpFormat::Mxfp4,
        false
    ));
    assert!(!should_requantize_shared_tensor(
        "model.layers.0.mlp.gate",
        256,
        2048,
        MxfpFormat::Mxfp4,
        false
    ));
    assert!(!should_requantize_shared_tensor(
        "lm_head",
        248_320,
        2048,
        MxfpFormat::Mxfp4,
        false
    ));
    assert!(should_requantize_shared_tensor(
        "lm_head",
        248_320,
        2048,
        MxfpFormat::Mxfp4,
        true
    ));

    // UE8M0 & FP4 E2M1 LUT + CPU MXFP4 quantizer roundtrip
    assert!((ue8m0_to_f32(127) - 1.0).abs() < 1e-7);
    assert!((ue8m0_to_f32(128) - 2.0).abs() < 1e-7);
    assert_eq!(FP4_E2M1_LUT[7], 6.0);
    assert_eq!(FP4_E2M1_LUT[15], -6.0);

    let data = Rng::new(88).normal(4 * 64, 0.5);
    let (packed, scales) = quantize_mxfp4_cpu(&data, 4, 64)?;
    assert_eq!(packed.len(), 4 * 32);
    assert_eq!(scales.len(), 4 * 2);
    assert!(quantize_mxfp4_cpu(&data, 4, 48).is_err());

    // Full-vocab KLD: identical logits -> KLD == 0.0 and top1 == true; mismatch -> KLD > 0.
    let (kld0, top0) = compute_full_vocab_kld(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]);
    assert!(kld0 < 1e-12 && top0);
    let (kld1, top1) = compute_full_vocab_kld(&[3.0, 1.0, 0.0], &[0.0, 1.0, 3.0]);
    assert!(kld1 > 0.5 && !top1);
    let (kld_nan, top_nan) = compute_full_vocab_kld(&[1.0], &[1.0, 2.0]);
    assert!(kld_nan.is_nan() && !top_nan);
    Ok(())
}

#[test]
fn test_conf_cpu_safetensors_repo_empty_invalid_and_missing_dir() -> Result<()> {
    let dir = tempfile::tempdir()?;
    // Missing directory returns error.
    assert!(SafetensorsRepo::open(&dir.path().join("nope")).is_err());

    // Valid empty shard opens cleanly with `is_empty() == true`.
    let empty_dir = dir.path().join("empty_shard");
    std::fs::create_dir_all(&empty_dir)?;
    let header = br#"{"__metadata__":{}}"#;
    let mut shard = (header.len() as u64).to_le_bytes().to_vec();
    shard.extend_from_slice(header);
    std::fs::write(empty_dir.join("model.safetensors"), shard)?;
    let repo = SafetensorsRepo::open(&empty_dir)?;
    assert!(repo.is_empty());

    // Corrupt header fails cleanly.
    let bad_dir = dir.path().join("bad_shard");
    std::fs::create_dir_all(&bad_dir)?;
    std::fs::write(bad_dir.join("model.safetensors"), b"\xFF\x00\x00\x00")?;
    assert!(SafetensorsRepo::open(&bad_dir).is_err());
    Ok(())
}

// ---------------------------------------------------------------------------
// macOS Apple Silicon Metal GPU conformance E2E tests (isolated from Linux CI)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod metal_e2e {
    use anyhow::Result;
    use qwen4_rs_conformance::{kernels, quant, support, weights};
    use qwen4_rs_reference::{AffineQuant, Rng};
    use tensa_metal::MetalContext;
    use tensa_qwen4_backend::Backend;

    #[test]
    fn test_conf_metal_support_bf16_and_upload_quant_roundtrip() -> Result<()> {
        let ctx = MetalContext::open()?;
        let vals = [0.0_f32, 1.5, -2.25, 42.0];
        let buf = support::bf16_buffer(&ctx, &vals)?;
        assert_eq!(support::read_bf16::<MetalContext>(&buf)?, vals);

        let q = AffineQuant::random(&mut Rng::new(7), 8, 128, 4, 64, 0.2)?;
        let w = support::upload_quant(&ctx, &q)?;
        assert_eq!(w.out_dim, 8);
        assert_eq!(w.in_dim, 128);
        assert_eq!(w.bits, 4);
        assert_eq!(w.group_size, 64);
        Ok(())
    }

    #[test]
    fn test_conf_metal_suite_arena_overflow() -> Result<()> {
        let ctx = MetalContext::open()?;
        weights::should_return_allocation_error_on_arena_new_and_reserve_overflow(&ctx)
    }

    #[test]
    fn test_conf_metal_suite_slice_rows_view_validation() -> Result<()> {
        let ctx = MetalContext::open()?;
        weights::should_reject_zero_group_size_and_overflow_in_slice_rows_view(&ctx)
    }

    #[test]
    fn test_conf_metal_suite_ops_invalid_args_and_grid_overflow() -> Result<()> {
        let ctx = MetalContext::open()?;
        kernels::should_reject_zero_compress_ratio_and_grid_overflow_in_ops(&ctx)
    }

    #[test]
    fn test_conf_metal_suite_quantized_matmul_all_regimes() -> Result<()> {
        let ctx = MetalContext::open()?;
        quant::should_match_reference_quantized_matmul_across_all_bits_groups_and_m_regimes(&ctx)
    }

    #[test]
    fn test_conf_metal_suite_replay_recurring_batch() -> Result<()> {
        let ctx = MetalContext::open()?;
        quant::should_replay_recurring_batch_with_new_inputs_and_bindings(&ctx)
    }

    #[test]
    fn test_conf_metal_suite_requantize_8b_to_6b_4b_3b() -> Result<()> {
        let ctx = MetalContext::open()?;
        weights::should_requantize_8bit_to_6bit_4bit_3bit_on_gpu_accurately(&ctx)
    }

    #[test]
    fn test_conf_metal_suite_compact_quant_rows_and_remap_sampler() -> Result<()> {
        let ctx = MetalContext::open()?;
        kernels::should_compact_quant_rows_and_remap_sampler_and_grammar_mask(&ctx)
    }

    #[test]
    fn test_conf_metal_suite_ple_4bit_vs_3bit_requantized_lookup() -> Result<()> {
        let ctx = MetalContext::open()?;
        kernels::should_match_4bit_ple_lookup_with_3bit_requantized_ple(&ctx)
    }

    #[test]
    fn test_conf_metal_suite_hc_gdn_qsa_and_argmax_parity() -> Result<()> {
        let ctx = MetalContext::open()?;
        kernels::should_match_reference_for_hc_gdn_qsa_and_argmax(&ctx)
    }
}
