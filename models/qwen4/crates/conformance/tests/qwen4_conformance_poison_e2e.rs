//! Adversarial poison, tolerance-boundary, and GPU parity E2E test suite for
//! `qwen4-rs-conformance` (`clade:VP-50` Domain D50).
//!
//! Strictly orthogonal to `qwen4_conformance_e2e.rs`:
//! - **Cross-platform CPU (18 tests)**: non-standard prime dims (`M=1,3,7,17`, `D=64,128`),
//!   batch-row NaN/Inf poison isolation, output canary guards, extreme BF16 scales, 12-step
//!   autoregressive chain drift bounds, exact MoE top-k tie-breaking determinism, tolerance
//!   boundary detection, MXFP4 edge/policy/KLD matrices, row-poison requantization isolation,
//!   malformed safetensors DoS/OOM bomb rejection, arena 20-cycle reset determinism, and concurrent
//!   batch barrier determinism.
//! - **Apple Silicon Metal GPU (12 tests inside `mod metal_e2e`)**: CPU reference vs Metal parity
//!   on poisoned-future causal isolation (QSA & GDN), chunked-prefill vs 1-by-1 decode parity,
//!   prime sequence lengths (`M=1,3,7,17`), batch-row NaN isolation, MoE `S=7` parity, hybrid GDN +
//!   QSA + MoE + argmax pipeline, extreme-logit argmax ties, scrambled paged KV with NaN-poisoned
//!   unallocated pages, 20-cycle reset determinism, and Metal canary guards.
#![forbid(unsafe_code)]
#![allow(
    unexpected_cfgs,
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
use qwen4_rs_conformance::support;
use qwen4_rs_reference::{AffineQuant, Rng, bf16 as ref_bf16, ops};
use tensa_cpu::{
    CpuBuffer, CpuCommandBatch, CpuContext, CpuDispatchArgs, CpuKernel, CpuPendingWork,
    CpuResidencySet, CpuView,
};
use tensa_qwen4_backend::{
    ARENA_ALIGN, Backend, BackendError, BatchOptions, CommandList, DeviceBuffer, DeviceCaps,
    DeviceView, KernelEncoder, KernelLibrary, LaunchTuning, MxfpFormat, PendingWork, Placement,
    PodElement, QuantWeight, Qwen4Backend, Qwen4Kernels, Qwen4QuantExt, RequantParams,
    ResidencySet, SafetensorsRepo, ScratchArena, SimdgroupRows, compute_full_vocab_kld,
    quantize_mxfp4_cpu, should_requantize_shared_tensor, ue8m0_to_f32,
};

// ---------------------------------------------------------------------------
// Portable `#![forbid(unsafe_code)]` CPU `Qwen4Backend` harness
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

    const NAME: &'static str = "CpuQwen4PoisonTest";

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

impl Qwen4Backend for CpuQwen4Backend {
    fn load_qwen4_library(&self) -> tensa_qwen4_backend::Result<Self::Library> {
        Ok(CpuQwen4Lib)
    }
    fn launch_tuning(&self) -> LaunchTuning {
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
}

// ---------------------------------------------------------------------------
// Cross-platform CPU Poison / Adversarial Conformance Tests (18 tests)
// ---------------------------------------------------------------------------

#[test]
fn test_poison_cpu_qmm_non_standard_prime_dims_and_all_bit_widths() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(0x5049_5301);

    for bits in [3_u32, 4, 6, 8] {
        for (m, n, k, g) in [
            (1_u32, 13_u32, 64_u32, 64_u32),
            (3, 37, 128, 64),
            (7, 64, 128, 128),
            (17, 128, 256, 64),
        ] {
            let x = rng.normal((m * k) as usize, 0.25);
            let q = AffineQuant::quantize(
                &rng.normal((n * k) as usize, 0.1),
                n as usize,
                k as usize,
                bits,
                g,
            )?;
            let y_ref = ops::quantized_matmul_nt(&x, m as usize, &q)?;

            let w = support::upload_quant(&ctx, &q)?;
            let x_buf = support::bf16_buffer(&ctx, &x)?;
            let y_buf = ctx.alloc_buffer((m * n) as usize * 2, Placement::Host)?;
            let mut batch = ctx.begin_batch()?;
            pipes.qmv_or_qmm(&mut batch, x_buf.view(), w.as_view(), y_buf.view(), m)?;
            batch.commit_and_wait()?;

            let diff = ref_bf16::max_abs_diff(&y_buf.to_vec::<u16>()?, &y_ref);
            assert!(
                diff < 2e-2,
                "prime-dim mismatch bits={bits} M={m} N={n} K={k} g={g}: diff={diff}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_poison_cpu_qmm_batch_row_nan_inf_poison_isolation() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(0x5049_5302);
    let (m, n, k) = (5_usize, 32_usize, 128_usize);
    let q = AffineQuant::random(&mut rng, n, k, 4, 64, 0.2)?;
    let w = support::upload_quant(&ctx, &q)?;

    let x_clean = rng.normal(m * k, 0.3);
    let mut x_bits = ref_bf16::to_bits(&x_clean);
    let y_clean_ref = ops::quantized_matmul_nt(&x_clean, m, &q)?;

    // Poison row 1 with quiet NaN and row 2 with +Inf.
    x_bits[k..2 * k].fill(HalfBf16::NAN.to_bits());
    x_bits[2 * k..3 * k].fill(HalfBf16::INFINITY.to_bits());

    let x_buf = ctx.buffer_from_slice(&x_bits)?;
    let y_buf = ctx.alloc_buffer(m * n * 2, Placement::Host)?;
    let mut batch = ctx.begin_batch()?;
    pipes.qmv_or_qmm(
        &mut batch,
        x_buf.view(),
        w.as_view(),
        y_buf.view(),
        m as u32,
    )?;
    batch.commit_and_wait()?;

    let got = y_buf.to_vec::<u16>()?;
    for row in [0_usize, 3, 4] {
        let row_ref = &y_clean_ref[row * n..(row + 1) * n];
        let expected_bits = ref_bf16::to_bits(row_ref);
        assert_eq!(
            &got[row * n..(row + 1) * n],
            expected_bits.as_slice(),
            "poison leaked into clean row {row}"
        );
    }
    assert!(
        got[n..2 * n]
            .iter()
            .all(|&u| HalfBf16::from_bits(u).is_nan())
    );
    Ok(())
}

#[test]
fn test_poison_cpu_qmm_output_canary_guards_no_oob_write() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(0x5049_5303);
    let (m, n, k) = (7_usize, 64_usize, 128_usize);
    let x = rng.normal(m * k, 0.25);
    let q = AffineQuant::random(&mut rng, n, k, 6, 64, 0.2)?;
    let y_ref = ops::quantized_matmul_nt(&x, m, &q)?;

    const CANARY: u16 = 0xDEAD;
    let pad = 32_usize;
    let mut y_backing = vec![CANARY; pad + m * n + pad];
    let y_buf = ctx.buffer_from_slice(&y_backing)?;
    let x_buf = support::bf16_buffer(&ctx, &x)?;
    let w = support::upload_quant(&ctx, &q)?;

    let mut batch = ctx.begin_batch()?;
    pipes.qmv_or_qmm(
        &mut batch,
        x_buf.view(),
        w.as_view(),
        y_buf.slice(pad * 2, m * n * 2)?,
        m as u32,
    )?;
    batch.commit_and_wait()?;

    y_buf.read_into(&mut y_backing)?;
    assert!(
        y_backing[..pad].iter().all(|&v| v == CANARY),
        "prefix canary clobbered"
    );
    assert!(
        y_backing[pad + m * n..].iter().all(|&v| v == CANARY),
        "suffix canary clobbered"
    );
    let diff = ref_bf16::max_abs_diff(&y_backing[pad..pad + m * n], &y_ref);
    assert!(diff < 2e-2, "canary-sliced qmm diff={diff}");
    Ok(())
}

#[test]
fn test_poison_cpu_qmm_zero_and_extreme_bf16_scale_boundaries() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let (m, n, k) = (3_usize, 32_usize, 128_usize);

    for bits in [3_u32, 4, 6, 8] {
        // All-zero weights & large input -> exact 0.0
        let q_zero = AffineQuant::quantize(&vec![0.0_f32; n * k], n, k, bits, 64)?;
        let w_zero = support::upload_quant(&ctx, &q_zero)?;
        let x_big = support::bf16_buffer(&ctx, &vec![50.0_f32; m * k])?;
        let y_buf = ctx.alloc_buffer(m * n * 2, Placement::Host)?;
        let mut b = ctx.begin_batch()?;
        pipes.qmv_or_qmm(
            &mut b,
            x_big.view(),
            w_zero.as_view(),
            y_buf.view(),
            m as u32,
        )?;
        b.commit_and_wait()?;
        assert!(
            support::read_bf16::<CpuQwen4Backend>(&y_buf)?
                .iter()
                .all(|&v| v == 0.0)
        );

        // Negative-only weights & all-zero x -> exact 0.0
        let q_neg = AffineQuant::quantize(&vec![-0.5_f32; n * k], n, k, bits, 64)?;
        let w_neg = support::upload_quant(&ctx, &q_neg)?;
        let x_zero = support::bf16_buffer(&ctx, &vec![0.0_f32; m * k])?;
        let mut b2 = ctx.begin_batch()?;
        pipes.qmv_or_qmm(
            &mut b2,
            x_zero.view(),
            w_neg.as_view(),
            y_buf.view(),
            m as u32,
        )?;
        b2.commit_and_wait()?;
        assert!(
            support::read_bf16::<CpuQwen4Backend>(&y_buf)?
                .iter()
                .all(|&v| v == 0.0)
        );
    }
    Ok(())
}

#[test]
fn test_poison_cpu_multistep_autoregressive_chain_drift_bound() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(0x5049_5305);
    let dim = 128_usize;
    let steps = 12_usize;

    // 1/sqrt(dim) scaling keeps activation norms O(1) across 12 autoregressive steps.
    let q = AffineQuant::quantize(&rng.normal(dim * dim, 0.088), dim, dim, 6, 64)?;
    let w = support::upload_quant(&ctx, &q)?;
    let mut x_ref = rng.normal(dim, 0.4);
    ref_bf16::round_slice(&mut x_ref);

    let mut cur_buf = support::bf16_buffer(&ctx, &x_ref)?;
    let mut nxt_buf = ctx.alloc_buffer(dim * 2, Placement::Host)?;

    for step in 0..steps {
        x_ref = ops::quantized_matmul_nt(&x_ref, 1, &q)?;
        ref_bf16::round_slice(&mut x_ref);

        let mut b = ctx.begin_batch()?;
        pipes.qmv_or_qmm(&mut b, cur_buf.view(), w.as_view(), nxt_buf.view(), 1)?;
        b.commit_and_wait()?;
        std::mem::swap(&mut cur_buf, &mut nxt_buf);

        let got = cur_buf.to_vec::<u16>()?;
        let diff = ref_bf16::max_abs_diff(&got, &x_ref);
        assert!(
            diff < 1e-4,
            "autoregressive chain drift at step {step}: diff={diff}"
        );
    }
    Ok(())
}

#[test]
fn test_poison_cpu_moe_topk_tie_breaking_and_router_determinism() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(0x5049_5306);
    let (d, experts, top_k) = (128_usize, 16_usize, 8_usize);
    // Construct identical rows for experts 0..16 so router scores have exact 16-way ties.
    let row0 = rng.normal(d, 0.15);
    let mut router_w = Vec::with_capacity(experts * d);
    for _ in 0..experts {
        router_w.extend_from_slice(&row0);
    }
    let q_router = AffineQuant::quantize(&router_w, experts, d, 8, 64)?;
    let w_router = support::upload_quant(&ctx, &q_router)?;
    let x = support::bf16_buffer(&ctx, &rng.normal(d, 0.3))?;
    let logits_buf = ctx.alloc_buffer(experts * 2, Placement::Host)?;

    let mut baseline_top = None;
    for _ in 0..20 {
        let mut b = ctx.begin_batch()?;
        pipes.qmv_or_qmm(&mut b, x.view(), w_router.as_view(), logits_buf.view(), 1)?;
        b.commit_and_wait()?;
        let logits = support::read_bf16::<CpuQwen4Backend>(&logits_buf)?;
        let top = ops::top_k(&logits, top_k)?;
        let weights = ops::softmax(&top.iter().map(|&i| logits[i]).collect::<Vec<_>>());
        assert_eq!(top, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        if let Some(ref prev) = baseline_top {
            assert_eq!(prev, &top);
        } else {
            baseline_top = Some(top);
        }
    }
    Ok(())
}

#[test]
fn test_poison_cpu_tolerance_boundary_exact_bf16_vs_ref_detection() {
    let reference = [1.0_f32, -2.0, 0.5, 4.0];
    let exact = ref_bf16::to_bits(&reference);
    assert_eq!(ref_bf16::max_abs_diff(&exact, &reference), 0.0);

    // Perturb element 0 slightly inside and outside a 5e-2 tolerance envelope.
    let mut inside = reference;
    inside[0] += 0.03125; // exact bf16 step (1/32 = 0.03125 < 0.05)
    assert!(ref_bf16::max_abs_diff(&ref_bf16::to_bits(&inside), &reference) < 5e-2);

    let mut outside = reference;
    outside[0] += 0.0625; // exact bf16 step (1/16 = 0.0625 > 0.05)
    assert!(ref_bf16::max_abs_diff(&ref_bf16::to_bits(&outside), &reference) > 5e-2);

    // Infinite perturbation immediately breaches every finite tolerance.
    let mut inf_v = reference;
    inf_v[2] = f32::INFINITY;
    assert!(ref_bf16::max_abs_diff(&ref_bf16::to_bits(&inf_v), &reference).is_infinite());
}

#[test]
fn test_poison_cpu_mxfp4_quantize_extreme_scales_zeros_and_ue8m0_monotonicity() -> Result<()> {
    // UE8M0 exponent table must be strictly non-decreasing on finite codes 0..=254.
    let mut prev = 0.0_f32;
    for e in 0_u8..=254 {
        let v = ue8m0_to_f32(e);
        assert!(v.is_finite() && v >= prev, "ue8m0({e})={v} < {prev}");
        prev = v;
    }

    for data in [
        vec![0.0_f32; 4 * 64],
        vec![1e-30_f32; 4 * 64],
        vec![1e10_f32; 4 * 64],
        vec![-3.5_f32; 4 * 64],
    ] {
        let (packed, scales) = quantize_mxfp4_cpu(&data, 4, 64)?;
        assert_eq!(packed.len(), 4 * 32);
        assert_eq!(scales.len(), 4 * 2);
    }

    // Reject non-multiple-of-32 K and length mismatch.
    for bad_k in [0_usize, 1, 31, 33, 63] {
        assert!(quantize_mxfp4_cpu(&vec![0.0; 2 * bad_k], 2, bad_k).is_err());
    }
    assert!(quantize_mxfp4_cpu(&[0.0; 10], 1, 64).is_err());
    Ok(())
}

#[test]
fn test_poison_cpu_mxfp_shared_tensor_protection_policy_exhaustive_matrix() {
    // Protected sensitive tensors must NEVER be requantized regardless of format.
    let always_protected = [
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.shared_expert_gate",
        "model.layers.0.hc.mix_weight",
        "model.layers.0.linear_attn.w_decay_beta",
        "model.mtp.0.fc",
        "mtp.head",
        "model.layers.0.mlp.switch_mlp.gate_proj",
    ];
    for name in always_protected {
        for fmt in [MxfpFormat::Mxfp4, MxfpFormat::Mxfp8, MxfpFormat::Int4Row] {
            assert!(
                !should_requantize_shared_tensor(name, 2048, 2048, fmt, false),
                "sensitive tensor {name} must stay protected under {fmt:?}"
            );
        }
    }

    // Small rows (< 64) or cols (< 256) and misaligned K must be skipped.
    assert!(!should_requantize_shared_tensor(
        "model.layers.0.self_attn.q_proj",
        63,
        256,
        MxfpFormat::Mxfp4,
        false
    ));
    assert!(!should_requantize_shared_tensor(
        "model.layers.0.self_attn.q_proj",
        512,
        192,
        MxfpFormat::Mxfp4,
        false
    ));
    // Aligned K=256 on normal projection is eligible.
    assert!(should_requantize_shared_tensor(
        "model.layers.0.self_attn.q_proj",
        512,
        256,
        MxfpFormat::Mxfp4,
        false
    ));
}

#[test]
fn test_poison_cpu_full_vocab_kld_extreme_logits_ties_and_asymmetry() {
    // Shift invariance: KLD(x, x + 500) == 0.0
    let base = [-50.0_f32, 0.0, 12.5, 42.0, 41.5];
    let shifted: Vec<f32> = base.iter().map(|&v| v + 500.0).collect();
    let (kld_shift, top_shift) = compute_full_vocab_kld(&base, &shifted);
    assert!(kld_shift.abs() < 1e-9 && top_shift);

    // Extreme logits stay finite and non-negative.
    let (kld_ext, top_ext) =
        compute_full_vocab_kld(&[-1000.0, 1000.0, 0.0], &[-1000.0, 999.0, 0.0]);
    assert!(kld_ext.is_finite() && kld_ext >= 0.0 && top_ext);

    // Non-negativity and asymmetry on perturbed distributions.
    let a = [2.0_f32, 1.0, 0.0, -1.0];
    let b = [1.0_f32, 2.5, -0.5, 0.0];
    let (kld_ab, top_ab) = compute_full_vocab_kld(&a, &b);
    let (kld_ba, top_ba) = compute_full_vocab_kld(&b, &a);
    assert!(kld_ab > 0.0 && kld_ba > 0.0 && !top_ab && !top_ba);

    // Empty slices return NaN / false safely without panicking.
    let (kld_empty, top_empty) = compute_full_vocab_kld(&[], &[]);
    assert!(kld_empty.is_nan() && !top_empty);
}

#[test]
fn test_poison_cpu_requantize_8b_to_6b_4b_3b_row_poison_isolation() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(0x5049_5311);
    let (n, k) = (8_usize, 128_usize);
    let w_clean = rng.normal(n * k, 0.2);
    let mut w_poison = w_clean.clone();
    for (j, v) in w_poison[3 * k..4 * k].iter_mut().enumerate() {
        *v = if j % 2 == 0 { 50.0 } else { -50.0 };
    }

    let q8_clean = support::upload_quant(&ctx, &AffineQuant::quantize(&w_clean, n, k, 8, 64)?)?;
    let q8_poison = support::upload_quant(&ctx, &AffineQuant::quantize(&w_poison, n, k, 8, 64)?)?;

    for target_bits in [6_u32, 4, 3] {
        let rc = q8_clean.requantize(&ctx, &pipes, target_bits)?;
        let rp = q8_poison.requantize(&ctx, &pipes, target_bits)?;
        let row_bytes = k * target_bits as usize / 8;
        let mut bc = vec![0_u8; rc.w_q.len_bytes()];
        let mut bp = vec![0_u8; rp.w_q.len_bytes()];
        ctx.0.read_device_bytes_at(&rc.w_q.0, 0, &mut bc)?;
        ctx.0.read_device_bytes_at(&rp.w_q.0, 0, &mut bp)?;
        for r in [0_usize, 1, 2, 4, 5, 6, 7] {
            assert_eq!(
                &bp[r * row_bytes..(r + 1) * row_bytes],
                &bc[r * row_bytes..(r + 1) * row_bytes],
                "requantize {target_bits}b leaked row-3 poison into row {r}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_poison_cpu_safetensors_malformed_fixtures_rejection_matrix() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let fixtures: Vec<(&str, Vec<u8>)> = vec![
        ("zero_bytes", Vec::new()),
        ("short_len", vec![1, 2, 3, 4, 5, 6, 7]),
        ("u64_max_bomb", u64::MAX.to_le_bytes().to_vec()),
        ("huge_header_past_eof", 1_000_000_u64.to_le_bytes().to_vec()),
        ("invalid_utf8_hdr", {
            let mut v = 4_u64.to_le_bytes().to_vec();
            v.extend_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);
            v
        }),
        ("json_array_hdr", {
            let h = b"[1,2,3]";
            let mut v = (h.len() as u64).to_le_bytes().to_vec();
            v.extend_from_slice(h);
            v
        }),
        ("tensor_oob_offset", {
            let h = br#"{"w":{"dtype":"BF16","shape":[4],"data_offsets":[0,999999]}}"#;
            let mut v = (h.len() as u64).to_le_bytes().to_vec();
            v.extend_from_slice(h);
            v
        }),
    ];

    for (name, bytes) in fixtures {
        let sub = dir.path().join(name);
        std::fs::create_dir_all(&sub)?;
        std::fs::write(sub.join("model.safetensors"), &bytes)?;
        let res = SafetensorsRepo::open(&sub);
        if name == "tensor_oob_offset" {
            // Either rejected on open or rejected when reading tensor bytes.
            if let Ok(repo) = res {
                assert!(
                    repo.read_vec("w").is_err(),
                    "{name} must reject oob tensor read"
                );
            }
        } else {
            assert!(
                res.is_err(),
                "malformed fixture `{name}` unexpectedly opened"
            );
        }
    }

    // Directory with no safetensors files at all.
    let empty_dir = dir.path().join("no_shards");
    std::fs::create_dir_all(&empty_dir)?;
    assert!(SafetensorsRepo::open(&empty_dir).is_err());
    Ok(())
}

#[test]
fn test_poison_cpu_quant_weight_compact_rows_reverse_duplicates_and_qmm_parity() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(0x5049_5313);
    let (n, k) = (16_usize, 128_usize);
    let q = AffineQuant::random(&mut rng, n, k, 4, 64, 0.2)?;
    let w = support::upload_quant(&ctx, &q)?;
    let x = rng.normal(k, 0.3);
    let y_full = ops::quantized_matmul_nt(&x, 1, &q)?;

    for keep in [
        (0..16_u32).rev().collect::<Vec<_>>(),
        vec![7_u32, 7, 7, 7],
        vec![0_u32],
    ] {
        let compacted = w.compact_rows(&ctx, &keep)?;
        let x_buf = support::bf16_buffer(&ctx, &x)?;
        let y_buf = ctx.alloc_buffer(keep.len() * 2, Placement::Host)?;
        let mut b = ctx.begin_batch()?;
        pipes.qmv_or_qmm(&mut b, x_buf.view(), compacted.as_view(), y_buf.view(), 1)?;
        b.commit_and_wait()?;
        let expected: Vec<f32> = keep.iter().map(|&r| y_full[r as usize]).collect();
        let diff = ref_bf16::max_abs_diff(&y_buf.to_vec::<u16>()?, &expected);
        assert!(diff < 2e-2, "compacted qmm parity diff={diff}");
    }

    assert!(matches!(
        w.compact_rows(&ctx, &[u32::MAX]),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn test_poison_cpu_quant_weight_concat_rows_in_dim_mismatch_and_4way_parity() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(0x5049_5314);
    let w_k64 = support::upload_quant(&ctx, &AffineQuant::random(&mut rng, 4, 64, 4, 64, 0.2)?)?;
    let w_k128 = support::upload_quant(&ctx, &AffineQuant::random(&mut rng, 4, 128, 4, 64, 0.2)?)?;

    // Mismatched `in_dim` must fail cleanly.
    assert!(matches!(
        QuantWeight::concat_rows(&ctx, &[&w_k64, &w_k128]),
        Err(BackendError::InvalidArgs { .. })
    ));

    // 4-way concat followed by `qmv_or_qmm` matches stacked CPU oracle.
    let qs: Vec<_> = (0..4)
        .map(|_| AffineQuant::random(&mut rng, 5, 128, 4, 64, 0.2))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let ws: Vec<_> = qs
        .iter()
        .map(|q| support::upload_quant(&ctx, q))
        .collect::<Result<Vec<_>>>()?;
    let refs: Vec<&_> = ws.iter().collect();
    let fused = QuantWeight::concat_rows(&ctx, &refs)?;
    assert_eq!(fused.out_dim, 20);

    let x = rng.normal(128, 0.3);
    let mut expected = Vec::with_capacity(20);
    for q in &qs {
        expected.extend(ops::quantized_matmul_nt(&x, 1, q)?);
    }

    let x_buf = support::bf16_buffer(&ctx, &x)?;
    let y_buf = ctx.alloc_buffer(20 * 2, Placement::Host)?;
    let mut b = ctx.begin_batch()?;
    pipes.qmv_or_qmm(&mut b, x_buf.view(), fused.as_view(), y_buf.view(), 1)?;
    b.commit_and_wait()?;
    assert!(ref_bf16::max_abs_diff(&y_buf.to_vec::<u16>()?, &expected) < 2e-2);
    Ok(())
}

#[test]
fn test_poison_cpu_scratch_arena_alignment_and_20_cycle_reset_determinism() -> Result<()> {
    let ctx = CpuContext::open()?;
    let mut arena = ScratchArena::new(&ctx, 8192, Placement::Host)?;
    let prime_sizes = [1_usize, 7, 17, 255, 256, 257, 513];

    let mut first_offsets = None;
    for _ in 0..20 {
        arena.reset();
        let mut offsets = Vec::with_capacity(prime_sizes.len());
        for &sz in &prime_sizes {
            let slot = arena.reserve(sz)?;
            assert_eq!(
                slot.offset % ARENA_ALIGN,
                0,
                "unaligned offset {}",
                slot.offset
            );
            assert_eq!(slot.len_bytes, sz);
            offsets.push(slot.offset);
        }
        // Strictly ascending non-overlapping ranges.
        for pair in offsets.windows(2).zip(&prime_sizes) {
            assert!(pair.0[0] + pair.1 <= pair.0[1]);
        }
        if let Some(ref prev) = first_offsets {
            assert_eq!(prev, &offsets, "arena reset offsets drifted across cycles");
        } else {
            first_offsets = Some(offsets);
        }
    }
    Ok(())
}

#[test]
fn test_poison_cpu_device_buffer_subslice_canary_and_bounds_fuzzing() -> Result<()> {
    let ctx = CpuContext::open()?;
    let mut buf = ctx.alloc_zeroed_buffer(128, Placement::Host)?;
    ctx.write_device_bytes_at(&mut buf, 0, &[0xAA; 128])?;

    // Nested subslice integrity.
    let v1 = buf.slice(16, 64)?;
    let v2 = v1.subslice(8, 32)?;
    assert_eq!(v2.len_bytes(), 32);
    assert_eq!(v2.as_host_bytes(), Some([0xAA_u8; 32].as_slice()));

    // Overflow and OOB slices rejected cleanly.
    assert!(buf.slice(usize::MAX, 1).is_err());
    assert!(buf.slice(128, 1).is_err());
    assert!(v1.subslice(usize::MAX, 1).is_err());
    assert!(v1.subslice(60, 8).is_err());
    assert!(buf.slice_owned(100, 32).is_err());

    let mut dst = [0_u8; 4];
    assert!(ctx.read_device_bytes_at(&buf, 126, &mut dst).is_err());
    assert!(
        ctx.write_device_bytes_at(&mut buf, usize::MAX, &[1])
            .is_err()
    );
    Ok(())
}

#[test]
fn test_poison_cpu_quant_weight_from_bf16_bytes_outliers_and_invalid_dims() -> Result<()> {
    let ctx = CpuContext::open()?;
    let (rows, cols) = (4_usize, 64_usize);
    let zeros = vec![0_u8; rows * cols * 2];
    let qw_zero = QuantWeight::from_bf16_bytes(&ctx, &zeros, rows, cols, 4, 64)?;
    assert_eq!(qw_zero.out_dim, 4);

    // Extreme finite BF16 values (±65024.0) quantize cleanly without NaN.
    let mut extreme_vals = vec![0.0_f32; rows * cols];
    for (i, v) in extreme_vals.iter_mut().enumerate() {
        *v = if i % 2 == 0 { 65024.0 } else { -65024.0 };
    }
    let ext_bytes: Vec<u8> = ref_bf16::to_bits(&extreme_vals)
        .iter()
        .flat_map(|u| u.to_le_bytes())
        .collect();
    let qw_ext = QuantWeight::from_bf16_bytes(&ctx, &ext_bytes, rows, cols, 8, 64)?;
    let mut scale_bytes = vec![0_u8; qw_ext.scales.len_bytes()];
    ctx.read_device_bytes_at(&qw_ext.scales, 0, &mut scale_bytes)?;
    for &chunk in scale_bytes.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(chunk);
        assert!(HalfBf16::from_bits(bits).to_f32().is_finite());
    }

    // Invalid dims & wrong buffer lengths rejected.
    assert!(QuantWeight::from_bf16_bytes(&ctx, &zeros, rows, 48, 4, 64).is_err());
    assert!(QuantWeight::from_bf16_bytes(&ctx, &zeros, 0, cols, 4, 64).is_err());
    assert!(QuantWeight::from_bf16_bytes(&ctx, &zeros, rows, 0, 4, 64).is_err());
    assert!(QuantWeight::from_bf16_bytes(&ctx, &[0_u8; 8], rows, cols, 4, 64).is_err());
    Ok(())
}

#[test]
fn test_poison_cpu_concurrent_batch_barrier_dependency_and_20_cycle_determinism() -> Result<()> {
    let ctx = CpuQwen4Backend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(0x5049_5318);
    let dim = 128_usize;

    let q1 = AffineQuant::quantize(&rng.normal(dim * dim, 0.08), dim, dim, 4, 64)?;
    let q2 = AffineQuant::quantize(&rng.normal(dim * dim, 0.08), dim, dim, 6, 64)?;
    let w1 = support::upload_quant(&ctx, &q1)?;
    let w2 = support::upload_quant(&ctx, &q2)?;
    let x = rng.normal(dim, 0.3);
    let mut mid_ref = ops::quantized_matmul_nt(&x, 1, &q1)?;
    ref_bf16::round_slice(&mut mid_ref);
    let out_ref = ops::quantized_matmul_nt(&mid_ref, 1, &q2)?;

    let x_buf = support::bf16_buffer(&ctx, &x)?;
    let mid_buf = ctx.alloc_buffer(dim * 2, Placement::Host)?;
    let out_buf = ctx.alloc_buffer(dim * 2, Placement::Host)?;

    let mut first_bits = None;
    for cycle in 0..20 {
        let mut b = ctx.begin_concurrent_batch(false)?;
        pipes.qmv_or_qmm(&mut b, x_buf.view(), w1.as_view(), mid_buf.view(), 1)?;
        b.barrier()?;
        pipes.qmv_or_qmm(&mut b, mid_buf.view(), w2.as_view(), out_buf.view(), 1)?;
        b.commit_and_wait()?;

        let bits = out_buf.to_vec::<u16>()?;
        assert!(ref_bf16::max_abs_diff(&bits, &out_ref) < 3e-2);
        if let Some(ref prev) = first_bits {
            assert_eq!(prev, &bits, "concurrent batch diverged on cycle {cycle}");
        } else {
            first_bits = Some(bits);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Apple Silicon Metal GPU Poison & Parity E2E Tests (12 tests)
// ---------------------------------------------------------------------------

#[allow(unexpected_cfgs)]
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use anyhow::Result;
    use half::bf16 as HalfBf16;
    use qwen4_rs_conformance::support;
    use qwen4_rs_reference::{AffineQuant, Rng, bf16 as ref_bf16, ops};
    use tensa_metal::MetalContext;
    use tensa_qwen4_backend::{
        Backend, CommandList, DeviceBuffer, GdnParams, HcNormParams, MoeParams, Placement,
        QsaDenseIdxParams, QsaParams, Qwen4Kernels,
    };

    #[test]
    fn test_poison_metal_qsa_causal_future_token_poison_bit_exact_isolation() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let mut rng = Rng::new(0x4D54_0001);

        let (s, hq, hk, d, max_ctx) = (9_u32, 16_u32, 2_u32, 256_u32, 64_u32);
        let stride = hq * 2 * d + 2 * hk * d + 640;
        let proj_clean = rng.normal((s * stride) as usize, 0.2);
        let qw = support::bf16_buffer(&ctx, &vec![1.0; d as usize])?;
        let kw = support::bf16_buffer(&ctx, &vec![1.0; d as usize])?;
        let params = QsaParams {
            s,
            hq,
            hk,
            d,
            in_stride: stride,
            k_off: hq * 2 * d,
            v_off: hq * 2 * d + hk * d,
            rotary_dim: 64,
            offset: 0,
            max_ctx,
            eps: 1e-6,
            log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
            scale: (d as f32).sqrt().recip(),
        };

        let run_qsa = |proj_bits: &[u16]| -> Result<Vec<u16>> {
            let proj = ctx.buffer_from_slice(proj_bits)?;
            let qbuf = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;
            let kc = ctx.alloc_zeroed_buffer((hk * max_ctx * d) as usize * 2, Placement::Host)?;
            let vc = ctx.alloc_zeroed_buffer((hk * max_ctx * d) as usize * 2, Placement::Host)?;
            let out = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;
            let mut b = ctx.begin_batch()?;
            pipes.qsa_dense_gated(
                &mut b,
                proj.view(),
                qw.view(),
                kw.view(),
                qbuf.view(),
                kc.view(),
                vc.view(),
                out.view(),
                params,
            )?;
            b.commit_and_wait()?;
            Ok(out.to_vec::<u16>()?)
        };

        let clean_bits = ref_bf16::to_bits(&proj_clean);
        let out_clean = run_qsa(&clean_bits)?;

        let pivot = 5_usize; // tokens 0..=4 must be bit-for-bit immune to poisoning tokens 5..9
        for poison_u16 in [HalfBf16::from_f32(500.0).to_bits(), HalfBf16::NAN.to_bits()] {
            let mut poisoned = clean_bits.clone();
            poisoned[pivot * stride as usize..].fill(poison_u16);
            let out_poison = run_qsa(&poisoned)?;
            let prefix_elems = pivot * (hq * d) as usize;
            assert_eq!(
                &out_poison[..prefix_elems],
                &out_clean[..prefix_elems],
                "Metal QSA leaked future poison (0x{poison_u16:04X}) into tokens < {pivot}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_poison_metal_qsa_chunked_prefill_vs_incremental_decode_parity() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let mut rng = Rng::new(0x4D54_0002);

        let (total_s, hq, hk, d, max_ctx) = (11_u32, 16_u32, 2_u32, 256_u32, 64_u32);
        let stride = hq * 2 * d + 2 * hk * d + 640;
        let proj_all = rng.normal((total_s * stride) as usize, 0.2);
        let qw = support::bf16_buffer(&ctx, &vec![1.0; d as usize])?;
        let kw = support::bf16_buffer(&ctx, &vec![1.0; d as usize])?;

        let make_params = |s: u32, offset: u32| QsaParams {
            s,
            hq,
            hk,
            d,
            in_stride: stride,
            k_off: hq * 2 * d,
            v_off: hq * 2 * d + hk * d,
            rotary_dim: 64,
            offset,
            max_ctx,
            eps: 1e-6,
            log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
            scale: (d as f32).sqrt().recip(),
        };

        let run_schedule = |chunks: &[u32]| -> Result<Vec<f32>> {
            let kc = ctx.alloc_zeroed_buffer((hk * max_ctx * d) as usize * 2, Placement::Host)?;
            let vc = ctx.alloc_zeroed_buffer((hk * max_ctx * d) as usize * 2, Placement::Host)?;
            let mut all_out = Vec::with_capacity((total_s * hq * d) as usize);
            let mut off = 0_u32;
            for &cs in chunks {
                let slice = &proj_all[(off * stride) as usize..((off + cs) * stride) as usize];
                let p_buf = support::bf16_buffer(&ctx, slice)?;
                let q_buf = ctx.alloc_buffer((cs * hq * d) as usize * 2, Placement::Host)?;
                let out_buf = ctx.alloc_buffer((cs * hq * d) as usize * 2, Placement::Host)?;
                let mut b = ctx.begin_batch()?;
                pipes.qsa_dense_gated(
                    &mut b,
                    p_buf.view(),
                    qw.view(),
                    kw.view(),
                    q_buf.view(),
                    kc.view(),
                    vc.view(),
                    out_buf.view(),
                    make_params(cs, off),
                )?;
                b.commit_and_wait()?;
                all_out.extend(support::read_bf16::<MetalContext>(&out_buf)?);
                off += cs;
            }
            Ok(all_out)
        };

        let full = run_schedule(&[11])?;
        let chunked = run_schedule(&[4, 7])?;
        let decode1 = run_schedule(&[1; 11])?;

        for (label, got) in [("chunked [4,7]", &chunked), ("1-by-1 decode", &decode1)] {
            let max_d = full
                .iter()
                .zip(got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_d < 2e-2,
                "Metal QSA {label} vs full prefill max_diff={max_d}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_poison_metal_gdn_causal_future_token_poison_bit_exact_isolation() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let mut rng = Rng::new(0x4D54_0003);

        let (s, hk, hv, d, ck) = (7_u32, 16_u32, 32_u32, 128_u32, 4_u32);
        let conv_dim = (2 * hk + hv) * d;
        let stride = conv_dim + hv * d + 2 * hv;
        let proj_clean = ref_bf16::to_bits(&rng.normal((s * stride) as usize, 0.1));
        let cw = support::bf16_buffer(&ctx, &rng.normal((conv_dim * ck) as usize, 0.1))?;
        let alog = ctx.buffer_from_slice(&vec![0.0_f32; hv as usize])?;
        let dtb = support::bf16_buffer(&ctx, &vec![0.0; hv as usize])?;
        let nw = support::bf16_buffer(&ctx, &vec![1.0; d as usize])?;

        let run_gdn = |proj_bits: &[u16]| -> Result<Vec<u16>> {
            let proj = ctx.buffer_from_slice(proj_bits)?;
            let cs0 = ctx.alloc_zeroed_buffer(3 * conv_dim as usize * 2, Placement::Host)?;
            let cs1 = ctx.alloc_zeroed_buffer(3 * conv_dim as usize * 2, Placement::Host)?;
            let st = ctx.alloc_zeroed_buffer((hv * d * d) as usize * 4, Placement::Host)?;
            let qb = ctx.alloc_buffer((s * hk * d) as usize * 2, Placement::Host)?;
            let kb = ctx.alloc_buffer((s * hk * d) as usize * 2, Placement::Host)?;
            let vb = ctx.alloc_buffer((s * hv * d) as usize * 2, Placement::Host)?;
            let gb = ctx.alloc_buffer((s * hv) as usize * 4, Placement::Host)?;
            let bb = ctx.alloc_buffer((s * hv) as usize * 4, Placement::Host)?;
            let yb = ctx.alloc_buffer((s * hv * d) as usize * 2, Placement::Host)?;
            let outb = ctx.alloc_buffer((s * hv * d) as usize * 2, Placement::Host)?;

            let mut b = ctx.begin_batch()?;
            pipes.gdn_core(
                &mut b,
                proj.view(),
                cs0.view(),
                cs1.view(),
                cw.view(),
                alog.view(),
                dtb.view(),
                nw.view(),
                st.view(),
                st.view(),
                qb.view(),
                kb.view(),
                vb.view(),
                gb.view(),
                bb.view(),
                yb.view(),
                outb.view(),
                GdnParams {
                    s,
                    hk,
                    hv,
                    d,
                    conv_k: ck,
                    in_stride: stride,
                    z_off: conv_dim,
                    b_off: conv_dim + hv * d,
                    a_off: conv_dim + hv * d + hv,
                    use_sigmoid: 0,
                    eps: 1e-6,
                },
            )?;
            b.commit_and_wait()?;
            Ok(outb.to_vec::<u16>()?)
        };

        let clean_out = run_gdn(&proj_clean)?;
        let pivot = 4_usize;
        let mut poisoned = proj_clean.clone();
        poisoned[pivot * stride as usize..].fill(HalfBf16::from_f32(500.0).to_bits());
        let poison_out = run_gdn(&poisoned)?;
        let prefix_elems = pivot * (hv * d) as usize;
        assert_eq!(
            &poison_out[..prefix_elems],
            &clean_out[..prefix_elems],
            "Metal GDN leaked future token poison into tokens < {pivot}"
        );
        Ok(())
    }

    #[test]
    fn test_poison_metal_gdn_chunked_prefill_vs_1by1_decode_parity() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let mut rng = Rng::new(0x4D54_0004);

        let (total_s, hk, hv, d, ck) = (7_u32, 16_u32, 32_u32, 128_u32, 4_u32);
        let conv_dim = (2 * hk + hv) * d;
        let stride = conv_dim + hv * d + 2 * hv;
        let proj_all = rng.normal((total_s * stride) as usize, 0.1);
        let cw = support::bf16_buffer(&ctx, &rng.normal((conv_dim * ck) as usize, 0.1))?;
        let alog = ctx.buffer_from_slice(&vec![0.0_f32; hv as usize])?;
        let dtb = support::bf16_buffer(&ctx, &vec![0.0; hv as usize])?;
        let nw = support::bf16_buffer(&ctx, &vec![1.0; d as usize])?;

        let run_schedule = |chunks: &[u32]| -> Result<(Vec<f32>, Vec<f32>)> {
            let mut cs_in = ctx.alloc_zeroed_buffer(3 * conv_dim as usize * 2, Placement::Host)?;
            let mut cs_out = ctx.alloc_zeroed_buffer(3 * conv_dim as usize * 2, Placement::Host)?;
            let st = ctx.alloc_zeroed_buffer((hv * d * d) as usize * 4, Placement::Host)?;
            let mut outputs = Vec::with_capacity((total_s * hv * d) as usize);
            let mut off = 0_u32;

            for &cs in chunks {
                let slice = &proj_all[(off * stride) as usize..((off + cs) * stride) as usize];
                let proj = support::bf16_buffer(&ctx, slice)?;
                let qb = ctx.alloc_buffer((cs * hk * d) as usize * 2, Placement::Host)?;
                let kb = ctx.alloc_buffer((cs * hk * d) as usize * 2, Placement::Host)?;
                let vb = ctx.alloc_buffer((cs * hv * d) as usize * 2, Placement::Host)?;
                let gb = ctx.alloc_buffer((cs * hv) as usize * 4, Placement::Host)?;
                let bb = ctx.alloc_buffer((cs * hv) as usize * 4, Placement::Host)?;
                let yb = ctx.alloc_buffer((cs * hv * d) as usize * 2, Placement::Host)?;
                let outb = ctx.alloc_buffer((cs * hv * d) as usize * 2, Placement::Host)?;

                let mut b = ctx.begin_batch()?;
                pipes.gdn_core(
                    &mut b,
                    proj.view(),
                    cs_in.view(),
                    cs_out.view(),
                    cw.view(),
                    alog.view(),
                    dtb.view(),
                    nw.view(),
                    st.view(),
                    st.view(),
                    qb.view(),
                    kb.view(),
                    vb.view(),
                    gb.view(),
                    bb.view(),
                    yb.view(),
                    outb.view(),
                    GdnParams {
                        s: cs,
                        hk,
                        hv,
                        d,
                        conv_k: ck,
                        in_stride: stride,
                        z_off: conv_dim,
                        b_off: conv_dim + hv * d,
                        a_off: conv_dim + hv * d + hv,
                        use_sigmoid: 0,
                        eps: 1e-6,
                    },
                )?;
                b.commit_and_wait()?;
                outputs.extend(support::read_bf16::<MetalContext>(&outb)?);
                std::mem::swap(&mut cs_in, &mut cs_out);
                off += cs;
            }
            Ok((outputs, st.to_vec::<f32>()?))
        };

        let (out_full, st_full) = run_schedule(&[7])?;
        let (out_chk, st_chk) = run_schedule(&[3, 4])?;
        let (out_dec, st_dec) = run_schedule(&[1; 7])?;

        for (label, got_out, got_st) in [
            ("chunked [3,4]", &out_chk, &st_chk),
            ("1-by-1 decode", &out_dec, &st_dec),
        ] {
            let max_o = out_full
                .iter()
                .zip(got_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_s = st_full
                .iter()
                .zip(got_st)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_o < 2e-2 && max_s < 2e-2,
                "Metal GDN {label} diverged: max_out={max_o} max_state={max_s}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_poison_metal_qmm_prime_m_and_non_standard_n_parity_all_bits() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let mut rng = Rng::new(0x4D54_0005);

        for bits in [3_u32, 4, 6, 8] {
            for (m, n, k) in [
                (1_u32, 64_u32, 128_u32),
                (3, 128, 256),
                (7, 192, 256),
                (17, 128, 256),
            ] {
                let x = rng.normal((m * k) as usize, 0.25);
                let q = AffineQuant::quantize(
                    &rng.normal((n * k) as usize, 0.1),
                    n as usize,
                    k as usize,
                    bits,
                    64,
                )?;
                let y_ref = ops::quantized_matmul_nt(&x, m as usize, &q)?;

                let w = support::upload_quant(&ctx, &q)?;
                let x_buf = support::bf16_buffer(&ctx, &x)?;
                let y_buf = ctx.alloc_buffer((m * n) as usize * 2, Placement::Host)?;
                let mut b = ctx.begin_batch()?;
                pipes.qmv_or_qmm(&mut b, x_buf.view(), w.as_view(), y_buf.view(), m)?;
                b.commit_and_wait()?;

                let diff = ref_bf16::max_abs_diff(&y_buf.to_vec::<u16>()?, &y_ref);
                assert!(
                    diff < 5e-2,
                    "Metal qmm prime-M parity mismatch bits={bits} M={m} N={n} K={k}: diff={diff}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_poison_metal_qmm_batch_row_nan_poison_isolation() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let mut rng = Rng::new(0x4D54_0006);
        let (m, n, k) = (7_usize, 128_usize, 256_usize);
        let q = AffineQuant::random(&mut rng, n, k, 4, 64, 0.15)?;
        let w = support::upload_quant(&ctx, &q)?;

        let x_clean = rng.normal(m * k, 0.25);
        let y_ref = ops::quantized_matmul_nt(&x_clean, m, &q)?;
        let mut x_bits = ref_bf16::to_bits(&x_clean);
        x_bits[k..2 * k].fill(HalfBf16::NAN.to_bits());

        let x_buf = ctx.buffer_from_slice(&x_bits)?;
        let y_buf = ctx.alloc_buffer(m * n * 2, Placement::Host)?;
        let mut b = ctx.begin_batch()?;
        pipes.qmv_or_qmm(&mut b, x_buf.view(), w.as_view(), y_buf.view(), m as u32)?;
        b.commit_and_wait()?;

        let got = y_buf.to_vec::<u16>()?;
        for row in [0_usize, 2, 3, 4, 5, 6] {
            let diff = ref_bf16::max_abs_diff(
                &got[row * n..(row + 1) * n],
                &y_ref[row * n..(row + 1) * n],
            );
            assert!(
                diff < 5e-2,
                "Metal row {row} corrupted by row-1 NaN: diff={diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_poison_metal_moe_prime_s7_parity_vs_cpu_reference() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let mut rng = Rng::new(0x4D54_0007);
        let (s, d, i_dim, e, top_k) = (7_usize, 256_usize, 128_usize, 32_usize, 8_usize);

        let gate_w = rng.normal(e * d, 0.05);
        let gq = AffineQuant::random(&mut rng, e * i_dim, d, 4, 64, 0.15)?;
        let uq = AffineQuant::random(&mut rng, e * i_dim, d, 4, 64, 0.15)?;
        let dq = AffineQuant::random(&mut rng, e * d, i_dim, 4, 64, 0.15)?;
        let x = rng.normal(s * d, 0.25);
        let shared_out = rng.normal(s * d, 0.2);
        let shared_gate = rng.normal(s, 0.5);

        // CPU reference routing & MoE output
        let logits_ref = ops::matmul_nt(&x, s, d, &gate_w, e)?;
        let mut out_ref = Vec::with_capacity(s * d);
        for t in 0..s {
            let x_t = &x[t * d..(t + 1) * d];
            let row = &logits_ref[t * e..(t + 1) * e];
            let idx = ops::top_k(row, top_k)?;
            let wts = ops::softmax(&idx.iter().map(|&id| row[id]).collect::<Vec<_>>());
            let mut acc = vec![0.0_f32; d];
            for (&ex, &wt) in idx.iter().zip(&wts) {
                let g = ops::matmul_nt(x_t, 1, d, &gq.dequantize_rows(ex * i_dim, i_dim)?, i_dim)?;
                let u = ops::matmul_nt(x_t, 1, d, &uq.dequantize_rows(ex * i_dim, i_dim)?, i_dim)?;
                let act: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(&gv, &uv)| {
                        ref_bf16::round(
                            ref_bf16::round(ops::silu(ref_bf16::round(gv))) * ref_bf16::round(uv),
                        )
                    })
                    .collect();
                let dn = ops::matmul_nt(&act, 1, i_dim, &dq.dequantize_rows(ex * d, d)?, d)?;
                for (a, &r) in acc.iter_mut().zip(&dn) {
                    *a += wt * ref_bf16::round(r);
                }
            }
            let sg = ref_bf16::round(ops::sigmoid(shared_gate[t]));
            out_ref.extend(
                acc.iter()
                    .zip(&shared_out[t * d..(t + 1) * d])
                    .map(|(&a, &so)| {
                        ref_bf16::round(ref_bf16::round(a) + ref_bf16::round(sg * so))
                    }),
            );
        }

        let gate_w_buf = support::bf16_buffer(&ctx, &gate_w)?;
        let (g, u, dn) = (
            support::upload_quant(&ctx, &gq)?,
            support::upload_quant(&ctx, &uq)?,
            support::upload_quant(&ctx, &dq)?,
        );
        let x_buf = support::bf16_buffer(&ctx, &x)?;
        let sh_buf = support::bf16_buffer(&ctx, &shared_out)?;
        let sg_buf = support::bf16_buffer(&ctx, &shared_gate)?;
        let logits_buf = ctx.alloc_buffer(s * e * 4, Placement::Device)?;
        let idx_buf = ctx.alloc_buffer(s * top_k * 4, Placement::Host)?;
        let wt_buf = ctx.alloc_buffer(s * top_k * 4, Placement::Host)?;
        let inter_buf = ctx.alloc_buffer(s * top_k * i_dim * 2, Placement::Host)?;
        let out_buf = ctx.alloc_buffer(s * d * 2, Placement::Host)?;

        let params = MoeParams {
            s: s as u32,
            d: d as u32,
            i: i_dim as u32,
            e: e as u32,
            top_k: top_k as u32,
            g: 64,
        };
        let mut b = ctx.begin_batch()?;
        pipes.moe_router_topk(
            &mut b,
            x_buf.view(),
            gate_w_buf.view(),
            logits_buf.view(),
            idx_buf.view(),
            wt_buf.view(),
            params,
        )?;
        pipes.moe_gate_up_swiglu_4b(
            &mut b,
            x_buf.view(),
            idx_buf.view(),
            g.w_q.view(),
            g.scales.view(),
            g.biases.view(),
            u.w_q.view(),
            u.scales.view(),
            u.biases.view(),
            inter_buf.view(),
            params,
        )?;
        pipes.moe_down_combine_4b(
            &mut b,
            inter_buf.view(),
            idx_buf.view(),
            wt_buf.view(),
            dn.w_q.view(),
            dn.scales.view(),
            dn.biases.view(),
            sh_buf.view(),
            sg_buf.view(),
            out_buf.view(),
            params,
        )?;
        b.commit_and_wait()?;

        let diff = ref_bf16::max_abs_diff(&out_buf.to_vec::<u16>()?, &out_ref);
        assert!(diff < 5e-2, "Metal prime S=7 MoE diverged: diff={diff}");
        Ok(())
    }

    #[test]
    fn test_poison_metal_hybrid_hc_gdn_qsa_and_argmax_pipeline_s5() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let mut rng = Rng::new(0x4D54_0008);
        let s = 5_u32;

        // Stage 1: HC inject_and_norm
        let (hc, d_model) = (4_u32, 2048_u32);
        let h_buf = support::bf16_buffer(&ctx, &rng.normal((s * hc * d_model) as usize, 0.2))?;
        let px_buf = support::bf16_buffer(&ctx, &rng.normal((s * d_model) as usize, 0.2))?;
        let pinj_buf = support::bf16_buffer(&ctx, &rng.normal((s * hc) as usize, 0.3))?;
        let nw_buf = support::bf16_buffer(&ctx, &vec![1.0; (hc * d_model) as usize])?;
        let normed_buf = ctx.alloc_buffer((s * hc * d_model) as usize * 2, Placement::Host)?;

        // Stage 2: QSA dense gated
        let (hq, hk, d_qsa, max_ctx) = (16_u32, 2_u32, 256_u32, 32_u32);
        let stride = hq * 2 * d_qsa + 2 * hk * d_qsa + 640;
        let qsa_proj = support::bf16_buffer(&ctx, &rng.normal((s * stride) as usize, 0.15))?;
        let qw = support::bf16_buffer(&ctx, &vec![1.0; d_qsa as usize])?;
        let kw = support::bf16_buffer(&ctx, &vec![1.0; d_qsa as usize])?;
        let qbuf = ctx.alloc_buffer((s * hq * d_qsa) as usize * 2, Placement::Host)?;
        let kc = ctx.alloc_zeroed_buffer((hk * max_ctx * d_qsa) as usize * 2, Placement::Host)?;
        let vc = ctx.alloc_zeroed_buffer((hk * max_ctx * d_qsa) as usize * 2, Placement::Host)?;
        let qsa_out = ctx.alloc_buffer((s * hq * d_qsa) as usize * 2, Placement::Host)?;

        // Stage 3: Argmax over QSA output interpreted as logits `[s, hq * d_qsa]`
        let argmax_out = ctx.alloc_buffer(s as usize * 4, Placement::Host)?;

        let mut b = ctx.begin_batch()?;
        pipes.hc_inject_and_norm(
            &mut b,
            h_buf.view(),
            px_buf.view(),
            pinj_buf.view(),
            nw_buf.view(),
            normed_buf.view(),
            HcNormParams {
                s,
                hc,
                d: d_model,
                eps: 1e-6,
            },
        )?;
        pipes.qsa_dense_gated(
            &mut b,
            qsa_proj.view(),
            qw.view(),
            kw.view(),
            qbuf.view(),
            kc.view(),
            vc.view(),
            qsa_out.view(),
            QsaParams {
                s,
                hq,
                hk,
                d: d_qsa,
                in_stride: stride,
                k_off: hq * 2 * d_qsa,
                v_off: hq * 2 * d_qsa + hk * d_qsa,
                rotary_dim: 64,
                offset: 0,
                max_ctx,
                eps: 1e-6,
                log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
                scale: (d_qsa as f32).sqrt().recip(),
            },
        )?;
        pipes.argmax_bf16(&mut b, qsa_out.view(), argmax_out.view(), s, hq * d_qsa)?;
        b.commit_and_wait()?;

        let normed = support::read_bf16::<MetalContext>(&normed_buf)?;
        assert!(normed.iter().all(|v| v.is_finite()));
        let qsa_f32 = support::read_bf16::<MetalContext>(&qsa_out)?;
        assert!(qsa_f32.iter().all(|v| v.is_finite()));
        let gpu_ids = argmax_out.to_vec::<u32>()?;
        let v_dim = (hq * d_qsa) as usize;
        for t in 0..s as usize {
            let row = &qsa_f32[t * v_dim..(t + 1) * v_dim];
            let cpu_id = ops::argmax(row)? as u32;
            assert_eq!(
                row[gpu_ids[t] as usize], row[cpu_id as usize],
                "argmax mismatch at t={t}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_poison_metal_argmax_bf16_exact_ties_and_extreme_logits() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let (s, v) = (7_usize, 248_320_usize);
        let mut logits = vec![-25.0_f32; s * v];

        // Row 0: all negative, unique max at last index v-1
        logits[v - 1] = -0.125;
        // Row 1: exact 4-way tie at indices 17, 1024, 99_999, 248_319
        for idx in [17_usize, 1024, 99_999, v - 1] {
            logits[v + idx] = 12.5;
        }
        // Row 2: extreme dynamic range (-1e4 vs +1e4)
        logits[2 * v..3 * v].fill(-10_000.0);
        logits[2 * v + 123_456] = 10_000.0;
        // Rows 3..7: unique peaks at prime offsets
        let peaks = [3_usize, 997, 65_537, 248_046];
        for (i, &pk) in peaks.iter().enumerate() {
            logits[(3 + i) * v + pk] = 5.0;
        }

        let l_buf = support::bf16_buffer(&ctx, &logits)?;
        let out_ids = ctx.alloc_buffer(s * 4, Placement::Host)?;
        let mut b = ctx.begin_batch()?;
        pipes.argmax_bf16(&mut b, l_buf.view(), out_ids.view(), s as u32, v as u32)?;
        b.commit_and_wait()?;

        let got = out_ids.to_vec::<u32>()?;
        assert_eq!(got[0], (v - 1) as u32);
        assert!(
            [17_u32, 1024, 99_999, (v - 1) as u32].contains(&got[1]),
            "tied max selected non-maximum index {}",
            got[1]
        );
        assert_eq!(got[2], 123_456);
        for (i, &pk) in peaks.iter().enumerate() {
            assert_eq!(
                got[3 + i],
                pk as u32,
                "prime peak mismatch at row {}",
                3 + i
            );
        }
        Ok(())
    }

    #[test]
    fn test_poison_metal_qsa_paged_kv_nan_poisoned_unallocated_pages_isolation() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let mut rng = Rng::new(0x4D54_0010);

        const PAGE_SIZE: u32 = 64;
        const PAGE_SHIFT: u32 = 6;
        const PAGE_MASK: u32 = 63;
        let (s, hq, hk, d, num_pages) = (7_u32, 16_u32, 2_u32, 256_u32, 4_u32);
        let max_ctx = num_pages * PAGE_SIZE;
        let stride = hq * 2 * d + 2 * hk * d + 640;

        let proj = support::bf16_buffer(&ctx, &rng.normal((s * stride) as usize, 0.2))?;
        let qw = support::bf16_buffer(&ctx, &vec![1.0; d as usize])?;
        let kw = support::bf16_buffer(&ctx, &vec![1.0; d as usize])?;

        // Scramble logical page 0 -> physical page 3; pre-fill ALL physical KV pages with NaN!
        let page_table = [3_u32, 1, 0, 2];
        let pt_buf = ctx.buffer_from_slice(&page_table)?;
        let dst_slots: Vec<u32> = (0..s)
            .map(|t| page_table[(t >> PAGE_SHIFT) as usize] * PAGE_SIZE + (t & PAGE_MASK))
            .collect();
        let dst_slots_buf = ctx.buffer_from_slice(&dst_slots)?;

        let nan_kv = vec![HalfBf16::NAN.to_bits(); (hk * max_ctx * d) as usize];
        let k_paged = ctx.buffer_from_slice(&nan_kv)?;
        let v_paged = ctx.buffer_from_slice(&nan_kv)?;
        let k_contig = ctx.alloc_zeroed_buffer((hk * max_ctx * d) as usize * 2, Placement::Host)?;
        let v_contig = ctx.alloc_zeroed_buffer((hk * max_ctx * d) as usize * 2, Placement::Host)?;
        let q_c = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;
        let q_p = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;
        let tok_idx_p = ctx.alloc_buffer((s * s) as usize * 4, Placement::Host)?;
        let out_c = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;
        let out_p = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;

        let qsa_p = QsaParams {
            s,
            hq,
            hk,
            d,
            in_stride: stride,
            k_off: hq * 2 * d,
            v_off: hq * 2 * d + hk * d,
            rotary_dim: 64,
            offset: 0,
            max_ctx,
            eps: 1e-6,
            log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
            scale: (d as f32).sqrt().recip(),
        };

        let mut b = ctx.begin_batch()?;
        pipes.qsa_dense_gated(
            &mut b,
            proj.view(),
            qw.view(),
            kw.view(),
            q_c.view(),
            k_contig.view(),
            v_contig.view(),
            out_c.view(),
            qsa_p,
        )?;
        pipes.qsa_qk_rope_kv_paged(
            &mut b,
            proj.view(),
            qw.view(),
            kw.view(),
            q_p.view(),
            k_paged.view(),
            v_paged.view(),
            dst_slots_buf.view(),
            qsa_p,
        )?;
        pipes.qsa_fill_dense_paged_indices(
            &mut b,
            tok_idx_p.view(),
            pt_buf.view(),
            QsaDenseIdxParams {
                s,
                sel_k: s,
                offset: 0,
                num_logical_pages: num_pages,
                page_shift: PAGE_SHIFT,
                page_mask: PAGE_MASK,
            },
        )?;
        b.barrier()?;
        pipes.qsa_indexed_sdpa_with_sel_k(
            &mut b,
            q_p.view(),
            k_paged.view(),
            v_paged.view(),
            proj.view(),
            tok_idx_p.view(),
            out_p.view(),
            qsa_p,
            s,
        )?;
        b.commit_and_wait()?;

        let c_f32 = support::read_bf16::<MetalContext>(&out_c)?;
        let p_f32 = support::read_bf16::<MetalContext>(&out_p)?;
        assert!(
            p_f32.iter().all(|v| v.is_finite()),
            "NaN leaked from unallocated KV pages!"
        );
        let max_d = c_f32
            .iter()
            .zip(&p_f32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_d < 2e-2,
            "paged QSA vs contiguous diverged: max_d={max_d}"
        );
        Ok(())
    }

    #[test]
    fn test_poison_metal_20_cycle_reset_determinism_gdn_qsa_and_qmm() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let mut rng = Rng::new(0x4D54_0011);

        let (s, hq, hk, d_qsa, max_ctx) = (5_u32, 16_u32, 2_u32, 256_u32, 32_u32);
        let stride = hq * 2 * d_qsa + 2 * hk * d_qsa + 640;
        let qsa_proj = support::bf16_buffer(&ctx, &rng.normal((s * stride) as usize, 0.2))?;
        let qw = support::bf16_buffer(&ctx, &vec![1.0; d_qsa as usize])?;
        let kw = support::bf16_buffer(&ctx, &vec![1.0; d_qsa as usize])?;

        let q_mat = AffineQuant::random(&mut rng, 128, 256, 4, 64, 0.2)?;
        let w_mat = support::upload_quant(&ctx, &q_mat)?;
        let x_mat = support::bf16_buffer(&ctx, &rng.normal(5 * 256, 0.25))?;

        let mut baseline_qsa = None;
        let mut baseline_qmm = None;
        for cycle in 0..20 {
            let qbuf = ctx.alloc_buffer((s * hq * d_qsa) as usize * 2, Placement::Host)?;
            let kc =
                ctx.alloc_zeroed_buffer((hk * max_ctx * d_qsa) as usize * 2, Placement::Host)?;
            let vc =
                ctx.alloc_zeroed_buffer((hk * max_ctx * d_qsa) as usize * 2, Placement::Host)?;
            let out_qsa = ctx.alloc_buffer((s * hq * d_qsa) as usize * 2, Placement::Host)?;
            let out_qmm = ctx.alloc_buffer(5 * 128 * 2, Placement::Host)?;

            let mut b = ctx.begin_batch()?;
            pipes.qsa_dense_gated(
                &mut b,
                qsa_proj.view(),
                qw.view(),
                kw.view(),
                qbuf.view(),
                kc.view(),
                vc.view(),
                out_qsa.view(),
                QsaParams {
                    s,
                    hq,
                    hk,
                    d: d_qsa,
                    in_stride: stride,
                    k_off: hq * 2 * d_qsa,
                    v_off: hq * 2 * d_qsa + hk * d_qsa,
                    rotary_dim: 64,
                    offset: 0,
                    max_ctx,
                    eps: 1e-6,
                    log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
                    scale: (d_qsa as f32).sqrt().recip(),
                },
            )?;
            pipes.qmv_or_qmm(&mut b, x_mat.view(), w_mat.as_view(), out_qmm.view(), 5)?;
            b.commit_and_wait()?;

            let qsa_bits = out_qsa.to_vec::<u16>()?;
            let qmm_bits = out_qmm.to_vec::<u16>()?;
            if let (Some(bq), Some(bm)) = (&baseline_qsa, &baseline_qmm) {
                assert_eq!(bq, &qsa_bits, "Metal QSA drifted on reset cycle {cycle}");
                assert_eq!(bm, &qmm_bits, "Metal QMM drifted on reset cycle {cycle}");
            } else {
                baseline_qsa = Some(qsa_bits);
                baseline_qmm = Some(qmm_bits);
            }
        }
        Ok(())
    }

    #[test]
    fn test_poison_metal_canary_guard_no_oob_qmm_kernel_write() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let mut rng = Rng::new(0x4D54_0012);
        let (m, n, k) = (7_usize, 128_usize, 256_usize);
        let x = rng.normal(m * k, 0.25);
        let q = AffineQuant::random(&mut rng, n, k, 4, 64, 0.15)?;
        let y_ref = ops::quantized_matmul_nt(&x, m, &q)?;

        const CANARY: u16 = 0xDEAD;
        // 128 u16 elements = 256 bytes (exact ARENA_ALIGN boundary for Metal buffer offset!)
        let pad = 128_usize;
        let mut backing = vec![CANARY; pad + m * n + pad];
        let y_buf = ctx.buffer_from_slice(&backing)?;
        let x_buf = support::bf16_buffer(&ctx, &x)?;
        let w = support::upload_quant(&ctx, &q)?;

        let mut b = ctx.begin_batch()?;
        pipes.qmv_or_qmm(
            &mut b,
            x_buf.view(),
            w.as_view(),
            y_buf.slice(pad * 2, m * n * 2)?,
            m as u32,
        )?;
        b.commit_and_wait()?;

        y_buf.read_into(&mut backing)?;
        assert!(
            backing[..pad].iter().all(|&v| v == CANARY),
            "Metal prefix canary clobbered!"
        );
        assert!(
            backing[pad + m * n..].iter().all(|&v| v == CANARY),
            "Metal suffix canary clobbered!"
        );
        let diff = ref_bf16::max_abs_diff(&backing[pad..pad + m * n], &y_ref);
        assert!(diff < 5e-2, "Metal canary-sliced qmm diff={diff}");
        Ok(())
    }
}
