//! Dual-tier (Metal 4.1 & Metal 3) numerical parity tests for V5-P4 dynamic LoRA hot-mount
//! kernels (`lora_project_a_bf16_native` + `lora_add_b_bf16_native`):
//! - Standalone projections (`col_offset = 0`, `out_dim = out_stride`) across `S = 1, 8, 64`, `rank
//!   = 8, 32, 300` (testing both shared-memory fast path `R <= 256` and fallback `R > 256`), and
//!   unaligned `in_dim` tail handling.
//! - Fused projection sub-slices (`col_offset > 0`, e.g. `k_proj`/`v_proj` inside `qsa.in_proj` and
//!   `up_proj` inside `shared_gate_up`), verifying untouched sibling columns stay bit-identical.
#![cfg(target_os = "macos")]
#![allow(clippy::expect_used)]

use half::bf16;
use tensa_metal::MetalContext;
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, LoraParams, Placement, Qwen4Kernels,
};

fn det_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            bf16::from_f32(u * scale)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn run_lora_case(
    ctx: &MetalContext,
    pipes: &Qwen4Kernels<MetalContext>,
    s: u32,
    in_dim: u32,
    rank: u32,
    out_dim: u32,
    out_stride: u32,
    col_offset: u32,
    scale: f32,
) {
    let x = det_bf16((s * in_dim) as usize, 0x1111 + u64::from(s), 0.5);
    let a = det_bf16((rank * in_dim) as usize, 0x2222 + u64::from(rank), 0.08);
    let b = det_bf16((out_dim * rank) as usize, 0x3333 + u64::from(out_dim), 0.08);
    let y_init = det_bf16(
        (s * out_stride) as usize,
        0x4444 + u64::from(col_offset),
        1.0,
    );

    // CPU FP32 reference with BF16 round-trip on final store.
    let mut y_ref = y_init.clone();
    let mut mid_ref = vec![0.0_f32; (s * rank) as usize];
    for si in 0..s as usize {
        for r in 0..rank as usize {
            let mut acc = 0.0_f32;
            for k in 0..in_dim as usize {
                acc += x[si * in_dim as usize + k].to_f32() * a[r * in_dim as usize + k].to_f32();
            }
            mid_ref[si * rank as usize + r] = acc;
        }
        for n in 0..out_dim as usize {
            let mut delta = 0.0_f32;
            for r in 0..rank as usize {
                delta += mid_ref[si * rank as usize + r] * b[n * rank as usize + r].to_f32();
            }
            let off = si * out_stride as usize + col_offset as usize + n;
            y_ref[off] = bf16::from_f32(y_init[off].to_f32() + delta * scale);
        }
    }

    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let a_buf = ctx.buffer_from_slice(&a).expect("a");
    let b_buf = ctx.buffer_from_slice(&b).expect("b");
    let y_buf = ctx.buffer_from_slice(&y_init).expect("y");
    let mid_buf = ctx
        .alloc_zeroed_buffer((s * rank) as usize * 4, Placement::Device)
        .expect("mid");

    let params = LoraParams {
        s,
        in_dim,
        rank,
        out_dim,
        out_stride,
        col_offset,
        scale,
        _pad0: 0,
    };

    let mut batch = ctx.begin_batch().expect("batch");
    pipes
        .lora_project_a_bf16(
            &mut batch,
            x_buf.view(),
            a_buf.view(),
            mid_buf.view(),
            params,
        )
        .expect("lora A");
    batch.barrier().expect("barrier");
    pipes
        .lora_add_b_bf16(
            &mut batch,
            mid_buf.view(),
            b_buf.view(),
            y_buf.view(),
            params,
        )
        .expect("lora B");
    batch.commit_and_wait().expect("commit");

    let y_gpu: Vec<bf16> = y_buf.to_vec().expect("read y");
    let mut max_diff = 0.0_f32;
    for si in 0..s as usize {
        for c in 0..out_stride as usize {
            let off = si * out_stride as usize + c;
            let in_slice = c >= col_offset as usize && c < (col_offset + out_dim) as usize;
            if !in_slice {
                assert_eq!(
                    y_gpu[off].to_bits(),
                    y_init[off].to_bits(),
                    "untouched column {c} modified at row {si}"
                );
            } else {
                let diff = (y_gpu[off].to_f32() - y_ref[off].to_f32()).abs();
                max_diff = max_diff.max(diff);
            }
        }
    }
    assert!(
        max_diff <= 0.02,
        "LoRA parity failed for s={s} K={in_dim} R={rank} N={out_dim} off={col_offset}: \
         max_diff={max_diff}"
    );
}

#[test]
fn test_should_match_cpu_reference_for_standalone_and_fused_slice_lora() {
    let ctx = MetalContext::new().expect("Metal context");
    let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");
    assert!(pipes.has_lora(), "LoRA kernels must load on Metal");

    // 1. Decode (S=1), Tree verify (S=8), Prefill (S=64) standalone projections
    run_lora_case(&ctx, &pipes, 1, 2048, 8, 2048, 2048, 0, 2.0);
    run_lora_case(&ctx, &pipes, 8, 2048, 32, 2048, 2048, 0, 0.5);
    run_lora_case(&ctx, &pipes, 64, 512, 16, 1024, 1024, 0, 1.0);

    // 2. Fused QKV / Gate+Up sub-slices (`col_offset > 0`, untouched sibling columns bit-identical)
    run_lora_case(&ctx, &pipes, 8, 2048, 16, 512, 6656, 4096, 1.5);
    run_lora_case(&ctx, &pipes, 4, 2048, 16, 512, 1024, 512, 0.75);

    // 3. Unaligned `in_dim` tail + large rank (`R = 272 > 256`, exercising global-mid fallback)
    run_lora_case(&ctx, &pipes, 3, 131, 272, 129, 256, 64, 0.25);
}
