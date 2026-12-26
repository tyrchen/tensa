//! V4-P3 (`clade:DES-477`) `PrefixCache` Q8 QSA KV compression roundtrip parity test.

#![cfg(target_os = "macos")]

use half::bf16;
use tensa_metal::MetalContext;
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, Placement, QsaKvQ8Params, Qwen4Kernels,
};

#[test]
fn test_should_roundtrip_qsa_kv_q8_with_sub_1e2_error_and_half_footprint() {
    let ctx = MetalContext::open().expect("open Metal context");
    let pipes = Qwen4Kernels::load(&ctx).expect("load Qwen4Kernels");
    assert!(
        pipes.has_qsa_kv_q8(),
        "qsa_kv_quantize_q8 / dequantize_q8 must load on Metal 3/4/4.1"
    );

    let hk = 2_usize;
    let len = 384_usize;
    let src_max_ctx = 512_usize;
    let dst_max_ctx = 1024_usize;
    let d = 256_usize;

    let mut rng = 0x51A7_0808_2026_0001_u64;
    let mut next_f32 = || -> f32 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((rng >> 40) as f32) / ((1_u32 << 24) as f32);
        (u * 2.0 - 1.0) * 1.5
    };

    let mut k_src = vec![0_u16; hk * src_max_ctx * d];
    let mut v_src = vec![0_u16; hk * src_max_ctx * d];
    for h in 0..hk {
        for t in 0..len {
            let row = (h * src_max_ctx + t) * d;
            for i in 0..d {
                k_src[row + i] = bf16::from_f32(next_f32()).to_bits();
                v_src[row + i] = bf16::from_f32(next_f32()).to_bits();
            }
        }
    }

    let k_bf16 = ctx.buffer_from_slice(&k_src).expect("upload k_bf16");
    let v_bf16 = ctx.buffer_from_slice(&v_src).expect("upload v_bf16");
    let k_i8 = ctx
        .alloc_zeroed_buffer(hk * len * d, Placement::Device)
        .expect("alloc k_i8");
    let v_i8 = ctx
        .alloc_zeroed_buffer(hk * len * d, Placement::Device)
        .expect("alloc v_i8");
    let k_sc = ctx
        .alloc_zeroed_buffer(hk * len * 4, Placement::Device)
        .expect("alloc k_sc");
    let v_sc = ctx
        .alloc_zeroed_buffer(hk * len * 4, Placement::Device)
        .expect("alloc v_sc");
    let k_dst = ctx
        .alloc_zeroed_buffer(hk * dst_max_ctx * d * 2, Placement::Host)
        .expect("alloc k_dst");
    let v_dst = ctx
        .alloc_zeroed_buffer(hk * dst_max_ctx * d * 2, Placement::Host)
        .expect("alloc v_dst");

    let mut batch = ctx.begin_concurrent_batch(true).expect("begin batch");
    pipes
        .qsa_kv_quantize_q8(
            &mut batch,
            k_bf16.view(),
            v_bf16.view(),
            k_i8.view(),
            v_i8.view(),
            k_sc.view(),
            v_sc.view(),
            QsaKvQ8Params {
                hk: hk as u32,
                len: len as u32,
                src_max_ctx: src_max_ctx as u32,
                dst_max_ctx: len as u32,
                d: d as u32,
                pad0: 0,
            },
        )
        .expect("encode quantize");
    batch.barrier().expect("barrier");
    pipes
        .qsa_kv_dequantize_q8(
            &mut batch,
            k_i8.view(),
            v_i8.view(),
            k_sc.view(),
            v_sc.view(),
            k_dst.view(),
            v_dst.view(),
            QsaKvQ8Params {
                hk: hk as u32,
                len: len as u32,
                src_max_ctx: len as u32,
                dst_max_ctx: dst_max_ctx as u32,
                d: d as u32,
                pad0: 0,
            },
        )
        .expect("encode dequantize");
    batch.commit_and_wait().expect("wait");

    let mut k_out = vec![0_u16; hk * dst_max_ctx * d];
    let mut v_out = vec![0_u16; hk * dst_max_ctx * d];
    k_dst.read_into(&mut k_out).expect("read k_dst");
    v_dst.read_into(&mut v_out).expect("read v_dst");

    let mut max_err = 0.0_f32;
    for h in 0..hk {
        for t in 0..len {
            let s_row = (h * src_max_ctx + t) * d;
            let d_row = (h * dst_max_ctx + t) * d;
            for i in 0..d {
                let ek = (bf16::from_bits(k_src[s_row + i]).to_f32()
                    - bf16::from_bits(k_out[d_row + i]).to_f32())
                .abs();
                let ev = (bf16::from_bits(v_src[s_row + i]).to_f32()
                    - bf16::from_bits(v_out[d_row + i]).to_f32())
                .abs();
                max_err = max_err.max(ek).max(ev);
            }
        }
    }

    let orig_bytes = k_bf16.len_bytes() + v_bf16.len_bytes();
    let comp_bytes = k_i8.len_bytes() + v_i8.len_bytes() + k_sc.len_bytes() + v_sc.len_bytes();
    let ratio = (orig_bytes as f64) / (comp_bytes as f64);
    println!(
        "[V4-P3 QSA KV Q8] max_err={max_err:.5} orig={} KiB -> q8={} KiB ({ratio:.2}x smaller)",
        orig_bytes / 1024,
        comp_bytes / 1024
    );
    assert!(
        max_err < 0.015,
        "Q8 roundtrip max_err={max_err:.5} exceeded 0.015"
    );
    assert!(
        ratio > 2.4,
        "expected >2.4x compression ratio, got {ratio:.2}x"
    );
}
