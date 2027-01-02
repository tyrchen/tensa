//! Zero-dependency, `#![forbid(unsafe_code)]` numerical parity self-test covering all
//! `wasm32+simd128`, `wasm32+relaxed-simd`, and native `tensa-cpu-kernels` microkernels
//! (`clade:DES-605`).
//!
//! Run natively:
//!   `cargo run --release -p tensa-cpu-kernels --example wasm_selftest`
//!
//! Run on real WebAssembly `+simd128` / `+relaxed-simd` (Node v24 or Wasmtime):
//!   `RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo build --release \`
//!     `--target wasm32-unknown-unknown --no-default-features -p tensa-cpu-kernels \`
//!     `--example wasm_selftest`
//!   `wasmtime --wasm relaxed-simd --invoke main
//! target/wasm32-unknown-unknown/release/examples/wasm_selftest.wasm`

#![forbid(unsafe_code)]

use tensa_cpu_kernels::{
    attn::{MhaSdpaParams, rope_apply_cos_sin_half_split_f32, sdpa_mha_strided_f32},
    conv::{
        Conv1dParams, Conv2dParams, ConvTranspose1dParams, ConvTranspose2dParams,
        conv_transpose_1d_f32_with_scratch, conv_transpose_1d_packed_weight_len,
        conv_transpose_1d_prepacked, conv_transpose_2d_f32, conv1d_f32_fused_with_scratch,
        conv1d_packed_weight_len, conv1d_prepacked_fused, conv2d_1x1_prepacked_fused,
        conv2d_f32_fused, conv2d_winograd_3x3_prepacked, conv2d_winograd_3x3_prepacked_tile_range,
        depthwise_conv1d_f32, depthwise_conv2d_f32, prepack_conv_transpose_1d_weight,
        prepack_conv1d_weight, prepack_conv2d_1x1_weight, prepack_winograd_3x3_filter,
        winograd_3x3_packed_filter_len,
    },
    math::{gelu_tanh, sigmoid, sin_cos_fast, tanh_fast},
    norm::{
        batch_norm_infer_inplace, group_norm_inplace, layer_norm_2d_chw_inplace,
        layer_norm_inplace, rms_norm_inplace, rms_norm_into,
    },
    quant::{
        QuantizedActivationsI8, dequant_row_q4_group, dequant_row_q4_packed, linear_q4_group_batch,
        linear_q4_group_batch_prequant, linear_q4_group_batch_prequant_row_range,
        linear_q4_group_vec, linear_q4_group_vec_prequant, linear_q4_packed_batch,
        linear_q4_packed_batch_prequant, linear_q4_packed_batch_prequant_row_range,
        linear_q4_packed_vec, linear_q4_packed_vec_prequant,
        linear_q8_per_channel_batch_with_scratch, linear_q8_per_channel_vec, pack_q4_rhs_4row,
        prepare_q4_activations_i8, quantize_activations_group_i8,
    },
    rnn::{gru_step_f32, lstm_step_f32},
    simd::{
        EpilogueAct, gelu_tanh_inplace, linear_batch, linear_batch_packed,
        linear_batch_packed_panel_range, pack_rhs_f32, packed_rhs_len, snake_1d_inplace,
    },
    vision::{ResizeMode, bilinear_resize_2d_f32, global_avg_pool_2d_f32, max_pool_2d_f32},
};

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

fn check_q4_and_q8_sdot() {
    let (t_len, in_dim, out_dim, group_size) = (9usize, 128usize, 19usize, 32usize);
    let groups = in_dim / group_size;
    let w_packed: Vec<u8> = (0..out_dim * (in_dim / 2))
        .map(|i| (((i * 7 + 3) & 0x0f) | (((i * 11 + 5) & 0x0f) << 4)) as u8)
        .collect();
    let scales: Vec<f32> = (0..out_dim * groups)
        .map(|i| 0.02 + ((i * 5) % 9) as f32 * 0.008)
        .collect();
    let bias: Vec<f32> = (0..out_dim).map(|i| (i as f32) * 0.04 - 0.3).collect();
    let x: Vec<f32> = (0..t_len * in_dim)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.17)
        .collect();

    // FP32 reference via dequant_row_q4_group + linear_batch
    let mut w_f32 = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        dequant_row_q4_group(
            &w_packed[r * (in_dim / 2)..(r + 1) * (in_dim / 2)],
            &scales[r * groups..(r + 1) * groups],
            in_dim,
            group_size,
            &mut w_f32[r * in_dim..(r + 1) * in_dim],
        );
    }
    let mut ref_batch = vec![0.0f32; t_len * out_dim];
    linear_batch(
        &x,
        in_dim,
        t_len,
        in_dim,
        &w_f32,
        out_dim,
        Some(&bias),
        &mut ref_batch,
        false,
    );

    // 1. Batch Q4 SDOT + prequant + row-range sharding
    let mut scratch = Vec::new();
    let mut got_batch = vec![0.0f32; t_len * out_dim];
    linear_q4_group_batch(
        &x,
        in_dim,
        t_len,
        in_dim,
        &w_packed,
        &scales,
        group_size,
        out_dim,
        Some(&bias),
        &mut got_batch,
        false,
        &mut scratch,
    );
    assert!(cosine_sim(&got_batch, &ref_batch) > 0.999);

    let mut xq = QuantizedActivationsI8::default();
    prepare_q4_activations_i8(&x, in_dim, t_len, in_dim, group_size, &mut xq);
    let mut got_preq = vec![0.0f32; t_len * out_dim];
    linear_q4_group_batch_prequant(
        &x,
        in_dim,
        &xq,
        &w_packed,
        &scales,
        out_dim,
        Some(&bias),
        &mut got_preq,
        false,
        &mut scratch,
    );
    assert!(cosine_sim(&got_preq, &ref_batch) > 0.999);

    let mut got_shard = vec![0.0f32; t_len * out_dim];
    linear_q4_group_batch_prequant_row_range(
        &x,
        in_dim,
        &xq,
        &w_packed,
        &scales,
        out_dim,
        0,
        8,
        Some(&bias),
        &mut got_shard,
        false,
        &mut scratch,
    );
    linear_q4_group_batch_prequant_row_range(
        &x,
        in_dim,
        &xq,
        &w_packed,
        &scales,
        out_dim,
        8,
        out_dim,
        Some(&bias),
        &mut got_shard,
        false,
        &mut scratch,
    );
    for (&a, &b) in got_shard.iter().zip(&got_preq) {
        assert!((a - b).abs() < 1e-4);
    }

    // 2. Single-vector Q4 MatVec + 4-row interleaved PackedQ4Rhs + prequant
    let x0 = &x[..in_dim];
    let ref0 = &ref_batch[..out_dim];
    let mut got_v = vec![0.0f32; out_dim];
    linear_q4_group_vec(
        x0,
        in_dim,
        &w_packed,
        &scales,
        group_size,
        out_dim,
        Some(&bias),
        &mut got_v,
    );
    assert!(cosine_sim(&got_v, ref0) > 0.999);

    let packed = pack_q4_rhs_4row(&w_packed, &scales, out_dim, in_dim, group_size);
    let mut got_p = vec![0.0f32; out_dim];
    linear_q4_packed_vec(x0, &packed, Some(&bias), &mut got_p);
    assert!(cosine_sim(&got_p, ref0) > 0.999);

    let mut xq1 = QuantizedActivationsI8::default();
    prepare_q4_activations_i8(x0, in_dim, 1, in_dim, group_size, &mut xq1);
    let mut got_pp = vec![0.0f32; out_dim];
    linear_q4_packed_vec_prequant(x0, &xq1, &packed, Some(&bias), &mut got_pp);
    let mut got_vp = vec![0.0f32; out_dim];
    linear_q4_group_vec_prequant(
        x0,
        &xq1,
        &w_packed,
        &scales,
        out_dim,
        Some(&bias),
        &mut got_vp,
    );
    for i in 0..out_dim {
        assert!((got_p[i] - got_pp[i]).abs() < 1e-4);
        assert!((got_v[i] - got_vp[i]).abs() < 1e-4);
    }

    // 2b. dequant_row_q4_packed (bit-exact vs dequant_row_q4_group across all rows incl. tails)
    let mut deq_packed = vec![0.0f32; in_dim];
    for r in 0..out_dim {
        dequant_row_q4_packed(&packed, r, &mut deq_packed);
        for c in 0..in_dim {
            assert_eq!(deq_packed[c].to_bits(), w_f32[r * in_dim + c].to_bits());
        }
    }

    // 2c. Packed Q4 batch GEMM (prequant, row-range sharding incl. non-4 split, and wrapper)
    let mut xq_all = QuantizedActivationsI8::default();
    quantize_activations_group_i8(&x, in_dim, t_len, in_dim, group_size, &mut xq_all);
    let mut got_pb = vec![0.0f32; t_len * out_dim];
    linear_q4_packed_batch_prequant(&xq_all, &packed, Some(&bias), &mut got_pb);
    assert!(cosine_sim(&got_pb, &ref_batch) > 0.999);

    let mut got_pb_shard = vec![0.0f32; t_len * out_dim];
    linear_q4_packed_batch_prequant_row_range(
        &xq_all,
        &packed,
        Some(&bias),
        &mut got_pb_shard,
        0,
        7,
    );
    linear_q4_packed_batch_prequant_row_range(
        &xq_all,
        &packed,
        Some(&bias),
        &mut got_pb_shard,
        7,
        out_dim,
    );
    assert_eq!(got_pb, got_pb_shard);

    let mut xq_tmp = QuantizedActivationsI8::default();
    for &sl in &[1usize, 2, 3, 4, 5, 7, 9] {
        let mut got_wrap = vec![0.0f32; sl * out_dim];
        linear_q4_packed_batch(
            &x[..sl * in_dim],
            sl,
            &packed,
            Some(&bias),
            &mut got_wrap,
            &mut xq_tmp,
        );
        assert!(cosine_sim(&got_wrap, &ref_batch[..sl * out_dim]) > 0.999);
    }

    // Test large group_size = 256 (multi-subblock i16 flush on baseline simd128) & seq_len = 65
    let (sl65, in256, out15, gs256) = (65usize, 256usize, 15usize, 256usize);
    let w256: Vec<u8> = (0..out15 * (in256 / 2))
        .map(|i| (((i * 5 + 1) & 0x0f) | (((i * 9 + 7) & 0x0f) << 4)) as u8)
        .collect();
    let s256: Vec<f32> = (0..out15).map(|i| 0.02 + (i % 6) as f32 * 0.005).collect();
    let x65: Vec<f32> = (0..sl65 * in256)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.12)
        .collect();
    let rhs256 = pack_q4_rhs_4row(&w256, &s256, out15, in256, gs256);
    let mut ref65 = vec![0.0f32; sl65 * out15];
    linear_q4_group_batch(
        &x65,
        in256,
        sl65,
        in256,
        &w256,
        &s256,
        gs256,
        out15,
        None,
        &mut ref65,
        false,
        &mut scratch,
    );
    let mut got65 = vec![0.0f32; sl65 * out15];
    linear_q4_packed_batch(&x65, sl65, &rhs256, None, &mut got65, &mut xq_tmp);
    assert!(cosine_sim(&got65, &ref65) > 0.999);

    // 3. Per-channel INT8 batch + single-vector SDOT
    let w_i8: Vec<i8> = (0..out_dim * in_dim)
        .map(|i| ((i * 13) % 200) as i32 - 100)
        .map(|v| v as i8)
        .collect();
    let sc_i8: Vec<f32> = (0..out_dim)
        .map(|i| 0.01 + (i % 5) as f32 * 0.005)
        .collect();
    let mut w8_f32 = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        for c in 0..in_dim {
            w8_f32[r * in_dim + c] = f32::from(w_i8[r * in_dim + c]) * sc_i8[r];
        }
    }
    let mut ref_q8 = vec![0.0f32; t_len * out_dim];
    linear_batch(
        &x,
        in_dim,
        t_len,
        in_dim,
        &w8_f32,
        out_dim,
        Some(&bias),
        &mut ref_q8,
        false,
    );
    let mut got_q8 = vec![0.0f32; t_len * out_dim];
    linear_q8_per_channel_batch_with_scratch(
        &x,
        in_dim,
        t_len,
        in_dim,
        &w_i8,
        &sc_i8,
        out_dim,
        Some(&bias),
        &mut got_q8,
        false,
        &mut scratch,
    );
    assert!(cosine_sim(&got_q8, &ref_q8) > 0.999);
    let mut got_q8v = vec![0.0f32; out_dim];
    linear_q8_per_channel_vec(
        x0,
        in_dim,
        &w_i8,
        &sc_i8,
        out_dim,
        Some(&bias),
        &mut got_q8v,
    );
    assert!(cosine_sim(&got_q8v, &ref_q8[..out_dim]) > 0.999);
}

fn check_gemm_kc_and_activations() {
    // KC=256 cache-blocked GEMM (in_dim = 320 > 256) + panel sharding
    let (t_len, in_dim, out_dim) = (9usize, 320usize, 21usize);
    let x: Vec<f32> = (0..t_len * in_dim)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
        .collect();
    let w: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.06)
        .collect();
    let b: Vec<f32> = (0..out_dim).map(|i| (i as f32) * 0.03 - 0.2).collect();
    let mut packed = vec![0.0f32; packed_rhs_len(out_dim, in_dim)];
    pack_rhs_f32(&w, out_dim, in_dim, &mut packed);

    let mut ref_out = vec![0.0f32; t_len * out_dim];
    linear_batch(
        &x,
        in_dim,
        t_len,
        in_dim,
        &w,
        out_dim,
        Some(&b),
        &mut ref_out,
        false,
    );
    let mut got = vec![0.0f32; t_len * out_dim];
    linear_batch_packed(
        &x,
        in_dim,
        t_len,
        in_dim,
        &packed,
        out_dim,
        Some(&b),
        &mut got,
        false,
        EpilogueAct::Relu6,
    );
    let mut sharded = vec![0.0f32; t_len * out_dim];
    linear_batch_packed_panel_range(
        &x,
        in_dim,
        t_len,
        in_dim,
        &packed,
        out_dim,
        0,
        1,
        Some(&b),
        &mut sharded,
        false,
        EpilogueAct::Relu6,
    );
    linear_batch_packed_panel_range(
        &x,
        in_dim,
        t_len,
        in_dim,
        &packed,
        out_dim,
        1,
        out_dim.div_ceil(8),
        Some(&b),
        &mut sharded,
        false,
        EpilogueAct::Relu6,
    );
    for (i, &r) in ref_out.iter().enumerate() {
        let e = r.clamp(0.0, 6.0);
        assert!((got[i] - e).abs() < 1e-3);
        assert!((sharded[i] - e).abs() < 1e-3);
    }

    // Snake1d (sin_sq_x4) & gelu_tanh_inplace
    let mut sx: Vec<f32> = (0..37).map(|i| (i as f32 - 18.0) * 0.45).collect();
    let alpha = [1.7f32];
    let sx_ref: Vec<f32> = sx
        .iter()
        .map(|&v| {
            let (s, _) = sin_cos_fast(alpha[0] * v);
            v + (s * s) / alpha[0]
        })
        .collect();
    snake_1d_inplace(&mut sx, &alpha, 1, 37);
    for (&g, &r) in sx.iter().zip(&sx_ref) {
        assert!((g - r).abs() < 1e-4);
    }
    let mut gx: Vec<f32> = (0..21).map(|i| (i as f32 - 10.0) * 0.35).collect();
    let gx_ref: Vec<f32> = gx.iter().map(|&v| gelu_tanh(v)).collect();
    gelu_tanh_inplace(&mut gx);
    for (&g, &r) in gx.iter().zip(&gx_ref) {
        assert!((g - r).abs() < 1e-4);
    }
}

fn check_norms_conv_attn_rnn_vision() {
    // 1. All 6 SIMD128 norms
    let mut ln: Vec<f32> = (0..35).map(|i| (i as f32) * 0.3 - 4.0).collect();
    let w: Vec<f32> = (0..35).map(|i| 0.8 + (i % 5) as f32 * 0.1).collect();
    let b: Vec<f32> = (0..35).map(|i| (i as f32) * 0.02 - 0.1).collect();
    layer_norm_inplace(&mut ln, Some(&w), Some(&b), 1e-5);
    assert!(ln.iter().all(|v| v.is_finite()));

    let src_rms: Vec<f32> = (0..19).map(|i| (i as f32) * 0.25 - 2.0).collect();
    let mut r1 = src_rms.clone();
    let mut r2 = vec![0.0f32; 19];
    rms_norm_inplace(&mut r1, Some(&w[..19]), 1e-5);
    rms_norm_into(&src_rms, &mut r2, Some(&w[..19]), 1e-5);
    for (&a, &c) in r1.iter().zip(&r2) {
        assert!((a - c).abs() < 1e-5);
    }

    let mut gn: Vec<f32> = (0..4 * 17).map(|i| (i as f32) * 0.15 - 3.0).collect();
    group_norm_inplace(&mut gn, 4, 17, 2, None, None, 1e-5);
    assert!(gn[..34].iter().sum::<f32>().abs() < 1e-4);

    let mut bn = vec![2.0f32; 2 * 13];
    batch_norm_infer_inplace(&mut bn, 2, 13, &[1.0, 3.0], &[1.0, 4.0], None, None, 0.0);
    assert!((bn[0] - 1.0).abs() < 1e-5 && (bn[13] + 0.5).abs() < 1e-5);

    let mut ln2d: Vec<f32> = (0..6 * 11).map(|i| (i as f32) * 0.2 - 5.0).collect();
    layer_norm_2d_chw_inplace(&mut ln2d, 6, 11, None, None, 1e-6);
    for s in 0..11 {
        let mean: f32 = (0..6).map(|c| ln2d[c * 11 + s]).sum::<f32>() / 6.0;
        assert!(mean.abs() < 1e-4);
    }

    // 2. Prepacked Conv1d, Conv2d 1x1, ConvTranspose1d/2d, Winograd tile sharding, 5x5 & s2 DWConv
    let mut scratch = Vec::new();
    let p_dw5 = Conv2dParams {
        in_channels: 4,
        out_channels: 4,
        in_h: 9,
        in_w: 11,
        kernel_h: 5,
        kernel_w: 5,
        stride_h: 1,
        stride_w: 1,
        pad_h: 2,
        pad_w: 2,
        dilation_h: 1,
        dilation_w: 1,
        groups: 4,
    };
    let x_dw: Vec<f32> = (0..4 * 99).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
    let w_dw5: Vec<f32> = (0..4 * 25).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let mut o_dw5 = vec![0.0f32; 4 * 99];
    depthwise_conv2d_f32(&x_dw, &w_dw5, None, p_dw5, &mut o_dw5);
    let mut ref_mid = 0.0f32;
    for ky in 0..5 {
        for kx in 0..5 {
            ref_mid += x_dw[(2 + ky) * 11 + (3 + kx)] * w_dw5[ky * 5 + kx];
        }
    }
    assert!((o_dw5[4 * 11 + 5] - ref_mid).abs() < 1e-4);

    let p_dw2 = Conv2dParams {
        in_channels: 4,
        out_channels: 4,
        in_h: 12,
        in_w: 14,
        kernel_h: 3,
        kernel_w: 3,
        stride_h: 2,
        stride_w: 2,
        pad_h: 1,
        pad_w: 1,
        dilation_h: 1,
        dilation_w: 1,
        groups: 4,
    };
    let x_dw2: Vec<f32> = (0..4 * 12 * 14)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
        .collect();
    let w_dw2: Vec<f32> = (0..4 * 9).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
    let mut o_dw2 = vec![0.0f32; 4 * 6 * 7];
    depthwise_conv2d_f32(&x_dw2, &w_dw2, None, p_dw2, &mut o_dw2);
    assert!(o_dw2.iter().all(|v| v.is_finite()));

    let p_dw1 = Conv1dParams {
        in_channels: 4,
        out_channels: 4,
        in_len: 29,
        kernel_size: 7,
        stride: 1,
        padding: 3,
        dilation: 1,
        groups: 4,
    };
    let mut o_dw1 = vec![0.0f32; 4 * 29];
    depthwise_conv1d_f32(&x_dw[..4 * 29], &w_dw5[..4 * 7], None, p_dw1, &mut o_dw1);
    assert!(o_dw1.iter().all(|v| v.is_finite()));

    // Winograd prepacked + tile sharding
    let (ci, co, h, w_sz) = (16usize, 16usize, 7usize, 9usize);
    let xw: Vec<f32> = (0..ci * h * w_sz)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.08)
        .collect();
    let ww: Vec<f32> = (0..co * ci * 9)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
        .collect();
    let bw = vec![0.1f32; co];
    let mut w_pack = vec![0.0f32; winograd_3x3_packed_filter_len(co, ci)];
    prepack_winograd_3x3_filter(&ww, co, ci, &mut w_pack);
    let mut o_full = vec![0.0f32; co * h * w_sz];
    let mut o_shard = vec![0.0f32; co * h * w_sz];
    conv2d_winograd_3x3_prepacked(
        &xw,
        &w_pack,
        Some(&bw),
        ci,
        co,
        h,
        w_sz,
        EpilogueAct::Relu,
        &mut o_full,
        &mut scratch,
    );
    let tot_t = h.div_ceil(2) * w_sz.div_ceil(2);
    conv2d_winograd_3x3_prepacked_tile_range(
        &xw,
        &w_pack,
        Some(&bw),
        ci,
        co,
        h,
        w_sz,
        0,
        tot_t / 2,
        EpilogueAct::Relu,
        &mut o_shard,
        &mut scratch,
    );
    conv2d_winograd_3x3_prepacked_tile_range(
        &xw,
        &w_pack,
        Some(&bw),
        ci,
        co,
        h,
        w_sz,
        tot_t / 2,
        tot_t,
        EpilogueAct::Relu,
        &mut o_shard,
        &mut scratch,
    );
    for (&a, &c) in o_full.iter().zip(&o_shard) {
        assert!((a - c).abs() < 1e-5);
    }

    // Prepacked Conv1d, 1x1 Conv2d, ConvTranspose1d, ConvTranspose2d
    let p1 = Conv1dParams {
        in_channels: 8,
        out_channels: 12,
        in_len: 15,
        kernel_size: 1,
        stride: 1,
        padding: 0,
        dilation: 1,
        groups: 1,
    };
    let mut p1w = vec![0.0f32; conv1d_packed_weight_len(12, 8, 1)];
    prepack_conv1d_weight(&ww[..96], 12, 8, 1, &mut p1w);
    let (mut r1c, mut g1c) = (vec![0.0f32; 12 * 15], vec![0.0f32; 12 * 15]);
    conv1d_f32_fused_with_scratch(
        &xw[..120],
        &ww[..96],
        None,
        p1,
        EpilogueAct::None,
        &mut r1c,
        &mut scratch,
    );
    conv1d_prepacked_fused(
        &xw[..120],
        &p1w,
        None,
        p1,
        EpilogueAct::None,
        &mut g1c,
        &mut scratch,
    );
    for (&a, &c) in r1c.iter().zip(&g1c) {
        assert!((a - c).abs() < 1e-4);
    }

    let mut p2w = vec![0.0f32; packed_rhs_len(12, 8)];
    prepack_conv2d_1x1_weight(&ww[..96], 12, 8, &mut p2w);
    let mut g2c = vec![0.0f32; 12 * 15];
    conv2d_1x1_prepacked_fused(
        &xw[..120],
        &p2w,
        None,
        8,
        12,
        15,
        EpilogueAct::None,
        &mut g2c,
        &mut scratch,
    );
    for (&a, &c) in r1c.iter().zip(&g2c) {
        assert!((a - c).abs() < 1e-4);
    }

    let pt1 = ConvTranspose1dParams {
        in_channels: 8,
        out_channels: 8,
        in_len: 10,
        kernel_size: 4,
        stride: 2,
        padding: 1,
        output_padding: 0,
        dilation: 1,
        groups: 1,
    };
    let mut ptw = vec![0.0f32; conv_transpose_1d_packed_weight_len(8, 8, 4)];
    prepack_conv_transpose_1d_weight(&ww[..256], 8, 8, 4, &mut ptw);
    let (mut rt1, mut gt1) = (
        vec![0.0f32; 8 * pt1.out_len()],
        vec![0.0f32; 8 * pt1.out_len()],
    );
    conv_transpose_1d_f32_with_scratch(&xw[..80], &ww[..256], None, pt1, &mut rt1, &mut scratch);
    conv_transpose_1d_prepacked(&xw[..80], &ptw, None, pt1, &mut gt1, &mut scratch);
    for (&a, &c) in rt1.iter().zip(&gt1) {
        assert!((a - c).abs() < 1e-4);
    }

    let pt2 = ConvTranspose2dParams {
        in_channels: 4,
        out_channels: 4,
        in_h: 4,
        in_w: 4,
        kernel_h: 2,
        kernel_w: 2,
        stride_h: 2,
        stride_w: 2,
        pad_h: 0,
        pad_w: 0,
        output_pad_h: 0,
        output_pad_w: 0,
        groups: 1,
    };
    let mut gt2 = vec![0.0f32; 4 * 8 * 8];
    conv_transpose_2d_f32(&xw[..64], &ww[..64], None, pt2, &mut gt2, &mut scratch);
    assert!(gt2.iter().all(|v| v.is_finite()));

    let p2f = Conv2dParams {
        in_channels: 8,
        out_channels: 12,
        in_h: 3,
        in_w: 5,
        kernel_h: 1,
        kernel_w: 1,
        stride_h: 1,
        stride_w: 1,
        pad_h: 0,
        pad_w: 0,
        dilation_h: 1,
        dilation_w: 1,
        groups: 1,
    };
    let mut r2f = vec![0.0f32; 12 * 15];
    conv2d_f32_fused(
        &xw[..120],
        &ww[..96],
        None,
        p2f,
        EpilogueAct::None,
        &mut r2f,
        &mut scratch,
    );
    for (&a, &c) in r1c.iter().zip(&r2f) {
        assert!((a - c).abs() < 1e-4);
    }

    // 3. Online FlashAttention (T = 96 > KV_TILE=64) + SIMD128 RoPE
    let (seq, nh, hd) = (96usize, 2usize, 16usize);
    let qkv: Vec<f32> = (0..seq * nh * hd)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.08)
        .collect();
    let mut o_attn = vec![0.0f32; seq * nh * hd];
    sdpa_mha_strided_f32(
        &qkv,
        &qkv,
        &qkv,
        None,
        MhaSdpaParams {
            q_len: seq,
            kv_len: seq,
            num_heads: nh,
            num_kv_heads: nh,
            head_dim: hd,
            scale: 0.25,
            causal: true,
            query_pos_offset: 0,
        },
        &mut o_attn,
        &mut scratch,
    );
    // Row 0 causal attention must exactly equal v[0]
    for i in 0..(nh * hd) {
        assert!((o_attn[i] - qkv[i]).abs() < 1e-4);
    }
    let mut rx: Vec<f32> = (0..18).map(|i| i as f32 * 0.2 - 1.5).collect();
    let orig_rx = rx.clone();
    let cos: Vec<f32> = (0..9).map(|i| sin_cos_fast(i as f32 * 0.3).1).collect();
    let sin: Vec<f32> = (0..9).map(|i| sin_cos_fast(i as f32 * 0.3).0).collect();
    rope_apply_cos_sin_half_split_f32(&mut rx, &cos, &sin, false);
    rope_apply_cos_sin_half_split_f32(&mut rx, &cos, &sin, true);
    for (&a, &c) in rx.iter().zip(&orig_rx) {
        assert!((a - c).abs() < 1e-5);
    }

    // 4. SIMD128 LSTM & GRU + Vision (bilinear, maxpool, GAP)
    let (h_dim, in_d) = (10usize, 6usize);
    let lx = vec![0.25f32; in_d];
    let lh = vec![0.1f32; h_dim];
    let lc = vec![0.3f32; h_dim];
    let lw_ih = vec![0.1f32; 4 * h_dim * in_d];
    let lw_hh = vec![-0.05f32; 4 * h_dim * h_dim];
    let (mut lh_out, mut lc_out) = (vec![0.0f32; h_dim], vec![0.0f32; h_dim]);
    lstm_step_f32(
        &lx,
        &lh,
        &lc,
        &lw_ih,
        &lw_hh,
        None,
        None,
        &mut lh_out,
        &mut lc_out,
        &mut scratch,
    );
    let pre = 0.25 * 6.0 * 0.1 + 0.1 * 10.0 * (-0.05);
    let c_exp = sigmoid(pre) * 0.3 + sigmoid(pre) * tanh_fast(pre);
    assert!(
        (lc_out[0] - c_exp).abs() < 1e-4
            && (lh_out[9] - sigmoid(pre) * tanh_fast(c_exp)).abs() < 1e-4
    );

    let mut gh_out = vec![0.0f32; h_dim];
    gru_step_f32(
        &lx,
        &lh,
        &lw_ih[..3 * h_dim * in_d],
        &lw_hh[..3 * h_dim * h_dim],
        None,
        None,
        &mut gh_out,
        &mut scratch,
    );
    assert!(gh_out.iter().all(|v| v.is_finite()));

    let v_src: Vec<f32> = (0..2 * 5 * 7).map(|i| i as f32 * 0.1).collect();
    let mut v_bil = vec![0.0f32; 2 * 9 * 11];
    bilinear_resize_2d_f32(
        &v_src,
        2,
        5,
        7,
        9,
        11,
        ResizeMode::PytorchHalfPixel,
        &mut v_bil,
    );
    let mut v_mp = vec![0.0f32; 2 * 5 * 7];
    max_pool_2d_f32(&v_src, 2, 5, 7, 3, 3, 1, 1, 1, 1, &mut v_mp);
    let mut v_gap = vec![0.0f32; 2];
    global_avg_pool_2d_f32(&v_src, 2, 35, &mut v_gap);
    assert!(
        (v_gap[0] - 1.7).abs() < 1e-4 && v_bil.iter().all(|v| v.is_finite()) && v_mp[0] >= v_src[0]
    );
}

fn main() {
    check_q4_and_q8_sdot();
    check_gemm_kc_and_activations();
    check_norms_conv_attn_rnn_vision();
}
