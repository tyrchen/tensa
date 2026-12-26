//! Orthogonal end-to-end Metal kernel test suite for `ace-music-metal-runtime`
//! (`clade:VP-50`, Domain D34).
//!
//! Directly tests EVERY compute kernel, loader path, quantization format, and arena/residency
//! primitive exposed by `ace-music-metal-runtime` across prime/odd dimensions against pure-Rust
//! FP64/FP32 CPU references, plus exhaustive bounds/alignment/error guards.
#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::{io::Write as _, sync::Arc};

use half::{bf16, f16};
use tempfile::NamedTempFile;
use tensa_ace_music::{
    core::WeightPrecision,
    metal_runtime::{
        DeviceContext, LinearWeight, MetalContext, MetalError, QUANT_GROUP_SIZE, SafetensorsReader,
        ScratchArena,
        decoder_ops::{
            Conv2dParams, ConvTranspose2dParams, encode_add_f32, encode_bottleneck_to_nhwc_f16,
            encode_conv_transpose2d_phase_f16, encode_conv1d_k1_f32, encode_conv2d_direct_f16,
            encode_f16_to_f32, encode_f32_to_f16, encode_snake_beta_1d_f32,
            encode_snake_beta_2d_f16, encode_split_stereo_nhwc_f16,
        },
        dit_ops::{
            encode_dit_concat4_bf16, encode_dit_extract_gdn_audio_q_bf16,
            encode_dit_refiner_add_bf16, encode_dit_reverse_rows_bf16, encode_dit_reverse_rows_f32,
        },
        gdn_attn::{
            CausalConv1dParams, GdnScanParams, SdpaParams, encode_causal_conv1d_silu_bf16,
            encode_gdn_chunkwise_wy_f32, encode_gdn_recurrent_scan_f32, encode_kv_cache_write_bf16,
            encode_partial_rope_bf16, encode_sdpa_gqa_gated_bf16, encode_split_q_gate_bf16,
            gdn_wy_scratch_bytes,
        },
        ops::{
            encode_add_bf16, encode_add_rmsnorm_offset_bf16, encode_bf16_to_f32,
            encode_embed_lookup_bf16, encode_f32_to_bf16, encode_linear, encode_linear_bf16,
            encode_loop_ortho_inject_bf16, encode_rmsnorm_gated_bf16, encode_rmsnorm_offset_bf16,
            encode_scale_rows_bf16_by_f32, encode_swiglu_bf16, encode_swiglu_split_bf16,
        },
        quantize_bf16_to_int4_g32, quantize_bf16_to_int8_g32,
    },
};

fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

fn to_bf16(v: &[f32]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x)).collect()
}

fn to_f16(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

fn max_abs_bf16(got: &[bf16], expected: &[f64]) -> f64 {
    got.iter()
        .zip(expected.iter())
        .map(|(a, &b)| (f64::from(a.to_f32()) - b).abs())
        .fold(0.0f64, f64::max)
}

fn max_abs_f16(got: &[f16], expected: &[f64]) -> f64 {
    got.iter()
        .zip(expected.iter())
        .map(|(a, &b)| (f64::from(a.to_f32()) - b).abs())
        .fold(0.0f64, f64::max)
}

fn max_abs_f32(got: &[f32], expected: &[f64]) -> f64 {
    got.iter()
        .zip(expected.iter())
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0f64, f64::max)
}

fn cpu_gemm_bf16(
    x: &[bf16],
    w: &[bf16],
    bias: Option<&[bf16]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = bias.map_or(0.0, |b| f64::from(b[c].to_f32()));
            for p in 0..k {
                acc += f64::from(x[r * k + p].to_f32()) * f64::from(w[c * k + p].to_f32());
            }
            out[r * n + c] = acc;
        }
    }
    out
}

fn write_safetensors(tensors: &[(&str, &str, &[usize], Vec<u8>)]) -> NamedTempFile {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hb = serde_json::to_vec(&header).expect("ser");
    let mut f = NamedTempFile::new().expect("tmp");
    f.write_all(&(hb.len() as u64).to_le_bytes()).expect("len");
    f.write_all(&hb).expect("hdr");
    f.write_all(&payload).expect("payload");
    f.flush().expect("flush");
    f
}

fn cpu_gdn_scan(
    mixed: &[bf16],
    b_raw: &[bf16],
    a_raw: &[bf16],
    a_log: &[f32],
    dt_bias: &[f32],
    init_state: &[f32],
    p: GdnScanParams,
) -> (Vec<f64>, Vec<f64>) {
    let conv_dim = p.num_k_heads * p.head_k_dim * 2 + p.num_v_heads * p.head_v_dim;
    let q_total = p.num_k_heads * p.head_k_dim;
    let q_scale = 1.0 / (p.head_k_dim as f64).sqrt();
    let mut state: Vec<f64> = init_state.iter().map(|&v| f64::from(v)).collect();
    let mut committed = state.clone();
    let mut out = vec![0.0f64; p.seq_len * p.num_v_heads * p.head_v_dim];

    for t in 0..p.seq_len {
        for hv in 0..p.num_v_heads {
            let hk = hv / (p.num_v_heads / p.num_k_heads);
            let row = t * conv_dim;
            let q_s = &mixed[row + hk * p.head_k_dim..row + (hk + 1) * p.head_k_dim];
            let k_s =
                &mixed[row + q_total + hk * p.head_k_dim..row + q_total + (hk + 1) * p.head_k_dim];
            let v_s = &mixed[row + 2 * q_total + hv * p.head_v_dim
                ..row + 2 * q_total + (hv + 1) * p.head_v_dim];

            let q_sq: f64 = q_s.iter().map(|v| f64::from(v.to_f32()).powi(2)).sum();
            let k_sq: f64 = k_s.iter().map(|v| f64::from(v.to_f32()).powi(2)).sum();
            let q_hat: Vec<f64> = q_s
                .iter()
                .map(|v| f64::from(v.to_f32()) / (q_sq + 1e-6).sqrt() * q_scale)
                .collect();
            let k_hat: Vec<f64> = k_s
                .iter()
                .map(|v| f64::from(v.to_f32()) / (k_sq + 1e-6).sqrt())
                .collect();

            let b = f64::from(b_raw[t * p.num_v_heads + hv].to_f32());
            let a = f64::from(a_raw[t * p.num_v_heads + hv].to_f32());
            let beta = 1.0 / (1.0 + (-b).exp());
            let sp_in = a + f64::from(dt_bias[hv]);
            let sp = if sp_in > 20.0 {
                sp_in
            } else {
                (1.0 + sp_in.exp()).ln()
            };
            let gamma = (-f64::from(a_log[hv]).exp() * sp).exp();

            let s_off = hv * p.head_k_dim * p.head_v_dim;
            for dv in 0..p.head_v_dim {
                let mut kv_dot = 0.0f64;
                for dk in 0..p.head_k_dim {
                    kv_dot += state[s_off + dk * p.head_v_dim + dv] * k_hat[dk];
                }
                let delta = beta * (f64::from(v_s[dv].to_f32()) - gamma * kv_dot);
                let mut y = 0.0f64;
                for dk in 0..p.head_k_dim {
                    let idx = s_off + dk * p.head_v_dim + dv;
                    state[idx] = gamma * state[idx] + k_hat[dk] * delta;
                    y += state[idx] * q_hat[dk];
                }
                out[(t * p.num_v_heads + hv) * p.head_v_dim + dv] = y;
            }
        }
        if t + 1 == p.commit_len {
            committed.clone_from(&state);
        }
    }
    (out, committed)
}

#[test]
fn metal_e2e_context_metal3_shared_and_residency_lifecycle() {
    let ctx = MetalContext::new().expect("default MetalContext");
    assert!(!ctx.device_name().is_empty());
    assert!(ctx.aot_metallib_bytes() > 0);

    let m3 = MetalContext::new_metal3().expect("Metal3 context");
    assert!(!m3.supports_nax());

    let shared_dev = Arc::new(DeviceContext::new().expect("DeviceContext"));
    let from_shared = MetalContext::from_shared(shared_dev).expect("from_shared");
    assert_eq!(from_shared.device_name(), ctx.device_name());

    let buf = ctx.alloc_buffer(512).expect("buf");
    let mut res = ctx.new_residency_set(8).expect("res");
    res.add_buffer(&buf);
    res.commit_and_request();
    ctx.attach_residency_set(&res);
    ctx.detach_residency_set(&res);
}

#[test]
fn metal_e2e_scratch_arena_alignment_watermarks_and_poison_resistance() {
    let ctx = MetalContext::new().expect("ctx");
    let arena = ScratchArena::new(&ctx, 1024).expect("arena");
    assert_eq!(arena.capacity(), 1024);
    assert_eq!(arena.used_bytes(), 0);

    let s1 = arena.alloc(17).expect("alloc 17B");
    assert_eq!(s1.offset(), 0);
    assert_eq!(s1.byte_len(), 17);
    assert_eq!(arena.used_bytes(), 17);

    // Next allocation rounds up cursor to 256-byte alignment (min alloc block is 16B).
    let s2 = arena.alloc_elems::<f32>(3).expect("alloc 12B");
    assert_eq!(s2.offset(), 256);
    assert_eq!(arena.used_bytes(), 272);

    // Failed allocation must NOT advance cursor.
    assert!(arena.alloc(2048).is_err());
    assert_eq!(arena.used_bytes(), 272);

    let s3 = arena.alloc(512).expect("exact remaining 512B");
    assert_eq!(s3.offset(), 512);
    assert_eq!(arena.used_bytes(), 1024);
    assert!(arena.alloc(1).is_err());

    arena.reset();
    assert_eq!(arena.used_bytes(), 0);
    assert!(arena.alloc(1024).is_ok());
}

#[test]
fn metal_e2e_safetensors_sharded_flex_and_quantized_loaders() {
    let ctx = MetalContext::new().expect("ctx");
    let w_a_f32 = det_f32(1, 5 * 32, 0.4);
    let w_b_f32 = det_f32(2, 7 * 32, 0.4);
    let w_a_bf16 = to_bf16(&w_a_f32);
    let w_b_bf16 = to_bf16(&w_b_f32);
    let bias_f32 = det_f32(3, 5, 0.1);
    let bias_bf16 = to_bf16(&bias_f32);
    let w_f16 = to_f16(&det_f32(4, 32 * 4, 0.3));

    let shard1 = write_safetensors(&[
        (
            "a.weight",
            "BF16",
            &[5, 32],
            w_a_bf16.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (
            "a.bias",
            "BF16",
            &[5],
            bias_bf16.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (
            "f32.vec",
            "F32",
            &[5],
            bias_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    ]);
    let shard2 = write_safetensors(&[
        (
            "b.weight",
            "BF16",
            &[7, 32],
            w_b_bf16.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (
            "conv1x1.weight",
            "F16",
            &[32, 4, 1],
            w_f16.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    ]);

    let reader = SafetensorsReader::open_sharded(&[
        shard1.path().to_path_buf(),
        shard2.path().to_path_buf(),
    ])
    .expect("sharded");
    let summary = reader.summary();
    assert_eq!(summary.total_tensors, 5);
    assert!(reader.contains("a.weight") && reader.contains("conv1x1.weight"));
    assert_eq!(reader.info("conv1x1.weight").expect("info").dtype, "F16");

    // Dtype conversion loaders (`F32` -> `f32`/`bf16`/`f16`).
    let v_f32 = reader.load_f32_vec("f32.vec").expect("f32 vec");
    assert_eq!(v_f32, bias_f32);
    let b_f32 = reader.load_f32_buffer(&ctx, "a.bias").expect("bf16->f32");
    assert_eq!(b_f32.read_vec::<f32>(0, 5).expect("read").len(), 5);
    let b_f16 = reader.load_f16_buffer(&ctx, "f32.vec").expect("f32->f16");
    assert_eq!(b_f16.read_vec::<f16>(0, 5).expect("read").len(), 5);
    let b_bf16 = reader.load_bf16_buffer(&ctx, "f32.vec").expect("f32->bf16");
    assert_eq!(b_bf16.read_vec::<bf16>(0, 5).expect("read").len(), 5);

    // Transposed 1x1 conv `[32, 4, 1]` -> LinearWeight `[out=4, in=32]` in Int8!
    let lin_t = reader
        .load_linear_flex(&ctx, "conv1x1.weight", None, true, WeightPrecision::Int8)
        .expect("transposed int8");
    assert_eq!((lin_t.out_features(), lin_t.in_features()), (4, 32));

    // Stacked BF16 & flex loaders produce `[5 + 7, 32]`.
    let stacked_bf16 = reader
        .load_stacked_bf16_linear(&ctx, "a.weight", "b.weight", WeightPrecision::Bf16)
        .expect("stacked bf16");
    let stacked_q4 = reader
        .load_stacked_linear_flex(&ctx, "a.weight", "b.weight", WeightPrecision::Int4)
        .expect("stacked q4");
    assert_eq!(
        (stacked_bf16.out_features(), stacked_bf16.in_features()),
        (12, 32)
    );
    assert_eq!(
        (stacked_q4.out_features(), stacked_q4.in_features()),
        (12, 32)
    );
    assert!(stacked_q4.byte_len() < stacked_bf16.byte_len());
}

#[test]
fn metal_e2e_safetensors_and_quantization_error_guards() {
    let ctx = MetalContext::new().expect("ctx");
    assert_eq!(QUANT_GROUP_SIZE, 32);

    // Non-multiple of 32, length mismatch, undersized bias, and NaN weight rejected.
    assert!(matches!(
        quantize_bf16_to_int8_g32(&ctx, &[bf16::ZERO; 30], 1, 30, None),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        quantize_bf16_to_int8_g32(&ctx, &[bf16::ZERO; 32], 2, 32, None),
        Err(MetalError::Shape(_))
    ));
    // `alloc_buffer` floors allocations at 16B; out_features=16 requires 32B bias.
    let tiny_bias = ctx.alloc_buffer(16).expect("tiny bias");
    assert!(matches!(
        quantize_bf16_to_int8_g32(&ctx, &[bf16::ZERO; 16 * 32], 16, 32, Some(tiny_bias)),
        Err(MetalError::Shape(_))
    ));
    let mut nan_w = vec![bf16::ZERO; 32];
    nan_w[7] = bf16::NAN;
    assert!(matches!(
        quantize_bf16_to_int8_g32(&ctx, &nan_w, 1, 32, None),
        Err(MetalError::Safetensors(_))
    ));
    assert!(matches!(
        quantize_bf16_to_int4_g32(&ctx, &nan_w, 1, 32, None),
        Err(MetalError::Safetensors(_))
    ));

    // Safetensors rank/dtype/bias/stacking error guards.
    let f = write_safetensors(&[
        ("u8.t", "U8", &[4, 32], vec![0u8; 128]),
        ("vec1d", "BF16", &[32], vec![0u8; 64]),
        ("w1", "BF16", &[4, 32], vec![0u8; 4 * 32 * 2]),
        ("w2", "BF16", &[4, 64], vec![0u8; 4 * 64 * 2]),
        ("bad_bias", "BF16", &[3], vec![0u8; 6]),
    ]);
    let r = SafetensorsReader::open(f.path()).expect("open");
    assert!(r.load_f32_vec("missing").is_err());
    assert!(r.load_f32_vec("u8.t").is_err());
    assert!(
        r.load_bf16_linear(&ctx, "vec1d", None, WeightPrecision::Bf16)
            .is_err()
    );
    assert!(
        r.load_bf16_linear(&ctx, "w1", Some("bad_bias"), WeightPrecision::Bf16)
            .is_err()
    );
    assert!(
        r.load_stacked_bf16_linear(&ctx, "w1", "w2", WeightPrecision::Bf16)
            .is_err()
    );
}

#[test]
fn metal_e2e_bf16_linear_prime_dims_gemv_gemm_and_metal3_parity() {
    for force_m3 in [false, true] {
        let ctx = if force_m3 {
            MetalContext::new_metal3().expect("m3")
        } else {
            MetalContext::new().expect("default")
        };
        // Prime (M, K, N) covering M=1 GEMV, M=7 M3, M=19 NAX32/M3, M=67/N=73 NAX64/M3.
        for (m, k, n, with_bias) in [
            (1usize, 53usize, 37usize, true),
            (7, 67, 41, false),
            (19, 73, 29, true),
            (67, 71, 73, true),
        ] {
            let x = to_bf16(&det_f32(10 + m as u64, m * k, 0.3));
            let w = to_bf16(&det_f32(20 + n as u64, n * k, 0.2));
            let b = to_bf16(&det_f32(30 + k as u64, n, 0.1));
            let expected = cpu_gemm_bf16(&x, &w, with_bias.then_some(b.as_slice()), m, k, n);

            let xb = ctx.buffer_from_slice(&x).expect("x");
            let wb = ctx.buffer_from_slice(&w).expect("w");
            let bb = ctx.buffer_from_slice(&b).expect("b");
            let yb = ctx.alloc_buffer(m * n * 2).expect("y");
            let batch = ctx.begin_batch().expect("batch");
            encode_linear_bf16(
                &ctx,
                &batch,
                xb.as_slice(),
                wb.as_slice(),
                with_bias.then(|| bb.as_slice()),
                yb.as_slice(),
                m,
                k,
                n,
            )
            .expect("encode");
            batch.commit_and_wait().expect("wait");
            let got = yb.read_vec::<bf16>(0, m * n).expect("read");
            let err = max_abs_bf16(&got, &expected);
            assert!(
                err < 3e-2,
                "bf16 linear m3={force_m3} ({m},{k},{n}) bias={with_bias} err={err}"
            );
        }
    }
}

#[test]
fn metal_e2e_int8_g32_linear_prime_rows_and_n_parity() {
    for force_m3 in [false, true] {
        let ctx = if force_m3 {
            MetalContext::new_metal3().expect("m3")
        } else {
            MetalContext::new().expect("default")
        };
        let k = 96usize;
        for (m, n, with_bias) in [(1usize, 17usize, true), (3, 37, false), (19, 73, true)] {
            let x = to_bf16(&det_f32(100 + m as u64, m * k, 0.3));
            let w = to_bf16(&det_f32(200 + n as u64, n * k, 0.25));
            let b = to_bf16(&det_f32(300, n, 0.1));
            let expected = cpu_gemm_bf16(&x, &w, with_bias.then_some(b.as_slice()), m, k, n);

            let b_buf = with_bias.then(|| ctx.buffer_from_slice(&b).expect("b"));
            let w_q8 = quantize_bf16_to_int8_g32(&ctx, &w, n, k, b_buf).expect("q8");
            let xb = ctx.buffer_from_slice(&x).expect("x");
            let yb = ctx.alloc_buffer(m * n * 2).expect("y");

            let batch = ctx.begin_batch().expect("batch");
            encode_linear(&ctx, &batch, xb.as_slice(), &w_q8, yb.as_slice(), m).expect("enc");
            batch.commit_and_wait().expect("wait");
            let got = yb.read_vec::<bf16>(0, m * n).expect("read");
            let err = max_abs_bf16(&got, &expected);
            assert!(
                err < 6e-2,
                "int8 linear m3={force_m3} ({m},{k},{n}) bias={with_bias} err={err}"
            );
        }
    }
}

#[test]
fn metal_e2e_int4_g32_linear_prime_rows_and_n_parity() {
    let ctx = MetalContext::new().expect("ctx");
    let k = 96usize;
    for (m, n, with_bias) in [(1usize, 17usize, true), (3, 29, false), (19, 73, true)] {
        let x = to_bf16(&det_f32(400 + m as u64, m * k, 0.3));
        let mut w = to_bf16(&det_f32(500 + n as u64, n * k, 0.2));
        // Make group 0 of row 0 constant (`span == 0`) to test zero-span affine handling.
        for slot in &mut w[..32] {
            *slot = bf16::from_f32(0.125);
        }
        let b = to_bf16(&det_f32(600, n, 0.1));
        let expected = cpu_gemm_bf16(&x, &w, with_bias.then_some(b.as_slice()), m, k, n);

        let b_buf = with_bias.then(|| ctx.buffer_from_slice(&b).expect("b"));
        let w_q4 = quantize_bf16_to_int4_g32(&ctx, &w, n, k, b_buf).expect("q4");
        let xb = ctx.buffer_from_slice(&x).expect("x");
        let yb = ctx.alloc_buffer(m * n * 2).expect("y");

        let batch = ctx.begin_batch().expect("batch");
        encode_linear(&ctx, &batch, xb.as_slice(), &w_q4, yb.as_slice(), m).expect("enc");
        batch.commit_and_wait().expect("wait");
        let got = yb.read_vec::<bf16>(0, m * n).expect("read");
        let err = max_abs_bf16(&got, &expected);
        assert!(
            err < 0.3,
            "int4 linear ({m},{k},{n}) bias={with_bias} err={err}"
        );
    }
}

#[test]
fn metal_e2e_embed_lookup_and_scale_rows_bf16_prime_dims() {
    let ctx = MetalContext::new().expect("ctx");
    let (vocab, seq_len, dim) = (29usize, 13usize, 71usize);
    let table = to_bf16(&det_f32(11, vocab * dim, 1.0));
    let ids: Vec<u32> = (0..seq_len).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
    let scales = det_f32(12, dim, 2.0);

    let tb = ctx.buffer_from_slice(&table).expect("t");
    let ib = ctx.buffer_from_slice(&ids).expect("ids");
    let sb = ctx.buffer_from_slice(&scales).expect("s");
    let emb_out = ctx.alloc_buffer(seq_len * dim * 2).expect("emb");
    let sc_out = ctx.alloc_buffer(seq_len * dim * 2).expect("sc");

    let batch = ctx.begin_batch().expect("batch");
    encode_embed_lookup_bf16(
        &ctx,
        &batch,
        tb.as_slice(),
        ib.as_slice(),
        emb_out.as_slice(),
        seq_len,
        dim,
        vocab,
    )
    .expect("embed");
    batch.memory_barrier();
    encode_scale_rows_bf16_by_f32(
        &ctx,
        &batch,
        emb_out.as_slice(),
        sb.as_slice(),
        sc_out.as_slice(),
        seq_len,
        dim,
    )
    .expect("scale");
    batch.commit_and_wait().expect("wait");

    let got_emb = emb_out
        .read_vec::<bf16>(0, seq_len * dim)
        .expect("read emb");
    let got_sc = sc_out.read_vec::<bf16>(0, seq_len * dim).expect("read sc");
    for (r, &tok) in ids.iter().enumerate() {
        let src = &table[tok as usize * dim..(tok as usize + 1) * dim];
        assert_eq!(&got_emb[r * dim..(r + 1) * dim], src);
        for d in 0..dim {
            let want = f64::from(src[d].to_f32()) * f64::from(scales[d]);
            assert!((f64::from(got_sc[r * dim + d].to_f32()) - want).abs() < 2e-2);
        }
    }
}

#[test]
fn metal_e2e_rmsnorm_offset_and_add_rmsnorm_prime_and_vec4_dims() {
    let ctx = MetalContext::new().expect("ctx");
    let eps = 1e-6f32;
    // Test both odd/prime dim=53 and vec4-aligned dim=132.
    for dim in [53usize, 132usize] {
        let rows = 7usize;
        let a = to_bf16(&det_f32(21 + dim as u64, rows * dim, 0.8));
        let b = to_bf16(&det_f32(22 + dim as u64, rows * dim, 0.6));
        let w = to_bf16(&det_f32(23 + dim as u64, dim, 0.3));

        let mut exp_res = vec![0.0f64; rows * dim];
        let mut exp_norm = vec![0.0f64; rows * dim];
        for r in 0..rows {
            let mut sum_sq = 0.0f64;
            for d in 0..dim {
                let s = f64::from(a[r * dim + d].to_f32()) + f64::from(b[r * dim + d].to_f32());
                exp_res[r * dim + d] = s;
                sum_sq += s * s;
            }
            let inv = (sum_sq / (dim as f64) + f64::from(eps)).sqrt().recip();
            for d in 0..dim {
                exp_norm[r * dim + d] =
                    exp_res[r * dim + d] * inv * (1.0 + f64::from(w[d].to_f32()));
            }
        }

        let ab = ctx.buffer_from_slice(&a).expect("a");
        let bb = ctx.buffer_from_slice(&b).expect("b");
        let wb = ctx.buffer_from_slice(&w).expect("w");
        let res_buf = ctx.alloc_buffer(rows * dim * 2).expect("res");
        let norm_fused = ctx.alloc_buffer(rows * dim * 2).expect("nf");
        let norm_plain = ctx.alloc_buffer(rows * dim * 2).expect("np");

        let batch = ctx.begin_batch().expect("batch");
        encode_add_rmsnorm_offset_bf16(
            &ctx,
            &batch,
            ab.as_slice(),
            bb.as_slice(),
            wb.as_slice(),
            res_buf.as_slice(),
            norm_fused.as_slice(),
            rows,
            dim,
            eps,
        )
        .expect("fused");
        batch.memory_barrier();
        encode_rmsnorm_offset_bf16(
            &ctx,
            &batch,
            res_buf.as_slice(),
            wb.as_slice(),
            norm_plain.as_slice(),
            rows,
            dim,
            eps,
        )
        .expect("plain");
        batch.commit_and_wait().expect("wait");

        let got_res = res_buf.read_vec::<bf16>(0, rows * dim).expect("res");
        let got_nf = norm_fused.read_vec::<bf16>(0, rows * dim).expect("nf");
        let got_np = norm_plain.read_vec::<bf16>(0, rows * dim).expect("np");
        assert!(max_abs_bf16(&got_res, &exp_res) < 2e-2, "dim={dim} res");
        assert!(max_abs_bf16(&got_nf, &exp_norm) < 2e-2, "dim={dim} fused");
        assert!(max_abs_bf16(&got_np, &exp_norm) < 2e-2, "dim={dim} plain");
    }
}

#[test]
fn metal_e2e_rmsnorm_gated_bf16_extreme_silu_and_prime_dim() {
    let ctx = MetalContext::new().expect("ctx");
    let (rows, dim, eps) = (7usize, 53usize, 1e-6f32);
    let x = det_f32(31, rows * dim, 1.0);
    let mut z = to_bf16(&det_f32(32, rows * dim, 2.0));
    z[0] = bf16::from_f32(-150.0);
    z[1] = bf16::ZERO;
    z[2] = bf16::from_f32(40.0);
    let w = to_bf16(&det_f32(33, dim, 0.5));

    let mut expected = vec![0.0f64; rows * dim];
    for r in 0..rows {
        let sum_sq: f64 = x[r * dim..(r + 1) * dim]
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum();
        let inv = (sum_sq / (dim as f64) + f64::from(eps)).sqrt().recip();
        for d in 0..dim {
            let zv = f64::from(z[r * dim + d].to_f32());
            let silu = if zv < -80.0 {
                0.0
            } else {
                zv / (1.0 + (-zv).exp())
            };
            // Plain weight `w` (NO `+1`!).
            expected[r * dim + d] =
                f64::from(x[r * dim + d]) * inv * f64::from(w[d].to_f32()) * silu;
        }
    }

    let xb = ctx.buffer_from_slice(&x).expect("x");
    let zb = ctx.buffer_from_slice(&z).expect("z");
    let wb = ctx.buffer_from_slice(&w).expect("w");
    let yb = ctx.alloc_buffer(rows * dim * 2).expect("y");
    let batch = ctx.begin_batch().expect("batch");
    encode_rmsnorm_gated_bf16(
        &ctx,
        &batch,
        xb.as_slice(),
        zb.as_slice(),
        wb.as_slice(),
        yb.as_slice(),
        rows,
        dim,
        eps,
    )
    .expect("gated");
    batch.commit_and_wait().expect("wait");

    let got = yb.read_vec::<bf16>(0, rows * dim).expect("read");
    assert_eq!(got[0], bf16::ZERO);
    assert_eq!(got[1], bf16::ZERO);
    assert!(got.iter().all(|v| v.to_f32().is_finite()));
    assert!(max_abs_bf16(&got, &expected) < 0.15);
}

#[test]
fn metal_e2e_swiglu_split_separate_add_and_bf16_f32_casts() {
    let ctx = MetalContext::new().expect("ctx");
    let (rows, inter) = (7usize, 53usize);
    let count = rows * inter;
    let gate = to_bf16(&det_f32(41, count, 1.2));
    let up = to_bf16(&det_f32(42, count, 1.2));
    let mut stacked = Vec::with_capacity(2 * count);
    for r in 0..rows {
        stacked.extend_from_slice(&gate[r * inter..(r + 1) * inter]);
        stacked.extend_from_slice(&up[r * inter..(r + 1) * inter]);
    }

    let expected_sw: Vec<f64> = gate
        .iter()
        .zip(up.iter())
        .map(|(g, u)| {
            let gv = f64::from(g.to_f32());
            let uv = f64::from(u.to_f32());
            (gv / (1.0 + (-gv).exp())) * uv
        })
        .collect();
    let expected_add: Vec<f64> = gate
        .iter()
        .zip(up.iter())
        .map(|(a, b)| f64::from(a.to_f32()) + f64::from(b.to_f32()))
        .collect();

    let gb = ctx.buffer_from_slice(&gate).expect("g");
    let ub = ctx.buffer_from_slice(&up).expect("u");
    let stb = ctx.buffer_from_slice(&stacked).expect("st");
    let sw_sep = ctx.alloc_buffer(count * 2).expect("sep");
    let sw_spl = ctx.alloc_buffer(count * 2).expect("spl");
    let add_out = ctx.alloc_buffer(count * 2).expect("add");
    let f32_buf = ctx.alloc_buffer(count * 4).expect("f32");
    let rt_buf = ctx.alloc_buffer(count * 2).expect("rt");

    let batch = ctx.begin_batch().expect("batch");
    encode_swiglu_bf16(
        &ctx,
        &batch,
        gb.as_slice(),
        ub.as_slice(),
        sw_sep.as_slice(),
        count,
    )
    .expect("swiglu");
    encode_swiglu_split_bf16(&ctx, &batch, stb.as_slice(), sw_spl.as_slice(), rows, inter)
        .expect("swiglu_split");
    encode_add_bf16(
        &ctx,
        &batch,
        gb.as_slice(),
        ub.as_slice(),
        add_out.as_slice(),
        count,
    )
    .expect("add");
    batch.memory_barrier();
    encode_bf16_to_f32(&ctx, &batch, sw_sep.as_slice(), f32_buf.as_slice(), count).expect("b2f");
    batch.memory_barrier();
    encode_f32_to_bf16(&ctx, &batch, f32_buf.as_slice(), rt_buf.as_slice(), count).expect("f2b");
    batch.commit_and_wait().expect("wait");

    let g_sep = sw_sep.read_vec::<bf16>(0, count).expect("r1");
    let g_spl = sw_spl.read_vec::<bf16>(0, count).expect("r2");
    let g_add = add_out.read_vec::<bf16>(0, count).expect("r3");
    let g_rt = rt_buf.read_vec::<bf16>(0, count).expect("r4");
    assert!(max_abs_bf16(&g_sep, &expected_sw) < 2e-2);
    assert_eq!(g_sep, g_spl);
    assert_eq!(g_sep, g_rt);
    assert!(max_abs_bf16(&g_add, &expected_add) < 2e-2);
}

#[test]
fn metal_e2e_loop_ortho_inject_both_modes_and_orthogonality_invariant() {
    let ctx = MetalContext::new().expect("ctx");
    let (rows, dim, eps) = (7usize, 73usize, 1e-6f32);
    let state = to_bf16(&det_f32(51, rows * dim, 1.0));
    let write = to_bf16(&det_f32(52, rows * dim, 0.8));
    let decay: Vec<f32> = (0..dim)
        .map(|i| 0.3 + 0.6 * (i as f32 / dim as f32))
        .collect();

    let mut exp_ortho = vec![0.0f64; rows * dim];
    let mut exp_add = vec![0.0f64; rows * dim];
    for r in 0..rows {
        let (mut rw, mut ww) = (0.0f64, 0.0f64);
        for d in 0..dim {
            let rv = f64::from(state[r * dim + d].to_f32()) * f64::from(decay[d]);
            let wv = f64::from(write[r * dim + d].to_f32());
            rw += rv * wv;
            ww += wv * wv;
        }
        let alpha = rw / (ww + f64::from(eps));
        for d in 0..dim {
            let rv = f64::from(state[r * dim + d].to_f32()) * f64::from(decay[d]);
            let wv = f64::from(write[r * dim + d].to_f32());
            exp_ortho[r * dim + d] = (rv - alpha * wv) + wv;
            exp_add[r * dim + d] = rv + wv;
        }
    }

    let sb = ctx.buffer_from_slice(&state).expect("s");
    let wb = ctx.buffer_from_slice(&write).expect("w");
    let db = ctx.buffer_from_slice(&decay).expect("d");
    let out_o = ctx.alloc_buffer(rows * dim * 2).expect("o");
    let out_a = ctx.alloc_buffer(rows * dim * 2).expect("a");
    let batch = ctx.begin_batch().expect("batch");
    encode_loop_ortho_inject_bf16(
        &ctx,
        &batch,
        sb.as_slice(),
        wb.as_slice(),
        db.as_slice(),
        out_o.as_slice(),
        rows,
        dim,
        Some(eps),
    )
    .expect("ortho");
    encode_loop_ortho_inject_bf16(
        &ctx,
        &batch,
        sb.as_slice(),
        wb.as_slice(),
        db.as_slice(),
        out_a.as_slice(),
        rows,
        dim,
        None,
    )
    .expect("add");
    batch.commit_and_wait().expect("wait");

    let got_o = out_o.read_vec::<bf16>(0, rows * dim).expect("ro");
    let got_a = out_a.read_vec::<bf16>(0, rows * dim).expect("ra");
    assert!(max_abs_bf16(&got_o, &exp_ortho) < 2e-2);
    assert!(max_abs_bf16(&got_a, &exp_add) < 2e-2);

    // Verify orthogonality: <(out_ortho - write), write> ≈ 0 per row.
    for r in 0..rows {
        let mut dot = 0.0f64;
        for d in 0..dim {
            let wv = f64::from(write[r * dim + d].to_f32());
            let perp = f64::from(got_o[r * dim + d].to_f32()) - wv;
            dot += perp * wv;
        }
        assert!(dot.abs() < 0.15, "row {r} orthogonality residual {dot}");
    }
}

#[test]
fn metal_e2e_dit_reverse_rows_bf16_and_f32_involution_prime_dims() {
    let ctx = MetalContext::new().expect("ctx");
    let (seq, dim) = (19usize, 53usize);
    let x_f32 = det_f32(61, seq * dim, 2.0);
    let x_bf16 = to_bf16(&x_f32);

    let b_src = ctx.buffer_from_slice(&x_bf16).expect("bs");
    let b_rev = ctx.alloc_buffer(seq * dim * 2).expect("br");
    let b_inv = ctx.alloc_buffer(seq * dim * 2).expect("bi");

    let f_src = ctx.buffer_from_slice(&x_f32).expect("fs");
    let f_rev = ctx.alloc_buffer(seq * dim * 4).expect("fr");
    let f_inv = ctx.alloc_buffer(seq * dim * 4).expect("fi");

    let batch = ctx.begin_batch().expect("batch");
    encode_dit_reverse_rows_bf16(&ctx, &batch, b_src.as_slice(), b_rev.as_slice(), seq, dim)
        .expect("rb1");
    encode_dit_reverse_rows_f32(&ctx, &batch, f_src.as_slice(), f_rev.as_slice(), seq, dim)
        .expect("rf1");
    batch.memory_barrier();
    encode_dit_reverse_rows_bf16(&ctx, &batch, b_rev.as_slice(), b_inv.as_slice(), seq, dim)
        .expect("rb2");
    encode_dit_reverse_rows_f32(&ctx, &batch, f_rev.as_slice(), f_inv.as_slice(), seq, dim)
        .expect("rf2");
    batch.commit_and_wait().expect("wait");

    let got_br = b_rev.read_vec::<bf16>(0, seq * dim).expect("gbr");
    let got_bi = b_inv.read_vec::<bf16>(0, seq * dim).expect("gbi");
    let got_fr = f_rev.read_vec::<f32>(0, seq * dim).expect("gfr");
    let got_fi = f_inv.read_vec::<f32>(0, seq * dim).expect("gfi");

    assert_eq!(got_bi, x_bf16);
    assert_eq!(got_fi, x_f32);
    for r in 0..seq {
        let rev_r = seq - 1 - r;
        assert_eq!(
            &got_br[r * dim..(r + 1) * dim],
            &x_bf16[rev_r * dim..(rev_r + 1) * dim]
        );
        assert_eq!(
            &got_fr[r * dim..(r + 1) * dim],
            &x_f32[rev_r * dim..(rev_r + 1) * dim]
        );
    }
}

#[test]
fn metal_e2e_dit_refiner_add_extract_gdn_q_and_concat4_prime_dims() {
    let ctx = MetalContext::new().expect("ctx");

    // 1) Refiner add: prefix [0..5) untouched; audio [5..12) adds scale * delta.
    let (prefix, audio_frames, dim) = (5usize, 7usize, 37usize);
    let total = prefix + audio_frames;
    let mixed = to_bf16(&det_f32(71, total * dim, 1.0));
    let delta = to_bf16(&det_f32(72, audio_frames * dim, 0.5));
    let scale = 0.35f32;
    let mb = ctx.buffer_from_slice(&mixed).expect("m");
    let db = ctx.buffer_from_slice(&delta).expect("d");

    // 2) Extract GDN audio Q (forward and reversed scan order).
    let (conv_dim, q_dim) = (59usize, 23usize);
    let gdn_mixed = to_bf16(&det_f32(73, total * conv_dim, 1.0));
    let gmb = ctx.buffer_from_slice(&gdn_mixed).expect("gm");
    let q_fwd = ctx.alloc_buffer(audio_frames * q_dim * 2).expect("qf");
    let q_rev = ctx.alloc_buffer(audio_frames * q_dim * 2).expect("qr");

    // 3) Concat4 `[frames, h]` x 4 -> `[frames, 4*h]`.
    let (c_frames, h) = (7usize, 29usize);
    let a = to_bf16(&det_f32(74, c_frames * h, 1.0));
    let b = to_bf16(&det_f32(75, c_frames * h, 1.0));
    let c = to_bf16(&det_f32(76, c_frames * h, 1.0));
    let d = to_bf16(&det_f32(77, c_frames * h, 1.0));
    let ab = ctx.buffer_from_slice(&a).expect("a");
    let bb = ctx.buffer_from_slice(&b).expect("b");
    let cb = ctx.buffer_from_slice(&c).expect("c");
    let db4 = ctx.buffer_from_slice(&d).expect("d");
    let c4_out = ctx.alloc_buffer(c_frames * 4 * h * 2).expect("c4");

    let batch = ctx.begin_batch().expect("batch");
    encode_dit_refiner_add_bf16(
        &ctx,
        &batch,
        mb.as_slice(),
        db.as_slice(),
        prefix,
        audio_frames,
        dim,
        scale,
    )
    .expect("refiner");
    encode_dit_extract_gdn_audio_q_bf16(
        &ctx,
        &batch,
        gmb.as_slice(),
        q_fwd.as_slice(),
        total,
        conv_dim,
        q_dim,
        prefix,
        audio_frames,
        false,
    )
    .expect("q_fwd");
    encode_dit_extract_gdn_audio_q_bf16(
        &ctx,
        &batch,
        gmb.as_slice(),
        q_rev.as_slice(),
        total,
        conv_dim,
        q_dim,
        prefix,
        audio_frames,
        true,
    )
    .expect("q_rev");
    encode_dit_concat4_bf16(
        &ctx,
        &batch,
        ab.as_slice(),
        bb.as_slice(),
        cb.as_slice(),
        db4.as_slice(),
        c4_out.as_slice(),
        c_frames,
        h,
    )
    .expect("c4");
    batch.commit_and_wait().expect("wait");

    let got_m = mb.read_vec::<bf16>(0, total * dim).expect("gm");
    assert_eq!(&got_m[..prefix * dim], &mixed[..prefix * dim]);
    for t in 0..audio_frames {
        for j in 0..dim {
            let want = f64::from(mixed[(prefix + t) * dim + j].to_f32())
                + f64::from(scale) * f64::from(delta[t * dim + j].to_f32());
            assert!((f64::from(got_m[(prefix + t) * dim + j].to_f32()) - want).abs() < 2e-2);
        }
    }

    let got_qf = q_fwd
        .read_vec::<bf16>(0, audio_frames * q_dim)
        .expect("gqf");
    let got_qr = q_rev
        .read_vec::<bf16>(0, audio_frames * q_dim)
        .expect("gqr");
    for t in 0..audio_frames {
        let fwd_row = prefix + t;
        let rev_row = total - 1 - fwd_row;
        assert_eq!(
            &got_qf[t * q_dim..(t + 1) * q_dim],
            &gdn_mixed[fwd_row * conv_dim..fwd_row * conv_dim + q_dim]
        );
        assert_eq!(
            &got_qr[t * q_dim..(t + 1) * q_dim],
            &gdn_mixed[rev_row * conv_dim..rev_row * conv_dim + q_dim]
        );
    }

    let got_c4 = c4_out.read_vec::<bf16>(0, c_frames * 4 * h).expect("gc4");
    for t in 0..c_frames {
        let base = t * 4 * h;
        assert_eq!(&got_c4[base..base + h], &a[t * h..(t + 1) * h]);
        assert_eq!(&got_c4[base + h..base + 2 * h], &b[t * h..(t + 1) * h]);
        assert_eq!(&got_c4[base + 2 * h..base + 3 * h], &c[t * h..(t + 1) * h]);
        assert_eq!(&got_c4[base + 3 * h..base + 4 * h], &d[t * h..(t + 1) * h]);
    }
}

#[test]
fn metal_e2e_causal_conv1d_silu_forward_reverse_and_stateful_streaming_parity() {
    let ctx = MetalContext::new().expect("ctx");
    let (seq, ch, k_sz) = (17usize, 53usize, 4usize);
    let x = to_bf16(&det_f32(81, seq * ch, 0.5));
    let w = to_bf16(&det_f32(82, ch * k_sz, 0.3));

    // CPU reference for forward and reverse causal depthwise conv1d + SiLU.
    let cpu_conv = |reverse: bool| -> Vec<f64> {
        let mut out = vec![0.0f64; seq * ch];
        for c in 0..ch {
            let mut win = vec![0.0f64; k_sz - 1];
            for t in 0..seq {
                let src_t = if reverse { seq - 1 - t } else { t };
                let cur = f64::from(x[src_t * ch + c].to_f32());
                let mut acc = 0.0f64;
                for k in 0..(k_sz - 1) {
                    acc += win[k] * f64::from(w[c * k_sz + k].to_f32());
                }
                acc += cur * f64::from(w[c * k_sz + (k_sz - 1)].to_f32());
                out[t * ch + c] = acc / (1.0 + (-acc).exp());
                win.rotate_left(1);
                win[k_sz - 2] = cur;
            }
        }
        out
    };
    let ref_fwd = cpu_conv(false);
    let ref_rev = cpu_conv(true);

    let xb = ctx.buffer_from_slice(&x).expect("x");
    let wb = ctx.buffer_from_slice(&w).expect("w");
    let st_fwd = ctx
        .buffer_from_slice(&vec![bf16::ZERO; (k_sz - 1) * ch])
        .expect("st1");
    let st_rev = ctx
        .buffer_from_slice(&vec![bf16::ZERO; (k_sz - 1) * ch])
        .expect("st2");
    let st_chunk = ctx
        .buffer_from_slice(&vec![bf16::ZERO; (k_sz - 1) * ch])
        .expect("st3");
    let out_fwd = ctx.alloc_buffer(seq * ch * 2).expect("of");
    let out_rev = ctx.alloc_buffer(seq * ch * 2).expect("or");
    let out_chunk = ctx.alloc_buffer(seq * ch * 2).expect("oc");

    let batch = ctx.begin_batch().expect("batch");
    encode_causal_conv1d_silu_bf16(
        &ctx,
        &batch,
        xb.as_slice(),
        wb.as_slice(),
        st_fwd.as_slice(),
        out_fwd.as_slice(),
        CausalConv1dParams {
            seq_len: seq,
            channels: ch,
            kernel_size: k_sz,
            has_state: false,
            update_state: true,
            reverse: false,
        },
    )
    .expect("fwd");
    encode_causal_conv1d_silu_bf16(
        &ctx,
        &batch,
        xb.as_slice(),
        wb.as_slice(),
        st_rev.as_slice(),
        out_rev.as_slice(),
        CausalConv1dParams {
            seq_len: seq,
            channels: ch,
            kernel_size: k_sz,
            has_state: false,
            update_state: false,
            reverse: true,
        },
    )
    .expect("rev");
    // Two-chunk stateful streaming (10 + 7 == 17).
    encode_causal_conv1d_silu_bf16(
        &ctx,
        &batch,
        xb.subslice(0, 10 * ch * 2).expect("x0"),
        wb.as_slice(),
        st_chunk.as_slice(),
        out_chunk.subslice(0, 10 * ch * 2).expect("o0"),
        CausalConv1dParams {
            seq_len: 10,
            channels: ch,
            kernel_size: k_sz,
            has_state: false,
            update_state: true,
            reverse: false,
        },
    )
    .expect("c0");
    batch.memory_barrier();
    encode_causal_conv1d_silu_bf16(
        &ctx,
        &batch,
        xb.subslice(10 * ch * 2, 7 * ch * 2).expect("x1"),
        wb.as_slice(),
        st_chunk.as_slice(),
        out_chunk.subslice(10 * ch * 2, 7 * ch * 2).expect("o1"),
        CausalConv1dParams {
            seq_len: 7,
            channels: ch,
            kernel_size: k_sz,
            has_state: true,
            update_state: true,
            reverse: false,
        },
    )
    .expect("c1");
    batch.commit_and_wait().expect("wait");

    let got_fwd = out_fwd.read_vec::<bf16>(0, seq * ch).expect("rf");
    let got_rev = out_rev.read_vec::<bf16>(0, seq * ch).expect("rr");
    let got_chk = out_chunk.read_vec::<bf16>(0, seq * ch).expect("rc");
    assert!(max_abs_bf16(&got_fwd, &ref_fwd) < 1.5e-2);
    assert!(max_abs_bf16(&got_rev, &ref_rev) < 1.5e-2);
    assert_eq!(
        got_fwd, got_chk,
        "chunked stateful conv1d must match single-shot bit-for-bit"
    );
}

#[test]
fn metal_e2e_gdn_recurrent_scan_f32_gqa_and_partial_commit_parity() {
    let ctx = MetalContext::new().expect("ctx");
    let p_full = GdnScanParams {
        seq_len: 13,
        commit_len: 13,
        num_k_heads: 2,
        num_v_heads: 4,
        head_k_dim: 37,
        head_v_dim: 32,
    };
    let conv_dim =
        p_full.num_k_heads * p_full.head_k_dim * 2 + p_full.num_v_heads * p_full.head_v_dim;
    let mixed = to_bf16(&det_f32(91, p_full.seq_len * conv_dim, 0.35));
    let b_raw = to_bf16(&det_f32(92, p_full.seq_len * p_full.num_v_heads, 0.5));
    let a_raw = to_bf16(&det_f32(93, p_full.seq_len * p_full.num_v_heads, 0.4));
    let a_log = vec![-1.2f32, -0.4, 0.1, 0.8];
    let dt_bias = vec![0.2f32, 0.4, 0.6, 0.8];
    let init_st = det_f32(
        94,
        p_full.num_v_heads * p_full.head_k_dim * p_full.head_v_dim,
        0.05,
    );

    let (ref_out, ref_st) =
        cpu_gdn_scan(&mixed, &b_raw, &a_raw, &a_log, &dt_bias, &init_st, p_full);

    // Partial commit at token 5, then resume tokens [5..13).
    let p_part = GdnScanParams {
        commit_len: 5,
        ..p_full
    };
    let (_, ref_st5) = cpu_gdn_scan(&mixed, &b_raw, &a_raw, &a_log, &dt_bias, &init_st, p_part);

    let mb = ctx.buffer_from_slice(&mixed).expect("m");
    let bb = ctx.buffer_from_slice(&b_raw).expect("b");
    let ab = ctx.buffer_from_slice(&a_raw).expect("a");
    let alb = ctx.buffer_from_slice(&a_log).expect("al");
    let dtb = ctx.buffer_from_slice(&dt_bias).expect("dt");
    let st_full = ctx.buffer_from_slice(&init_st).expect("stf");
    let st_part = ctx.buffer_from_slice(&init_st).expect("stp");
    let out_full = ctx.alloc_buffer(ref_out.len() * 4).expect("of");
    let out_part = ctx.alloc_buffer(ref_out.len() * 4).expect("op");

    let batch = ctx.begin_batch().expect("batch");
    encode_gdn_recurrent_scan_f32(
        &ctx,
        &batch,
        mb.as_slice(),
        bb.as_slice(),
        ab.as_slice(),
        alb.as_slice(),
        dtb.as_slice(),
        st_full.as_slice(),
        out_full.as_slice(),
        p_full,
    )
    .expect("full");
    encode_gdn_recurrent_scan_f32(
        &ctx,
        &batch,
        mb.as_slice(),
        bb.as_slice(),
        ab.as_slice(),
        alb.as_slice(),
        dtb.as_slice(),
        st_part.as_slice(),
        out_part.as_slice(),
        p_part,
    )
    .expect("part");
    batch.commit_and_wait().expect("wait");

    let got_out = out_full.read_vec::<f32>(0, ref_out.len()).expect("go");
    let got_st = st_full.read_vec::<f32>(0, ref_st.len()).expect("gs");
    let got_st5 = st_part.read_vec::<f32>(0, ref_st5.len()).expect("gs5");
    assert!(max_abs_f32(&got_out, &ref_out) < 1e-4);
    assert!(max_abs_f32(&got_st, &ref_st) < 1e-4);
    assert!(max_abs_f32(&got_st5, &ref_st5) < 1e-4);
}

#[test]
fn metal_e2e_gdn_chunkwise_wy_f32_vs_recurrent_and_cpu_parity() {
    let ctx = MetalContext::new().expect("ctx");
    for seq_len in [37usize, 64usize] {
        let p = GdnScanParams {
            seq_len,
            commit_len: seq_len,
            num_k_heads: 2,
            num_v_heads: 4,
            head_k_dim: 32,
            head_v_dim: 32,
        };
        let conv_dim = p.num_k_heads * p.head_k_dim * 2 + p.num_v_heads * p.head_v_dim;
        let mixed = to_bf16(&det_f32(111 + seq_len as u64, seq_len * conv_dim, 0.25));
        let b_raw = to_bf16(&det_f32(112, seq_len * p.num_v_heads, 0.4));
        let a_raw = to_bf16(&det_f32(113, seq_len * p.num_v_heads, 0.5));
        let a_log = vec![-1.5f32, -0.3, 0.2, 1.5];
        let dt_bias = vec![0.2f32, 0.5, 0.8, 1.1];
        let init_st = det_f32(114, p.num_v_heads * p.head_k_dim * p.head_v_dim, 0.03);
        let (ref_out, ref_st) = cpu_gdn_scan(&mixed, &b_raw, &a_raw, &a_log, &dt_bias, &init_st, p);

        let scratch_bytes =
            gdn_wy_scratch_bytes(seq_len, p.num_v_heads, p.head_k_dim, p.head_v_dim);
        let mb = ctx.buffer_from_slice(&mixed).expect("m");
        let bb = ctx.buffer_from_slice(&b_raw).expect("b");
        let ab = ctx.buffer_from_slice(&a_raw).expect("a");
        let alb = ctx.buffer_from_slice(&a_log).expect("al");
        let dtb = ctx.buffer_from_slice(&dt_bias).expect("dt");
        let st_wy = ctx.buffer_from_slice(&init_st).expect("sw");
        let st_ro = ctx.buffer_from_slice(&init_st).expect("sro");
        let out_wy = ctx.alloc_buffer(ref_out.len() * 4).expect("ow");
        let out_ro = ctx.alloc_buffer(ref_out.len() * 4).expect("oro");
        let scratch = ctx.alloc_buffer(scratch_bytes).expect("sc");

        let batch = ctx.begin_batch().expect("batch");
        encode_gdn_chunkwise_wy_f32(
            &ctx,
            &batch,
            mb.as_slice(),
            bb.as_slice(),
            ab.as_slice(),
            alb.as_slice(),
            dtb.as_slice(),
            st_wy.as_slice(),
            out_wy.as_slice(),
            Some(scratch.as_slice()),
            p,
        )
        .expect("wy");
        batch.memory_barrier();
        // commit_len = 0 must leave `st_ro` completely untouched.
        encode_gdn_chunkwise_wy_f32(
            &ctx,
            &batch,
            mb.as_slice(),
            bb.as_slice(),
            ab.as_slice(),
            alb.as_slice(),
            dtb.as_slice(),
            st_ro.as_slice(),
            out_ro.as_slice(),
            Some(scratch.as_slice()),
            GdnScanParams { commit_len: 0, ..p },
        )
        .expect("wy0");
        batch.commit_and_wait().expect("wait");

        let got_out = out_wy.read_vec::<f32>(0, ref_out.len()).expect("go");
        let got_st = st_wy.read_vec::<f32>(0, ref_st.len()).expect("gs");
        let got_ro = st_ro.read_vec::<f32>(0, init_st.len()).expect("gro");
        assert!(max_abs_f32(&got_out, &ref_out) < 1.5e-4, "seq={seq_len}");
        assert!(max_abs_f32(&got_st, &ref_st) < 1.5e-4, "seq={seq_len}");
        assert_eq!(got_ro, init_st, "commit_len=0 mutated state");
    }
}

#[test]
fn metal_e2e_partial_rope_and_kv_cache_write_prime_dims() {
    let ctx = MetalContext::new().expect("ctx");
    let (seq, heads, hd, rot, offset, theta) =
        (11usize, 3usize, 53usize, 18usize, 7usize, 10_000.0f32);
    let x = to_bf16(&det_f32(121, seq * heads * hd, 1.0));
    let half_r = rot / 2;

    let mut expected: Vec<f64> = x.iter().map(|v| f64::from(v.to_f32())).collect();
    for t in 0..seq {
        for h in 0..heads {
            let base = (t * heads + h) * hd;
            for k in 0..half_r {
                let exp_arg = -(2.0 * k as f64) / (rot as f64);
                let angle = ((offset + t) as f64) * f64::from(theta).powf(exp_arg);
                let (s, c) = angle.sin_cos();
                let x0 = f64::from(x[base + k].to_f32());
                let x1 = f64::from(x[base + k + half_r].to_f32());
                expected[base + k] = x0 * c - x1 * s;
                expected[base + k + half_r] = x1 * c + x0 * s;
            }
        }
    }

    let xb = ctx.buffer_from_slice(&x).expect("x");
    let max_seq = 20usize;
    let row_elems = heads * hd;
    let cache = ctx
        .buffer_from_slice(&vec![bf16::ZERO; max_seq * row_elems])
        .expect("cache");

    let batch = ctx.begin_batch().expect("batch");
    encode_partial_rope_bf16(
        &ctx,
        &batch,
        xb.as_slice(),
        seq,
        heads,
        hd,
        rot,
        offset,
        theta,
    )
    .expect("rope");
    batch.memory_barrier();
    encode_kv_cache_write_bf16(
        &ctx,
        &batch,
        xb.as_slice(),
        cache.as_slice(),
        seq,
        row_elems,
        offset,
        max_seq,
    )
    .expect("kv write");
    batch.commit_and_wait().expect("wait");

    let got_rope = xb.read_vec::<bf16>(0, x.len()).expect("gr");
    assert!(max_abs_bf16(&got_rope, &expected) < 2e-2);
    // Unrotated tail `[rot..hd)` must remain bit-for-bit identical!
    for t in 0..seq {
        for h in 0..heads {
            let base = (t * heads + h) * hd;
            assert_eq!(&got_rope[base + rot..base + hd], &x[base + rot..base + hd]);
        }
    }

    let got_cache = cache.read_vec::<bf16>(0, max_seq * row_elems).expect("gc");
    assert_eq!(
        &got_cache[offset * row_elems..(offset + seq) * row_elems],
        got_rope.as_slice()
    );
    assert!(
        got_cache[..offset * row_elems]
            .iter()
            .all(|&v| v == bf16::ZERO)
    );
}

#[test]
fn metal_e2e_sdpa_gqa_gated_decode_prefill_causal_and_noncausal_parity() {
    let ctx = MetalContext::new().expect("ctx");

    // 1) Split Q+Gate on prime dims.
    let (sg_seq, sg_heads, sg_hd) = (7usize, 3usize, 29usize);
    let qg_vals = to_bf16(&det_f32(130, sg_seq * sg_heads * 2 * sg_hd, 1.0));
    let qgb = ctx.buffer_from_slice(&qg_vals).expect("qg");
    let qo = ctx.alloc_buffer(sg_seq * sg_heads * sg_hd * 2).expect("qo");
    let go = ctx.alloc_buffer(sg_seq * sg_heads * sg_hd * 2).expect("go");
    let b0 = ctx.begin_batch().expect("b0");
    encode_split_q_gate_bf16(
        &ctx,
        &b0,
        qgb.as_slice(),
        qo.as_slice(),
        go.as_slice(),
        sg_seq,
        sg_heads,
        sg_hd,
    )
    .expect("split");
    b0.commit_and_wait().expect("w0");
    let got_qo = qo
        .read_vec::<bf16>(0, sg_seq * sg_heads * sg_hd)
        .expect("gqo");
    let got_go = go
        .read_vec::<bf16>(0, sg_seq * sg_heads * sg_hd)
        .expect("ggo");
    for t in 0..sg_seq {
        for h in 0..sg_heads {
            let src = (t * sg_heads + h) * 2 * sg_hd;
            let dst = (t * sg_heads + h) * sg_hd;
            assert_eq!(&got_qo[dst..dst + sg_hd], &qg_vals[src..src + sg_hd]);
            assert_eq!(
                &got_go[dst..dst + sg_hd],
                &qg_vals[src + sg_hd..src + 2 * sg_hd]
            );
        }
    }

    // 2) SDPA across all dispatch regimes: general, decode split-KV (D=256), prefill NAX/M3
    //    (D=128).
    let cases = [
        (7usize, 11usize, 4usize, 2usize, 48usize, true, 4usize, true),
        (1, 23, 4, 2, 256, true, 22, false),
        (37, 37, 4, 2, 128, false, 0, true),
    ];
    for (l_q, l_k, h_q, h_kv, hd, is_causal, q_offset, gated) in cases {
        let scale = 1.0f32 / (hd as f32).sqrt();
        let q = to_bf16(&det_f32(131 + l_q as u64, l_q * h_q * hd, 0.25));
        let k = to_bf16(&det_f32(132 + l_k as u64, l_k * h_kv * hd, 0.25));
        let v = to_bf16(&det_f32(133 + hd as u64, l_k * h_kv * hd, 0.25));
        let g = to_bf16(&det_f32(134, l_q * h_q * hd, 0.6));

        let mut expected = vec![0.0f64; l_q * h_q * hd];
        for qp in 0..l_q {
            let k_lim = if is_causal {
                l_k.min(q_offset + qp + 1)
            } else {
                l_k
            };
            for h in 0..h_q {
                let kvh = h / (h_q / h_kv);
                let mut scores = Vec::with_capacity(k_lim);
                for kp in 0..k_lim {
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += f64::from(q[(qp * h_q + h) * hd + d].to_f32())
                            * f64::from(k[(kp * h_kv + kvh) * hd + d].to_f32());
                    }
                    scores.push(dot * f64::from(scale));
                }
                let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for (kp, &e) in exps.iter().enumerate() {
                        acc += (e / sum_e) * f64::from(v[(kp * h_kv + kvh) * hd + d].to_f32());
                    }
                    let mult = if gated {
                        let gv = f64::from(g[(qp * h_q + h) * hd + d].to_f32());
                        1.0 / (1.0 + (-gv).exp())
                    } else {
                        1.0
                    };
                    expected[(qp * h_q + h) * hd + d] = acc * mult;
                }
            }
        }

        let qb = ctx.buffer_from_slice(&q).expect("q");
        let kb = ctx.buffer_from_slice(&k).expect("k");
        let vb = ctx.buffer_from_slice(&v).expect("v");
        let gb = ctx.buffer_from_slice(&g).expect("g");
        let ob = ctx.alloc_buffer(expected.len() * 2).expect("o");
        let batch = ctx.begin_batch().expect("batch");
        encode_sdpa_gqa_gated_bf16(
            &ctx,
            &batch,
            qb.as_slice(),
            kb.as_slice(),
            vb.as_slice(),
            gated.then(|| gb.as_slice()),
            ob.as_slice(),
            SdpaParams {
                l_q,
                l_k,
                num_q_heads: h_q,
                num_kv_heads: h_kv,
                head_dim: hd,
                scale,
                is_causal,
                q_offset,
            },
        )
        .expect("sdpa");
        batch.commit_and_wait().expect("wait");
        let got = ob.read_vec::<bf16>(0, expected.len()).expect("read");
        let err = max_abs_bf16(&got, &expected);
        assert!(
            err < 2e-2,
            "sdpa ({l_q},{l_k},D={hd},causal={is_causal},gated={gated}) err={err}"
        );
    }
}

#[test]
fn metal_e2e_decoder_snake_beta_1d_conv1d_k1_and_add_f32_prime_dims() {
    let ctx = MetalContext::new().expect("ctx");
    let (seq, c_in, c_out) = (13usize, 37usize, 53usize);
    let x = det_f32(141, seq * c_in, 1.5);
    let alpha: Vec<f32> = det_f32(142, c_in, 0.5)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect();
    let inv_beta: Vec<f32> = det_f32(143, c_in, 0.4)
        .into_iter()
        .map(|v| v.abs() + 0.2)
        .collect();
    let w = det_f32(144, c_out * c_in, 0.2);
    let bias = det_f32(145, c_out, 0.1);
    let residual = det_f32(146, seq * c_out, 0.5);

    let mut exp_snake = vec![0.0f64; seq * c_in];
    for t in 0..seq {
        for c in 0..c_in {
            let xv = f64::from(x[t * c_in + c]);
            let s = (xv * f64::from(alpha[c])).sin();
            exp_snake[t * c_in + c] = xv + f64::from(inv_beta[c]) * s * s;
        }
    }
    let mut exp_conv = vec![0.0f64; seq * c_out];
    for t in 0..seq {
        for co in 0..c_out {
            let mut acc = f64::from(bias[co]);
            for ci in 0..c_in {
                acc += exp_snake[t * c_in + ci] * f64::from(w[co * c_in + ci]);
            }
            exp_conv[t * c_out + co] = acc;
        }
    }
    let exp_sum: Vec<f64> = exp_conv
        .iter()
        .zip(residual.iter())
        .map(|(&a, &b)| a + f64::from(b))
        .collect();

    let xb = ctx.buffer_from_slice(&x).expect("x");
    let ab = ctx.buffer_from_slice(&alpha).expect("a");
    let ib = ctx.buffer_from_slice(&inv_beta).expect("ib");
    let wb = ctx.buffer_from_slice(&w).expect("w");
    let bb = ctx.buffer_from_slice(&bias).expect("b");
    let rb = ctx.buffer_from_slice(&residual).expect("r");
    let sb = ctx.alloc_buffer(seq * c_in * 4).expect("s");
    let cb = ctx.alloc_buffer(seq * c_out * 4).expect("c");

    let batch = ctx.begin_batch().expect("batch");
    encode_snake_beta_1d_f32(
        &ctx,
        &batch,
        xb.as_slice(),
        ab.as_slice(),
        ib.as_slice(),
        sb.as_slice(),
        seq,
        c_in,
    )
    .expect("snake1d");
    batch.memory_barrier();
    encode_conv1d_k1_f32(
        &ctx,
        &batch,
        sb.as_slice(),
        wb.as_slice(),
        Some(bb.as_slice()),
        cb.as_slice(),
        seq,
        c_in,
        c_out,
    )
    .expect("conv1d");
    batch.memory_barrier();
    // In-place add_f32: cb = cb + rb.
    encode_add_f32(
        &ctx,
        &batch,
        cb.as_slice(),
        rb.as_slice(),
        cb.as_slice(),
        seq * c_out,
    )
    .expect("add");
    batch.commit_and_wait().expect("wait");

    let got_s = sb.read_vec::<f32>(0, seq * c_in).expect("rs");
    let got_sum = cb.read_vec::<f32>(0, seq * c_out).expect("rc");
    assert!(max_abs_f32(&got_s, &exp_snake) < 1e-5);
    assert!(max_abs_f32(&got_sum, &exp_sum) < 1e-4);
}

#[test]
fn metal_e2e_decoder_f32_f16_casts_bottleneck_nhwc_and_stereo_split() {
    let ctx = MetalContext::new().expect("ctx");

    // 1) f32 <-> f16 cast roundtrip on prime count=137.
    let vals_f32 = det_f32(151, 137, 10.0);
    let src_f32 = ctx.buffer_from_slice(&vals_f32).expect("s32");
    let mid_f16 = ctx.alloc_buffer(137 * 2).expect("m16");
    let dst_f32 = ctx.alloc_buffer(137 * 4).expect("d32");

    // 2) bottleneck [T=7, C=19, F=5] (f32) -> NHWC [T=7, F=5, C=19] (f16).
    let (t_len, ch, freq) = (7usize, 19usize, 5usize);
    let bn_src = det_f32(152, t_len * ch * freq, 2.0);
    let bn_in = ctx.buffer_from_slice(&bn_src).expect("bni");
    let bn_out = ctx.alloc_buffer(bn_src.len() * 2).expect("bno");

    // 3) stereo split [spatial=23, 2 * split_ch=34] -> L, R [23, 17].
    let (spatial, split_ch) = (23usize, 17usize);
    let st_src = to_f16(&det_f32(153, spatial * 2 * split_ch, 2.0));
    let st_in = ctx.buffer_from_slice(&st_src).expect("sti");
    let st_l = ctx.alloc_buffer(spatial * split_ch * 2).expect("stl");
    let st_r = ctx.alloc_buffer(spatial * split_ch * 2).expect("str");

    let batch = ctx.begin_batch().expect("batch");
    encode_f32_to_f16(&ctx, &batch, src_f32.as_slice(), mid_f16.as_slice(), 137).expect("f32_16");
    batch.memory_barrier();
    encode_f16_to_f32(&ctx, &batch, mid_f16.as_slice(), dst_f32.as_slice(), 137).expect("f16_32");
    encode_bottleneck_to_nhwc_f16(
        &ctx,
        &batch,
        bn_in.as_slice(),
        bn_out.as_slice(),
        t_len,
        ch,
        freq,
    )
    .expect("bn");
    encode_split_stereo_nhwc_f16(
        &ctx,
        &batch,
        st_in.as_slice(),
        st_l.as_slice(),
        st_r.as_slice(),
        spatial,
        split_ch,
    )
    .expect("split");
    batch.commit_and_wait().expect("wait");

    let got_f16 = mid_f16.read_vec::<f16>(0, 137).expect("g16");
    let got_f32 = dst_f32.read_vec::<f32>(0, 137).expect("g32");
    for (i, &v) in vals_f32.iter().enumerate() {
        let h = f16::from_f32(v);
        assert_eq!(got_f16[i], h);
        assert_eq!(got_f32[i], h.to_f32());
    }

    let got_bn = bn_out.read_vec::<f16>(0, bn_src.len()).expect("gbn");
    for t in 0..t_len {
        for f in 0..freq {
            for c in 0..ch {
                let want = f16::from_f32(bn_src[(t * ch + c) * freq + f]);
                assert_eq!(got_bn[(t * freq + f) * ch + c], want);
            }
        }
    }

    let got_l = st_l.read_vec::<f16>(0, spatial * split_ch).expect("gl");
    let got_r = st_r.read_vec::<f16>(0, spatial * split_ch).expect("gr");
    for m in 0..spatial {
        assert_eq!(
            &got_l[m * split_ch..(m + 1) * split_ch],
            &st_src[m * 2 * split_ch..m * 2 * split_ch + split_ch]
        );
        assert_eq!(
            &got_r[m * split_ch..(m + 1) * split_ch],
            &st_src[m * 2 * split_ch + split_ch..(m + 1) * 2 * split_ch]
        );
    }
}

#[test]
fn metal_e2e_decoder_snake_beta_2d_f16_prime_dims() {
    let ctx = MetalContext::new().expect("ctx");
    let (t_len, freq, ch) = (7usize, 11usize, 19usize);
    let x = to_f16(&det_f32(161, t_len * freq * ch, 1.5));
    let alpha: Vec<f32> = det_f32(162, freq, 0.5)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect();
    let inv_beta: Vec<f32> = det_f32(163, freq, 0.4)
        .into_iter()
        .map(|v| v.abs() + 0.2)
        .collect();

    let mut expected = vec![0.0f64; x.len()];
    for t in 0..t_len {
        for f in 0..freq {
            for c in 0..ch {
                let idx = (t * freq + f) * ch + c;
                let xv = f64::from(x[idx].to_f32());
                let s = (xv * f64::from(alpha[f])).sin();
                expected[idx] = xv + f64::from(inv_beta[f]) * s * s;
            }
        }
    }

    let xb = ctx.buffer_from_slice(&x).expect("x");
    let ab = ctx.buffer_from_slice(&alpha).expect("a");
    let ib = ctx.buffer_from_slice(&inv_beta).expect("ib");
    let yb = ctx.alloc_buffer(x.len() * 2).expect("y");
    let batch = ctx.begin_batch().expect("batch");
    encode_snake_beta_2d_f16(
        &ctx,
        &batch,
        xb.as_slice(),
        ab.as_slice(),
        ib.as_slice(),
        yb.as_slice(),
        t_len,
        freq,
        ch,
    )
    .expect("snake2d");
    batch.commit_and_wait().expect("wait");
    let got = yb.read_vec::<f16>(0, x.len()).expect("read");
    assert!(max_abs_f16(&got, &expected) < 5e-3);
}

#[test]
fn metal_e2e_decoder_conv2d_direct_k1_and_im2col_paths_parity() {
    let ctx = MetalContext::new().expect("ctx");
    // 1) Small channels -> direct kernel; 2) Large channels 1x1 -> k1 NAX/M3; 3) Large channels
    // 3x3 -> im2col NAX/M3.
    let cases = [
        (
            Conv2dParams {
                time_len: 5,
                freq_bins: 7,
                c_in: 5,
                c_out: 7,
                k_t: 3,
                k_f: 3,
                pad_t: 1,
                pad_f: 1,
            },
            true,
        ),
        (
            Conv2dParams {
                time_len: 5,
                freq_bins: 7,
                c_in: 37,
                c_out: 41,
                k_t: 1,
                k_f: 1,
                pad_t: 0,
                pad_f: 0,
            },
            false,
        ),
        (
            Conv2dParams {
                time_len: 5,
                freq_bins: 7,
                c_in: 36,
                c_out: 41,
                k_t: 3,
                k_f: 3,
                pad_t: 1,
                pad_f: 1,
            },
            true,
        ),
    ];

    for (p, with_bias) in cases {
        let x = to_f16(&det_f32(
            170 + p.c_in as u64,
            p.time_len * p.freq_bins * p.c_in,
            0.25,
        ));
        let w = to_f16(&det_f32(
            171 + p.k_t as u64,
            p.c_out * p.k_t * p.k_f * p.c_in,
            0.15,
        ));
        let bias = det_f32(172, p.c_out, 0.1);

        let mut expected = vec![0.0f64; p.time_len * p.freq_bins * p.c_out];
        for t in 0..p.time_len {
            for f in 0..p.freq_bins {
                for co in 0..p.c_out {
                    let mut acc = if with_bias { f64::from(bias[co]) } else { 0.0 };
                    for kt in 0..p.k_t {
                        let it = (t + kt) as isize - p.pad_t as isize;
                        if it < 0 || it >= p.time_len as isize {
                            continue;
                        }
                        for kf in 0..p.k_f {
                            let if_i = (f + kf) as isize - p.pad_f as isize;
                            if if_i < 0 || if_i >= p.freq_bins as isize {
                                continue;
                            }
                            let x_base = ((it as usize) * p.freq_bins + (if_i as usize)) * p.c_in;
                            let w_base = ((co * p.k_t + kt) * p.k_f + kf) * p.c_in;
                            for ci in 0..p.c_in {
                                acc += f64::from(x[x_base + ci].to_f32())
                                    * f64::from(w[w_base + ci].to_f32());
                            }
                        }
                    }
                    expected[(t * p.freq_bins + f) * p.c_out + co] = acc;
                }
            }
        }

        let xb = ctx.buffer_from_slice(&x).expect("x");
        let wb = ctx.buffer_from_slice(&w).expect("w");
        let bb = ctx.buffer_from_slice(&bias).expect("b");
        let yb = ctx.alloc_buffer(expected.len() * 2).expect("y");
        let batch = ctx.begin_batch().expect("batch");
        encode_conv2d_direct_f16(
            &ctx,
            &batch,
            xb.as_slice(),
            wb.as_slice(),
            with_bias.then(|| bb.as_slice()),
            yb.as_slice(),
            p,
        )
        .expect("conv2d");
        batch.commit_and_wait().expect("wait");
        let got = yb.read_vec::<f16>(0, expected.len()).expect("read");
        let err = max_abs_f16(&got, &expected);
        assert!(
            err < 2e-2,
            "conv2d c_in={} c_out={} k={}x{} err={err}",
            p.c_in,
            p.c_out,
            p.k_t,
            p.k_f
        );
    }
}

#[test]
fn metal_e2e_decoder_conv_transpose2d_direct_and_nax_strides_and_shortcut() {
    let ctx = MetalContext::new().expect("ctx");
    // Exercises EAR-VAE2 stride=(1,4) k=(3,8) pad=(1,2) direct path + stride=(2,2) k=(4,4)
    // pad=(1,1) large-channel NAX/M3 path.
    let cases = [
        (
            ConvTranspose2dParams {
                in_t: 3,
                in_f: 5,
                c_in: 7,
                c_out: 5,
                k_t: 3,
                k_f: 8,
                stride_t: 1,
                stride_f: 4,
                pad_t: 1,
                pad_f: 2,
            },
            true,
        ),
        (
            ConvTranspose2dParams {
                in_t: 5,
                in_f: 7,
                c_in: 36,
                c_out: 41,
                k_t: 4,
                k_f: 4,
                stride_t: 2,
                stride_f: 2,
                pad_t: 1,
                pad_f: 1,
            },
            true,
        ),
    ];

    for (p, with_sc) in cases {
        let out_t = p.in_t * p.stride_t;
        let out_f = p.in_f * p.stride_f;
        let x = to_f16(&det_f32(180 + p.c_in as u64, p.in_t * p.in_f * p.c_in, 0.2));
        let w = to_f16(&det_f32(
            181 + p.stride_f as u64,
            p.c_out * p.k_t * p.k_f * p.c_in,
            0.12,
        ));
        let bias = det_f32(182, p.c_out, 0.08);
        let sc = to_f16(&det_f32(183, p.in_t * p.in_f * p.c_out, 0.2));

        let mut expected = vec![0.0f64; out_t * out_f * p.c_out];
        for ot in 0..out_t {
            for of in 0..out_f {
                for co in 0..p.c_out {
                    let mut v = f64::from(bias[co]);
                    if with_sc {
                        let st = ot / p.stride_t;
                        let sf = of / p.stride_f;
                        v += f64::from(sc[(st * p.in_f + sf) * p.c_out + co].to_f32());
                    }
                    expected[(ot * out_f + of) * p.c_out + co] = v;
                }
            }
        }
        for it in 0..p.in_t {
            for if_i in 0..p.in_f {
                for kt in 0..p.k_t {
                    let ot_s = (it * p.stride_t + kt) as isize - p.pad_t as isize;
                    if ot_s < 0 || ot_s >= out_t as isize {
                        continue;
                    }
                    let ot = ot_s as usize;
                    for kf in 0..p.k_f {
                        let of_s = (if_i * p.stride_f + kf) as isize - p.pad_f as isize;
                        if of_s < 0 || of_s >= out_f as isize {
                            continue;
                        }
                        let of = of_s as usize;
                        for co in 0..p.c_out {
                            for ci in 0..p.c_in {
                                let xv = f64::from(x[(it * p.in_f + if_i) * p.c_in + ci].to_f32());
                                let wv = f64::from(
                                    w[(((co * p.k_t + kt) * p.k_f + kf) * p.c_in) + ci].to_f32(),
                                );
                                expected[(ot * out_f + of) * p.c_out + co] += xv * wv;
                            }
                        }
                    }
                }
            }
        }

        let xb = ctx.buffer_from_slice(&x).expect("x");
        let wb = ctx.buffer_from_slice(&w).expect("w");
        let bb = ctx.buffer_from_slice(&bias).expect("b");
        let scb = ctx.buffer_from_slice(&sc).expect("sc");
        let yb = ctx.alloc_buffer(expected.len() * 2).expect("y");

        let batch = ctx.begin_batch().expect("batch");
        encode_conv_transpose2d_phase_f16(
            &ctx,
            &batch,
            xb.as_slice(),
            wb.as_slice(),
            Some(bb.as_slice()),
            with_sc.then(|| scb.as_slice()),
            yb.as_slice(),
            p,
        )
        .expect("tconv");
        batch.commit_and_wait().expect("wait");
        let got = yb.read_vec::<f16>(0, expected.len()).expect("read");
        let err = max_abs_f16(&got, &expected);
        assert!(
            err < 2e-2,
            "tconv c_in={} c_out={} stride=({},{}) err={err}",
            p.c_in,
            p.c_out,
            p.stride_t,
            p.stride_f
        );
    }
}

#[test]
fn metal_e2e_all_kernel_bounds_alignment_and_error_guards() {
    let ctx = MetalContext::new().expect("ctx");
    let small = ctx.alloc_buffer(16).expect("small");
    let big = ctx.alloc_buffer(4096).expect("big");
    let unaligned_odd = big.subslice(1, 512).expect("odd offset");
    let batch = ctx.begin_batch().expect("batch");

    // Zero-length no-ops return Ok(()) cleanly without dispatching invalid grids.
    let w_zero = LinearWeight::Bf16 {
        weight: ctx.alloc_buffer(64).expect("w"),
        bias: None,
        in_features: 4,
        out_features: 4,
    };
    assert!(encode_linear(&ctx, &batch, small.as_slice(), &w_zero, small.as_slice(), 0).is_ok());
    assert!(
        encode_add_bf16(
            &ctx,
            &batch,
            small.as_slice(),
            small.as_slice(),
            small.as_slice(),
            0
        )
        .is_ok()
    );
    assert!(
        encode_add_f32(
            &ctx,
            &batch,
            small.as_slice(),
            small.as_slice(),
            small.as_slice(),
            0
        )
        .is_ok()
    );

    // Alignment and buffer-size rejections.
    assert!(matches!(
        encode_add_bf16(
            &ctx,
            &batch,
            unaligned_odd,
            big.as_slice(),
            big.as_slice(),
            8
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        encode_add_bf16(
            &ctx,
            &batch,
            small.as_slice(),
            small.as_slice(),
            small.as_slice(),
            64
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        encode_rmsnorm_offset_bf16(
            &ctx,
            &batch,
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            1,
            0,
            1e-6
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        encode_rmsnorm_offset_bf16(
            &ctx,
            &batch,
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            1,
            8,
            -1.0
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        encode_loop_ortho_inject_bf16(
            &ctx,
            &batch,
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            1,
            8,
            Some(0.0),
        ),
        Err(MetalError::Shape(_))
    ));

    // DiT kernel error guards.
    assert!(matches!(
        encode_dit_refiner_add_bf16(
            &ctx,
            &batch,
            big.as_slice(),
            big.as_slice(),
            0,
            2,
            8,
            f32::NAN
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        encode_dit_extract_gdn_audio_q_bf16(
            &ctx,
            &batch,
            big.as_slice(),
            big.as_slice(),
            4,
            16,
            8,
            3,
            2,
            false,
        ),
        Err(MetalError::Shape(_))
    ));

    // GDN / Conv1d / RoPE / KV / SDPA error guards.
    assert!(matches!(
        encode_causal_conv1d_silu_bf16(
            &ctx,
            &batch,
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            CausalConv1dParams {
                seq_len: 2,
                channels: 4,
                kernel_size: 9,
                has_state: false,
                update_state: false,
                reverse: false,
            },
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        encode_gdn_recurrent_scan_f32(
            &ctx,
            &batch,
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            GdnScanParams {
                seq_len: 2,
                commit_len: 3, // commit_len > seq_len
                num_k_heads: 1,
                num_v_heads: 1,
                head_k_dim: 32,
                head_v_dim: 32,
            },
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        encode_partial_rope_bf16(&ctx, &batch, big.as_slice(), 2, 1, 16, 7, 0, 10_000.0),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        encode_kv_cache_write_bf16(&ctx, &batch, big.as_slice(), big.as_slice(), 4, 8, 6, 8),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        encode_sdpa_gqa_gated_bf16(
            &ctx,
            &batch,
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            None,
            big.as_slice(),
            SdpaParams {
                l_q: 2,
                l_k: 2,
                num_q_heads: 5,
                num_kv_heads: 2, // 5 not divisible by 2
                head_dim: 16,
                scale: 0.25,
                is_causal: false,
                q_offset: 0,
            },
        ),
        Err(MetalError::Shape(_))
    ));

    // Decoder kernel error guards.
    assert!(matches!(
        encode_conv1d_k1_f32(
            &ctx,
            &batch,
            big.as_slice(),
            big.as_slice(),
            None,
            big.as_slice(),
            2,
            0,
            4
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        encode_conv2d_direct_f16(
            &ctx,
            &batch,
            big.as_slice(),
            big.as_slice(),
            None,
            big.as_slice(),
            Conv2dParams {
                time_len: 2,
                freq_bins: 2,
                c_in: 0,
                c_out: 4,
                k_t: 3,
                k_f: 3,
                pad_t: 1,
                pad_f: 1,
            },
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        encode_conv_transpose2d_phase_f16(
            &ctx,
            &batch,
            big.as_slice(),
            big.as_slice(),
            None,
            None,
            big.as_slice(),
            ConvTranspose2dParams {
                in_t: 2,
                in_f: 2,
                c_in: 4,
                c_out: 4,
                k_t: 3,
                k_f: 3,
                stride_t: 0,
                stride_f: 2,
                pad_t: 1,
                pad_f: 1,
            },
        ),
        Err(MetalError::Shape(_))
    ));

    batch.commit_and_wait().expect("empty commit");
}
