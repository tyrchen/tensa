//! Brutal hardware-poison, canary OOB sentinel, non-zero offset, causal-padding isolation, and
//! Metal 4 NAX vs Metal 3 dual-path parity E2E suite for `ltx-metal-runtime` (`clade:VP-50`,
//! Domain D41).
//!
//! Strictly orthogonal to `kernel_tests.rs` and `ltx_metal_e2e.rs`:
//! - Wraps output slices in byte-exact `0xDEADBEEF` pre/post canaries at non-zero offsets and
//!   surrounds read-only inputs with NaN guards across `fwht_block` (all 10 group sizes on prime
//!   rows), `gelu_fwht_block`, `LinearWeight::Bf16`/`Int8`, AdaLN/norm/gate/RoPE, `flash_sdpa_*`,
//!   and every `VaeMetalOps` kernel.
//! - Verifies masked-prefix (`k < first_valid_k`) NaN poisoning in `flash_sdpa_masked`,
//!   outside-window NaN poisoning in `flash_sdpa_windowed`, causal future-frame NaN isolation in
//!   `conv3d` & `im2col_3d_nhwc_bf16`, and causal-H future-row NaN isolation in `conv2d`.
//! - Verifies Metal 4 NAX vs Metal 3 dual-path parity across prime/tile-edge `M, N, K` for BF16
//!   linear, INT8 linear (`nax_32`, `nax_64`, `m3`), and `flash_sdpa` (`d=64`, `d=128`).

#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

mod common;

use common::{
    assert_bf16_close, assert_f32_close, bf16_slice_bytes as bf16_bytes, cpu_conv1d_f64,
    cpu_conv2d_f64, cpu_conv3d_f64, cpu_fwht_block as cpu_fwht_f64,
    cpu_gelu_tanh_f64 as cpu_gelu_f64, cpu_layernorm_adaln_f64, cpu_linear_bf16_f64,
    cpu_linear_int8_f64, cpu_transpose_conv1d_f64, det_i8, det_vec as det_f32, max_bf16_diff,
    metal::{ALL_FWHT_GROUPS, CanaryBuf, NanInput, PRE_GUARD, harness},
    to_bf16,
};
use half::bf16;
use tensa_ltx::metal_runtime::{LinearWeight, ScratchArena};

type TestResult = Result<(), Box<dyn std::error::Error>>;

// ============================================================================
// 1. MetalOps Canary OOB Sentinels + Non-Zero Offsets (Tests 1-15)
// ============================================================================

#[test]
fn canary_fwht_block_all_10_group_sizes_prime_rows_nonzero_offset_fp64_oracle() -> TestResult {
    let h = harness();
    let rows = 7; // prime rows
    for &g in &ALL_FWHT_GROUPS {
        let blocks = if g <= 128 { 3 } else { 2 };
        let k = g * blocks;
        let x = to_bf16(&det_f32(100 + g as u64, rows * k, 0.8));
        let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);
        let yo = CanaryBuf::new_output(&h.ctx, rows * k * 2, PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        h.ops
            .fwht_block(&batch, xi.slice(), yo.slice(), rows, k, g)?;
        batch.commit_and_wait()?;
        yo.assert_canaries_intact(&format!("fwht_g{g}"));

        let mut exp: Vec<f64> = x.iter().map(|v| f64::from(v.to_f32())).collect();
        cpu_fwht_f64(&mut exp, g);
        assert_bf16_close(&yo.read_bf16(), &exp, 0.06, &format!("fwht_g{g}"));
    }
    Ok(())
}

#[test]
fn canary_fwht_block_inplace_and_involution_all_10_group_sizes() -> TestResult {
    let h = harness();
    let rows = 5;
    for &g in &ALL_FWHT_GROUPS {
        let k = g * 2;
        let x = to_bf16(&det_f32(200 + g as u64, rows * k, 0.7));
        let io = CanaryBuf::new_init(&h.ctx, &bf16_bytes(&x), PRE_GUARD)?;
        let batch = h.ctx.begin_batch()?;
        h.ops
            .fwht_block(&batch, io.slice(), io.slice(), rows, k, g)?;
        h.ops
            .fwht_block(&batch, io.slice(), io.slice(), rows, k, g)?;
        batch.commit_and_wait()?;
        io.assert_canaries_intact(&format!("fwht_involution_g{g}"));
        let exp: Vec<f64> = x.iter().map(|v| f64::from(v.to_f32())).collect();
        assert_bf16_close(
            &io.read_bf16(),
            &exp,
            0.08,
            &format!("fwht_involution_g{g}"),
        );
    }
    Ok(())
}

#[test]
fn canary_gelu_fwht_block_all_10_group_sizes_prime_rows_nonzero_offset_fp64_oracle() -> TestResult {
    let h = harness();
    let rows = 7;
    for &g in &ALL_FWHT_GROUPS {
        let blocks = if g <= 128 { 3 } else { 2 };
        let k = g * blocks;
        let x = to_bf16(&det_f32(300 + g as u64, rows * k, 1.5));
        let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);
        let yo = CanaryBuf::new_output(&h.ctx, rows * k * 2, PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        h.ops
            .gelu_fwht_block(&batch, xi.slice(), yo.slice(), rows, k, g)?;
        batch.commit_and_wait()?;
        yo.assert_canaries_intact(&format!("gelu_fwht_g{g}"));

        let mut exp: Vec<f64> = x
            .iter()
            .map(|v| cpu_gelu_f64(f64::from(v.to_f32())))
            .collect();
        cpu_fwht_f64(&mut exp, g);
        assert_bf16_close(&yo.read_bf16(), &exp, 0.08, &format!("gelu_fwht_g{g}"));
    }
    Ok(())
}

#[test]
fn canary_linear_bf16_gemv_and_gemm_prime_dims_nonzero_offset() -> TestResult {
    let h = harness();
    let arena = ScratchArena::new(&h.ctx, 256 * 1024)?;
    for (m, k, n) in [(1, 53, 37), (5, 73, 41), (35, 67, 59), (67, 97, 71)] {
        let x = to_bf16(&det_f32(400 + m as u64, m * k, 0.3));
        let w = to_bf16(&det_f32(450 + n as u64, n * k, 0.3));
        let b = to_bf16(&det_f32(480, n, 0.2));
        let lw = LinearWeight::Bf16 {
            weight: h.ctx.buffer_from_slice(&w)?,
            bias: Some(h.ctx.buffer_from_slice(&b)?),
            in_features: k,
            out_features: n,
        };
        let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);
        let yo = CanaryBuf::new_output(&h.ctx, m * n * 2, PRE_GUARD)?;
        let batch = h.ctx.begin_batch()?;
        h.ops
            .linear(&batch, &arena, xi.slice(), &lw, yo.slice(), m)?;
        batch.commit_and_wait()?;
        yo.assert_canaries_intact(&format!("ltx_bf16_{m}x{k}x{n}"));

        let exp = cpu_linear_bf16_f64(&x, &w, Some(&b), m, k, n);
        assert_bf16_close(
            &yo.read_bf16(),
            &exp,
            0.12,
            &format!("ltx_bf16_{m}x{k}x{n}"),
        );
    }
    Ok(())
}

#[test]
fn canary_linear_int8_rowwise_m1_m5_m35_m67_prime_dims_nonzero_offset() -> TestResult {
    let h = harness();
    let arena = ScratchArena::new(&h.ctx, 256 * 1024)?;
    for (m, k, n) in [(1, 73, 37), (5, 67, 43), (35, 97, 59), (67, 65, 71)] {
        let x = to_bf16(&det_f32(500 + m as u64, m * k, 0.3));
        let w = det_i8(550 + n as u64, n * k);
        let sc: Vec<f32> = det_f32(580 + k as u64, n, 0.004)
            .into_iter()
            .map(|v| v.abs() + 0.001)
            .collect();
        let b = to_bf16(&det_f32(590, n, 0.15));
        let lw = LinearWeight::Int8 {
            weight: h.ctx.buffer_from_slice(&w)?,
            scale: h.ctx.buffer_from_slice(&sc)?,
            bias: Some(h.ctx.buffer_from_slice(&b)?),
            in_features: k,
            out_features: n,
            convrot_group_size: None,
        };
        let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);
        let yo = CanaryBuf::new_output(&h.ctx, m * n * 2, PRE_GUARD)?;
        let batch = h.ctx.begin_batch()?;
        h.ops
            .linear(&batch, &arena, xi.slice(), &lw, yo.slice(), m)?;
        batch.commit_and_wait()?;
        yo.assert_canaries_intact(&format!("int8_rowwise_{m}x{k}x{n}"));

        let exp = cpu_linear_int8_f64(&x, &w, &sc, Some(&b), m, k, n);
        assert_bf16_close(
            &yo.read_bf16(),
            &exp,
            0.12,
            &format!("int8_rowwise_{m}x{k}x{n}"),
        );
    }
    Ok(())
}

#[test]
fn canary_linear_int8_convrot_g64_g256_m1_m19_m67_nonzero_offset() -> TestResult {
    let h = harness();
    let arena = ScratchArena::new(&h.ctx, 1024 * 1024)?;
    for (g, m, n) in [(64usize, 1usize, 37usize), (64, 19, 41), (256, 67, 71)] {
        let k = g * 2;
        let x = to_bf16(&det_f32(600 + (g + m) as u64, m * k, 0.3));
        let w = det_i8(650 + n as u64, n * k);
        let sc: Vec<f32> = det_f32(680, n, 0.003)
            .into_iter()
            .map(|v| v.abs() + 0.001)
            .collect();
        let lw = LinearWeight::Int8 {
            weight: h.ctx.buffer_from_slice(&w)?,
            scale: h.ctx.buffer_from_slice(&sc)?,
            bias: None,
            in_features: k,
            out_features: n,
            convrot_group_size: Some(g),
        };
        arena.reset();
        let _bump = arena.alloc(512)?;
        let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);
        let yo = CanaryBuf::new_output(&h.ctx, m * n * 2, PRE_GUARD)?;
        let batch = h.ctx.begin_batch()?;
        h.ops
            .linear(&batch, &arena, xi.slice(), &lw, yo.slice(), m)?;
        batch.commit_and_wait()?;
        yo.assert_canaries_intact(&format!("int8_convrot_g{g}_m{m}"));
        assert!(yo.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn canary_rmsnorm_and_rmsnorm_adaln_shared_and_per_row_nonzero_offset() -> TestResult {
    let h = harness();
    let (rows, dim) = (11, 73);
    let x = to_bf16(&det_f32(701, rows * dim, 1.2));
    let w = to_bf16(&det_f32(702, dim, 0.8));
    let sc1 = to_bf16(&det_f32(703, dim, 0.5));
    let sh1 = to_bf16(&det_f32(704, dim, 0.4));
    let scr = to_bf16(&det_f32(705, rows * dim, 0.5));
    let shr = to_bf16(&det_f32(706, rows * dim, 0.4));

    let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);
    let wi = NanInput::from_bf16(&h.ctx, &w, 136);
    let sc1i = NanInput::from_bf16(&h.ctx, &sc1, 136);
    let sh1i = NanInput::from_bf16(&h.ctx, &sh1, 200);
    let scri = NanInput::from_bf16(&h.ctx, &scr, 136);
    let shri = NanInput::from_bf16(&h.ctx, &shr, 200);

    let o_rms = CanaryBuf::new_output(&h.ctx, rows * dim * 2, PRE_GUARD)?;
    let o_now = CanaryBuf::new_output(&h.ctx, rows * dim * 2, 136)?;
    let o_ada1 = CanaryBuf::new_output(&h.ctx, rows * dim * 2, 200)?;
    let o_adar = CanaryBuf::new_output(&h.ctx, rows * dim * 2, PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.rmsnorm(
        &batch,
        xi.slice(),
        Some(wi.slice()),
        o_rms.slice(),
        rows,
        dim,
        1e-6,
    )?;
    h.ops
        .rmsnorm(&batch, xi.slice(), None, o_now.slice(), rows, dim, 1e-6)?;
    h.ops.rmsnorm_adaln(
        &batch,
        xi.slice(),
        sc1i.slice(),
        sh1i.slice(),
        o_ada1.slice(),
        rows,
        dim,
        1e-6,
        false,
    )?;
    h.ops.rmsnorm_adaln(
        &batch,
        xi.slice(),
        scri.slice(),
        shri.slice(),
        o_adar.slice(),
        rows,
        dim,
        1e-6,
        true,
    )?;
    batch.commit_and_wait()?;

    o_rms.assert_canaries_intact("rmsnorm_w");
    o_now.assert_canaries_intact("rmsnorm_no_w");
    o_ada1.assert_canaries_intact("rmsnorm_adaln_shared");
    o_adar.assert_canaries_intact("rmsnorm_adaln_per_row");
    assert!(o_adar.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

#[test]
fn canary_rmsnorm_adaln_fwht_with_and_without_y_norm_nonzero_offset() -> TestResult {
    let h = harness();
    let (rows, dim, g) = (7, 128, 64);
    let x = to_bf16(&det_f32(801, rows * dim, 1.0));
    let sc = to_bf16(&det_f32(802, rows * dim, 0.4));
    let sh = to_bf16(&det_f32(803, rows * dim, 0.3));
    let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);
    let sci = NanInput::from_bf16(&h.ctx, &sc, 136);
    let shi = NanInput::from_bf16(&h.ctx, &sh, 200);

    let y_rot1 = CanaryBuf::new_output(&h.ctx, rows * dim * 2, PRE_GUARD)?;
    let y_norm1 = CanaryBuf::new_output(&h.ctx, rows * dim * 2, 136)?;
    let y_rot2 = CanaryBuf::new_output(&h.ctx, rows * dim * 2, 200)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.rmsnorm_adaln_fwht(
        &batch,
        xi.slice(),
        sci.slice(),
        shi.slice(),
        y_rot1.slice(),
        Some(y_norm1.slice()),
        rows,
        dim,
        1e-6,
        g,
        true,
    )?;
    h.ops.rmsnorm_adaln_fwht(
        &batch,
        xi.slice(),
        sci.slice(),
        shi.slice(),
        y_rot2.slice(),
        None,
        rows,
        dim,
        1e-6,
        g,
        true,
    )?;
    batch.commit_and_wait()?;

    y_rot1.assert_canaries_intact("rmsnorm_adaln_fwht.y_rot1");
    y_norm1.assert_canaries_intact("rmsnorm_adaln_fwht.y_norm1");
    y_rot2.assert_canaries_intact("rmsnorm_adaln_fwht.y_rot2");
    assert_eq!(y_rot1.read_bf16(), y_rot2.read_bf16());
    Ok(())
}

#[test]
fn canary_layernorm_adaln_affine_mod_and_add_broadcast_row_nonzero_offset() -> TestResult {
    let h = harness();
    let (rows, dim) = (13, 67);
    let x = to_bf16(&det_f32(901, rows * dim, 1.3));
    let sc = to_bf16(&det_f32(902, dim, 0.5));
    let sh = to_bf16(&det_f32(903, dim, 0.4));
    let vec = to_bf16(&det_f32(904, dim, 0.6));

    let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);
    let sci = NanInput::from_bf16(&h.ctx, &sc, 136);
    let shi = NanInput::from_bf16(&h.ctx, &sh, 200);
    let vi = NanInput::from_bf16(&h.ctx, &vec, 136);

    let o_ln = CanaryBuf::new_output(&h.ctx, rows * dim * 2, PRE_GUARD)?;
    let o_aff = CanaryBuf::new_output(&h.ctx, rows * dim * 2, 136)?;
    let o_bcast = CanaryBuf::new_init(&h.ctx, &bf16_bytes(&x), 200)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.layernorm_adaln(
        &batch,
        xi.slice(),
        sci.slice(),
        shi.slice(),
        o_ln.slice(),
        rows,
        dim,
        1e-6,
    )?;
    h.ops.affine_mod(
        &batch,
        xi.slice(),
        sci.slice(),
        shi.slice(),
        o_aff.slice(),
        rows,
        dim,
    )?;
    h.ops
        .add_broadcast_row(&batch, o_bcast.slice(), vi.slice(), rows, dim)?;
    batch.commit_and_wait()?;

    o_ln.assert_canaries_intact("layernorm_adaln");
    o_aff.assert_canaries_intact("affine_mod");
    o_bcast.assert_canaries_intact("add_broadcast_row");

    let exp_ln = cpu_layernorm_adaln_f64(&x, &sc, &sh, rows, dim, 1e-6);
    assert_bf16_close(&o_ln.read_bf16(), &exp_ln, 0.04, "layernorm_adaln");
    Ok(())
}

#[test]
fn canary_residual_gate_add_shared_and_per_row_prime_dims_nonzero_offset() -> TestResult {
    let h = harness();
    let (rows, dim) = (11, 59);
    let x = to_bf16(&det_f32(1001, rows * dim, 1.0));
    let y = to_bf16(&det_f32(1002, rows * dim, 0.8));
    let g1 = to_bf16(&det_f32(1003, dim, 0.7));
    let gr = to_bf16(&det_f32(1004, rows * dim, 0.7));

    let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);
    let yi = NanInput::from_bf16(&h.ctx, &y, 136);
    let g1i = NanInput::from_bf16(&h.ctx, &g1, 200);
    let gri = NanInput::from_bf16(&h.ctx, &gr, 200);
    let o1 = CanaryBuf::new_output(&h.ctx, rows * dim * 2, PRE_GUARD)?;
    let or = CanaryBuf::new_output(&h.ctx, rows * dim * 2, 136)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.residual_gate_add(
        &batch,
        xi.slice(),
        yi.slice(),
        g1i.slice(),
        o1.slice(),
        rows,
        dim,
        false,
    )?;
    h.ops.residual_gate_add(
        &batch,
        xi.slice(),
        yi.slice(),
        gri.slice(),
        or.slice(),
        rows,
        dim,
        true,
    )?;
    batch.commit_and_wait()?;

    o1.assert_canaries_intact("residual_gate_add_shared");
    or.assert_canaries_intact("residual_gate_add_per_row");
    let exp: Vec<f64> = (0..rows * dim)
        .map(|i| f64::from(x[i].to_f32()) + f64::from(gr[i].to_f32()) * f64::from(y[i].to_f32()))
        .collect();
    assert_bf16_close(&or.read_bf16(), &exp, 0.03, "residual_gate_add_per_row");
    Ok(())
}

#[test]
fn canary_gelu_approx_silu_swiglu_geglu_and_scale_prime_dims_nonzero_offset() -> TestResult {
    let h = harness();
    let n = 313;
    let a = to_bf16(&det_f32(1101, n, 2.0));
    let b = to_bf16(&det_f32(1102, n, 1.5));
    let ai = NanInput::from_bf16(&h.ctx, &a, PRE_GUARD);
    let bi = NanInput::from_bf16(&h.ctx, &b, 136);

    let og = CanaryBuf::new_output(&h.ctx, n * 2, PRE_GUARD)?;
    let os = CanaryBuf::new_output(&h.ctx, n * 2, 136)?;
    let osw = CanaryBuf::new_output(&h.ctx, n * 2, 200)?;
    let oge = CanaryBuf::new_output(&h.ctx, n * 2, 264)?;
    let osc = CanaryBuf::new_output(&h.ctx, n * 2, 136)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.gelu_approx(&batch, ai.slice(), og.slice(), n)?;
    h.ops.silu(&batch, ai.slice(), os.slice(), n)?;
    h.ops
        .swiglu(&batch, ai.slice(), bi.slice(), osw.slice(), n)?;
    h.ops
        .geglu(&batch, ai.slice(), bi.slice(), oge.slice(), n)?;
    h.ops.scale(&batch, ai.slice(), osc.slice(), n, -0.375)?;
    batch.commit_and_wait()?;

    og.assert_canaries_intact("gelu_approx");
    os.assert_canaries_intact("silu");
    osw.assert_canaries_intact("swiglu");
    oge.assert_canaries_intact("geglu");
    osc.assert_canaries_intact("scale");
    assert!(oge.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

#[test]
fn canary_embed_lookup_add_scaled_apply_attn_gate_and_euler_f32_nonzero_offset() -> TestResult {
    let h = harness();
    let (vocab, seq, heads, hd) = (23, 7, 5, 19);
    let dim = heads * hd;
    let ids: Vec<u32> = (0..seq).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
    let table = to_bf16(&det_f32(1201, vocab * dim, 0.8));
    let logits = to_bf16(&det_f32(1202, seq * heads, 1.0));
    let delta = to_bf16(&det_f32(1203, seq * dim, 0.5));

    let idi = NanInput::from_u32(&h.ctx, &ids, 128);
    let ti = NanInput::from_bf16(&h.ctx, &table, 136);
    let li = NanInput::from_bf16(&h.ctx, &logits, 200);
    let di = NanInput::from_bf16(&h.ctx, &delta, 264);

    let emb = CanaryBuf::new_output(&h.ctx, seq * dim * 2, PRE_GUARD)?;
    let added = CanaryBuf::new_output(&h.ctx, seq * dim * 2, 136)?;

    let n_f = 197;
    let s_f = det_f32(1204, n_f, 1.0);
    let v_f = det_f32(1205, n_f, 0.6);
    let z_f = det_f32(1206, n_f, 0.3);
    let si = NanInput::from_f32(&h.ctx, &s_f, 128);
    let vi = NanInput::from_f32(&h.ctx, &v_f, 256);
    let zi = NanInput::from_f32(&h.ctx, &z_f, 128);
    let eul = CanaryBuf::new_output(&h.ctx, n_f * 4, PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.embed_lookup(
        &batch,
        idi.slice(),
        ti.slice(),
        emb.slice(),
        seq,
        dim,
        vocab,
        1.25,
    )?;
    h.ops
        .apply_attn_gate(&batch, emb.slice(), li.slice(), seq, heads, hd)?;
    h.ops.add_scaled(
        &batch,
        emb.slice(),
        di.slice(),
        added.slice(),
        seq * dim,
        0.5,
    )?;
    h.ops.ancestral_euler_step_f32(
        &batch,
        si.slice(),
        vi.slice(),
        zi.slice(),
        eul.slice(),
        n_f,
        -0.1,
        0.05,
    )?;
    batch.commit_and_wait()?;

    emb.assert_canaries_intact("embed_and_attn_gate");
    added.assert_canaries_intact("add_scaled");
    eul.assert_canaries_intact("ancestral_euler_step_f32");

    let exp_eul: Vec<f64> = (0..n_f)
        .map(|i| f64::from(s_f[i]) - 0.1 * f64::from(v_f[i]) + 0.05 * f64::from(z_f[i]))
        .collect();
    assert_f32_close(&eul.read_f32(), &exp_eul, 1e-5, "ancestral_euler_step_f32");
    Ok(())
}

#[test]
fn canary_scatter_layer_rms_layer_slot_isolation_and_nonzero_offset() -> TestResult {
    let h = harness();
    let (seq, dim, num_layers, target_layer) = (9, 37, 4, 2);
    let x = to_bf16(&det_f32(1301, seq * dim, 1.0));
    let mask: Vec<f32> = (0..seq)
        .map(|t| if t % 3 == 0 { 0.0 } else { 1.0 })
        .collect();
    let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);
    let mi = NanInput::from_f32(&h.ctx, &mask, 128);
    let out = CanaryBuf::new_output(&h.ctx, seq * dim * num_layers * 2, PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.scatter_layer_rms(
        &batch,
        xi.slice(),
        mi.slice(),
        out.slice(),
        seq,
        dim,
        num_layers,
        target_layer,
        1e-6,
    )?;
    batch.commit_and_wait()?;
    out.assert_canaries_intact("scatter_layer_rms");

    let got = out.read_bf16();
    for t in 0..seq {
        for d in 0..dim {
            let v = got[(t * dim + d) * num_layers + target_layer];
            if mask[t] == 0.0 {
                assert_eq!(v.to_f32(), 0.0, "masked row {t} must be zero");
            } else {
                assert!(v.to_f32().is_finite());
            }
        }
    }
    Ok(())
}

#[test]
fn canary_apply_split_rope_and_apply_shared_rope_prime_dims_nonzero_offset() -> TestResult {
    let h = harness();
    let (seq, heads, hd) = (11, 5, 38);
    let half_d = hd / 2;
    let x0 = to_bf16(&det_f32(1401, seq * heads * hd, 0.8));
    let cos_split = det_f32(1402, seq * heads * half_d, 1.0);
    let sin_split = det_f32(1403, seq * heads * half_d, 1.0);
    let cos_shared = det_f32(1404, seq * half_d, 1.0);
    let sin_shared = det_f32(1405, seq * half_d, 1.0);

    let x_sp = CanaryBuf::new_init(&h.ctx, &bf16_bytes(&x0), PRE_GUARD)?;
    let x_sh = CanaryBuf::new_init(&h.ctx, &bf16_bytes(&x0), 136)?;
    let csp = NanInput::from_f32(&h.ctx, &cos_split, 128);
    let ssp = NanInput::from_f32(&h.ctx, &sin_split, 256);
    let csh = NanInput::from_f32(&h.ctx, &cos_shared, 128);
    let ssh = NanInput::from_f32(&h.ctx, &sin_shared, 256);

    let batch = h.ctx.begin_batch()?;
    h.ops.apply_split_rope(
        &batch,
        x_sp.slice(),
        csp.slice(),
        ssp.slice(),
        seq,
        heads,
        hd,
    )?;
    h.ops.apply_shared_rope(
        &batch,
        x_sh.slice(),
        csh.slice(),
        ssh.slice(),
        seq,
        heads,
        hd,
    )?;
    batch.commit_and_wait()?;

    x_sp.assert_canaries_intact("apply_split_rope");
    x_sh.assert_canaries_intact("apply_shared_rope");
    assert!(x_sp.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    assert!(x_sh.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

#[test]
fn canary_flash_sdpa_windowed_and_masked_prime_seq_gqa_nonzero_offset() -> TestResult {
    let h = harness();
    let (l_q, l_k, hq, hkv, hd) = (17, 17, 6, 2, 64);
    let q = to_bf16(&det_f32(1501, l_q * hq * hd, 0.4));
    let k = to_bf16(&det_f32(1502, l_k * hkv * hd, 0.4));
    let v = to_bf16(&det_f32(1503, l_k * hkv * hd, 0.4));
    let qi = NanInput::from_bf16(&h.ctx, &q, PRE_GUARD);
    let ki = NanInput::from_bf16(&h.ctx, &k, 136);
    let vi = NanInput::from_bf16(&h.ctx, &v, 200);
    let o_win = CanaryBuf::new_output(&h.ctx, l_q * hq * hd * 2, PRE_GUARD)?;
    let o_msk = CanaryBuf::new_output(&h.ctx, l_q * hq * hd * 2, 136)?;
    let scale = 1.0 / (hd as f32).sqrt();

    let batch = h.ctx.begin_batch()?;
    h.ops.flash_sdpa_windowed(
        &batch,
        qi.slice(),
        ki.slice(),
        vi.slice(),
        o_win.slice(),
        l_q,
        l_k,
        hq,
        hkv,
        hd,
        scale,
        true,
        5,
    )?;
    h.ops.flash_sdpa_masked(
        &batch,
        qi.slice(),
        ki.slice(),
        vi.slice(),
        o_msk.slice(),
        l_q,
        l_k,
        hq,
        hkv,
        hd,
        scale,
        true,
        5,
        3,
    )?;
    batch.commit_and_wait()?;

    o_win.assert_canaries_intact("flash_sdpa_windowed");
    o_msk.assert_canaries_intact("flash_sdpa_masked");
    assert!(o_win.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    assert!(o_msk.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

// ============================================================================
// 2. VaeMetalOps Canary OOB Sentinels + FP64 Oracles (Tests 16-23)
// ============================================================================

#[test]
fn canary_vae_conv3d_all_three_temporal_modes_prime_dims_nonzero_offset_fp64_oracle() -> TestResult
{
    let h = harness();
    let (ci, co, t, hh, ww) = (5, 7, 5, 5, 7);
    let (kt, kh, kw) = (3, 3, 3);
    let x = det_f32(2001, ci * t * hh * ww, 0.5);
    let w = det_f32(2002, co * ci * kt * kh * kw, 0.3);
    let bias = det_f32(2003, co, 0.2);

    let xi = NanInput::from_f32(&h.ctx, &x, PRE_GUARD);
    let wb = h.ctx.buffer_from_slice(&w)?;
    let bb = h.ctx.buffer_from_slice(&bias)?;

    for mode in [0u32, 1, 2] {
        let yo = CanaryBuf::new_output(&h.ctx, co * t * hh * ww * 4, PRE_GUARD)?;
        let batch = h.ctx.begin_batch()?;
        h.vae.conv3d_temporal_mode(
            &batch,
            xi.slice(),
            &wb,
            Some(&bb),
            yo.slice(),
            ci,
            co,
            t,
            hh,
            ww,
            (kt, kh, kw),
            mode,
        )?;
        batch.commit_and_wait()?;
        yo.assert_canaries_intact(&format!("conv3d_mode_{mode}"));

        let exp = cpu_conv3d_f64(&x, &w, Some(&bias), ci, co, t, hh, ww, (kt, kh, kw), mode);
        assert_f32_close(&yo.read_f32(), &exp, 2e-4, &format!("conv3d_mode_{mode}"));
    }
    Ok(())
}

#[test]
fn canary_vae_conv2d_small_and_tiled_causal_h_prime_dims_nonzero_offset_fp64_oracle() -> TestResult
{
    let h = harness();
    // Both small (<16) and tiled (>=16) paths, causal_h false and true
    for (idx, &(b, ci, co, hh, ww, causal_h)) in [
        (2, 7, 11, 5, 7, false),
        (2, 17, 19, 7, 5, true),
        (1, 33, 31, 9, 7, false),
    ]
    .iter()
    .enumerate()
    {
        let (kh, kw) = (3, 3);
        let x = det_f32(2100 + idx as u64, b * ci * hh * ww, 0.5);
        let w = det_f32(2150 + idx as u64, co * ci * kh * kw, 0.3);
        let bias = det_f32(2180 + idx as u64, co, 0.2);

        let xi = NanInput::from_f32(&h.ctx, &x, PRE_GUARD);
        let wb = h.ctx.buffer_from_slice(&w)?;
        let bb = h.ctx.buffer_from_slice(&bias)?;
        let yo = CanaryBuf::new_output(&h.ctx, b * co * hh * ww * 4, PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        h.vae.conv2d(
            &batch,
            xi.slice(),
            &wb,
            Some(&bb),
            yo.slice(),
            b,
            ci,
            co,
            hh,
            ww,
            (kh, kw),
            causal_h,
        )?;
        batch.commit_and_wait()?;
        let tag = format!("vae_conv2d_{ci}x{co}_ch_{causal_h}");
        yo.assert_canaries_intact(&tag);

        let exp = cpu_conv2d_f64(&x, &w, Some(&bias), b, ci, co, hh, ww, (kh, kw), causal_h);
        assert_f32_close(&yo.read_f32(), &exp, 3e-4, &tag);
    }
    Ok(())
}

#[test]
fn canary_vae_conv1d_small_and_tiled_dilated_prime_dims_nonzero_offset_fp64_oracle() -> TestResult {
    let h = harness();
    for (idx, &(ci, co, len, k, dil)) in [(7, 11, 29, 5, 1), (17, 19, 37, 3, 2), (33, 31, 41, 5, 3)]
        .iter()
        .enumerate()
    {
        let x = det_f32(2200 + idx as u64, ci * len, 0.5);
        let w = det_f32(2250 + idx as u64, co * ci * k, 0.3);
        let bias = det_f32(2280 + idx as u64, co, 0.2);

        let xi = NanInput::from_f32(&h.ctx, &x, PRE_GUARD);
        let wb = h.ctx.buffer_from_slice(&w)?;
        let bb = h.ctx.buffer_from_slice(&bias)?;
        let yo = CanaryBuf::new_output(&h.ctx, co * len * 4, PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        h.vae.conv1d(
            &batch,
            xi.slice(),
            &wb,
            Some(&bb),
            yo.slice(),
            ci,
            co,
            len,
            k,
            dil,
        )?;
        batch.commit_and_wait()?;
        let tag = format!("vae_conv1d_{ci}x{co}_d{dil}");
        yo.assert_canaries_intact(&tag);

        let exp = cpu_conv1d_f64(&x, &w, Some(&bias), ci, co, len, k, dil);
        assert_f32_close(&yo.read_f32(), &exp, 3e-4, &tag);
    }
    Ok(())
}

#[test]
fn canary_vae_transpose_conv1d_prime_dims_nonzero_offset_fp64_oracle() -> TestResult {
    let h = harness();
    let (ci, co, l_in, k, stride, pad) = (13, 17, 11, 7, 3, 2);
    let l_out = (l_in - 1) * stride + k - 2 * pad;
    let x = det_f32(2301, ci * l_in, 0.5);
    let w = det_f32(2302, ci * co * k, 0.3);
    let bias = det_f32(2303, co, 0.2);

    let xi = NanInput::from_f32(&h.ctx, &x, PRE_GUARD);
    let wb = h.ctx.buffer_from_slice(&w)?;
    let bb = h.ctx.buffer_from_slice(&bias)?;
    let yo = CanaryBuf::new_output(&h.ctx, co * l_out * 4, PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.vae.transpose_conv1d(
        &batch,
        xi.slice(),
        &wb,
        Some(&bb),
        yo.slice(),
        ci,
        co,
        l_in,
        l_out,
        k,
        stride,
        pad,
    )?;
    batch.commit_and_wait()?;
    yo.assert_canaries_intact("vae_transpose_conv1d");

    let exp = cpu_transpose_conv1d_f64(&x, &w, Some(&bias), ci, co, l_in, l_out, k, stride, pad);
    assert_f32_close(&yo.read_f32(), &exp, 3e-4, "vae_transpose_conv1d");
    Ok(())
}

#[test]
fn canary_vae_group_norm_pixel_norm_silu_add_and_snake_beta_nonzero_offset() -> TestResult {
    let h = harness();
    let (ch, spatial, groups) = (24, 37, 6);
    let n = ch * spatial;
    let x = det_f32(2401, n, 1.5);
    let gw = det_f32(2402, ch, 0.8);
    let gb = det_f32(2403, ch, 0.3);
    let alpha = det_f32(2404, ch, 0.6);
    let beta = det_f32(2405, ch, 0.6);

    let xi = NanInput::from_f32(&h.ctx, &x, PRE_GUARD);
    let gwb = h.ctx.buffer_from_slice(&gw)?;
    let gbb = h.ctx.buffer_from_slice(&gb)?;
    let ab = h.ctx.buffer_from_slice(&alpha)?;
    let bb = h.ctx.buffer_from_slice(&beta)?;

    let o_gn = CanaryBuf::new_output(&h.ctx, n * 4, PRE_GUARD)?;
    let o_pn = CanaryBuf::new_output(&h.ctx, n * 4, 128)?;
    let o_si = CanaryBuf::new_output(&h.ctx, n * 4, 200)?;
    let o_sn = CanaryBuf::new_output(&h.ctx, n * 4, 264)?;
    let o_ad = CanaryBuf::new_output(&h.ctx, n * 4, 128)?;

    let batch = h.ctx.begin_batch()?;
    h.vae.group_norm(
        &batch,
        xi.slice(),
        &gwb,
        &gbb,
        o_gn.slice(),
        ch,
        spatial,
        groups,
        1e-5,
    )?;
    h.vae
        .pixel_norm(&batch, xi.slice(), o_pn.slice(), ch, spatial, 1e-5)?;
    h.vae.silu_f32(&batch, o_gn.slice(), o_si.slice(), n)?;
    h.vae
        .snake_beta(&batch, o_pn.slice(), &ab, &bb, o_sn.slice(), ch, spatial)?;
    h.vae
        .add_f32(&batch, o_si.slice(), o_sn.slice(), o_ad.slice(), n)?;
    batch.commit_and_wait()?;

    o_gn.assert_canaries_intact("group_norm");
    o_pn.assert_canaries_intact("pixel_norm");
    o_si.assert_canaries_intact("silu_f32");
    o_sn.assert_canaries_intact("snake_beta");
    o_ad.assert_canaries_intact("add_f32");
    assert!(o_ad.read_f32().iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn canary_vae_im2col_3d_nhwc_bf16_all_modes_nonzero_m_start_and_offset() -> TestResult {
    let h = harness();
    let (t, hh, ww, c_in) = (5, 5, 7, 12); // c_in % 4 == 0
    let total_m = t * hh * ww;
    let (m_start, m_count) = (13, 29);
    assert!(m_start + m_count <= total_m);
    let x = to_bf16(&det_f32(2501, total_m * c_in, 0.8));
    let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);

    for mode in [0u32, 1, 2] {
        let col = CanaryBuf::new_output(&h.ctx, m_count * 27 * c_in * 2, PRE_GUARD)?;
        let batch = h.ctx.begin_batch()?;
        h.vae.im2col_3d_nhwc_bf16(
            &batch,
            xi.slice(),
            col.slice(),
            t,
            hh,
            ww,
            c_in,
            m_start,
            m_count,
            mode,
        )?;
        batch.commit_and_wait()?;
        col.assert_canaries_intact(&format!("im2col_3d_mode_{mode}"));
        assert!(col.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn canary_vae_nhwc_bf16_ops_pixel_norm_d2s_s2d_dup_and_group_mean_nonzero_offset() -> TestResult {
    let h = harness();
    let (c_out, t_in, h_in, w_in) = (8, 3, 4, 6);
    let stride = (2, 2, 2);
    let c_in = c_out * stride.0 * stride.1 * stride.2;
    let x = to_bf16(&det_f32(2601, t_in * h_in * w_in * c_in, 1.0));
    let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);

    let t_out = t_in * stride.0 - (stride.0 - 1);
    let o_pn = CanaryBuf::new_output(&h.ctx, x.len() * 2, PRE_GUARD)?;
    let o_d2s = CanaryBuf::new_output(&h.ctx, t_out * h_in * 2 * w_in * 2 * c_out * 2, 136)?;
    let o_s2d = CanaryBuf::new_output(&h.ctx, x.len() * 2, 200)?;
    let o_dup = CanaryBuf::new_output(&h.ctx, (t_out + 1) * h_in * 2 * w_in * 2 * c_out * 2, 264)?;

    let main_sp = t_in * h_in * w_in;
    let main_init = to_bf16(&det_f32(2602, main_sp * c_out, 0.5));
    let o_main = CanaryBuf::new_init(&h.ctx, &bf16_bytes(&main_init), PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.vae
        .pixel_norm_silu_nhwc_bf16(&batch, xi.slice(), o_pn.slice(), main_sp, c_in, 1e-6)?;
    h.vae.depth_to_space_3d_nhwc_bf16(
        &batch,
        o_pn.slice(),
        o_d2s.slice(),
        c_out,
        t_in,
        h_in,
        w_in,
        stride,
        true,
    )?;
    h.vae.space_to_depth_3d_nhwc_bf16(
        &batch,
        o_d2s.slice(),
        o_s2d.slice(),
        c_out,
        t_out,
        h_in * 2,
        w_in * 2,
        stride,
        true,
    )?;
    h.vae.dup_first_frame_nhwc_bf16(
        &batch,
        o_d2s.slice(),
        o_dup.slice(),
        t_out,
        h_in * 2 * w_in * 2 * c_out,
    )?;
    h.vae.channel_group_mean_add_nhwc_bf16(
        &batch,
        o_main.slice(),
        o_pn.slice(),
        main_sp,
        c_out,
        c_in / c_out,
    )?;
    batch.commit_and_wait()?;

    o_pn.assert_canaries_intact("pixel_norm_silu_nhwc");
    o_d2s.assert_canaries_intact("d2s_3d_nhwc");
    o_s2d.assert_canaries_intact("s2d_3d_nhwc");
    o_dup.assert_canaries_intact("dup_first_frame");
    o_main.assert_canaries_intact("channel_group_mean_add");
    assert!(o_main.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

#[test]
fn canary_vae_depth_to_space_3d_upsample2x_reshape_mel_copy_add_scaled_cthw_nonzero_offset()
-> TestResult {
    let h = harness();
    let (co, ti, hi, wi) = (3, 3, 5, 7);
    let d2s_in = det_f32(2701, co * 8 * ti * hi * wi, 0.8);
    let d2s_i = NanInput::from_f32(&h.ctx, &d2s_in, PRE_GUARD);
    let t_out = ti * 2 - 1;
    let d2s_o = CanaryBuf::new_output(&h.ctx, co * t_out * hi * 2 * wi * 2 * 4, PRE_GUARD)?;

    let up_in = det_f32(2702, 5 * 7 * 9, 0.8);
    let up_i = NanInput::from_f32(&h.ctx, &up_in, 128);
    let up_o = CanaryBuf::new_output(&h.ctx, 5 * 14 * 18 * 4, 256)?;

    let mel_in = det_f32(2703, 2 * 13 * 17, 0.8);
    let mel_i = NanInput::from_f32(&h.ctx, &mel_in, 128);
    let mel_o = CanaryBuf::new_output(&h.ctx, 2 * 17 * 13 * 4, PRE_GUARD)?;

    let cp_o = CanaryBuf::new_output(&h.ctx, mel_in.len() * 4, 128)?;
    let thwc_o = CanaryBuf::new_output(&h.ctx, mel_in.len() * 2, PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.vae.depth_to_space_3d(
        &batch,
        d2s_i.slice(),
        d2s_o.slice(),
        co,
        ti,
        hi,
        wi,
        (2, 2, 2),
        true,
    )?;
    h.vae
        .upsample_nearest_2x_f32(&batch, up_i.slice(), up_o.slice(), 5, 7, 9)?;
    h.vae
        .reshape_stereo_mel_f32(&batch, mel_i.slice(), mel_o.slice(), 2, 13, 17)?;
    h.vae
        .copy_f32(&batch, mel_o.slice(), cp_o.slice(), mel_in.len())?;
    h.vae
        .add_scaled_f32(&batch, mel_o.slice(), cp_o.slice(), mel_in.len(), 0.5, 2.0)?;
    h.vae
        .cthw_f32_to_thwc_bf16(&batch, cp_o.slice(), thwc_o.slice(), 34, 13)?;
    batch.commit_and_wait()?;

    d2s_o.assert_canaries_intact("depth_to_space_3d_f32");
    up_o.assert_canaries_intact("upsample_nearest_2x");
    mel_o.assert_canaries_intact("reshape_stereo_mel");
    cp_o.assert_canaries_intact("copy_and_add_scaled_f32");
    thwc_o.assert_canaries_intact("cthw_f32_to_thwc_bf16");
    assert!(thwc_o.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

// ============================================================================
// 3. Hardware NaN Poisoning & Causal Isolation Invariants (Tests 24-31)
// ============================================================================

fn run_sdpa_pair(
    ctx: &tensa_ltx::metal_runtime::MetalContext,
    ops: &tensa_ltx::metal_runtime::MetalOps,
    q: &[bf16],
    k_clean: &[bf16],
    v_clean: &[bf16],
    k_poison: &[bf16],
    v_poison: &[bf16],
    l_q: usize,
    l_k: usize,
    hq: usize,
    hkv: usize,
    hd: usize,
    causal: bool,
    window: usize,
    first_valid_k: usize,
    label: &str,
) -> Result<(Vec<bf16>, Vec<bf16>), Box<dyn std::error::Error>> {
    let scale = 1.0 / (hd as f32).sqrt();
    let qi = NanInput::from_bf16(ctx, q, PRE_GUARD);
    let kc = NanInput::from_bf16(ctx, k_clean, 136);
    let vc = NanInput::from_bf16(ctx, v_clean, 200);
    let kp = NanInput::from_bf16(ctx, k_poison, 136);
    let vp = NanInput::from_bf16(ctx, v_poison, 200);
    let oc = CanaryBuf::new_output(ctx, l_q * hq * hd * 2, PRE_GUARD)?;
    let op = CanaryBuf::new_output(ctx, l_q * hq * hd * 2, PRE_GUARD)?;
    let batch = ctx.begin_batch()?;
    for (k_s, v_s, o_s) in [
        (kc.slice(), vc.slice(), oc.slice()),
        (kp.slice(), vp.slice(), op.slice()),
    ] {
        if first_valid_k > 0 {
            ops.flash_sdpa_masked(
                &batch,
                qi.slice(),
                k_s,
                v_s,
                o_s,
                l_q,
                l_k,
                hq,
                hkv,
                hd,
                scale,
                causal,
                window,
                first_valid_k,
            )?;
        } else if window > 0 {
            ops.flash_sdpa_windowed(
                &batch,
                qi.slice(),
                k_s,
                v_s,
                o_s,
                l_q,
                l_k,
                hq,
                hkv,
                hd,
                scale,
                causal,
                window,
            )?;
        } else {
            ops.flash_sdpa(
                &batch,
                qi.slice(),
                k_s,
                v_s,
                o_s,
                l_q,
                l_k,
                hq,
                hkv,
                hd,
                scale,
                causal,
            )?;
        }
    }
    batch.commit_and_wait()?;
    op.assert_canaries_intact(label);
    Ok((oc.read_bf16(), op.read_bf16()))
}

#[test]
fn poison_flash_sdpa_masked_prefix_k_lt_first_valid_k_nan_causal_and_bidir_bit_exact() -> TestResult
{
    let h = harness();
    let (l_q, l_k, hq, hkv, hd, first_valid_k) = (17, 17, 6, 2, 64, 5);
    let q = to_bf16(&det_f32(3001, l_q * hq * hd, 0.4));
    let k_clean = to_bf16(&det_f32(3002, l_k * hkv * hd, 0.4));
    let v_clean = to_bf16(&det_f32(3003, l_k * hkv * hd, 0.4));

    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    // Poison left-padded prefix [0..first_valid_k) with NaN!
    k_poison[..first_valid_k * hkv * hd].fill(bf16::NAN);
    v_poison[..first_valid_k * hkv * hd].fill(bf16::NAN);

    for is_causal in [false, true] {
        let (cv, pv) = run_sdpa_pair(
            &h.ctx,
            &h.ops,
            &q,
            &k_clean,
            &v_clean,
            &k_poison,
            &v_poison,
            l_q,
            l_k,
            hq,
            hkv,
            hd,
            is_causal,
            0,
            first_valid_k,
            &format!("sdpa_masked_prefix_causal_{is_causal}"),
        )?;
        let start_q = if is_causal { first_valid_k } else { 0 };
        for i in (start_q * hq * hd)..(l_q * hq * hd) {
            assert_eq!(
                pv[i].to_bits(),
                cv[i].to_bits(),
                "masked prefix k < first_valid_k NaN leaked (causal={is_causal}) at {i}"
            );
        }
    }
    Ok(())
}

#[test]
fn poison_flash_sdpa_windowed_outside_sliding_window_nan_bit_exact() -> TestResult {
    let h = harness();
    let (l_q, l_k, hq, hkv, hd, window) = (19, 19, 4, 2, 64, 5);
    let q = to_bf16(&det_f32(3101, l_q * hq * hd, 0.4));
    let k_clean = to_bf16(&det_f32(3102, l_k * hkv * hd, 0.4));
    let v_clean = to_bf16(&det_f32(3103, l_k * hkv * hd, 0.4));

    // Focus on query `q_pos = 10` with causal window=5 -> attends ONLY to k in [6..=10].
    // Poison BOTH k < 6 (old outside-window) AND k > 10 (future outside-window) with NaN!
    let q_pos = 10usize;
    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    for t in 0..l_k {
        if t + window <= q_pos || t > q_pos {
            let off = t * hkv * hd;
            k_poison[off..off + hkv * hd].fill(bf16::NAN);
            v_poison[off..off + hkv * hd].fill(bf16::NAN);
        }
    }

    let (cv, pv) = run_sdpa_pair(
        &h.ctx,
        &h.ops,
        &q,
        &k_clean,
        &v_clean,
        &k_poison,
        &v_poison,
        l_q,
        l_k,
        hq,
        hkv,
        hd,
        true,
        window,
        0,
        "sdpa_windowed_poison",
    )?;
    let row_off = q_pos * hq * hd;
    for i in 0..(hq * hd) {
        assert_eq!(
            pv[row_off + i].to_bits(),
            cv[row_off + i].to_bits(),
            "outside-window KV NaN leaked into q_pos={q_pos} elem {i}"
        );
    }
    Ok(())
}

#[test]
fn poison_flash_sdpa_causal_future_kv_nan_m3_and_nax_bit_exact() -> TestResult {
    let h = harness();
    // 1. Metal 3 (`ops_m3`) intra-tile K+V NaN poisoning (`l_q=37, l_k=37, cut=19`)
    let (l_q, l_k, hq, hkv, hd, cut) = (37, 37, 4, 2, 128, 19);
    let q = to_bf16(&det_f32(3201, l_q * hq * hd, 0.35));
    let k_clean = to_bf16(&det_f32(3202, l_k * hkv * hd, 0.35));
    let v_clean = to_bf16(&det_f32(3203, l_k * hkv * hd, 0.35));
    let mut k_p = k_clean.clone();
    let mut v_p = v_clean.clone();
    k_p[(cut + 1) * hkv * hd..].fill(bf16::NAN);
    v_p[(cut + 1) * hkv * hd..].fill(bf16::NAN);

    let (c3, p3) = run_sdpa_pair(
        &h.ctx_m3,
        &h.ops_m3,
        &q,
        &k_clean,
        &v_clean,
        &k_p,
        &v_p,
        l_q,
        l_k,
        hq,
        hkv,
        hd,
        true,
        0,
        0,
        "ltx_sdpa_m3_causal_poison",
    )?;
    for i in 0..((cut + 1) * hq * hd) {
        assert_eq!(
            p3[i].to_bits(),
            c3[i].to_bits(),
            "M3 causal future KV leaked at {i}"
        );
    }

    // 2. Default (NAX) cross-tile K+V NaN poisoning (`k >= 32`) + intra-tile K-only NaN (`k >= 20`)
    let mut k_tile = k_clean.clone();
    let mut v_tile = v_clean.clone();
    k_tile[32 * hkv * hd..].fill(bf16::NAN);
    v_tile[32 * hkv * hd..].fill(bf16::NAN);

    let (cd, td) = run_sdpa_pair(
        &h.ctx,
        &h.ops,
        &q,
        &k_clean,
        &v_clean,
        &k_tile,
        &v_tile,
        l_q,
        l_k,
        hq,
        hkv,
        hd,
        true,
        0,
        0,
        "ltx_sdpa_nax_tile_poison",
    )?;
    let (_, kd) = run_sdpa_pair(
        &h.ctx,
        &h.ops,
        &q,
        &k_clean,
        &v_clean,
        &k_p,
        &v_clean,
        l_q,
        l_k,
        hq,
        hkv,
        hd,
        true,
        0,
        0,
        "ltx_sdpa_nax_k_only_poison",
    )?;
    for i in 0..(32 * hq * hd) {
        assert_eq!(
            td[i].to_bits(),
            cd[i].to_bits(),
            "NAX cross-tile future KV leaked at {i}"
        );
    }
    for i in 0..((cut + 1) * hq * hd) {
        assert_eq!(
            kd[i].to_bits(),
            cd[i].to_bits(),
            "NAX intra-tile K-only NaN leaked at {i}"
        );
    }
    Ok(())
}

#[test]
fn poison_flash_sdpa_kv_head1_nan_isolation_q_heads_group0_bit_exact() -> TestResult {
    let h = harness();
    let (l_q, l_k, hq, hkv, hd) = (17, 23, 6, 2, 64);
    let q = to_bf16(&det_f32(3301, l_q * hq * hd, 0.4));
    let k_clean = to_bf16(&det_f32(3302, l_k * hkv * hd, 0.4));
    let v_clean = to_bf16(&det_f32(3303, l_k * hkv * hd, 0.4));
    let mut k_p = k_clean.clone();
    let mut v_p = v_clean.clone();
    for t in 0..l_k {
        let base = (t * hkv + 1) * hd;
        k_p[base..base + hd].fill(bf16::NAN);
        v_p[base..base + hd].fill(bf16::NAN);
    }

    let (cv, pv) = run_sdpa_pair(
        &h.ctx,
        &h.ops,
        &q,
        &k_clean,
        &v_clean,
        &k_p,
        &v_p,
        l_q,
        l_k,
        hq,
        hkv,
        hd,
        false,
        0,
        0,
        "sdpa_kv_head1_poison",
    )?;
    let ratio = hq / hkv;
    for t in 0..l_q {
        for hh in 0..ratio {
            let off = (t * hq + hh) * hd;
            for d in 0..hd {
                assert_eq!(
                    pv[off + d].to_bits(),
                    cv[off + d].to_bits(),
                    "KV head-1 NaN leaked into Q head {hh} at t={t} d={d}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn poison_vae_conv3d_causal_temporal_padding_future_frame_nan_isolation_bit_exact() -> TestResult {
    let h = harness();
    // Causal conv3d (causal_time=true / mode=2): frame `t_future = 4` poisoned with NaN ->
    // frames 0..4 MUST be bit-exact identical to clean run (zero future temporal leakage)!
    let (ci, co, t, hh, ww) = (5, 7, 7, 5, 5);
    let x_clean = det_f32(3401, ci * t * hh * ww, 0.6);
    let mut x_poison = x_clean.clone();
    let cut_t = 4usize;
    for ic in 0..ci {
        for ft in cut_t..t {
            let base = (ic * t + ft) * hh * ww;
            x_poison[base..base + hh * ww].fill(f32::NAN);
        }
    }
    let w = det_f32(3402, co * ci * 27, 0.3);
    let bias = det_f32(3403, co, 0.2);

    let xc = NanInput::from_f32(&h.ctx, &x_clean, PRE_GUARD);
    let xp = NanInput::from_f32(&h.ctx, &x_poison, PRE_GUARD);
    let wb = h.ctx.buffer_from_slice(&w)?;
    let bb = h.ctx.buffer_from_slice(&bias)?;
    let oc = CanaryBuf::new_output(&h.ctx, co * t * hh * ww * 4, PRE_GUARD)?;
    let op = CanaryBuf::new_output(&h.ctx, co * t * hh * ww * 4, PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.vae.conv3d(
        &batch,
        xc.slice(),
        &wb,
        Some(&bb),
        oc.slice(),
        ci,
        co,
        t,
        hh,
        ww,
        (3, 3, 3),
        true,
    )?;
    h.vae.conv3d(
        &batch,
        xp.slice(),
        &wb,
        Some(&bb),
        op.slice(),
        ci,
        co,
        t,
        hh,
        ww,
        (3, 3, 3),
        true,
    )?;
    batch.commit_and_wait()?;
    op.assert_canaries_intact("conv3d_causal_poison");

    let cv = oc.read_f32();
    let pv = op.read_f32();
    for oc_i in 0..co {
        for ot in 0..cut_t {
            let base = (oc_i * t + ot) * hh * ww;
            for p in 0..(hh * ww) {
                assert_eq!(
                    pv[base + p].to_bits(),
                    cv[base + p].to_bits(),
                    "causal conv3d future frame NaN leaked into oc={oc_i} t={ot}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn poison_vae_im2col_3d_nhwc_causal_future_frame_nan_isolation_bit_exact() -> TestResult {
    let h = harness();
    let (t, hh, ww, c_in) = (6, 4, 5, 8);
    let cut_t = 3usize;
    let x_clean = to_bf16(&det_f32(3501, t * hh * ww * c_in, 0.8));
    let mut x_poison = x_clean.clone();
    x_poison[cut_t * hh * ww * c_in..].fill(bf16::NAN);

    let m_count = cut_t * hh * ww; // only frames 0..cut_t
    let xc = NanInput::from_bf16(&h.ctx, &x_clean, PRE_GUARD);
    let xp = NanInput::from_bf16(&h.ctx, &x_poison, PRE_GUARD);
    let oc = CanaryBuf::new_output(&h.ctx, m_count * 27 * c_in * 2, PRE_GUARD)?;
    let op = CanaryBuf::new_output(&h.ctx, m_count * 27 * c_in * 2, PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.vae.im2col_3d_nhwc_bf16(
        &batch,
        xc.slice(),
        oc.slice(),
        t,
        hh,
        ww,
        c_in,
        0,
        m_count,
        2,
    )?;
    h.vae.im2col_3d_nhwc_bf16(
        &batch,
        xp.slice(),
        op.slice(),
        t,
        hh,
        ww,
        c_in,
        0,
        m_count,
        2,
    )?;
    batch.commit_and_wait()?;
    op.assert_canaries_intact("im2col_3d_causal_poison");

    let cb: Vec<u16> = oc.read_bf16().iter().map(|v| v.to_bits()).collect();
    let pb: Vec<u16> = op.read_bf16().iter().map(|v| v.to_bits()).collect();
    assert_eq!(pb, cb, "causal im2col_3d leaked future frame NaN");
    Ok(())
}

#[test]
fn poison_vae_conv2d_causal_h_future_row_nan_isolation_bit_exact() -> TestResult {
    let h = harness();
    // Both small and tiled conv2d with causal_h = true: poisoning rows >= cut_h must NOT leak
    // into rows < cut_h!
    for (ci, co) in [(7usize, 11usize), (17, 19)] {
        let (b, hh, ww, cut_h) = (2, 7, 5, 4);
        let x_clean = det_f32(3600 + ci as u64, b * ci * hh * ww, 0.5);
        let mut x_poison = x_clean.clone();
        for bi in 0..b {
            for ic in 0..ci {
                for r in cut_h..hh {
                    let base = ((bi * ci + ic) * hh + r) * ww;
                    x_poison[base..base + ww].fill(f32::NAN);
                }
            }
        }
        let w = det_f32(3650 + co as u64, co * ci * 9, 0.3);
        let wb = h.ctx.buffer_from_slice(&w)?;
        let xc = NanInput::from_f32(&h.ctx, &x_clean, PRE_GUARD);
        let xp = NanInput::from_f32(&h.ctx, &x_poison, PRE_GUARD);
        let oc = CanaryBuf::new_output(&h.ctx, b * co * hh * ww * 4, PRE_GUARD)?;
        let op = CanaryBuf::new_output(&h.ctx, b * co * hh * ww * 4, PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        h.vae.conv2d(
            &batch,
            xc.slice(),
            &wb,
            None,
            oc.slice(),
            b,
            ci,
            co,
            hh,
            ww,
            (3, 3),
            true,
        )?;
        h.vae.conv2d(
            &batch,
            xp.slice(),
            &wb,
            None,
            op.slice(),
            b,
            ci,
            co,
            hh,
            ww,
            (3, 3),
            true,
        )?;
        batch.commit_and_wait()?;
        op.assert_canaries_intact(&format!("conv2d_causal_h_poison_{ci}x{co}"));

        let cv = oc.read_f32();
        let pv = op.read_f32();
        for bi in 0..b {
            for oc_i in 0..co {
                for r in 0..cut_h {
                    let base = ((bi * co + oc_i) * hh + r) * ww;
                    for col in 0..ww {
                        assert_eq!(
                            pv[base + col].to_bits(),
                            cv[base + col].to_bits(),
                            "conv2d causal_h future row NaN leaked ({ci}x{co}) at b={bi} \
                             oc={oc_i} r={r} col={col}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn poison_scatter_layer_rms_other_layers_untouched_with_sentinel_and_mask_zero() -> TestResult {
    let h = harness();
    let (seq, dim, num_layers, target_layer) = (7, 29, 4, 1);
    let mut x = to_bf16(&det_f32(3701, seq * dim, 1.0));
    let mask: Vec<f32> = vec![1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    // Poison masked rows (mask == 0) with NaN to verify mask==0 zeroes without propagating NaN!
    for (t, &m) in mask.iter().enumerate() {
        if m == 0.0 {
            x[t * dim..(t + 1) * dim].fill(bf16::NAN);
        }
    }
    let sentinel = bf16::from_bits(0x7FC3);
    let init_out = vec![sentinel; seq * dim * num_layers];
    let xi = NanInput::from_bf16(&h.ctx, &x, PRE_GUARD);
    let mi = NanInput::from_f32(&h.ctx, &mask, 128);
    let out = CanaryBuf::new_init(&h.ctx, &bf16_bytes(&init_out), PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.scatter_layer_rms(
        &batch,
        xi.slice(),
        mi.slice(),
        out.slice(),
        seq,
        dim,
        num_layers,
        target_layer,
        1e-6,
    )?;
    batch.commit_and_wait()?;
    out.assert_canaries_intact("scatter_layer_rms_sentinel");

    let got = out.read_bf16();
    for t in 0..seq {
        for d in 0..dim {
            for l in 0..num_layers {
                let v = got[(t * dim + d) * num_layers + l];
                if l != target_layer {
                    assert_eq!(
                        v.to_bits(),
                        sentinel.to_bits(),
                        "scatter_layer_rms corrupted sibling layer {l}"
                    );
                } else if mask[t] == 0.0 {
                    assert_eq!(v.to_f32(), 0.0, "masked row {t} leaked NaN: {v:?}");
                } else {
                    assert!(v.to_f32().is_finite());
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// 4. Metal 4 NAX vs Metal 3 Dual-Path Parity & Arena Reuse (Tests 32-35)
// ============================================================================

fn assert_dual_path_linear_parity(
    arena_d: &ScratchArena,
    arena_3: &ScratchArena,
    x: &[bf16],
    lw_d: &LinearWeight,
    lw_3: &LinearWeight,
    m: usize,
    k: usize,
    n: usize,
    kind: &str,
) -> TestResult {
    let h = harness();
    let xd = NanInput::from_bf16(&h.ctx, x, PRE_GUARD);
    let x3 = NanInput::from_bf16(&h.ctx_m3, x, PRE_GUARD);
    let yd = CanaryBuf::new_output(&h.ctx, m * n * 2, PRE_GUARD)?;
    let y3 = CanaryBuf::new_output(&h.ctx_m3, m * n * 2, PRE_GUARD)?;
    let bd = h.ctx.begin_batch()?;
    h.ops
        .linear(&bd, arena_d, xd.slice(), lw_d, yd.slice(), m)?;
    bd.commit_and_wait()?;
    let b3 = h.ctx_m3.begin_batch()?;
    h.ops_m3
        .linear(&b3, arena_3, x3.slice(), lw_3, y3.slice(), m)?;
    b3.commit_and_wait()?;
    yd.assert_canaries_intact(&format!("dual_{kind}_nax_{m}x{k}x{n}"));
    y3.assert_canaries_intact(&format!("dual_{kind}_m3_{m}x{k}x{n}"));
    let max_diff = max_bf16_diff(&yd.read_bf16(), &y3.read_bf16());
    assert!(
        max_diff < 0.08,
        "NAX vs M3 {kind} linear drift for {m}x{k}x{n}: max_diff={max_diff}"
    );
    Ok(())
}

#[test]
fn dual_path_nax_vs_metal3_parity_linear_bf16_prime_and_tile_edge_dims() -> TestResult {
    let h = harness();
    let arena_d = ScratchArena::new(&h.ctx, 512 * 1024)?;
    let arena_3 = ScratchArena::new(&h.ctx_m3, 512 * 1024)?;
    let cases = [
        (1, 65, 33),
        (3, 37, 31),
        (7, 73, 59),
        (15, 64, 65),
        (16, 65, 64),
        (17, 67, 63),
        (31, 97, 33),
        (32, 64, 64),
        (33, 65, 65),
        (63, 73, 63),
        (64, 64, 64),
        (65, 67, 67),
    ];
    for (idx, &(m, k, n)) in cases.iter().enumerate() {
        let x = to_bf16(&det_f32(4000 + idx as u64, m * k, 0.3));
        let w = to_bf16(&det_f32(4100 + idx as u64, n * k, 0.3));
        let b = to_bf16(&det_f32(4200 + idx as u64, n, 0.15));
        let lw_d = LinearWeight::Bf16 {
            weight: h.ctx.buffer_from_slice(&w)?,
            bias: Some(h.ctx.buffer_from_slice(&b)?),
            in_features: k,
            out_features: n,
        };
        let lw_3 = LinearWeight::Bf16 {
            weight: h.ctx_m3.buffer_from_slice(&w)?,
            bias: Some(h.ctx_m3.buffer_from_slice(&b)?),
            in_features: k,
            out_features: n,
        };
        assert_dual_path_linear_parity(&arena_d, &arena_3, &x, &lw_d, &lw_3, m, k, n, "bf16")?;
    }
    Ok(())
}

#[test]
fn dual_path_nax_vs_metal3_parity_linear_int8_gemv_32_64_tile_edges() -> TestResult {
    let h = harness();
    let arena_d = ScratchArena::new(&h.ctx, 512 * 1024)?;
    let arena_3 = ScratchArena::new(&h.ctx_m3, 512 * 1024)?;
    // Covers int8_gemv (M=1), int8_gemm_nax_32 (M<64 or N<64), int8_gemm_nax_64 (M>=64 && N>=64)
    for (idx, &(m, k, n)) in [
        (1, 65, 37),
        (17, 73, 41),
        (33, 67, 63),
        (64, 64, 64),
        (65, 97, 67),
    ]
    .iter()
    .enumerate()
    {
        let x = to_bf16(&det_f32(4300 + idx as u64, m * k, 0.3));
        let w = det_i8(4400 + idx as u64, n * k);
        let sc: Vec<f32> = det_f32(4500 + idx as u64, n, 0.004)
            .into_iter()
            .map(|v| v.abs() + 0.001)
            .collect();
        let b = to_bf16(&det_f32(4600 + idx as u64, n, 0.15));
        let lw_d = LinearWeight::Int8 {
            weight: h.ctx.buffer_from_slice(&w)?,
            scale: h.ctx.buffer_from_slice(&sc)?,
            bias: Some(h.ctx.buffer_from_slice(&b)?),
            in_features: k,
            out_features: n,
            convrot_group_size: None,
        };
        let lw_3 = LinearWeight::Int8 {
            weight: h.ctx_m3.buffer_from_slice(&w)?,
            scale: h.ctx_m3.buffer_from_slice(&sc)?,
            bias: Some(h.ctx_m3.buffer_from_slice(&b)?),
            in_features: k,
            out_features: n,
            convrot_group_size: None,
        };
        assert_dual_path_linear_parity(&arena_d, &arena_3, &x, &lw_d, &lw_3, m, k, n, "int8")?;
    }
    Ok(())
}

#[test]
fn dual_path_nax_vs_metal3_parity_flash_sdpa_d64_d128_causal_and_bidir_prime_seq() -> TestResult {
    let h = harness();
    for (idx, &(l_q, l_k, hq, hkv, hd, causal)) in [
        (17, 17, 4, 2, 64, true),
        (37, 29, 6, 2, 64, false),
        (35, 35, 4, 2, 128, true),
        (41, 31, 4, 2, 128, false),
    ]
    .iter()
    .enumerate()
    {
        let scale = 1.0 / (hd as f32).sqrt();
        let q = to_bf16(&det_f32(4700 + idx as u64, l_q * hq * hd, 0.35));
        let k = to_bf16(&det_f32(4750 + idx as u64, l_k * hkv * hd, 0.35));
        let v = to_bf16(&det_f32(4800 + idx as u64, l_k * hkv * hd, 0.35));

        let qd = NanInput::from_bf16(&h.ctx, &q, PRE_GUARD);
        let kd = NanInput::from_bf16(&h.ctx, &k, 136);
        let vd = NanInput::from_bf16(&h.ctx, &v, 200);
        let od = CanaryBuf::new_output(&h.ctx, l_q * hq * hd * 2, PRE_GUARD)?;

        let q3 = NanInput::from_bf16(&h.ctx_m3, &q, PRE_GUARD);
        let k3 = NanInput::from_bf16(&h.ctx_m3, &k, 136);
        let v3 = NanInput::from_bf16(&h.ctx_m3, &v, 200);
        let o3 = CanaryBuf::new_output(&h.ctx_m3, l_q * hq * hd * 2, PRE_GUARD)?;

        let bd = h.ctx.begin_batch()?;
        h.ops.flash_sdpa(
            &bd,
            qd.slice(),
            kd.slice(),
            vd.slice(),
            od.slice(),
            l_q,
            l_k,
            hq,
            hkv,
            hd,
            scale,
            causal,
        )?;
        bd.commit_and_wait()?;
        let b3 = h.ctx_m3.begin_batch()?;
        h.ops_m3.flash_sdpa(
            &b3,
            q3.slice(),
            k3.slice(),
            v3.slice(),
            o3.slice(),
            l_q,
            l_k,
            hq,
            hkv,
            hd,
            scale,
            causal,
        )?;
        b3.commit_and_wait()?;

        od.assert_canaries_intact("dual_sdpa_nax");
        o3.assert_canaries_intact("dual_sdpa_m3");

        let max_diff = max_bf16_diff(&od.read_bf16(), &o3.read_bf16());
        assert!(
            max_diff < 0.03,
            "NAX vs M3 flash_sdpa drift ({l_q}x{l_k}, d={hd}, causal={causal}): {max_diff}"
        );
    }
    Ok(())
}

#[test]
fn arena_40_cycle_reuse_zero_drift_convrot_linear_and_adaln_chain() -> TestResult {
    let h = harness();
    let arena = ScratchArena::new(&h.ctx, 256 * 1024)?;
    let (m, k, n, g) = (17, 128, 37, 64);
    let x = h
        .ctx
        .buffer_from_slice(&to_bf16(&det_f32(5001, m * k, 0.6)))?;
    let sc = h.ctx.buffer_from_slice(&to_bf16(&det_f32(5002, k, 0.3)))?;
    let sh = h.ctx.buffer_from_slice(&to_bf16(&det_f32(5003, k, 0.2)))?;
    let lw = LinearWeight::Int8 {
        weight: h.ctx.buffer_from_slice(&det_i8(5004, n * k))?,
        scale: h.ctx.buffer_from_slice(
            &det_f32(5005, n, 0.003)
                .into_iter()
                .map(|v| v.abs() + 0.001)
                .collect::<Vec<_>>(),
        )?,
        bias: None,
        in_features: k,
        out_features: n,
        convrot_group_size: Some(g),
    };

    let mut ref_bits: Option<Vec<u16>> = None;
    for cycle in 0..40usize {
        arena.reset();
        let _shift = arena.alloc(((cycle % 7) + 1) * 256)?;
        let y_rot = arena.alloc_elems::<bf16>(m * k)?;
        let y_lin = arena.alloc_elems::<bf16>(m * n)?;
        let batch = h.ctx.begin_batch()?;
        h.ops.rmsnorm_adaln_fwht(
            &batch,
            x.as_slice(),
            sc.as_slice(),
            sh.as_slice(),
            y_rot,
            None,
            m,
            k,
            1e-6,
            g,
            false,
        )?;
        h.ops.linear_pre_rotated(&batch, y_rot, &lw, y_lin, m)?;
        batch.commit_and_wait()?;
        let bits: Vec<u16> = y_lin
            .read_vec::<bf16>(m * n)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        if let Some(ref exp) = ref_bits {
            assert_eq!(&bits, exp, "LTX arena drift at cycle {cycle}");
        } else {
            ref_bits = Some(bits);
        }
    }
    Ok(())
}
