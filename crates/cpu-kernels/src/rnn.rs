//! Single-step recurrent microkernels (`LSTM` and `GRU`) matching PyTorch / ONNX gate conventions
//! (`clade:DES-605`).
//!
//! Designed for streaming edge audio models such as Silero VAD (LSTM), GTCRN (GRU), and
//! DeepFilterNet3 (GRU).

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_div, f32x4_mul, f32x4_neg, f32x4_splat, f32x4_sub,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::simd::{exp_fast_x4, fma_x4, store_v4, tanh_fast_x4};
use crate::{
    math::{sigmoid, tanh_fast},
    simd::linear_vec,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn sigmoid_x4(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    let one = f32x4_splat(1.0);
    f32x4_div(one, f32x4_add(one, exp_fast_x4(f32x4_neg(x))))
}

/// Single-step LSTM cell matching PyTorch `nn.LSTMCell` gate order `[i, f, g, o]`
/// (4-wide SIMD128 gate activations on `wasm32`).
///
/// - `x`: `[in_dim]`
/// - `h_prev`, `c_prev`, `h_out`, `c_out`: `[hidden_dim]`
/// - `w_ih`: `[4 * hidden_dim, in_dim]`, `w_hh`: `[4 * hidden_dim, hidden_dim]`
/// - `b_ih`, `b_hh`: optional `[4 * hidden_dim]`
/// - `scratch`: caller-reused workspace (resized to at least `8 * hidden_dim` when smaller)
#[allow(clippy::too_many_arguments)]
pub fn lstm_step_f32(
    x: &[f32],
    h_prev: &[f32],
    c_prev: &[f32],
    w_ih: &[f32],
    w_hh: &[f32],
    b_ih: Option<&[f32]>,
    b_hh: Option<&[f32]>,
    h_out: &mut [f32],
    c_out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    let in_dim = x.len();
    let h_dim = h_prev.len();
    let gates = 4 * h_dim;
    if h_dim == 0 {
        return;
    }
    if scratch.len() < 2 * gates {
        scratch.resize(2 * gates, 0.0);
    }
    let (gi, gh) = scratch.split_at_mut(gates);
    linear_vec(x, in_dim, w_ih, gates, b_ih, gi);
    linear_vec(h_prev, h_dim, w_hh, gates, b_hh, &mut gh[..gates]);

    let mut k = 0usize;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    while k + 4 <= h_dim {
        let vi = sigmoid_x4(f32x4_add(
            f32x4(gi[k], gi[k + 1], gi[k + 2], gi[k + 3]),
            f32x4(gh[k], gh[k + 1], gh[k + 2], gh[k + 3]),
        ));
        let f_off = h_dim + k;
        let vf = sigmoid_x4(f32x4_add(
            f32x4(gi[f_off], gi[f_off + 1], gi[f_off + 2], gi[f_off + 3]),
            f32x4(gh[f_off], gh[f_off + 1], gh[f_off + 2], gh[f_off + 3]),
        ));
        let g_off = 2 * h_dim + k;
        let vg = tanh_fast_x4(f32x4_add(
            f32x4(gi[g_off], gi[g_off + 1], gi[g_off + 2], gi[g_off + 3]),
            f32x4(gh[g_off], gh[g_off + 1], gh[g_off + 2], gh[g_off + 3]),
        ));
        let o_off = 3 * h_dim + k;
        let vo = sigmoid_x4(f32x4_add(
            f32x4(gi[o_off], gi[o_off + 1], gi[o_off + 2], gi[o_off + 3]),
            f32x4(gh[o_off], gh[o_off + 1], gh[o_off + 2], gh[o_off + 3]),
        ));
        let vcp = f32x4(c_prev[k], c_prev[k + 1], c_prev[k + 2], c_prev[k + 3]);
        let vc = fma_x4(vi, vg, f32x4_mul(vf, vcp));
        let vh = f32x4_mul(vo, tanh_fast_x4(vc));
        if let Ok(a) = <&mut [f32; 4]>::try_from(&mut c_out[k..k + 4]) {
            store_v4(a, vc);
        }
        if let Ok(a) = <&mut [f32; 4]>::try_from(&mut h_out[k..k + 4]) {
            store_v4(a, vh);
        }
        k += 4;
    }

    while k < h_dim {
        let i_gate = sigmoid(gi[k] + gh[k]);
        let f_gate = sigmoid(gi[h_dim + k] + gh[h_dim + k]);
        let g_gate = tanh_fast(gi[2 * h_dim + k] + gh[2 * h_dim + k]);
        let o_gate = sigmoid(gi[3 * h_dim + k] + gh[3 * h_dim + k]);
        let c = f_gate * c_prev[k] + i_gate * g_gate;
        c_out[k] = c;
        h_out[k] = o_gate * tanh_fast(c);
        k += 1;
    }
}

/// Single-step GRU cell matching PyTorch `nn.GRUCell` (`linear_before_reset = 1`) gate order
/// `[r, z, n]` (4-wide SIMD128 gate activations on `wasm32`):
///
/// ```text
/// r = sigmoid(W_ir x + b_ir + W_hr h + b_hr)
/// z = sigmoid(W_iz x + b_iz + W_hz h + b_hz)
/// n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
/// h' = (1 - z) * n + z * h
/// ```
///
/// - `x`: `[in_dim]`, `h_prev`, `h_out`: `[hidden_dim]`
/// - `w_ih`: `[3 * hidden_dim, in_dim]`, `w_hh`: `[3 * hidden_dim, hidden_dim]`
/// - `b_ih`, `b_hh`: optional `[3 * hidden_dim]`
/// - `scratch`: caller-reused workspace (resized to at least `6 * hidden_dim` when smaller)
#[allow(clippy::too_many_arguments)]
pub fn gru_step_f32(
    x: &[f32],
    h_prev: &[f32],
    w_ih: &[f32],
    w_hh: &[f32],
    b_ih: Option<&[f32]>,
    b_hh: Option<&[f32]>,
    h_out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    let in_dim = x.len();
    let h_dim = h_prev.len();
    let gates = 3 * h_dim;
    if h_dim == 0 {
        return;
    }
    if scratch.len() < 2 * gates {
        scratch.resize(2 * gates, 0.0);
    }
    let (gi, gh) = scratch.split_at_mut(gates);
    linear_vec(x, in_dim, w_ih, gates, b_ih, gi);
    linear_vec(h_prev, h_dim, w_hh, gates, b_hh, &mut gh[..gates]);

    let mut k = 0usize;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let one = f32x4_splat(1.0);
        while k + 4 <= h_dim {
            let vr = sigmoid_x4(f32x4_add(
                f32x4(gi[k], gi[k + 1], gi[k + 2], gi[k + 3]),
                f32x4(gh[k], gh[k + 1], gh[k + 2], gh[k + 3]),
            ));
            let z_off = h_dim + k;
            let vz = sigmoid_x4(f32x4_add(
                f32x4(gi[z_off], gi[z_off + 1], gi[z_off + 2], gi[z_off + 3]),
                f32x4(gh[z_off], gh[z_off + 1], gh[z_off + 2], gh[z_off + 3]),
            ));
            let n_off = 2 * h_dim + k;
            let vn = tanh_fast_x4(fma_x4(
                vr,
                f32x4(gh[n_off], gh[n_off + 1], gh[n_off + 2], gh[n_off + 3]),
                f32x4(gi[n_off], gi[n_off + 1], gi[n_off + 2], gi[n_off + 3]),
            ));
            let vhp = f32x4(h_prev[k], h_prev[k + 1], h_prev[k + 2], h_prev[k + 3]);
            let vh = fma_x4(vz, vhp, f32x4_mul(f32x4_sub(one, vz), vn));
            if let Ok(a) = <&mut [f32; 4]>::try_from(&mut h_out[k..k + 4]) {
                store_v4(a, vh);
            }
            k += 4;
        }
    }

    while k < h_dim {
        let r = sigmoid(gi[k] + gh[k]);
        let z = sigmoid(gi[h_dim + k] + gh[h_dim + k]);
        let n = tanh_fast(gi[2 * h_dim + k] + r * gh[2 * h_dim + k]);
        h_out[k] = (1.0 - z) * n + z * h_prev[k];
        k += 1;
    }
}

/// Single-step gated linear recurrence with residual update (SSRU / MinGRU-style `O(1)` step):
///
/// ```text
/// fg = sigmoid(f_gate[i])
/// state[i] = fg * state[i] + (1 - fg) * candidate[i]
/// residual[i] += state[i]
/// ```
///
/// Vectorized 4-wide with `wasm32::simd128` FMA on WebAssembly.
///
/// # Examples
///
/// ```
/// use tensa_cpu_kernels::rnn::gated_lerp_step_inplace_f32;
///
/// let f_gate = [0.0f32; 4]; // sigmoid(0) = 0.5
/// let cand = [2.0f32; 4];
/// let mut state = [0.0f32; 4];
/// let mut residual = [1.0f32; 4];
/// gated_lerp_step_inplace_f32(&f_gate, &cand, &mut state, &mut residual);
/// assert!((state[0] - 1.0).abs() < 1e-5);
/// assert!((residual[0] - 2.0).abs() < 1e-5);
/// ```
#[inline]
pub fn gated_lerp_step_inplace_f32(
    f_gate: &[f32],
    candidate: &[f32],
    state: &mut [f32],
    residual: &mut [f32],
) {
    let n = f_gate
        .len()
        .min(candidate.len())
        .min(state.len())
        .min(residual.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let one = f32x4_splat(1.0);
        let (fc, fr) = f_gate[..n].as_chunks::<4>();
        let (cc, cr) = candidate[..n].as_chunks::<4>();
        let (sc, sr) = state[..n].as_chunks_mut::<4>();
        let (xc, xr) = residual[..n].as_chunks_mut::<4>();
        for (((fv, cv), sv), xv) in fc
            .iter()
            .zip(cc.iter())
            .zip(sc.iter_mut())
            .zip(xc.iter_mut())
        {
            let fg = sigmoid_x4(f32x4(fv[0], fv[1], fv[2], fv[3]));
            let vst = f32x4(sv[0], sv[1], sv[2], sv[3]);
            let vc = f32x4(cv[0], cv[1], cv[2], cv[3]);
            let st = fma_x4(fg, vst, f32x4_mul(f32x4_sub(one, fg), vc));
            store_v4(sv, st);
            store_v4(xv, f32x4_add(f32x4(xv[0], xv[1], xv[2], xv[3]), st));
        }
        for (((&fv, &cv), sv), xv) in fr
            .iter()
            .zip(cr.iter())
            .zip(sr.iter_mut())
            .zip(xr.iter_mut())
        {
            let fg = sigmoid(fv);
            *sv = fg * *sv + (1.0 - fg) * cv;
            *xv += *sv;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (((&fv, &cv), sv), xv) in f_gate[..n]
            .iter()
            .zip(candidate[..n].iter())
            .zip(state[..n].iter_mut())
            .zip(residual[..n].iter_mut())
        {
            let fg = sigmoid(fv);
            *sv = fg * *sv + (1.0 - fg) * cv;
            *xv += *sv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lstm_and_gru_match_analytic_formulas() {
        let x = [0.5f32, -0.25];
        let h_prev = [0.1f32, -0.2];
        let c_prev = [0.3f32, 0.4];
        let w_ih = vec![0.2f32; 8 * 2];
        let w_hh = vec![-0.1f32; 8 * 2];
        let b_ih = vec![0.05f32; 8];
        let b_hh = vec![-0.02f32; 8];
        let mut h_out = [0.0f32; 2];
        let mut c_out = [0.0f32; 2];
        let mut scratch = Vec::new();
        lstm_step_f32(
            &x,
            &h_prev,
            &c_prev,
            &w_ih,
            &w_hh,
            Some(&b_ih),
            Some(&b_hh),
            &mut h_out,
            &mut c_out,
            &mut scratch,
        );
        // Each gate pre-activation = (0.5 - 0.25)*0.2 + (0.1 - 0.2)*(-0.1) + 0.05 - 0.02 = 0.09
        let pre = 0.09f32;
        let s = sigmoid(pre);
        let t = tanh_fast(pre);
        let c0 = s * 0.3 + s * t;
        assert!((c_out[0] - c0).abs() < 1e-5);
        assert!((h_out[0] - s * tanh_fast(c0)).abs() < 1e-5);

        let w_ih_g = vec![0.2f32; 6 * 2];
        let w_hh_g = vec![-0.1f32; 6 * 2];
        let mut h_gru = [0.0f32; 2];
        gru_step_f32(
            &x,
            &h_prev,
            &w_ih_g,
            &w_hh_g,
            None,
            None,
            &mut h_gru,
            &mut scratch,
        );
        // gi = 0.05, gh = 0.01
        let r = sigmoid(0.06);
        let z = sigmoid(0.06);
        let n = tanh_fast(0.05 + r * 0.01);
        assert!((h_gru[0] - ((1.0 - z) * n + z * 0.1)).abs() < 1e-5);
    }
}
