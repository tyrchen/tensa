//! Single-step recurrent microkernels (`LSTM` and `GRU`) matching PyTorch / ONNX gate conventions
//! (`clade:DES-605`).
//!
//! Designed for streaming edge audio models such as Silero VAD (LSTM), GTCRN (GRU), and
//! DeepFilterNet3 (GRU).

use crate::{
    math::{sigmoid, tanh_fast},
    simd::linear_vec,
};

/// Single-step LSTM cell matching PyTorch `nn.LSTMCell` gate order `[i, f, g, o]`.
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

    for k in 0..h_dim {
        let i_gate = sigmoid(gi[k] + gh[k]);
        let f_gate = sigmoid(gi[h_dim + k] + gh[h_dim + k]);
        let g_gate = tanh_fast(gi[2 * h_dim + k] + gh[2 * h_dim + k]);
        let o_gate = sigmoid(gi[3 * h_dim + k] + gh[3 * h_dim + k]);
        let c = f_gate * c_prev[k] + i_gate * g_gate;
        c_out[k] = c;
        h_out[k] = o_gate * tanh_fast(c);
    }
}

/// Single-step GRU cell matching PyTorch `nn.GRUCell` (`linear_before_reset = 1`) gate order
/// `[r, z, n]`:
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

    for k in 0..h_dim {
        let r = sigmoid(gi[k] + gh[k]);
        let z = sigmoid(gi[h_dim + k] + gh[h_dim + k]);
        let n = tanh_fast(gi[2 * h_dim + k] + r * gh[2 * h_dim + k]);
        h_out[k] = (1.0 - z) * n + z * h_prev[k];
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
