//! Variable-step Adams-Bashforth 3rd-order (AB3) flow-matching ODE solver (15 steps / 16 NFE)
//! with 2-point Gauss-Legendre Lagrange quadrature and streaming 240-locked + 16-redo continuation
//! (`clade:RES-186` §4.3).

use crate::dit::error::{DitError, DitResult};

/// Default Flash AB3 integration steps (`15` intervals = `16` model evaluations).
pub const DEFAULT_AB3_STEPS: usize = 15;

/// Computes the shifted flow-matching time grid `t[0..=steps]` descending from `1.0` to `0.0`:
/// `t_k = shift * u_k / (1 + (shift - 1) * u_k)`.
///
/// # Errors
/// Returns [`DitError::Shape`] if `steps == 0` or `shift <= 0.0`.
pub fn shifted_time_grid(steps: usize, shift: f32) -> DitResult<Vec<f32>> {
    if steps == 0 || !shift.is_finite() || shift <= 0.0 {
        return Err(DitError::Shape(format!(
            "invalid ODE schedule: steps={steps}, shift={shift}"
        )));
    }
    let mut grid = Vec::with_capacity(steps + 1);
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    for k in 0..=steps {
        let u = 1.0f64 - (k as f64) / (steps as f64);
        let s = f64::from(shift);
        let t = (s * u) / (1.0 + (s - 1.0) * u);
        grid.push(t as f32);
    }
    Ok(grid)
}

/// Computes normalized Lagrange polynomial integration weights over `[t_next, t_curr]` using exact
/// 2-point Gauss-Legendre quadrature (exact for polynomials up to degree 3, hence exact for AB3).
fn ab_lagrange_weights(nodes: &[f64], t_curr: f64, t_next: f64) -> Vec<f64> {
    let mid = f64::midpoint(t_curr, t_next);
    let half_h = 0.5 * (t_curr - t_next);
    let gl_offset = half_h / 3.0f64.sqrt();
    let q0 = mid - gl_offset;
    let q1 = mid + gl_offset;

    let k = nodes.len();
    let mut weights = vec![0.0f64; k];
    for j in 0..k {
        let mut l0 = 1.0f64;
        let mut l1 = 1.0f64;
        let tj = nodes.get(j).copied().unwrap_or(0.0);
        for m in 0..k {
            if m == j {
                continue;
            }
            let tm = nodes.get(m).copied().unwrap_or(0.0);
            let denom = tj - tm;
            if denom.abs() > 1e-12 {
                l0 *= (q0 - tm) / denom;
                l1 *= (q1 - tm) / denom;
            }
        }
        if let Some(slot) = weights.get_mut(j) {
            *slot = f64::midpoint(l0, l1);
        }
    }
    weights
}

/// Optional streaming continuation context (`240` locked frames + `16` linear redo frames).
#[derive(Debug, Clone, Copy)]
pub struct OverlapContinuation<'a> {
    /// Previously generated reference overlap latents `[overlap_frames * latent_channels]`.
    pub reference: &'a [f32],
    /// Number of overlap frames (`<= total_frames`, normally `256`).
    pub overlap_frames: usize,
    /// Number of transition frames linearly blended after ODE (`normally 16`).
    pub redo_frames: usize,
    /// Latent channels per frame (`128`).
    pub latent_channels: usize,
}

impl OverlapContinuation<'_> {
    /// Locked prefix frame count (`overlap_frames - redo_frames`, normally `240`).
    #[must_use]
    pub const fn locked_frames(&self) -> usize {
        self.overlap_frames.saturating_sub(self.redo_frames)
    }

    /// Clamps the locked prefix of `state` to the exact forward-noised trajectory
    /// `(1 - t) * reference + t * noise` before every NFE (`clade:RES-186` §4.3).
    pub fn clamp_locked_prefix(&self, state: &mut [f32], noise: &[f32], t: f32) {
        let locked_elems = self.locked_frames() * self.latent_channels;
        let one_minus_t = 1.0 - t;
        if let (Some(dst), Some(ref_s), Some(n_s)) = (
            state.get_mut(..locked_elems),
            self.reference.get(..locked_elems),
            noise.get(..locked_elems),
        ) {
            for ((x, &r), &eps) in dst.iter_mut().zip(ref_s.iter()).zip(n_s.iter()) {
                *x = one_minus_t * r + t * eps;
            }
        }
    }

    /// Post-ODE stitching: restores `[0..locked)` exactly from `reference` and linearly blends
    /// `[locked..overlap)` across `redo` frames.
    pub fn stitch_after_ode(&self, result: &mut [f32]) {
        let locked = self.locked_frames();
        let ch = self.latent_channels;
        let locked_elems = locked * ch;
        if let (Some(dst), Some(src)) = (
            result.get_mut(..locked_elems),
            self.reference.get(..locked_elems),
        ) {
            dst.copy_from_slice(src);
        }
        let redo = self.redo_frames;
        if redo == 0 {
            return;
        }
        for r in 0..redo {
            #[allow(clippy::cast_precision_loss)]
            let alpha = if redo <= 1 {
                1.0f32
            } else {
                (r as f32) / ((redo - 1) as f32)
            };
            let start = (locked + r) * ch;
            let end = start + ch;
            if let (Some(dst), Some(src)) =
                (result.get_mut(start..end), self.reference.get(start..end))
            {
                for (val, &ref_v) in dst.iter_mut().zip(src.iter()) {
                    *val = (1.0 - alpha) * ref_v + alpha * *val;
                }
            }
        }
    }
}

/// Integrates the flow-matching ODE `dx/dt = v(x, t)` from `t_0 = 1.0` down to `t_steps = 0.0`
/// using the exact upstream variable-step AB3 recipe (`steps` intervals, `steps + 1` NFE):
///
/// - Interval 0: Explicit midpoint (2 NFE)
/// - Interval 1: AB2 (1 NFE)
/// - Intervals 2..steps: AB3 with 2-point Gauss-Legendre weights (1 NFE each)
///
/// # Errors
/// Returns [`DitError`] if `velocity_fn` fails or returns a wrong length / NaN.
pub fn integrate_ab3<F>(
    initial_noise: &[f32],
    steps: usize,
    shift: f32,
    continuation: Option<OverlapContinuation<'_>>,
    velocity_fn: F,
) -> DitResult<Vec<f32>>
where
    F: FnMut(&[f32], f32) -> DitResult<Vec<f32>>,
{
    integrate_ab3_with_progress(
        initial_noise,
        steps,
        shift,
        continuation,
        velocity_fn,
        |_, _| Ok(()),
    )
}

/// Integrates the flow-matching ODE like [`integrate_ab3`] while invoking `on_step(completed_step,
/// total_steps)` after every integration interval (`1..=steps`). Returning an error from `on_step`
/// aborts integration cleanly (e.g. cooperative cancellation).
///
/// # Errors
/// Returns [`DitError`] if `velocity_fn` or `on_step` fails or returns non-finite output.
pub fn integrate_ab3_with_progress<F, P>(
    initial_noise: &[f32],
    steps: usize,
    shift: f32,
    continuation: Option<OverlapContinuation<'_>>,
    mut velocity_fn: F,
    mut on_step: P,
) -> DitResult<Vec<f32>>
where
    F: FnMut(&[f32], f32) -> DitResult<Vec<f32>>,
    P: FnMut(usize, usize) -> DitResult<()>,
{
    let grid = shifted_time_grid(steps, shift)?;
    let n = initial_noise.len();
    let mut x = initial_noise.to_vec();

    // History of newest up to 3 `(t_i, v_i)` pairs (index 0 is newest).
    let mut hist_t: Vec<f64> = Vec::with_capacity(3);
    let mut hist_v: Vec<Vec<f32>> = Vec::with_capacity(3);

    for step in 0..steps {
        let t_curr = grid.get(step).copied().unwrap_or(0.0);
        let t_next = grid.get(step + 1).copied().unwrap_or(0.0);
        let h = f64::from(t_curr) - f64::from(t_next);

        if let Some(cont) = continuation {
            cont.clamp_locked_prefix(&mut x, initial_noise, t_curr);
        }

        let v_curr = velocity_fn(&x, t_curr)?;
        if v_curr.len() != n {
            return Err(DitError::Shape(format!(
                "velocity len {} != state len {n}",
                v_curr.len()
            )));
        }
        if v_curr.iter().any(|v| !v.is_finite()) {
            return Err(DitError::NumericalInstability(format!(
                "non-finite velocity at step {step} (t={t_curr})"
            )));
        }

        if step == 0 {
            // Interval 0: explicit midpoint (2 NFE)
            hist_t.insert(0, f64::from(t_curr));
            hist_v.insert(0, v_curr.clone());

            #[allow(clippy::cast_possible_truncation)]
            let half_h_f32 = (0.5 * h) as f32;
            let t_mid = t_curr - half_h_f32;
            let mut x_mid: Vec<f32> = x
                .iter()
                .zip(v_curr.iter())
                .map(|(&xi, &vi)| xi - half_h_f32 * vi)
                .collect();
            if let Some(cont) = continuation {
                cont.clamp_locked_prefix(&mut x_mid, initial_noise, t_mid);
            }
            let v_mid = velocity_fn(&x_mid, t_mid)?;
            if v_mid.len() != n {
                return Err(DitError::Shape("midpoint velocity len mismatch".to_owned()));
            }
            if v_mid.iter().any(|v| !v.is_finite()) {
                return Err(DitError::NumericalInstability(
                    "non-finite midpoint velocity in AB3 step 0".to_owned(),
                ));
            }
            #[allow(clippy::cast_possible_truncation)]
            let h_f32 = h as f32;
            for (xi, &vm) in x.iter_mut().zip(v_mid.iter()) {
                *xi -= h_f32 * vm;
            }
        } else {
            hist_t.insert(0, f64::from(t_curr));
            hist_v.insert(0, v_curr);
            if hist_t.len() > 3 {
                hist_t.truncate(3);
                hist_v.truncate(3);
            }

            let weights = ab_lagrange_weights(&hist_t, f64::from(t_curr), f64::from(t_next));
            for (i, xi) in x.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for (w, v_hist) in weights.iter().zip(hist_v.iter()) {
                    acc += w * f64::from(v_hist.get(i).copied().unwrap_or(0.0));
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    *xi -= (h * acc) as f32;
                }
            }
        }
        on_step(step + 1, steps)?;
    }

    if let Some(cont) = continuation {
        cont.stitch_after_ode(&mut x);
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_integrate_cubic_ode_with_third_order_ab3_accuracy() {
        // 1) Quadratic ODE: dx/dt = 2 t, x(1) = 1.0 -> exact x(0) = 0.0.
        // Midpoint + AB2 + AB3 are all exact for linear velocity v(t) = 2 t.
        let mut nfe = 0usize;
        let quad = integrate_ab3(&[1.0f32, 2.0f32], DEFAULT_AB3_STEPS, 1.0, None, |_x, t| {
            nfe += 1;
            Ok(vec![2.0 * t, 2.0 * t])
        });
        assert!(quad.is_ok());
        assert_eq!(nfe, DEFAULT_AB3_STEPS + 1);
        if let Ok(out) = quad {
            assert!(out.first().is_some_and(|&v| v.abs() < 1e-5), "got {out:?}");
            assert!(
                out.get(1).is_some_and(|&v| (v - 1.0).abs() < 1e-5),
                "got {out:?}"
            );
        }

        // 2) Cubic ODE: dx/dt = 3 t^2, x(1) = 1.0 -> exact x(0) = 0.0.
        // Interval 0 (midpoint) + interval 1 (AB2) contribute O(h^3) = (11/4) h^3 (~8.15e-4 at 15
        // steps), while intervals 2..steps (AB3) are exact for quadratic velocity; doubling steps
        // shrinks error by 8x (3rd-order global convergence).
        let err_15 = integrate_ab3(&[1.0f32], DEFAULT_AB3_STEPS, 1.0, None, |_x, t| {
            Ok(vec![3.0 * t * t])
        })
        .ok()
        .and_then(|v| v.first().copied())
        .map(f32::abs);
        let err_30 = integrate_ab3(&[1.0f32], DEFAULT_AB3_STEPS * 2, 1.0, None, |_x, t| {
            Ok(vec![3.0 * t * t])
        })
        .ok()
        .and_then(|v| v.first().copied())
        .map(f32::abs);
        assert!(err_15.is_some_and(|e| e < 1e-3), "err_15={err_15:?}");
        assert!(
            matches!((err_15, err_30), (Some(e15), Some(e30)) if e30 * 7.5 < e15),
            "expected ~8x O(h^3) reduction: err_15={err_15:?}, err_30={err_30:?}"
        );
    }

    #[test]
    fn test_should_preserve_locked_prefix_and_linearly_blend_redo_frames() {
        // 6 frames x 2 channels = 12 elems; overlap = 4, redo = 2 => locked = 2 frames (4 elems)
        let reference = vec![10.0f32; 8];
        let noise = vec![0.0f32; 12];
        let cont = OverlapContinuation {
            reference: &reference,
            overlap_frames: 4,
            redo_frames: 2,
            latent_channels: 2,
        };
        let out = integrate_ab3(&noise, 4, 1.0, Some(cont), |_x, _t| Ok(vec![0.0f32; 12]));
        assert!(out.is_ok());
        if let Ok(out) = out {
            // Locked frames [0..2) restored to 10.0; redo frame 2 has alpha=0 -> 10.0; redo frame 3
            // has alpha=1 -> 0.0
            assert_eq!(out.get(0..4), Some([10.0, 10.0, 10.0, 10.0].as_slice()));
            assert_eq!(out.get(4..6), Some([10.0, 10.0].as_slice()));
            assert_eq!(out.get(6..8), Some([0.0, 0.0].as_slice()));
        }
    }
}
