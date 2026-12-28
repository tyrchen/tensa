//! Exact CPU FP32 golden reference matching `modeling_nemotron_h.py` (`clade:RFC-160`).
#![forbid(unsafe_code)]

use tensa_nemotron::{BlockType, LayerSlot, NemotronConfig, NemotronSchedule};

/// Deterministic SplitMix64 PRNG for reproducible synthetic weights without external rand seeds.
#[derive(Debug, Clone)]
pub struct DetRng(u64);

impl DetRng {
    /// Creates a deterministic generator from `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[-scale, +scale]`.
    pub fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    /// Generates `n` values in `[-scale, +scale]`.
    pub fn vec_f32(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    if x < -80.0 {
        0.0
    } else {
        x / (1.0 + (-x).exp())
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x < -80.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

#[inline]
fn relu2(x: f32) -> f32 {
    let r = x.max(0.0);
    r * r
}

/// Dense row-major linear `Y[T, N] = X[T, K] @ W[N, K]^T`.
#[must_use]
pub fn linear_f32(x: &[f32], w: &[f32], t: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; t * n];
    for row in 0..t {
        let xr = &x[row * k..(row + 1) * k];
        for col in 0..n {
            let wr = &w[col * k..(col + 1) * k];
            let mut acc = 0.0_f32;
            for i in 0..k {
                acc = xr[i].mul_add(wr[i], acc);
            }
            out[row * n + col] = acc;
        }
    }
    out
}

/// Exact `NemotronHRMSNorm`: FP32 variance & weight scaling across `[T, D]`.
#[must_use]
pub fn rmsnorm_f32(x: &[f32], weight: &[f32], t: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; t * d];
    for row in 0..t {
        let xr = &x[row * d..(row + 1) * d];
        let mean_sq = xr.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
        let rstd = (mean_sq + eps).sqrt().recip();
        for i in 0..d {
            out[row * d + i] = xr[i] * rstd * weight[i];
        }
    }
    out
}

/// Exact `MambaRMSNormGated` (`norm_before_gate = false`):
/// `u = y * silu(z)`, then per-group (`group_size = d_inner / n_groups`) RMSNorm * `weight`.
#[must_use]
pub fn mamba2_grouped_rmsnorm_gated_f32(
    y: &[f32],
    z: &[f32],
    weight: &[f32],
    t: usize,
    d_inner: usize,
    n_groups: usize,
    eps: f32,
) -> Vec<f32> {
    let group_size = d_inner / n_groups;
    let mut out = vec![0.0_f32; t * d_inner];
    for row in 0..t {
        let base = row * d_inner;
        for g in 0..n_groups {
            let g0 = g * group_size;
            let mut sum_sq = 0.0_f32;
            for i in 0..group_size {
                let idx = base + g0 + i;
                let u = y[idx] * silu(z[idx]);
                out[idx] = u;
                sum_sq = u.mul_add(u, sum_sq);
            }
            let rstd = (sum_sq / (group_size as f32) + eps).sqrt().recip();
            for i in 0..group_size {
                let idx = base + g0 + i;
                out[idx] *= rstd * weight[g0 + i];
            }
        }
    }
    out
}

/// CPU reference parameters for one Mamba-2 mixer layer.
#[derive(Debug, Clone)]
pub struct Mamba2RefLayer {
    /// Pre-norm gamma `[D]`.
    pub norm_w: Vec<f32>,
    /// `in_proj` weight `[in_proj_dim, D]`.
    pub in_proj_w: Vec<f32>,
    /// Depthwise `conv1d` weight `[conv_dim, conv_k]`.
    pub conv_w: Vec<f32>,
    /// Optional `conv1d` bias `[conv_dim]`.
    pub conv_b: Option<Vec<f32>>,
    /// Log-parameterized decay `A_log` `[H]`.
    pub a_log: Vec<f32>,
    /// Time-step bias `dt_bias` `[H]`.
    pub dt_bias: Vec<f32>,
    /// Skip connection `D` `[H]`.
    pub d_skip: Vec<f32>,
    /// `MambaRMSNormGated` weight `[d_inner]`.
    pub gated_norm_w: Vec<f32>,
    /// `out_proj` weight `[D, d_inner]`.
    pub out_proj_w: Vec<f32>,
}

/// Mutable per-layer Mamba-2 recurrent state (`conv_state` + FP32 `ssm_state`).
#[derive(Debug, Clone)]
pub struct Mamba2RefState {
    /// Last `conv_k - 1` pre-conv `x_B_C` rows, layout `[conv_k - 1, conv_dim]`.
    pub conv_state: Vec<f32>,
    /// Recurrent SSM state, layout `[H, d_head, ssm_state_size]`.
    pub ssm_state: Vec<f32>,
}

impl Mamba2RefState {
    /// Allocates zero-initialized Mamba-2 state matching `cfg`.
    #[must_use]
    pub fn zeros(cfg: &NemotronConfig) -> Self {
        let keep = cfg.conv_kernel.saturating_sub(1);
        Self {
            conv_state: vec![0.0; keep * cfg.mamba_conv_dim()],
            ssm_state: vec![0.0; cfg.mamba_num_heads * cfg.mamba_head_dim * cfg.ssm_state_size],
        }
    }
}

/// Runs causal depthwise `conv1d + bias + SiLU` over `x_bc[T, conv_dim]`, updating `conv_state`
/// in place to the last `conv_k - 1` pre-conv rows.
fn causal_conv1d_silu_ref(
    x_bc: &[f32],
    conv_w: &[f32],
    conv_b: Option<&[f32]>,
    conv_state: &mut [f32],
    t: usize,
    conv_dim: usize,
    conv_k: usize,
) -> Vec<f32> {
    let keep = conv_k.saturating_sub(1);
    let mut out = vec![0.0_f32; t * conv_dim];
    for step in 0..t {
        for ch in 0..conv_dim {
            let mut acc = conv_b.map_or(0.0, |b| b[ch]);
            for tap in 0..conv_k {
                let src_idx = step as isize + tap as isize - keep as isize;
                let v = if src_idx < 0 {
                    conv_state[(src_idx + keep as isize) as usize * conv_dim + ch]
                } else {
                    x_bc[src_idx as usize * conv_dim + ch]
                };
                acc = v.mul_add(conv_w[ch * conv_k + tap], acc);
            }
            out[step * conv_dim + ch] = silu(acc);
        }
    }
    if keep > 0 {
        let mut next_state = vec![0.0_f32; keep * conv_dim];
        for slot in 0..keep {
            let src_idx = t as isize - keep as isize + slot as isize;
            for ch in 0..conv_dim {
                next_state[slot * conv_dim + ch] = if src_idx < 0 {
                    conv_state[(src_idx + keep as isize) as usize * conv_dim + ch]
                } else {
                    x_bc[src_idx as usize * conv_dim + ch]
                };
            }
        }
        conv_state.copy_from_slice(&next_state);
    }
    out
}

/// Exact step-by-step Mamba-2 reference forward over `T >= 1` tokens (ground-truth recurrence).
///
/// Uses contiguous group mapping `g = h / (H / n_groups)` matching `cuda_kernels_forward` and
/// `selective_state_update` in `modeling_nemotron_h.py`.
#[must_use]
pub fn mamba2_step_ref(
    cfg: &NemotronConfig,
    layer: &Mamba2RefLayer,
    x_in: &[f32],
    t: usize,
    state: &mut Mamba2RefState,
) -> Vec<f32> {
    let d = cfg.hidden_size;
    let d_inner = cfg.mamba_d_inner();
    let conv_dim = cfg.mamba_conv_dim();
    let in_dim = cfg.mamba_in_proj_dim();
    let h_cnt = cfg.mamba_num_heads;
    let d_head = cfg.mamba_head_dim;
    let n_state = cfg.ssm_state_size;
    let n_groups = cfg.n_groups;
    let h_per_g = cfg.mamba_heads_per_group();

    let proj = linear_f32(x_in, &layer.in_proj_w, t, d, in_dim);
    let mut z = vec![0.0_f32; t * d_inner];
    let mut x_bc_in = vec![0.0_f32; t * conv_dim];
    let mut dt_raw = vec![0.0_f32; t * h_cnt];
    for step in 0..t {
        let row = &proj[step * in_dim..(step + 1) * in_dim];
        z[step * d_inner..(step + 1) * d_inner].copy_from_slice(&row[..d_inner]);
        x_bc_in[step * conv_dim..(step + 1) * conv_dim]
            .copy_from_slice(&row[d_inner..d_inner + conv_dim]);
        dt_raw[step * h_cnt..(step + 1) * h_cnt].copy_from_slice(&row[d_inner + conv_dim..in_dim]);
    }

    let x_bc = causal_conv1d_silu_ref(
        &x_bc_in,
        &layer.conv_w,
        layer.conv_b.as_deref(),
        &mut state.conv_state,
        t,
        conv_dim,
        cfg.conv_kernel,
    );

    let a_vals: Vec<f32> = layer.a_log.iter().map(|&al| -al.exp()).collect();
    let mut y_all = vec![0.0_f32; t * d_inner];
    let (dt_lo, dt_hi) = cfg.time_step_limit;
    let b_off = d_inner;
    let c_off = d_inner + n_groups * n_state;

    for step in 0..t {
        let row = &x_bc[step * conv_dim..(step + 1) * conv_dim];
        for h in 0..h_cnt {
            let g = h / h_per_g;
            let dt = softplus(dt_raw[step * h_cnt + h] + layer.dt_bias[h]).clamp(dt_lo, dt_hi);
            let da = (dt * a_vals[h]).exp();
            let b_vec = &row[b_off + g * n_state..b_off + (g + 1) * n_state];
            let c_vec = &row[c_off + g * n_state..c_off + (g + 1) * n_state];
            for p in 0..d_head {
                let x_hp = row[h * d_head + p];
                let s_base = (h * d_head + p) * n_state;
                let mut acc = layer.d_skip[h] * x_hp;
                for n in 0..n_state {
                    let next_s = state.ssm_state[s_base + n] * da + dt * b_vec[n] * x_hp;
                    state.ssm_state[s_base + n] = next_s;
                    acc = next_s.mul_add(c_vec[n], acc);
                }
                y_all[step * d_inner + h * d_head + p] = acc;
            }
        }
    }

    let normed = mamba2_grouped_rmsnorm_gated_f32(
        &y_all,
        &z,
        &layer.gated_norm_w,
        t,
        d_inner,
        n_groups,
        cfg.norm_eps,
    );
    linear_f32(&normed, &layer.out_proj_w, t, d_inner, d)
}

/// Exact 4-step Chunked SSD (`chunk_size = cfg.chunk_size`) Mamba-2 forward reference.
///
/// Handles arbitrary `t >= 1` (including non-multiples of `chunk_size`) and non-zero initial
/// `state` for prefix-cached incremental prefill.
#[must_use]
pub fn mamba2_chunked_ssd_ref(
    cfg: &NemotronConfig,
    layer: &Mamba2RefLayer,
    x_in: &[f32],
    t: usize,
    state: &mut Mamba2RefState,
) -> Vec<f32> {
    let d = cfg.hidden_size;
    let d_inner = cfg.mamba_d_inner();
    let conv_dim = cfg.mamba_conv_dim();
    let in_dim = cfg.mamba_in_proj_dim();
    let h_cnt = cfg.mamba_num_heads;
    let d_head = cfg.mamba_head_dim;
    let n_state = cfg.ssm_state_size;
    let n_groups = cfg.n_groups;
    let h_per_g = cfg.mamba_heads_per_group();
    let q_sz = cfg.chunk_size;

    let proj = linear_f32(x_in, &layer.in_proj_w, t, d, in_dim);
    let mut z = vec![0.0_f32; t * d_inner];
    let mut x_bc_in = vec![0.0_f32; t * conv_dim];
    let mut dt_raw = vec![0.0_f32; t * h_cnt];
    for step in 0..t {
        let row = &proj[step * in_dim..(step + 1) * in_dim];
        z[step * d_inner..(step + 1) * d_inner].copy_from_slice(&row[..d_inner]);
        x_bc_in[step * conv_dim..(step + 1) * conv_dim]
            .copy_from_slice(&row[d_inner..d_inner + conv_dim]);
        dt_raw[step * h_cnt..(step + 1) * h_cnt].copy_from_slice(&row[d_inner + conv_dim..in_dim]);
    }

    let x_bc = causal_conv1d_silu_ref(
        &x_bc_in,
        &layer.conv_w,
        layer.conv_b.as_deref(),
        &mut state.conv_state,
        t,
        conv_dim,
        cfg.conv_kernel,
    );

    let a_vals: Vec<f32> = layer.a_log.iter().map(|&al| -al.exp()).collect();
    let (dt_lo, dt_hi) = cfg.time_step_limit;
    let b_off = d_inner;
    let c_off = d_inner + n_groups * n_state;
    let mut y_all = vec![0.0_f32; t * d_inner];

    let num_chunks = t.div_ceil(q_sz);
    for c_idx in 0..num_chunks {
        let t0 = c_idx * q_sz;
        let len = (t - t0).min(q_sz);

        for h in 0..h_cnt {
            let g = h / h_per_g;
            let mut a_cs = vec![0.0_f32; len];
            let mut dt_c = vec![0.0_f32; len];
            let mut running = 0.0_f32;
            for i in 0..len {
                let dt =
                    softplus(dt_raw[(t0 + i) * h_cnt + h] + layer.dt_bias[h]).clamp(dt_lo, dt_hi);
                dt_c[i] = dt;
                running += a_vals[h] * dt;
                a_cs[i] = running;
            }
            let a_end = a_cs[len - 1];

            // 1. Intra-chunk diagonal block Y_diag = ((C @ B^T) * L) @ (X * dt)
            let mut m_mat = vec![0.0_f32; len * len];
            for i in 0..len {
                let c_row = &x_bc[(t0 + i) * conv_dim + c_off + g * n_state
                    ..(t0 + i) * conv_dim + c_off + (g + 1) * n_state];
                for j in 0..=i {
                    let b_row = &x_bc[(t0 + j) * conv_dim + b_off + g * n_state
                        ..(t0 + j) * conv_dim + b_off + (g + 1) * n_state];
                    let mut cb = 0.0_f32;
                    for n in 0..n_state {
                        cb = c_row[n].mul_add(b_row[n], cb);
                    }
                    let decay = (a_cs[i] - a_cs[j]).exp();
                    m_mat[i * len + j] = cb * decay;
                }
            }

            // 2. Output Y = Y_diag + Y_off(from prev state) + D * x
            for i in 0..len {
                let c_row = &x_bc[(t0 + i) * conv_dim + c_off + g * n_state
                    ..(t0 + i) * conv_dim + c_off + (g + 1) * n_state];
                let out_decay = a_cs[i].exp();
                for p in 0..d_head {
                    let mut y_diag = 0.0_f32;
                    for j in 0..=i {
                        let x_jp = x_bc[(t0 + j) * conv_dim + h * d_head + p] * dt_c[j];
                        y_diag = m_mat[i * len + j].mul_add(x_jp, y_diag);
                    }
                    let s_base = (h * d_head + p) * n_state;
                    let mut c_dot_s = 0.0_f32;
                    for n in 0..n_state {
                        c_dot_s = c_row[n].mul_add(state.ssm_state[s_base + n], c_dot_s);
                    }
                    let x_ip = x_bc[(t0 + i) * conv_dim + h * d_head + p];
                    y_all[(t0 + i) * d_inner + h * d_head + p] =
                        y_diag + out_decay * c_dot_s + layer.d_skip[h] * x_ip;
                }
            }

            // 3. Inter-chunk state update: state <- exp(a_end) * state + sum_j exp(a_end - a_cs[j])
            //    * dt[j] * x[j] * B[j]^T
            let chunk_decay = a_end.exp();
            for p in 0..d_head {
                let s_base = (h * d_head + p) * n_state;
                for n in 0..n_state {
                    state.ssm_state[s_base + n] *= chunk_decay;
                }
                for j in 0..len {
                    let coeff = (a_end - a_cs[j]).exp()
                        * dt_c[j]
                        * x_bc[(t0 + j) * conv_dim + h * d_head + p];
                    let b_row = &x_bc[(t0 + j) * conv_dim + b_off + g * n_state
                        ..(t0 + j) * conv_dim + b_off + (g + 1) * n_state];
                    for n in 0..n_state {
                        state.ssm_state[s_base + n] =
                            coeff.mul_add(b_row[n], state.ssm_state[s_base + n]);
                    }
                }
            }
        }
    }

    let normed = mamba2_grouped_rmsnorm_gated_f32(
        &y_all,
        &z,
        &layer.gated_norm_w,
        t,
        d_inner,
        n_groups,
        cfg.norm_eps,
    );
    linear_f32(&normed, &layer.out_proj_w, t, d_inner, d)
}

/// CPU reference parameters for one `NemotronHMOE` layer.
#[derive(Debug, Clone)]
pub struct MoeRefLayer {
    /// Pre-norm gamma `[D]`.
    pub norm_w: Vec<f32>,
    /// Router weight `[E, D]` FP32.
    pub router_w: Vec<f32>,
    /// Auxiliary-loss-free bias `e_score_correction_bias` `[E]` FP32.
    pub router_bias: Vec<f32>,
    /// Routed expert `up_proj` weights `[E][I_moe * D]`.
    pub experts_up: Vec<Vec<f32>>,
    /// Routed expert `down_proj` weights `[E][D * I_moe]`.
    pub experts_down: Vec<Vec<f32>>,
    /// Optional shared expert `(up_proj [I_shared * D], down_proj [D * I_shared])`.
    pub shared_expert: Option<(Vec<f32>, Vec<f32>)>,
}

/// Hyperparameters for [`moe_sigmoid_bias_router_ref`].
#[derive(Debug, Clone, Copy)]
pub struct RouterRefSpec {
    /// Total routed experts `E`.
    pub num_experts: usize,
    /// Selected experts per token `K`.
    pub top_k: usize,
    /// Router expert group count.
    pub n_group: usize,
    /// Selected expert group count.
    pub topk_group: usize,
    /// Normalize selected sigmoid weights by `(sum + 1e-20)`.
    pub norm_topk_prob: bool,
    /// Output weight multiplier (`2.5` for Cascade-3).
    pub routed_scaling_factor: f32,
}

/// Exact `NemotronHTopkRouter` forward returning `(topk_indices [T * top_k], topk_weights [T *
/// top_k])`.
#[must_use]
pub fn moe_sigmoid_bias_router_ref(
    logits: &[f32],
    bias: &[f32],
    t: usize,
    spec: RouterRefSpec,
) -> (Vec<u32>, Vec<f32>) {
    let RouterRefSpec {
        num_experts,
        top_k,
        n_group,
        topk_group,
        norm_topk_prob,
        routed_scaling_factor,
    } = spec;
    let mut out_idx = vec![0_u32; t * top_k];
    let mut out_w = vec![0.0_f32; t * top_k];
    let g_size = num_experts / n_group;

    for tok in 0..t {
        let row = &logits[tok * num_experts..(tok + 1) * num_experts];
        let scores: Vec<f32> = row.iter().map(|&x| sigmoid(x)).collect();
        let mut choice: Vec<f32> = scores
            .iter()
            .zip(bias.iter())
            .map(|(&s, &b)| s + b)
            .collect();

        if n_group > 1 && topk_group < n_group {
            let mut g_scores: Vec<(usize, f32)> = (0..n_group)
                .map(|g| {
                    let mut vals: Vec<f32> = choice[g * g_size..(g + 1) * g_size].to_vec();
                    vals.sort_by(|a, b| b.total_cmp(a));
                    let s = vals.iter().take(2).sum::<f32>();
                    (g, s)
                })
                .collect();
            g_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut allowed = vec![false; n_group];
            for &(g, _) in g_scores.iter().take(topk_group) {
                allowed[g] = true;
            }
            for (g, &ok) in allowed.iter().enumerate() {
                if !ok {
                    for v in &mut choice[g * g_size..(g + 1) * g_size] {
                        *v = 0.0;
                    }
                }
            }
        }

        let mut ranked: Vec<(usize, f32)> = choice.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut w_sum = 0.0_f32;
        for k in 0..top_k {
            let e = ranked[k].0;
            out_idx[tok * top_k + k] = e as u32;
            out_w[tok * top_k + k] = scores[e];
            w_sum += scores[e];
        }
        let mult = if norm_topk_prob {
            routed_scaling_factor / (w_sum + 1e-20)
        } else {
            routed_scaling_factor
        };
        for k in 0..top_k {
            out_w[tok * top_k + k] *= mult;
        }
    }
    (out_idx, out_w)
}

/// Exact `NemotronHMOE` forward (2-matrix ReLU² routed experts + optional un-gated shared expert).
#[must_use]
pub fn moe_relu2_forward_ref(
    cfg: &NemotronConfig,
    layer: &MoeRefLayer,
    x_in: &[f32],
    t: usize,
) -> Vec<f32> {
    let d = cfg.hidden_size;
    let i_moe = cfg.moe_intermediate_size;
    let top_k = cfg.num_experts_per_tok;

    let logits = linear_f32(x_in, &layer.router_w, t, d, cfg.n_routed_experts);
    let (topk_idx, topk_w) = moe_sigmoid_bias_router_ref(
        &logits,
        &layer.router_bias,
        t,
        RouterRefSpec {
            num_experts: cfg.n_routed_experts,
            top_k,
            n_group: cfg.n_group,
            topk_group: cfg.topk_group,
            norm_topk_prob: cfg.norm_topk_prob,
            routed_scaling_factor: cfg.routed_scaling_factor,
        },
    );

    let mut out = vec![0.0_f32; t * d];
    for tok in 0..t {
        let xt = &x_in[tok * d..(tok + 1) * d];
        for k in 0..top_k {
            let e = topk_idx[tok * top_k + k] as usize;
            let w = topk_w[tok * top_k + k];
            let up = linear_f32(xt, &layer.experts_up[e], 1, d, i_moe);
            let act: Vec<f32> = up.into_iter().map(relu2).collect();
            let down = linear_f32(&act, &layer.experts_down[e], 1, i_moe, d);
            for c in 0..d {
                out[tok * d + c] = w.mul_add(down[c], out[tok * d + c]);
            }
        }
    }

    if let Some((ref sh_up, ref sh_down)) = layer.shared_expert {
        let i_sh = cfg.moe_shared_expert_intermediate_size;
        let up = linear_f32(x_in, sh_up, t, d, i_sh);
        let act: Vec<f32> = up.into_iter().map(relu2).collect();
        let down = linear_f32(&act, sh_down, t, i_sh, d);
        for (o, s) in out.iter_mut().zip(down.iter()) {
            *o += *s;
        }
    }
    out
}

/// CPU reference parameters for one dense `NemotronHMLP` (`'-'`) layer.
#[derive(Debug, Clone)]
pub struct MlpRefLayer {
    /// Pre-norm gamma `[D]`.
    pub norm_w: Vec<f32>,
    /// `up_proj` `[I, D]`.
    pub up_w: Vec<f32>,
    /// `down_proj` `[D, I]`.
    pub down_w: Vec<f32>,
}

/// CPU reference parameters for one NoPE `NemotronHAttention` (`'*'`) layer.
#[derive(Debug, Clone)]
pub struct NopeAttnRefLayer {
    /// Pre-norm gamma `[D]`.
    pub norm_w: Vec<f32>,
    /// `q_proj` `[H_q * head_dim, D]`.
    pub q_w: Vec<f32>,
    /// `k_proj` `[H_kv * head_dim, D]`.
    pub k_w: Vec<f32>,
    /// `v_proj` `[H_kv * head_dim, D]`.
    pub v_w: Vec<f32>,
    /// `o_proj` `[D, H_q * head_dim]`.
    pub o_w: Vec<f32>,
}

/// Per-layer KV cache for NoPE GQA attention (`[kv_len, H_kv * head_dim]`).
#[derive(Debug, Clone, Default)]
pub struct NopeKvRefState {
    /// Cached K vectors.
    pub k: Vec<f32>,
    /// Cached V vectors.
    pub v: Vec<f32>,
    /// Current number of cached tokens.
    pub len: usize,
}

/// Exact NoPE causal GQA attention forward, appending new `(K, V)` into `kv`.
#[must_use]
pub fn nope_gqa_attention_ref(
    cfg: &NemotronConfig,
    layer: &NopeAttnRefLayer,
    x_in: &[f32],
    t: usize,
    kv: &mut NopeKvRefState,
) -> Vec<f32> {
    let d = cfg.hidden_size;
    let h_q = cfg.num_attention_heads;
    let h_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let gqa = h_q / h_kv;
    let scale = (hd as f32).sqrt().recip();

    let q = linear_f32(x_in, &layer.q_w, t, d, h_q * hd);
    let k_new = linear_f32(x_in, &layer.k_w, t, d, h_kv * hd);
    let v_new = linear_f32(x_in, &layer.v_w, t, d, h_kv * hd);

    let start_pos = kv.len;
    kv.k.extend_from_slice(&k_new);
    kv.v.extend_from_slice(&v_new);
    kv.len += t;

    let mut attn_out = vec![0.0_f32; t * h_q * hd];
    for qi in 0..t {
        let max_k = start_pos + qi + 1;
        for h in 0..h_q {
            let kvh = h / gqa;
            let q_vec = &q[(qi * h_q + h) * hd..(qi * h_q + h + 1) * hd];
            let mut scores = vec![0.0_f32; max_k];
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..max_k {
                let k_vec = &kv.k[(ki * h_kv + kvh) * hd..(ki * h_kv + kvh + 1) * hd];
                let mut dot = 0.0_f32;
                for c in 0..hd {
                    dot = q_vec[c].mul_add(k_vec[c], dot);
                }
                let s = dot * scale;
                scores[ki] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let inv_denom = denom.recip();
            let out_slice = &mut attn_out[(qi * h_q + h) * hd..(qi * h_q + h + 1) * hd];
            for (ki, &p_w) in scores.iter().enumerate() {
                let w = p_w * inv_denom;
                let v_vec = &kv.v[(ki * h_kv + kvh) * hd..(ki * h_kv + kvh + 1) * hd];
                for c in 0..hd {
                    out_slice[c] = w.mul_add(v_vec[c], out_slice[c]);
                }
            }
        }
    }
    linear_f32(&attn_out, &layer.o_w, t, h_q * hd, d)
}

/// One typed reference layer matching [`BlockType`].
#[derive(Debug, Clone)]
pub enum NemotronRefLayer {
    /// Mamba-2 block.
    Mamba(Mamba2RefLayer),
    /// MoE block.
    Moe(MoeRefLayer),
    /// NoPE GQA Attention block.
    Attention(NopeAttnRefLayer),
    /// Dense ReLU² MLP block.
    Mlp(MlpRefLayer),
}

/// Complete CPU FP32 reference state across all Mamba and Attention slots.
#[derive(Debug, Clone)]
pub struct NemotronRefCache {
    /// Mamba-2 states indexed by `MambaSlotIdx`.
    pub mamba: Vec<Mamba2RefState>,
    /// NoPE KV states indexed by `AttnSlotIdx`.
    pub attn: Vec<NopeKvRefState>,
}

impl NemotronRefCache {
    /// Allocates empty cache matching `cfg`.
    #[must_use]
    pub fn new(cfg: &NemotronConfig) -> Self {
        let sched = cfg.schedule();
        Self {
            mamba: (0..sched.num_mamba)
                .map(|_| Mamba2RefState::zeros(cfg))
                .collect(),
            attn: (0..sched.num_attention)
                .map(|_| NopeKvRefState::default())
                .collect(),
        }
    }
}

/// Complete CPU FP32 reference `NemotronHForCausalLM` model.
#[derive(Debug, Clone)]
pub struct NemotronRefModel {
    /// Validated model configuration.
    pub cfg: NemotronConfig,
    /// Precomputed schedule.
    pub schedule: NemotronSchedule,
    /// Token embedding table `[vocab_size, D]`.
    pub embeddings: Vec<f32>,
    /// Ordered layer parameters.
    pub layers: Vec<NemotronRefLayer>,
    /// Final RMSNorm weight `[D]`.
    pub norm_f: Vec<f32>,
    /// Unembedding matrix `[vocab_size, D]`.
    pub lm_head: Vec<f32>,
}

impl NemotronRefModel {
    /// Builds a deterministic synthetic model matching `cfg` for numerical parity tests.
    #[must_use]
    pub fn synthetic(cfg: NemotronConfig, seed: u64) -> Self {
        let mut rng = DetRng::new(seed);
        let schedule = cfg.schedule();
        let d = cfg.hidden_size;
        let embeddings = rng.vec_f32(cfg.vocab_size * d, 0.15);
        let norm_f = (0..d).map(|_| 1.0 + rng.next_f32(0.05)).collect();
        let lm_head = rng.vec_f32(cfg.vocab_size * d, 0.08);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for &bt in &cfg.block_types {
            let norm_w: Vec<f32> = (0..d).map(|_| 1.0 + rng.next_f32(0.05)).collect();
            let layer = match bt {
                BlockType::Mamba => {
                    let d_inner = cfg.mamba_d_inner();
                    let conv_dim = cfg.mamba_conv_dim();
                    let in_dim = cfg.mamba_in_proj_dim();
                    let h_cnt = cfg.mamba_num_heads;
                    NemotronRefLayer::Mamba(Mamba2RefLayer {
                        norm_w,
                        in_proj_w: rng.vec_f32(in_dim * d, 0.08),
                        conv_w: rng.vec_f32(conv_dim * cfg.conv_kernel, 0.15),
                        conv_b: cfg.use_conv_bias.then(|| rng.vec_f32(conv_dim, 0.05)),
                        a_log: (0..h_cnt).map(|i| ((i + 1) as f32 * 0.25).ln()).collect(),
                        dt_bias: rng.vec_f32(h_cnt, 0.2),
                        d_skip: (0..h_cnt).map(|_| 0.8 + rng.next_f32(0.2)).collect(),
                        gated_norm_w: (0..d_inner).map(|_| 1.0 + rng.next_f32(0.05)).collect(),
                        out_proj_w: rng.vec_f32(d * d_inner, 0.08),
                    })
                }
                BlockType::Moe => {
                    let e_cnt = cfg.n_routed_experts;
                    let i_moe = cfg.moe_intermediate_size;
                    let experts_up = (0..e_cnt).map(|_| rng.vec_f32(i_moe * d, 0.08)).collect();
                    let experts_down = (0..e_cnt).map(|_| rng.vec_f32(d * i_moe, 0.08)).collect();
                    let shared_expert = (cfg.n_shared_experts == 1).then(|| {
                        let i_sh = cfg.moe_shared_expert_intermediate_size;
                        (rng.vec_f32(i_sh * d, 0.08), rng.vec_f32(d * i_sh, 0.08))
                    });
                    NemotronRefLayer::Moe(MoeRefLayer {
                        norm_w,
                        router_w: rng.vec_f32(e_cnt * d, 0.12),
                        router_bias: rng.vec_f32(e_cnt, 0.05),
                        experts_up,
                        experts_down,
                        shared_expert,
                    })
                }
                BlockType::Attention => {
                    let q_dim = cfg.num_attention_heads * cfg.head_dim;
                    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                    NemotronRefLayer::Attention(NopeAttnRefLayer {
                        norm_w,
                        q_w: rng.vec_f32(q_dim * d, 0.08),
                        k_w: rng.vec_f32(kv_dim * d, 0.08),
                        v_w: rng.vec_f32(kv_dim * d, 0.08),
                        o_w: rng.vec_f32(d * q_dim, 0.08),
                    })
                }
                BlockType::Mlp => NemotronRefLayer::Mlp(MlpRefLayer {
                    norm_w,
                    up_w: rng.vec_f32(cfg.intermediate_size * d, 0.08),
                    down_w: rng.vec_f32(d * cfg.intermediate_size, 0.08),
                }),
                _ => unreachable!("unhandled BlockType variant in synthetic reference"),
            };
            layers.push(layer);
        }

        Self {
            cfg,
            schedule,
            embeddings,
            layers,
            norm_f,
            lm_head,
        }
    }

    /// Runs full forward pass for `tokens`, returning logits `[tokens.len(), vocab_size]`.
    ///
    /// When `use_chunked_ssd` is `true`, Mamba-2 layers execute the 4-step Chunked SSD algorithm;
    /// otherwise they execute exact token-by-token recurrence.
    #[must_use]
    pub fn forward(
        &self,
        tokens: &[u32],
        cache: &mut NemotronRefCache,
        use_chunked_ssd: bool,
    ) -> Vec<f32> {
        let t = tokens.len();
        let d = self.cfg.hidden_size;
        let mut h = vec![0.0_f32; t * d];
        for (i, &tok) in tokens.iter().enumerate() {
            let id = tok as usize;
            h[i * d..(i + 1) * d].copy_from_slice(&self.embeddings[id * d..(id + 1) * d]);
        }

        for (slot, layer) in self.schedule.slots.iter().zip(self.layers.iter()) {
            let delta = match (slot, layer) {
                (LayerSlot::Mamba { slot: ms, .. }, NemotronRefLayer::Mamba(ml)) => {
                    let x = rmsnorm_f32(&h, &ml.norm_w, t, d, self.cfg.norm_eps);
                    if use_chunked_ssd && t > 1 {
                        mamba2_chunked_ssd_ref(&self.cfg, ml, &x, t, &mut cache.mamba[ms.0])
                    } else {
                        mamba2_step_ref(&self.cfg, ml, &x, t, &mut cache.mamba[ms.0])
                    }
                }
                (LayerSlot::Moe { .. }, NemotronRefLayer::Moe(moel)) => {
                    let x = rmsnorm_f32(&h, &moel.norm_w, t, d, self.cfg.norm_eps);
                    moe_relu2_forward_ref(&self.cfg, moel, &x, t)
                }
                (LayerSlot::Attention { slot: aslot, .. }, NemotronRefLayer::Attention(al)) => {
                    let x = rmsnorm_f32(&h, &al.norm_w, t, d, self.cfg.norm_eps);
                    nope_gqa_attention_ref(&self.cfg, al, &x, t, &mut cache.attn[aslot.0])
                }
                (LayerSlot::Mlp { .. }, NemotronRefLayer::Mlp(mlpl)) => {
                    let x = rmsnorm_f32(&h, &mlpl.norm_w, t, d, self.cfg.norm_eps);
                    let up = linear_f32(&x, &mlpl.up_w, t, d, self.cfg.intermediate_size);
                    let act: Vec<f32> = up.into_iter().map(relu2).collect();
                    linear_f32(&act, &mlpl.down_w, t, self.cfg.intermediate_size, d)
                }
                _ => unreachable!("schedule and layers are constructed in lockstep"),
            };
            for (dst, &dv) in h.iter_mut().zip(delta.iter()) {
                *dst += dv;
            }
        }

        let normed = rmsnorm_f32(&h, &self.norm_f, t, d, self.cfg.norm_eps);
        linear_f32(&normed, &self.lm_head, t, d, self.cfg.vocab_size)
    }
}
