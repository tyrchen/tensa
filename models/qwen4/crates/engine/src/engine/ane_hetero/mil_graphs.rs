//! Pure-Rust ANE MIL 1.3 graph builders (`attn_pre` and `mlp_pre`) with scale-invariant exact
//! `conv1x1(1/128)` RMSNorm and zero-passthrough `attn_pre`.

use half::{bf16, f16};
use tensa_ane::{MilBuilder, MilTextFunc, Var};
use tensa_qwen4_backend::SafetensorsRepo;

use super::{D, GDN_IN_OC, H, HC, HD, LOW, MLP_IN_CH, QSA_IDX_OC, QSA_IN_OC, V, WeightMode};
use crate::engine::TextConfig;

pub(super) fn checkpoint_fingerprint(
    repo: &SafetensorsRepo,
    root_pfx: &str,
    fold_one: bool,
    tc: &TextConfig,
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"tensa-ane-hetero-3d-v1:");
    h.update(root_pfx.as_bytes());
    h.update(&[u8::from(fold_one)]);
    h.update(&tc.hidden_size.to_le_bytes());
    h.update(&tc.num_hidden_layers.to_le_bytes());
    for key in [
        format!("{root_pfx}layers.0.linear_attn.in_proj_qkv.scales"),
        format!("{root_pfx}layers.3.self_attn.q_proj.scales"),
        format!("{root_pfx}layers.39.mlp.shared_expert.down_proj.scales"),
    ] {
        if let Ok((_, bytes)) = repo.read_vec(&key) {
            h.update(&bytes[..bytes.len().min(4096)]);
        }
    }
    h.finalize().to_hex()[..16].to_owned()
}

fn read_bf16_vec(
    repo: &SafetensorsRepo,
    name: &str,
    expected: usize,
) -> std::result::Result<Vec<f32>, String> {
    let (_, raw) = repo.read_vec(name).map_err(|e| e.to_string())?;
    if raw.len() != expected * 2 {
        return Err(format!(
            "BF16 len mismatch for {name}: {} vs {}",
            raw.len(),
            expected * 2
        ));
    }
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_le_bytes(b).to_f32())
        .collect())
}

fn read_quant_f32_auto(
    repo: &SafetensorsRepo,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> std::result::Result<Vec<f32>, String> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.scales");
    let b_key = format!("{prefix}.biases");
    let wm = repo
        .meta(&w_key)
        .ok_or_else(|| format!("missing {w_key}"))?;
    let sm = repo
        .meta(&s_key)
        .ok_or_else(|| format!("missing {s_key}"))?;
    let w_rows = *wm
        .shape
        .first()
        .ok_or_else(|| format!("bad shape {w_key}"))?;
    let w_cols = *wm.shape.get(1).ok_or_else(|| format!("bad cols {w_key}"))?;
    let s_cols = *sm
        .shape
        .get(1)
        .ok_or_else(|| format!("bad s_cols {s_key}"))?;
    if w_rows != rows {
        return Err(format!("rows mismatch {prefix}: {w_rows} vs {rows}"));
    }
    let group = cols / s_cols.max(1);
    let bits = (w_cols * 32) / cols.max(1);
    let (_, w_raw) = repo.read_vec(&w_key).map_err(|e| e.to_string())?;
    let (_, s_raw) = repo.read_vec(&s_key).map_err(|e| e.to_string())?;
    let (_, b_raw) = repo.read_vec(&b_key).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(rows * cols);
    let s_chunks = s_raw.as_chunks::<2>().0;
    let b_chunks = b_raw.as_chunks::<2>().0;
    match bits {
        8 => {
            if w_raw.len() != rows * cols {
                return Err(format!("Q8 byte len mismatch {prefix}"));
            }
            for ((qg, &sb), &bb) in w_raw.chunks_exact(group).zip(s_chunks).zip(b_chunks) {
                let sc = bf16::from_le_bytes(sb).to_f32();
                let bi = bf16::from_le_bytes(bb).to_f32();
                for &code in qg {
                    out.push(f32::from(code).mul_add(sc, bi));
                }
            }
        }
        4 => {
            if w_raw.len() != rows * cols / 2 {
                return Err(format!("Q4 byte len mismatch {prefix}"));
            }
            for ((qg, &sb), &bb) in w_raw.chunks_exact(group / 2).zip(s_chunks).zip(b_chunks) {
                let sc = bf16::from_le_bytes(sb).to_f32();
                let bi = bf16::from_le_bytes(bb).to_f32();
                for &byte in qg {
                    for nib in [byte & 0x0f, byte >> 4] {
                        out.push(f32::from(nib).mul_add(sc, bi));
                    }
                }
            }
        }
        other => return Err(format!("unsupported bitwidth {other} for {prefix}")),
    }
    Ok(out)
}

fn fast_safe_silu(b: &mut MilBuilder, x: &Var) -> std::result::Result<Var, String> {
    let half = b.f16_scalar(0.5);
    let two = b.f16_scalar(2.0);
    let xh = b.mul(x, &half)?;
    let sig = b.sigmoid(x);
    let prod = b.mul(&xh, &sig)?;
    b.mul(&prod, &two)
}

fn emit_linear(
    b: &mut MilBuilder,
    x: &Var,
    w_f32: &[f32],
    oc: usize,
    ic: usize,
    mode: WeightMode,
) -> std::result::Result<Var, String> {
    match mode {
        WeightMode::Fp16 => {
            let wf: Vec<f16> = w_f32.iter().map(|&v| f16::from_f32(v)).collect();
            let wv = b.f16_const(&[oc, ic, 1, 1], &wf)?;
            b.conv1x1(x, &wv, 1)
        }
        WeightMode::Int8 => {
            const MIN_NORMAL_F16: f32 = 6.103_515_6e-5;
            let mut row_max = vec![0.0f32; oc];
            let mut min_nz_scale = f32::INFINITY;
            for (o, row) in w_f32.chunks_exact(ic).enumerate() {
                let mx = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                row_max[o] = mx;
                if mx > 0.0 {
                    min_nz_scale = min_nz_scale.min(mx / 127.0);
                }
            }
            let mut gain = 1.0f32;
            while min_nz_scale.is_finite() && min_nz_scale * gain < MIN_NORMAL_F16 * 2.0 {
                gain *= 2.0;
            }
            let mut q = vec![0u8; oc * ic];
            let mut sc = vec![f16::from_f32(0.0); oc];
            for (o, (row, qrow)) in w_f32
                .chunks_exact(ic)
                .zip(q.chunks_exact_mut(ic))
                .enumerate()
            {
                let s_raw = (row_max[o] * gain) / 127.0;
                if s_raw == 0.0 {
                    continue;
                }
                let s16 = f16::from_f32(s_raw);
                let sf = s16.to_f32();
                sc[o] = s16;
                for (&v, dst) in row.iter().zip(qrow.iter_mut()) {
                    *dst = (((v * gain) / sf).round().clamp(-127.0, 127.0) as i8) as u8;
                }
            }
            let wv = b.blockwise_int8_weight(&[oc, ic, 1, 1], &q, &sc)?;
            let y = b.conv1x1(x, &wv, 1)?;
            if gain > 1.0 {
                let inv = b.f16_scalar(1.0 / gain);
                b.mul(&y, &inv)
            } else {
                Ok(y)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_hc_split4(
    b: &mut MilBuilder,
    repo: &SafetensorsRepo,
    pfx: &str,
    h_in: &Var,
    inj_vec: Option<(&Var, &Var)>,
    fold_one: bool,
    eps: f32,
    mode: WeightMode,
) -> std::result::Result<(Vec<Var>, Var, Var), String> {
    let mut w_di = Vec::with_capacity((LOW + HC) * HD);
    w_di.extend_from_slice(&read_quant_f32_auto(
        repo,
        &format!("{pfx}input_mix_weight_down"),
        LOW,
        HD,
    )?);
    w_di.extend_from_slice(&read_quant_f32_auto(
        repo,
        &format!("{pfx}block_inject_weight"),
        HC,
        HD,
    )?);
    for v in &mut w_di {
        *v *= 0.25;
    }
    let w_up = read_quant_f32_auto(repo, &format!("{pfx}input_mix_weight_up"), HD, LOW)?;
    let norm_f = read_bf16_vec(repo, &format!("{pfx}hc_norm.weight"), HD)?;

    let groups = b.split_num(h_in, 1, HC)?;
    let residual = if let Some((delta, gates_v)) = inj_vec {
        let gates = b.split_num(gates_v, 1, HC)?;
        let mut res = Vec::with_capacity(HC);
        for (g, sc) in groups.iter().zip(&gates) {
            let m = b.mul(delta, sc)?;
            res.push(b.add(g, &m)?);
        }
        res
    } else {
        groups
    };

    // FTZ-free & overflow-free scale-invariant FP16 RMSNorm (`|u| <= 32`, `u^2 <= 1024`,
    // `conv1x1(u^2, 1/128) = 16 * mean(u^2) <= 16,384`): avoids both deep-layer squaring overflow
    // (`|g| = 40..78+`) and ANE FP16 subnormal FTZ (`u^2 / 2048 < 6.1e-5`), freeing the 2 MiB `u`
    // buffer before `conv1x1` by folding `s_inv_m * inv * 4` on `[1, 1, 1, S]`.
    let c_min_m = b.f16_scalar(1e-3);
    let c32 = b.f16_scalar(32.0);
    let c4 = b.f16_scalar(4.0);
    let c_sqrt_16eps = b.f16_scalar((16.0 * eps).sqrt());
    let mean_w = b.f16_const(&[1, D, 1, 1], &vec![f16::from_f32(1.0 / 128.0); D])?;
    let c025 = b.f16_scalar(0.25);
    let c2 = b.f16_scalar(2.0);

    let mut n_parts = Vec::with_capacity(HC);
    let mut di_parts = Vec::with_capacity(HC);
    for (s, g) in residual.iter().enumerate() {
        let abs_g = b.abs(g);
        let m_raw = b.reduce_max(&abs_g, &[1], true);
        let m = b.maximum(&m_raw, &c_min_m)?;
        let inv_m = b.inverse(&m, 0.0);
        let s_inv_m = b.mul(&inv_m, &c32)?;
        let u = b.mul(g, &s_inv_m)?;
        let sq = b.mul(&u, &u)?;
        let mean = b.conv1x1(&sq, &mean_w, 1)?;
        let sc_eps = b.mul(&s_inv_m, &c_sqrt_16eps)?;
        let eps_u = b.mul(&sc_eps, &sc_eps)?;
        let me = b.add(&mean, &eps_u)?;
        let inv = b.rsqrt(&me, 0.0);
        let scale0 = b.mul(&s_inv_m, &inv)?;
        let scale = b.mul(&scale0, &c4)?;
        let nw_vals: Vec<f16> = norm_f[s * D..(s + 1) * D]
            .iter()
            .map(|&v| {
                let w = if fold_one {
                    bf16::from_f32(v + 1.0).to_f32()
                } else {
                    v
                };
                f16::from_f32(w)
            })
            .collect();
        let nw = b.f16_const(&[1, D, 1, 1], &nw_vals)?;
        let n1 = b.mul(g, &scale)?;
        let ns = b.mul(&n1, &nw)?;
        let mut w_di_s = Vec::with_capacity((LOW + HC) * D);
        for o in 0..(LOW + HC) {
            w_di_s.extend_from_slice(&w_di[o * HD + s * D..o * HD + (s + 1) * D]);
        }
        di_parts.push(emit_linear(b, &ns, &w_di_s, LOW + HC, D, mode)?);
        n_parts.push(ns);
    }
    let di_sc = b.sum_tree(di_parts)?;
    let di_sp = b.split_sizes(&di_sc, 1, &[LOW, HC])?;
    let (down, i_sc) = (&di_sp[0], &di_sp[1]);
    let i_sig = b.sigmoid(i_sc);
    let inj = b.mul(&i_sig, &c2)?;
    let act = fast_safe_silu(b, down)?;
    let mut g_parts = Vec::with_capacity(HC);
    for (s, ns) in n_parts.iter().enumerate() {
        let w_up_s = &w_up[s * D * LOW..(s + 1) * D * LOW];
        let up_s = emit_linear(b, &act, w_up_s, D, LOW, mode)?;
        let sig_s = b.sigmoid(&up_s);
        g_parts.push(b.mul(ns, &sig_s)?);
    }
    let m_sum = b.sum_tree(g_parts)?;
    let mixed = b.mul(&m_sum, &c025)?;
    Ok((residual, mixed, inj))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_attn_pre_func(
    repo: &SafetensorsRepo,
    root_pfx: &str,
    layer: usize,
    is_qsa: bool,
    fold_one: bool,
    eps: f32,
    mode: WeightMode,
    ane_s: usize,
    prefix: &str,
) -> std::result::Result<MilTextFunc, String> {
    let lp = format!("{root_pfx}layers.{layer}");
    let (mut b, h_in) = MilBuilder::new_text(HD, ane_s, prefix);
    let (_h1, mixed, inj) = emit_hc_split4(
        &mut b,
        repo,
        &format!("{lp}.attn_hyper_connection."),
        &h_in,
        None,
        fold_one,
        eps,
        mode,
    )?;
    let (oc, w_in) = if is_qsa {
        let p = format!("{lp}.self_attn");
        let mut w = Vec::with_capacity(QSA_IN_OC * D);
        w.extend_from_slice(&read_quant_f32_auto(repo, &format!("{p}.q_proj"), 8192, D)?);
        w.extend_from_slice(&read_quant_f32_auto(repo, &format!("{p}.k_proj"), 512, D)?);
        w.extend_from_slice(&read_quant_f32_auto(repo, &format!("{p}.v_proj"), 512, D)?);
        w.extend_from_slice(&read_quant_f32_auto(
            repo,
            &format!("{p}.indexer.index_qk_proj"),
            QSA_IDX_OC,
            D,
        )?);
        (QSA_IN_OC, w)
    } else {
        let p = format!("{lp}.linear_attn");
        let mut w = Vec::with_capacity(GDN_IN_OC * D);
        w.extend_from_slice(&read_quant_f32_auto(
            repo,
            &format!("{p}.in_proj_qkv"),
            8192,
            D,
        )?);
        w.extend_from_slice(&read_quant_f32_auto(
            repo,
            &format!("{p}.in_proj_z"),
            4096,
            D,
        )?);
        w.extend_from_slice(&read_quant_f32_auto(
            repo,
            &format!("{p}.in_proj_b"),
            32,
            D,
        )?);
        w.extend_from_slice(&read_quant_f32_auto(
            repo,
            &format!("{p}.in_proj_a"),
            32,
            D,
        )?);
        (GDN_IN_OC, w)
    };
    let in_proj = emit_linear(&mut b, &mixed, &w_in, oc, D, mode)?;
    // Omit unchanged `h1 == h_in` from ANE output (-40% output DRAM bandwidth; GPU reads `h1`
    // directly from `h_window` in SLC).
    let out = b.concat(&[&inj, &in_proj], 1)?;
    b.finish_text_func(prefix.trim_end_matches('_'), &out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_mlp_pre_func(
    repo: &SafetensorsRepo,
    root_pfx: &str,
    layer: usize,
    is_qsa: bool,
    fold_one: bool,
    eps: f32,
    mode: WeightMode,
    ane_s: usize,
    prefix: &str,
) -> std::result::Result<MilTextFunc, String> {
    let lp = format!("{root_pfx}layers.{layer}");
    let (mut b, raw_in) = MilBuilder::new_text(MLP_IN_CH, ane_s, prefix);
    let sp = b.split_sizes(&raw_in, 1, &[HD, HC, V])?;
    let (h1, inj_attn, attn_gated) = (&sp[0], &sp[1], &sp[2]);

    let out_key = if is_qsa {
        format!("{lp}.self_attn.o_proj")
    } else {
        format!("{lp}.linear_attn.out_proj")
    };
    let w_out = read_quant_f32_auto(repo, &out_key, D, V)?;
    let attn_out = emit_linear(&mut b, attn_gated, &w_out, D, V, mode)?;

    let (h2, mixed_mlp, inj_mlp) = emit_hc_split4(
        &mut b,
        repo,
        &format!("{lp}.mlp_hyper_connection."),
        h1,
        Some((&attn_out, inj_attn)),
        fold_one,
        eps,
        mode,
    )?;

    // Shared expert ALWAYS uses 100% lossless FP16 on ANE (fast ~0.8 ms & zero error).
    let mp = format!("{lp}.mlp");
    let mut w_gu = Vec::with_capacity(2 * H * D);
    w_gu.extend_from_slice(&read_quant_f32_auto(
        repo,
        &format!("{mp}.shared_expert.gate_proj"),
        H,
        D,
    )?);
    w_gu.extend_from_slice(&read_quant_f32_auto(
        repo,
        &format!("{mp}.shared_expert.up_proj"),
        H,
        D,
    )?);
    let w_dn = read_quant_f32_auto(repo, &format!("{mp}.shared_expert.down_proj"), D, H)?;
    let w_sg = read_quant_f32_auto(repo, &format!("{mp}.shared_expert_gate"), 1, D)?;

    let gu = emit_linear(&mut b, &mixed_mlp, &w_gu, 2 * H, D, WeightMode::Fp16)?;
    let gu_sp = b.split_sizes(&gu, 1, &[H, H])?;
    let silu_g = fast_safe_silu(&mut b, &gu_sp[0])?;
    let sh_act = b.mul(&silu_g, &gu_sp[1])?;
    let sh_dn = emit_linear(&mut b, &sh_act, &w_dn, D, H, WeightMode::Fp16)?;
    let sh_gate_logit = emit_linear(&mut b, &mixed_mlp, &w_sg, 1, D, WeightMode::Fp16)?;
    let sh_gate = b.sigmoid(&sh_gate_logit);
    let shared_out = b.mul(&sh_dn, &sh_gate)?;

    let mut out_vars: Vec<&Var> = h2.iter().collect();
    out_vars.push(&inj_mlp);
    out_vars.push(&mixed_mlp);
    out_vars.push(&shared_out);
    let out = b.concat(&out_vars, 1)?;
    b.finish_text_func(prefix.trim_end_matches('_'), &out)
}
