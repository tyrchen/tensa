//! WeightNorm 2D convolution forward/backward chain helpers for [`super::CombinedDisc`].
//!
//! On CUDA, uses NHWC-resident `im2col/col2im` + `cuBLASLt` TF32 Tensor Core GEMMs (zero layout
//! transposes across all 45 layers). On Metal/CPU, uses zero-materialization Implicit-GEMM.
#![forbid(unsafe_code)]

use tensa_core::{Backend, DeviceBuffer, KernelEncoder};
use tensa_ops::{Im2Col2dParams, ImplicitConv2dParams, SharedAudioOps};

use super::{Conv2dScratch, LEAKY_SLOPE, WnConv2d};
use crate::error::Result;

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_conv_chain_fwd<'a, B: Backend, E: KernelEncoder<B>>(
    enc: &mut E,
    audio: &SharedAudioOps<B>,
    layers: &[WnConv2d<B>],
    scratches: &'a [Conv2dScratch<B>],
    x0: B::View<'a>,
    batch: usize,
    f16_acc: bool,
    col_buf: Option<B::View<'a>>,
    refresh_weight_norm: bool,
) -> Result<()> {
    let use_nhwc = audio.has_nhwc_conv2d() && col_buf.is_some();
    for (i, (layer, sc)) in layers.iter().zip(scratches.iter()).enumerate() {
        let s = layer.spec;
        let x_in = if i == 0 {
            x0
        } else {
            scratches[i - 1].act_nchw.view()
        };
        if use_nhwc && let Some(col) = col_buf {
            if refresh_weight_norm {
                audio.weight_norm_fwd_nhwc(
                    enc,
                    layer.v.w.view(),
                    layer.g.w.view(),
                    layer.w_eff.view(),
                    s.c_out,
                    s.c_in,
                    s.kh,
                    s.kw,
                    1e-12,
                )?;
            }
            let im_p = Im2Col2dParams {
                batch: batch as u32,
                c_in: s.c_in as u32,
                h_in: sc.h_in as u32,
                w_in: sc.w_in as u32,
                kh: s.kh as u32,
                kw: s.kw as u32,
                sh: s.sh as u32,
                sw: s.sw as u32,
                ph: s.ph as u32,
                pw: s.pw as u32,
                h_out: sc.h_out as u32,
                w_out: sc.w_out as u32,
            };
            let rows = batch * sc.h_out * sc.w_out;
            audio.im2col_2d_nhwc(enc, x_in, col, im_p)?;
            audio.gemm_nt(
                enc,
                col,
                layer.w_eff.view(),
                layer.b.w.view(),
                sc.y_nchw.view(),
                rows,
                s.fan_in(),
                s.c_out,
                true,
                1.0,
                0.0,
            )?;
            if s.has_act {
                audio.leaky_relu_fwd(
                    enc,
                    sc.y_nchw.view(),
                    sc.act_nchw.view(),
                    sc.out_elems(batch, s.c_out),
                    LEAKY_SLOPE,
                )?;
            }
            continue;
        }
        if refresh_weight_norm {
            audio.weight_norm_fwd(
                enc,
                layer.v.w.view(),
                layer.g.w.view(),
                layer.w_eff.view(),
                s.c_out,
                s.fan_in(),
                1e-12,
            )?;
        }
        let icp = ImplicitConv2dParams {
            batch: batch as u32,
            c_in: s.c_in as u32,
            c_out: s.c_out as u32,
            h_in: sc.h_in as u32,
            w_in: sc.w_in as u32,
            kh: s.kh as u32,
            kw: s.kw as u32,
            sh: s.sh as u32,
            sw: s.sw as u32,
            ph: s.ph as u32,
            pw: s.pw as u32,
            h_out: sc.h_out as u32,
            w_out: sc.w_out as u32,
            splits: 1,
            has_act: u32::from(s.has_act),
            act_slope: LEAKY_SLOPE,
        };
        audio.conv2d_implicit_fwd_prec(
            enc,
            x_in,
            layer.w_eff.view(),
            layer.b.w.view(),
            sc.y_nchw.view(),
            sc.act_nchw.view(),
            icp,
            f16_acc,
        )?;
    }
    Ok(())
}

/// Backward through a `WnConv2d` chain: uses NHWC-resident `im2col/col2im` + `cuBLASLt` TF32
/// Tensor Core GEMMs on CUDA (zero layout transposes across all 45 layers) and zero-materialization
/// Implicit-GEMM on Metal/CPU.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_conv_chain_bwd<'a, B: Backend, E: KernelEncoder<B>>(
    enc: &mut E,
    audio: &SharedAudioOps<B>,
    layers: &[WnConv2d<B>],
    scratches: &'a [Conv2dScratch<B>],
    x0: B::View<'a>,
    fm_ref: Option<&[Conv2dScratch<B>]>,
    fm_scale: f32,
    batch: usize,
    update_weights: bool,
    grad_acc_beta: f32,
    d_x0: Option<B::View<'a>>,
    splitk_buf: B::View<'a>,
    splitk_cap: usize,
    f16_acc: bool,
    col_buf: Option<B::View<'a>>,
) -> Result<()> {
    let use_nhwc = audio.has_nhwc_conv2d() && col_buf.is_some();
    let n_layers = layers.len();
    for i in (0..n_layers).rev() {
        let layer = &layers[i];
        let sc = &scratches[i];
        let s = layer.spec;
        let rows = batch * sc.h_out * sc.w_out;
        let out_n = sc.out_elems(batch, s.c_out);

        if s.has_act {
            if let Some(ref_sc) = fm_ref
                && fm_scale > 0.0
            {
                let g_s = fm_scale / (out_n as f32);
                audio.l1_grad_acc(
                    enc,
                    sc.act_nchw.view(),
                    ref_sc[i].act_nchw.view(),
                    sc.d_act_nchw.view(),
                    out_n,
                    g_s,
                    1.0,
                )?;
            }
            audio.leaky_relu_bwd(
                enc,
                sc.y_nchw.view(),
                sc.d_act_nchw.view(),
                sc.d_y_nchw.view(),
                out_n,
                LEAKY_SLOPE,
            )?;
        }

        if use_nhwc && let Some(col) = col_buf {
            let im_p = Im2Col2dParams {
                batch: batch as u32,
                c_in: s.c_in as u32,
                h_in: sc.h_in as u32,
                w_in: sc.w_in as u32,
                kh: s.kh as u32,
                kw: s.kw as u32,
                sh: s.sh as u32,
                sw: s.sw as u32,
                ph: s.ph as u32,
                pw: s.pw as u32,
                h_out: sc.h_out as u32,
                w_out: sc.w_out as u32,
            };
            if update_weights {
                let x_in = if i == 0 {
                    x0
                } else {
                    scratches[i - 1].act_nchw.view()
                };
                audio.im2col_2d_nhwc(enc, x_in, col, im_p)?;
                audio.gemm_tn(
                    enc,
                    sc.d_y_nchw.view(),
                    col,
                    layer.dw_eff.view(),
                    s.c_out,
                    rows,
                    s.fan_in(),
                    1.0,
                    0.0,
                )?;
                let b_splits = (rows / 2048)
                    .clamp(1, 64)
                    .min((splitk_cap / s.c_out.max(1)).max(1));
                audio.bias_bwd_splitk(
                    enc,
                    sc.d_y_nchw.view(),
                    splitk_buf,
                    layer.db_tmp.view(),
                    rows,
                    s.c_out,
                    b_splits,
                    0.0,
                )?;
                audio.weight_norm_bwd_nhwc(
                    enc,
                    layer.v.w.view(),
                    layer.g.w.view(),
                    layer.dw_eff.view(),
                    layer.dv_tmp.view(),
                    layer.dg_tmp.view(),
                    s.c_out,
                    s.c_in,
                    s.kh,
                    s.kw,
                    1e-12,
                )?;
                audio.axpby(
                    enc,
                    layer.v.g.view(),
                    layer.dv_tmp.view(),
                    layer.v.g.view(),
                    layer.v.len,
                    grad_acc_beta,
                    1.0,
                )?;
                audio.axpby(
                    enc,
                    layer.g.g.view(),
                    layer.dg_tmp.view(),
                    layer.g.g.view(),
                    layer.g.len,
                    grad_acc_beta,
                    1.0,
                )?;
                audio.axpby(
                    enc,
                    layer.b.g.view(),
                    layer.db_tmp.view(),
                    layer.b.g.view(),
                    layer.b.len,
                    grad_acc_beta,
                    1.0,
                )?;
            }
            let need_dx = i > 0 || d_x0.is_some();
            if need_dx {
                let dx_dst = if i > 0 {
                    scratches[i - 1].d_act_nchw.view()
                } else if let Some(dx0) = d_x0 {
                    dx0
                } else {
                    continue;
                };
                audio.gemm_nn(
                    enc,
                    sc.d_y_nchw.view(),
                    layer.w_eff.view(),
                    col,
                    rows,
                    s.c_out,
                    s.fan_in(),
                    1.0,
                    0.0,
                )?;
                audio.col2im_2d_nhwc(enc, col, dx_dst, im_p)?;
            }
            continue;
        }

        let icp_base = ImplicitConv2dParams {
            batch: batch as u32,
            c_in: s.c_in as u32,
            c_out: s.c_out as u32,
            h_in: sc.h_in as u32,
            w_in: sc.w_in as u32,
            kh: s.kh as u32,
            kw: s.kw as u32,
            sh: s.sh as u32,
            sw: s.sw as u32,
            ph: s.ph as u32,
            pw: s.pw as u32,
            h_out: sc.h_out as u32,
            w_out: sc.w_out as u32,
            splits: 1,
            has_act: 0,
            act_slope: 0.0,
        };

        if update_weights {
            let x_in = if i == 0 {
                x0
            } else {
                scratches[i - 1].act_nchw.view()
            };
            let mn = s.c_out * s.fan_in();
            let max_splits = splitk_cap.checked_div(mn).unwrap_or(1);
            let splits = (rows / 1024).clamp(1, 64).min(max_splits.max(1));
            let icp = ImplicitConv2dParams {
                splits: splits as u32,
                ..icp_base
            };
            audio.conv2d_implicit_bwd_dw_prec(
                enc,
                sc.d_y_nchw.view(),
                x_in,
                splitk_buf,
                layer.dw_eff.view(),
                icp,
                0.0,
                f16_acc,
            )?;
            let b_splits = (rows / 2048)
                .clamp(1, 64)
                .min((splitk_cap / s.c_out.max(1)).max(1));
            let icp_b = ImplicitConv2dParams {
                splits: b_splits as u32,
                ..icp_base
            };
            audio.bias_bwd_nchw_splitk(
                enc,
                sc.d_y_nchw.view(),
                splitk_buf,
                layer.db_tmp.view(),
                icp_b,
                0.0,
            )?;
            audio.weight_norm_bwd(
                enc,
                layer.v.w.view(),
                layer.g.w.view(),
                layer.dw_eff.view(),
                layer.dv_tmp.view(),
                layer.dg_tmp.view(),
                s.c_out,
                s.fan_in(),
                1e-12,
            )?;
            audio.axpby(
                enc,
                layer.v.g.view(),
                layer.dv_tmp.view(),
                layer.v.g.view(),
                layer.v.len,
                grad_acc_beta,
                1.0,
            )?;
            audio.axpby(
                enc,
                layer.g.g.view(),
                layer.dg_tmp.view(),
                layer.g.g.view(),
                layer.g.len,
                grad_acc_beta,
                1.0,
            )?;
            audio.axpby(
                enc,
                layer.b.g.view(),
                layer.db_tmp.view(),
                layer.b.g.view(),
                layer.b.len,
                grad_acc_beta,
                1.0,
            )?;
        }

        let need_dx = i > 0 || d_x0.is_some();
        if need_dx {
            let dx_dst = if i > 0 {
                scratches[i - 1].d_act_nchw.view()
            } else if let Some(dx0) = d_x0 {
                dx0
            } else {
                continue;
            };
            audio.conv2d_implicit_bwd_dx(
                enc,
                sc.d_y_nchw.view(),
                layer.w_eff.view(),
                dx_dst,
                icp_base,
                f16_acc,
            )?;
        }
    }
    Ok(())
}
