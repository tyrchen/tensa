//! Feathered spatial tiled decoding helpers for [`super::AutoencoderKlDecoder`].
#![forbid(unsafe_code)]

use tensa_core::Backend;

use super::{AutoencoderKlDecoder, VaeTileConfig};
use crate::error::Result;

impl<B: Backend> AutoencoderKlDecoder<B> {
    pub(super) fn decode_tiled_nchw_f32(
        &self,
        latent_chw: &[f32],
        lat_h: usize,
        lat_w: usize,
        tile: VaeTileConfig,
    ) -> Result<Vec<f32>> {
        let scale = self.config.spatial_scale_factor();
        let tile_lat = (tile.tile_sample_min_size / scale).max(2);
        let overlap_lat = (tile.tile_overlap / scale).min(tile_lat / 2);
        let stride_lat = (tile_lat - overlap_lat).max(1);
        let blend_px = overlap_lat * scale;
        let (out_c, out_h, out_w) = (self.config.out_channels, lat_h * scale, lat_w * scale);
        let y_starts = tile_starts(lat_h, tile_lat, stride_lat);
        let x_starts = tile_starts(lat_w, tile_lat, stride_lat);

        let mut row_strips: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(y_starts.len());
        for &y0 in &y_starts {
            let th = (y0 + tile_lat).min(lat_h) - y0;
            let strip_h = th * scale;
            let mut strip = vec![0.0_f32; out_c * strip_h * out_w];
            for (tx_idx, &x0) in x_starts.iter().enumerate() {
                let tw = (x0 + tile_lat).min(lat_w) - x0;
                let sub = crop_chw(
                    latent_chw,
                    self.config.latent_channels,
                    lat_h,
                    lat_w,
                    y0,
                    x0,
                    th,
                    tw,
                );
                let dec = self.decode_single_nchw_f32(&sub, th, tw)?;
                let (dec_w, dst_x0) = (tw * scale, x0 * scale);
                let prev_end = if tx_idx == 0 {
                    0
                } else {
                    (x_starts[tx_idx - 1] + tile_lat).min(lat_w) * scale
                };
                let ov_w = prev_end.saturating_sub(dst_x0).min(blend_px).min(dec_w);
                for c in 0..out_c {
                    for ry in 0..strip_h {
                        let s = (c * strip_h + ry) * dec_w;
                        let d = (c * strip_h + ry) * out_w + dst_x0;
                        for rx in 0..dec_w {
                            let val = dec[s + rx];
                            strip[d + rx] = if rx < ov_w && ov_w > 0 {
                                let a = rx as f32 / ov_w as f32;
                                strip[d + rx] * (1.0 - a) + val * a
                            } else {
                                val
                            };
                        }
                    }
                }
            }
            row_strips.push((y0 * scale, strip_h, strip));
        }

        let mut full = vec![0.0_f32; out_c * out_h * out_w];
        for (ty_idx, (dst_y0, strip_h, strip)) in row_strips.iter().enumerate() {
            let prev_end = if ty_idx == 0 {
                0
            } else {
                row_strips[ty_idx - 1].0 + row_strips[ty_idx - 1].1
            };
            let ov_h = prev_end.saturating_sub(*dst_y0).min(blend_px).min(*strip_h);
            for c in 0..out_c {
                for ry in 0..*strip_h {
                    let s = (c * (*strip_h) + ry) * out_w;
                    let d = (c * out_h + (*dst_y0 + ry)) * out_w;
                    if ry < ov_h && ov_h > 0 {
                        let a = ry as f32 / ov_h as f32;
                        for rx in 0..out_w {
                            full[d + rx] = full[d + rx] * (1.0 - a) + strip[s + rx] * a;
                        }
                    } else {
                        full[d..d + out_w].copy_from_slice(&strip[s..s + out_w]);
                    }
                }
            }
        }
        Ok(full)
    }
}

fn tile_starts(total: usize, tile: usize, stride: usize) -> Vec<usize> {
    if total <= tile {
        return vec![0];
    }
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + tile < total {
        out.push(pos);
        pos += stride;
    }
    out.push(total - tile);
    out
}

#[allow(clippy::too_many_arguments)]
fn crop_chw(
    src: &[f32],
    c: usize,
    h: usize,
    w: usize,
    y0: usize,
    x0: usize,
    th: usize,
    tw: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; c * th * tw];
    for ch in 0..c {
        for ry in 0..th {
            let s = (ch * h + y0 + ry) * w + x0;
            let d = (ch * th + ry) * tw;
            out[d..d + tw].copy_from_slice(&src[s..s + tw]);
        }
    }
    out
}
