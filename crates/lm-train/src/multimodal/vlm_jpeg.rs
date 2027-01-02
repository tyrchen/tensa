//! Zero-dependency, bounds-checked baseline SOF0 JPEG decoder for VLM image loading.
#![forbid(unsafe_code)]

use super::vlm_image::{DecodedRgbImage, ImagePreprocessConfig};
use crate::error::{LmTrainError, Result};

// ---------------------------------------------------------------------------
// Baseline SOF0 JPEG Decoder (zero-dependency, bounds-checked)
// ---------------------------------------------------------------------------

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Default, Clone)]
struct JpegHuff {
    min_code: [i32; 17],
    max_code: [i32; 17],
    val_ptr: [usize; 17],
    values: Vec<u8>,
}

impl JpegHuff {
    fn build(counts: &[u8; 16], values: Vec<u8>) -> Self {
        let mut h = Self {
            min_code: [0; 17],
            max_code: [-1; 17],
            val_ptr: [0; 17],
            values,
        };
        let mut code = 0_i32;
        let mut k = 0_usize;
        for bits in 1..=16 {
            let c = usize::from(counts[bits - 1]);
            if c > 0 {
                h.val_ptr[bits] = k;
                h.min_code[bits] = code;
                h.max_code[bits] = code + (c as i32) - 1;
                code += c as i32;
                k += c;
            }
            code <<= 1;
        }
        h
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    cnt: u32,
}

impl<'a> JpegBitReader<'a> {
    const fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            cnt: 0,
        }
    }

    fn fill(&mut self) -> Result<()> {
        while self.cnt <= 24 {
            let Some(&b) = self.data.get(self.pos) else {
                self.buf <<= 8;
                self.cnt += 8;
                continue;
            };
            self.pos += 1;
            if b == 0xFF {
                let next = self.data.get(self.pos).copied().unwrap_or(0);
                if next == 0x00 {
                    self.pos += 1;
                } else {
                    self.pos = self.pos.saturating_sub(1);
                    self.buf <<= 8;
                    self.cnt += 8;
                    continue;
                }
            }
            self.buf = (self.buf << 8) | u32::from(b);
            self.cnt += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u32) -> Result<i32> {
        if n == 0 {
            return Ok(0);
        }
        if self.cnt < n {
            self.fill()?;
        }
        self.cnt -= n;
        Ok(((self.buf >> self.cnt) & ((1_u32 << n) - 1)) as i32)
    }

    fn decode_huff(&mut self, h: &JpegHuff) -> Result<u8> {
        let mut code = 0_i32;
        for bits in 1..=16 {
            code = (code << 1) | self.read_bits(1)?;
            if h.max_code[bits] >= 0 && code <= h.max_code[bits] {
                let idx = h.val_ptr[bits] + (code - h.min_code[bits]) as usize;
                return h.values.get(idx).copied().ok_or_else(|| {
                    LmTrainError::InvalidInput("JPEG huffman index out of range".to_owned())
                });
            }
        }
        Err(LmTrainError::InvalidInput(
            "invalid JPEG huffman code".to_owned(),
        ))
    }

    fn receive_extend(&mut self, s: u32) -> Result<i32> {
        if s == 0 {
            return Ok(0);
        }
        let v = self.read_bits(s)?;
        let thresh = 1_i32 << (s - 1);
        Ok(if v < thresh { v - (1_i32 << s) + 1 } else { v })
    }
}

#[derive(Clone, Copy, Default)]
struct JpegComp {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    q_idx: usize,
    dc_tbl: usize,
    ac_tbl: usize,
}

pub(super) fn decode_jpeg_baseline(
    bytes: &[u8],
    cfg: &ImagePreprocessConfig,
) -> Result<DecodedRgbImage> {
    let mut pos = 2_usize;
    let mut qtables = [[16_i32; 64]; 4];
    let mut dc_huff: [Option<JpegHuff>; 4] = [None, None, None, None];
    let mut ac_huff: [Option<JpegHuff>; 4] = [None, None, None, None];
    let mut width = 0_u32;
    let mut height = 0_u32;
    let mut comps: Vec<JpegComp> = Vec::new();
    let mut restart_interval = 0_usize;

    while pos + 2 <= bytes.len() {
        while pos < bytes.len() && bytes[pos] != 0xFF {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 {
            break;
        }
        if matches!(marker, 0xD0..=0xD8 | 0x01) {
            continue;
        }
        if pos + 2 > bytes.len() {
            return Err(LmTrainError::InvalidInput(
                "truncated JPEG marker".to_owned(),
            ));
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err(LmTrainError::InvalidInput(
                "invalid JPEG segment length".to_owned(),
            ));
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => {
                let mut p = 0_usize;
                while p < seg.len() {
                    let info = seg[p];
                    p += 1;
                    let prec = info >> 4;
                    let idx = usize::from(info & 0x0F);
                    if prec != 0 || idx >= 4 || p + 64 > seg.len() {
                        return Err(LmTrainError::InvalidInput(
                            "unsupported JPEG DQT precision or index".to_owned(),
                        ));
                    }
                    for i in 0..64 {
                        qtables[idx][ZIGZAG[i]] = i32::from(seg[p + i]);
                    }
                    p += 64;
                }
            }
            0xC0 => {
                if seg.len() < 6 {
                    return Err(LmTrainError::InvalidInput("invalid JPEG SOF0".to_owned()));
                }
                if seg[0] != 8 {
                    return Err(LmTrainError::InvalidInput(
                        "only 8-bit baseline JPEG is supported".to_owned(),
                    ));
                }
                height = u32::from(u16::from_be_bytes([seg[1], seg[2]]));
                width = u32::from(u16::from_be_bytes([seg[3], seg[4]]));
                if width == 0
                    || height == 0
                    || width > cfg.max_dimension
                    || height > cfg.max_dimension
                {
                    return Err(LmTrainError::InvalidInput(format!(
                        "JPEG dimensions {width}x{height} exceed limit {}",
                        cfg.max_dimension
                    )));
                }
                let ncomp = usize::from(seg[5]);
                if !matches!(ncomp, 1 | 3) || seg.len() < 6 + ncomp * 3 {
                    return Err(LmTrainError::InvalidInput(
                        "unsupported JPEG component count".to_owned(),
                    ));
                }
                comps.clear();
                for i in 0..ncomp {
                    let id = seg[6 + i * 3];
                    let samp = seg[7 + i * 3];
                    let q_idx = usize::from(seg[8 + i * 3]);
                    let h_samp = usize::from(samp >> 4).max(1);
                    let v_samp = usize::from(samp & 0x0F).max(1);
                    if q_idx >= 4 || h_samp > 2 || v_samp > 2 {
                        return Err(LmTrainError::InvalidInput(
                            "unsupported JPEG sampling factor".to_owned(),
                        ));
                    }
                    comps.push(JpegComp {
                        id,
                        h_samp,
                        v_samp,
                        q_idx,
                        dc_tbl: 0,
                        ac_tbl: 0,
                    });
                }
            }
            0xC2 => {
                return Err(LmTrainError::InvalidInput(
                    "progressive JPEG (SOF2) is not supported; use baseline JPEG or PNG".to_owned(),
                ));
            }
            0xC4 => {
                let mut p = 0_usize;
                while p + 17 <= seg.len() {
                    let info = seg[p];
                    p += 1;
                    let tc = info >> 4;
                    let th = usize::from(info & 0x0F);
                    if th >= 4 {
                        return Err(LmTrainError::InvalidInput("invalid JPEG DHT id".to_owned()));
                    }
                    let mut counts = [0_u8; 16];
                    counts.copy_from_slice(&seg[p..p + 16]);
                    p += 16;
                    let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    if p + total > seg.len() {
                        return Err(LmTrainError::InvalidInput("truncated JPEG DHT".to_owned()));
                    }
                    let vals = seg[p..p + total].to_vec();
                    p += total;
                    let tbl = JpegHuff::build(&counts, vals);
                    if tc == 0 {
                        dc_huff[th] = Some(tbl);
                    } else {
                        ac_huff[th] = Some(tbl);
                    }
                }
            }
            0xDD => {
                if seg.len() >= 2 {
                    restart_interval = usize::from(u16::from_be_bytes([seg[0], seg[1]]));
                }
            }
            0xDA => {
                if comps.is_empty() || seg.is_empty() {
                    return Err(LmTrainError::InvalidInput(
                        "JPEG SOS before SOF0".to_owned(),
                    ));
                }
                let ns = usize::from(seg[0]);
                if ns != comps.len() || seg.len() < 1 + ns * 2 {
                    return Err(LmTrainError::InvalidInput(
                        "invalid JPEG SOS component table".to_owned(),
                    ));
                }
                for i in 0..ns {
                    let cid = seg[1 + i * 2];
                    let td_ta = seg[2 + i * 2];
                    if let Some(c) = comps.iter_mut().find(|c| c.id == cid) {
                        c.dc_tbl = usize::from(td_ta >> 4).min(3);
                        c.ac_tbl = usize::from(td_ta & 0x0F).min(3);
                    }
                }
                return decode_jpeg_scan(
                    bytes,
                    pos,
                    width,
                    height,
                    &comps,
                    &qtables,
                    &dc_huff,
                    &ac_huff,
                    restart_interval,
                );
            }
            _ => {}
        }
    }
    Err(LmTrainError::InvalidInput(
        "malformed JPEG: missing SOS scan".to_owned(),
    ))
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn decode_jpeg_scan(
    bytes: &[u8],
    scan_pos: usize,
    width: u32,
    height: u32,
    comps: &[JpegComp],
    qtables: &[[i32; 64]; 4],
    dc_huff: &[Option<JpegHuff>; 4],
    ac_huff: &[Option<JpegHuff>; 4],
    restart_interval: usize,
) -> Result<DecodedRgbImage> {
    let max_h = comps.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = comps.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mcu_w = max_h * 8;
    let mcu_h = max_v * 8;
    let w = width as usize;
    let h = height as usize;
    let mcus_x = w.div_ceil(mcu_w);
    let mcus_y = h.div_ceil(mcu_h);
    let mut rgb = vec![0_u8; w * h * 3];
    let mut br = JpegBitReader::new(bytes, scan_pos);
    let mut prev_dc = vec![0_i32; comps.len()];
    let mut mcu_idx = 0_usize;

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            if restart_interval > 0 && mcu_idx > 0 && mcu_idx.is_multiple_of(restart_interval) {
                prev_dc.fill(0);
                br.cnt = 0;
                br.buf = 0;
                while br.pos + 1 < bytes.len()
                    && !(bytes[br.pos] == 0xFF && (0xD0..=0xD7).contains(&bytes[br.pos + 1]))
                {
                    br.pos += 1;
                }
                if br.pos + 2 <= bytes.len() {
                    br.pos += 2;
                }
            }
            let mut mcu_planes: Vec<Vec<f32>> = Vec::with_capacity(comps.len());
            for (ci, comp) in comps.iter().enumerate() {
                let dc_t = dc_huff[comp.dc_tbl].as_ref().ok_or_else(|| {
                    LmTrainError::InvalidInput("missing JPEG DC huffman table".to_owned())
                })?;
                let ac_t = ac_huff[comp.ac_tbl].as_ref().ok_or_else(|| {
                    LmTrainError::InvalidInput("missing JPEG AC huffman table".to_owned())
                })?;
                let bw = comp.h_samp * 8;
                let bh = comp.v_samp * 8;
                let mut plane = vec![0.0_f32; bw * bh];
                for bv in 0..comp.v_samp {
                    for bhh in 0..comp.h_samp {
                        let mut coeffs = [0_i32; 64];
                        let s = u32::from(br.decode_huff(dc_t)?);
                        let diff = br.receive_extend(s)?;
                        prev_dc[ci] += diff;
                        coeffs[0] = prev_dc[ci] * qtables[comp.q_idx][0];
                        let mut k = 1_usize;
                        while k < 64 {
                            let rs = br.decode_huff(ac_t)?;
                            if rs == 0 {
                                break;
                            }
                            let run = usize::from(rs >> 4);
                            let sz = u32::from(rs & 0x0F);
                            if rs == 0xF0 {
                                k += 16;
                                continue;
                            }
                            k += run;
                            if k >= 64 {
                                break;
                            }
                            let val = br.receive_extend(sz)?;
                            let zz = ZIGZAG[k];
                            coeffs[zz] = val * qtables[comp.q_idx][zz];
                            k += 1;
                        }
                        let block = idct_8x8(&coeffs);
                        for r in 0..8 {
                            for c in 0..8 {
                                plane[(bv * 8 + r) * bw + (bhh * 8 + c)] = block[r * 8 + c];
                            }
                        }
                    }
                }
                mcu_planes.push(plane);
            }

            for py in 0..mcu_h {
                let iy = my * mcu_h + py;
                if iy >= h {
                    break;
                }
                for px in 0..mcu_w {
                    let ix = mx * mcu_w + px;
                    if ix >= w {
                        break;
                    }
                    let out_off = (iy * w + ix) * 3;
                    if comps.len() == 1 {
                        let yv = mcu_planes[0][py * mcu_w + px].clamp(0.0, 255.0) as u8;
                        rgb[out_off] = yv;
                        rgb[out_off + 1] = yv;
                        rgb[out_off + 2] = yv;
                    } else {
                        let y_val = sample_plane(&mcu_planes[0], comps[0], max_h, max_v, px, py);
                        let cb =
                            sample_plane(&mcu_planes[1], comps[1], max_h, max_v, px, py) - 128.0;
                        let cr =
                            sample_plane(&mcu_planes[2], comps[2], max_h, max_v, px, py) - 128.0;
                        rgb[out_off] = (y_val + 1.402 * cr).clamp(0.0, 255.0) as u8;
                        rgb[out_off + 1] =
                            (y_val - 0.344_136 * cb - 0.714_136 * cr).clamp(0.0, 255.0) as u8;
                        rgb[out_off + 2] = (y_val + 1.772 * cb).clamp(0.0, 255.0) as u8;
                    }
                }
            }
            mcu_idx += 1;
        }
    }

    Ok(DecodedRgbImage { width, height, rgb })
}

fn sample_plane(
    plane: &[f32],
    comp: JpegComp,
    max_h: usize,
    max_v: usize,
    px: usize,
    py: usize,
) -> f32 {
    let sx = (px * comp.h_samp) / max_h;
    let sy = (py * comp.v_samp) / max_v;
    plane[sy * (comp.h_samp * 8) + sx]
}

#[allow(clippy::cast_precision_loss)]
fn idct_8x8(coeffs: &[i32; 64]) -> [f32; 64] {
    use std::f32::consts::PI;
    let mut tmp = [0.0_f32; 64];
    let mut out = [0.0_f32; 64];
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

    for r in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0_f32;
            for u in 0..8 {
                let c = coeffs[r * 8 + u] as f32;
                if c == 0.0 {
                    continue;
                }
                let alpha = if u == 0 { inv_sqrt2 } else { 1.0 };
                sum += alpha * c * (((2 * x + 1) as f32) * (u as f32) * PI / 16.0).cos();
            }
            tmp[r * 8 + x] = sum * 0.5;
        }
    }
    for c in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0_f32;
            for v in 0..8 {
                let t = tmp[v * 8 + c];
                if t == 0.0 {
                    continue;
                }
                let alpha = if v == 0 { inv_sqrt2 } else { 1.0 };
                sum += alpha * t * (((2 * y + 1) as f32) * (v as f32) * PI / 16.0).cos();
            }
            out[y * 8 + c] = sum * 0.5 + 128.0;
        }
    }
    out
}
