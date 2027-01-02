//! Shared integration test fixtures, SafeTensors/GGUF writers, deterministic generators, and
//! independent FP32 reference math helpers for `tensa-model-kit`
//! (`UMEM-01MAXGKZGYNA6VBAJ1MS0VGEPH`).
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::too_many_arguments,
    clippy::unwrap_used
)]

#[cfg(feature = "cuda")]
use std::sync::Arc;
use std::{collections::BTreeMap, path::Path};

use half::{bf16, f16};
use safetensors::{Dtype, tensor::TensorView};
use tensa_core::{
    Backend, DeviceBuffer, GgmlType, dequantize_block_fp8_e4m3_to_f32,
    dequantize_nvfp4_block16_to_f32, quantize_f32_to_block_fp8_e4m3,
};

#[cfg(feature = "cuda")]
pub fn try_cuda_context() -> Option<Arc<tensa_cuda::CudaContext>> {
    tensa_cuda::CudaContext::with_ordinal(0).ok().map(Arc::new)
}

pub fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub fn f16_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect()
}
pub fn bf16_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}
pub fn bf16_slice_to_le_bytes(vals: &[bf16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub fn u32_to_le_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub fn i32_to_le_bytes(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn read_buf_bytes<B: Backend>(dev: &B, buf: &B::Buffer) -> Vec<u8> {
    let mut raw = vec![0_u8; buf.len_bytes()];
    dev.read_device_bytes_at(buf, 0, &mut raw)
        .expect("read_device_bytes_at");
    raw
}
pub fn read_bf16_buf<B: Backend>(dev: &B, buf: &B::Buffer) -> Vec<f32> {
    read_buf_bytes(dev, buf)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect()
}
pub fn read_f32_buf<B: Backend>(dev: &B, buf: &B::Buffer) -> Vec<f32> {
    read_buf_bytes(dev, buf)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

pub struct Lcg(pub u64);

impl Lcg {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((self.0 >> 40) as u32) as f32 / ((1_u32 << 24) as f32);
        bf16::from_f32((bits * 2.0 - 1.0) * scale).to_f32()
    }
    pub fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

pub fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((s >> 33) as f32) / ((1_u64 << 31) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}
pub fn det_norm_w(len: usize, seed: u64) -> Vec<f32> {
    det_vec(len, seed, 0.12)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect()
}
pub fn det_rgb(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x517C_C1B7_2722_0A95);
    (0..width * height * 3)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (s >> 56) as u8
        })
        .collect()
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "slice length mismatch {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

pub fn argmax(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map_or(0, |(i, _)| i)
}

pub fn ref_gelu(g: f32) -> f32 {
    let x = f64::from(g);
    let inner = ((x + 0.044_715 * x * x * x) * 0.797_884_560_802_865_4).clamp(-15.0, 15.0);
    (0.5 * x * (1.0 + inner.tanh())) as f32
}
pub fn ref_silu(g: f32) -> f32 {
    let x = f64::from(g);
    (x / (1.0 + (-x).exp())) as f32
}
pub fn ref_add_inplace(dst: &mut [f32], rhs: &[f32]) {
    for (a, &b) in dst.iter_mut().zip(rhs) {
        *a += b;
    }
}

pub fn ref_linear(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    rows: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows * n];
    for r in 0..rows {
        for o in 0..n {
            let init = b.map_or(0.0_f64, |bv| f64::from(bv[o]));
            let acc = (0..k).fold(init, |a, j| {
                a + f64::from(x[r * k + j]) * f64::from(w[o * k + j])
            });
            y[r * n + o] = acc as f32;
        }
    }
    y
}

pub fn ref_norm(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    rows: usize,
    d: usize,
    is_rms: bool,
    eps: f32,
    plus_one: bool,
) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let mean = if is_rms {
            0.0
        } else {
            xr.iter().map(|&v| f64::from(v)).sum::<f64>() / (d as f64)
        };
        let var: f64 = xr
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / (d as f64);
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for j in 0..d {
            let scale = f64::from(w[j]) + if plus_one { 1.0 } else { 0.0 };
            y[r * d + j] = ((f64::from(xr[j]) - mean) * inv * scale
                + b.map_or(0.0, |bv| f64::from(bv[j]))) as f32;
        }
    }
    y
}

pub fn ref_rope_1d(
    x: &mut [f32],
    m: usize,
    start_pos: usize,
    n_heads: usize,
    hd: usize,
    theta: f32,
) {
    let half = hd / 2;
    for t in 0..m {
        let pos = (start_pos + t) as f32;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * hd;
            for p in 0..half {
                let (s, c) = (pos * theta.powf(-((2 * p) as f32) / (hd as f32))).sin_cos();
                let (x0, x1) = (x[base + p], x[base + half + p]);
                x[base + p] = x0 * c - x1 * s;
                x[base + half + p] = x0 * s + x1 * c;
            }
        }
    }
}

pub fn ref_sdpa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
    start_pos: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    scale: f32,
    causal: bool,
    window: Option<usize>,
) -> Vec<f32> {
    let gqa = n_heads / n_kv;
    let mut out = vec![0.0_f32; q_len * n_heads * hd];
    for qi in 0..q_len {
        let q_pos = start_pos + qi;
        let (lo, hi) = if causal {
            let hi = q_pos.min(kv_len - 1);
            (window.map_or(0, |w| (hi + 1).saturating_sub(w)), hi)
        } else {
            (
                window.map_or(0, |w| q_pos.saturating_sub(w / 2)),
                window.map_or(kv_len - 1, |w| (q_pos + w / 2).min(kv_len - 1)),
            )
        };
        for h in 0..n_heads {
            let (kvh, qb) = (h / gqa, (qi * n_heads + h) * hd);
            let mut sc: Vec<f32> = (lo..=hi)
                .map(|s| {
                    let kb = (s * n_kv + kvh) * hd;
                    (0..hd).map(|j| q[qb + j] * k[kb + j]).sum::<f32>() * scale
                })
                .collect();
            let max_s = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0_f32;
            for v_s in &mut sc {
                *v_s = (*v_s - max_s).exp();
                sum += *v_s;
            }
            for j in 0..hd {
                out[qb + j] = (lo..=hi)
                    .enumerate()
                    .map(|(idx, s)| (sc[idx] / sum) * v[(s * n_kv + kvh) * hd + j])
                    .sum();
            }
        }
    }
    out
}

pub fn ref_l2_norm(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt() as f32;
    if n > 1e-12 {
        for x in &mut v {
            *x /= n;
        }
    }
    v
}

#[derive(Default)]
pub struct TensorMap {
    pub tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
}

impl TensorMap {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn insert_raw(
        &mut self,
        name: impl Into<String>,
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) {
        self.tensors.insert(name.into(), (dtype, shape, bytes));
    }
    pub fn insert_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        self.insert_raw(name, Dtype::BF16, shape, bf16_to_le_bytes(vals));
    }
    pub fn insert_block_fp8(
        &mut self,
        prefix: &str,
        n: usize,
        k: usize,
        vals: &[f32],
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        let (wb, sc) = quantize_f32_to_block_fp8_e4m3(vals, n, k, 128, 128).expect("fp8 quant");
        self.insert_raw(
            format!("{prefix}.weight"),
            Dtype::F8_E4M3,
            vec![n, k],
            wb.clone(),
        );
        self.insert_raw(
            format!("{prefix}.weight_scale_inv"),
            Dtype::F32,
            vec![n.div_ceil(128), k.div_ceil(128)],
            f32_to_le_bytes(&sc),
        );
        if let Some(b) = bias {
            self.insert_bf16(format!("{prefix}.bias"), vec![n], b);
        }
        dequantize_block_fp8_e4m3_to_f32(&wb, &sc, n, k, 128, 128).expect("fp8 deq")
    }
    pub fn insert_nvfp4(&mut self, prefix: &str, n: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut lcg = Lcg::new(seed);
        let packed: Vec<u8> = (0..n * (k / 2))
            .map(|_| {
                lcg.next_f32(1.0);
                ((((lcg.0 >> 36) & 0x0F) as u8) << 4) | (((lcg.0 >> 32) & 0x0F) as u8)
            })
            .collect();
        let scales: Vec<u8> = (0..n * (k / 16))
            .map(|i| if i % 2 == 0 { 0x28 } else { 0x24 })
            .collect();
        let outer = 0.0625_f32;
        self.insert_raw(
            format!("{prefix}.weight"),
            Dtype::U8,
            vec![n, k / 2],
            packed.clone(),
        );
        self.insert_raw(
            format!("{prefix}.weight_scale"),
            Dtype::F8_E4M3,
            vec![n, k / 16],
            scales.clone(),
        );
        self.insert_raw(
            format!("{prefix}.weight_scale_2"),
            Dtype::F32,
            vec![1],
            outer.to_le_bytes().to_vec(),
        );
        dequantize_nvfp4_block16_to_f32(&packed, &scales, outer, n, k).expect("nvfp4 deq")
    }
    pub fn write_to_file(&self, path: &Path) {
        let views: Vec<(&str, TensorView<'_>)> = self
            .tensors
            .iter()
            .map(|(k, (dt, sh, bytes))| {
                (
                    k.as_str(),
                    TensorView::new(*dt, sh.clone(), bytes).expect("view"),
                )
            })
            .collect();
        std::fs::write(path, safetensors::serialize(views, None).expect("ser")).expect("write");
    }
    pub fn write_to_dir(&self, dir: &Path) {
        self.write_to_file(&dir.join("model.safetensors"));
    }
}

/// Named FP32 tensor store that writes BF16 SafeTensors checkpoints and evaluates exact FP32
/// reference projections/norms/MLPs by tensor prefix — eliminating 20-arg reference signatures.
#[derive(Default)]
pub struct Bf16Map(pub BTreeMap<String, (Vec<usize>, Vec<f32>)>);

impl Bf16Map {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn put(&mut self, name: impl Into<String>, shape: &[usize], vals: Vec<f32>) {
        self.0.insert(name.into(), (shape.to_vec(), vals));
    }
    pub fn put_lin(
        &mut self,
        pfx: &str,
        out_d: usize,
        in_d: usize,
        w: Vec<f32>,
        b: Option<Vec<f32>>,
    ) {
        self.put(format!("{pfx}.weight"), &[out_d, in_d], w);
        if let Some(bv) = b {
            self.put(format!("{pfx}.bias"), &[out_d], bv);
        }
    }
    pub fn put_det_lin(
        &mut self,
        pfx: &str,
        out_d: usize,
        in_d: usize,
        seed: u64,
        scale: f32,
        bias_scale: Option<f32>,
    ) {
        let w = det_vec(out_d * in_d, seed, scale);
        let b = bias_scale.map(|bs| det_vec(out_d, seed + 1, bs));
        self.put_lin(pfx, out_d, in_d, w, b);
    }
    pub fn get(&self, name: &str) -> &[f32] {
        &self.0[name].1
    }
    pub fn lin(
        &self,
        x: &[f32],
        pfx: &str,
        bias: bool,
        rows: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let b = bias.then(|| self.get(&format!("{pfx}.bias")));
        ref_linear(x, self.get(&format!("{pfx}.weight")), b, rows, k, n)
    }
    pub fn ln(
        &self,
        x: &[f32],
        pfx: &str,
        bias: bool,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Vec<f32> {
        let b = bias.then(|| self.get(&format!("{pfx}.bias")));
        ref_norm(
            x,
            self.get(&format!("{pfx}.weight")),
            b,
            rows,
            d,
            false,
            eps,
            false,
        )
    }
    pub fn rms(
        &self,
        x: &[f32],
        pfx: &str,
        rows: usize,
        d: usize,
        eps: f32,
        plus_one: bool,
    ) -> Vec<f32> {
        ref_norm(
            x,
            self.get(&format!("{pfx}.weight")),
            None,
            rows,
            d,
            true,
            eps,
            plus_one,
        )
    }
    pub fn gated_mlp(
        &self,
        x: &[f32],
        pfx: &str,
        rows: usize,
        d: usize,
        inter: usize,
        geglu: bool,
    ) -> Vec<f32> {
        let act_fn = if geglu { ref_gelu } else { ref_silu };
        let g = self.lin(x, &format!("{pfx}.gate_proj"), false, rows, d, inter);
        let u = self.lin(x, &format!("{pfx}.up_proj"), false, rows, d, inter);
        let mid: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| act_fn(a) * b).collect();
        self.lin(&mid, &format!("{pfx}.down_proj"), false, rows, inter, d)
    }
    pub fn embed(&self, seq: &[u32], name: &str, d: usize, scale: f32) -> Vec<f32> {
        let emb = self.get(name);
        let mut h = vec![0.0_f32; seq.len() * d];
        for (i, &tok) in seq.iter().enumerate() {
            for j in 0..d {
                h[i * d + j] = emb[tok as usize * d + j] * scale;
            }
        }
        h
    }
    pub fn write_to_dir(&mut self, dir: &Path, round_in_place: bool) {
        let mut map = TensorMap::new();
        for (k, (shape, vals)) in self.0.iter_mut() {
            if round_in_place {
                for v in vals.iter_mut() {
                    *v = bf16::from_f32(*v).to_f32();
                }
            }
            map.insert_bf16(k.clone(), shape.clone(), vals);
        }
        map.write_to_dir(dir);
    }
}

pub enum GgufKv<'a> {
    Str(&'a str, &'a str),
    U32(&'a str, u32),
    F32(&'a str, f32),
}
pub struct GgufTensorSpec<'a> {
    pub name: &'a str,
    pub dims_gguf: Vec<u64>,
    pub ggml_type: GgmlType,
    pub payload: Vec<u8>,
}

pub fn encode_q8_0(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(32));
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.as_chunks::<32>().0 {
        let amax = blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let d_f16 = f16::from_f32(if amax > 0.0 { amax / 127.0 } else { 0.0 });
        let d_eff = d_f16.to_f32();
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in blk {
            out.push(if d_eff > 0.0 {
                (v / d_eff).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            } as u8);
        }
    }
    out
}

pub fn build_gguf_v3(kvs: &[GgufKv<'_>], tensors: &[GgufTensorSpec<'_>]) -> Vec<u8> {
    let push_str = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        match *kv {
            GgufKv::Str(k, v) => {
                push_str(&mut out, k);
                out.extend_from_slice(&8_u32.to_le_bytes());
                push_str(&mut out, v);
            }
            GgufKv::U32(k, v) => {
                push_str(&mut out, k);
                out.extend_from_slice(&4_u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            GgufKv::F32(k, v) => {
                push_str(&mut out, k);
                out.extend_from_slice(&6_u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let mut data_section = Vec::new();
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        data_section.resize(data_section.len().div_ceil(32) * 32, 0);
        offsets.push(data_section.len() as u64);
        data_section.extend_from_slice(&t.payload);
    }
    for (t, offset) in tensors.iter().zip(offsets) {
        push_str(&mut out, t.name);
        out.extend_from_slice(&(t.dims_gguf.len() as u32).to_le_bytes());
        for &d in &t.dims_gguf {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ggml_type.as_u32().to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }
    out.resize(out.len().div_ceil(32) * 32, 0);
    out.extend_from_slice(&data_section);
    out
}

pub fn write_gguf_v3_file(path: &Path, kvs: &[GgufKv<'_>], tensors: &[GgufTensorSpec<'_>]) {
    std::fs::write(path, build_gguf_v3(kvs, tensors)).expect("write gguf v3");
}
