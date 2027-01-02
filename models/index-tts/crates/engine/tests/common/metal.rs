//! Shared GPU context, canary OOB buffers, NaN-guarded input slices, and compact dispatch helpers.

#![forbid(unsafe_code)]
#![allow(
    dead_code,
    missing_docs,
    missing_debug_implementations,
    clippy::disallowed_methods,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

use std::sync::{Arc, OnceLock};

use half::{bf16, f16};
use tensa_index_tts::metal_runtime::{
    AsrMetalOps, AudioMetalOps, BufferSlice, CommandBatch, MetalBuffer, MetalContext, MetalOps,
    PodElement, ScratchArena,
};

use super::{
    TestResult, bytes_to_f32, bytes_to_u16, bytes_to_u32, f32_to_bytes, from_bf16_bits,
    from_f16_vec, pseudo_f32, u16_to_bytes,
};

pub type Slice<'a> = BufferSlice<'a>;
pub type ErrBox = Box<dyn std::error::Error>;
pub type Conv2dDims = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    i32,
    i32,
);

pub trait BufSl {
    fn sl(&self) -> Slice<'_>;
}

impl BufSl for MetalBuffer {
    fn sl(&self) -> Slice<'_> {
        self.as_slice()
    }
}

pub const GUARD_BYTES: usize = 256;
pub const CANARY_U32: u32 = 0xDEAD_BEEF;
pub const CANARY_BYTES: [u8; 4] = CANARY_U32.to_le_bytes();

pub struct SharedGpu {
    pub ctx: Arc<MetalContext>,
    pub ops: MetalOps,
    pub audio: AudioMetalOps,
    pub asr: AsrMetalOps,
}

static SHARED_GPU: OnceLock<SharedGpu> = OnceLock::new();

pub fn gpu() -> &'static SharedGpu {
    SHARED_GPU.get_or_init(|| {
        let ctx = Arc::new(
            MetalContext::new().unwrap_or_else(|e| panic!("MetalContext::new failed: {e}")),
        );
        let ops = MetalOps::new(&ctx).unwrap_or_else(|e| panic!("MetalOps::new failed: {e}"));
        let audio =
            AudioMetalOps::new(&ctx).unwrap_or_else(|e| panic!("AudioMetalOps::new failed: {e}"));
        let asr = AsrMetalOps::new(&ctx).unwrap_or_else(|e| panic!("AsrMetalOps::new failed: {e}"));
        SharedGpu {
            ctx,
            ops,
            audio,
            asr,
        }
    })
}

pub fn canary_bytes(len: usize) -> Vec<u8> {
    (0..len).map(|i| CANARY_BYTES[i & 3]).collect()
}

pub struct GuardedBuf {
    buf: MetalBuffer,
    payload_bytes: usize,
}

impl GuardedBuf {
    pub fn s(&self) -> Result<Slice<'_>, ErrBox> {
        Ok(self.buf.subslice(GUARD_BYTES, self.payload_bytes)?)
    }
}

pub struct CanaryBuf {
    buf: MetalBuffer,
    payload_bytes: usize,
}

impl CanaryBuf {
    pub fn s(&self) -> Result<Slice<'_>, ErrBox> {
        Ok(self.buf.subslice(GUARD_BYTES, self.payload_bytes)?)
    }
    pub fn verify_bytes(&self, label: &str) -> Result<Vec<u8>, ErrBox> {
        verify_canary_extract(&self.buf, self.payload_bytes, label)
    }
    pub fn verify_f32(&self, label: &str) -> Result<Vec<f32>, ErrBox> {
        Ok(bytes_to_f32(&self.verify_bytes(label)?))
    }
    pub fn verify_u16(&self, label: &str) -> Result<Vec<u16>, ErrBox> {
        Ok(bytes_to_u16(&self.verify_bytes(label)?))
    }
    pub fn verify_u32(&self, label: &str) -> Result<Vec<u32>, ErrBox> {
        Ok(bytes_to_u32(&self.verify_bytes(label)?))
    }
    pub fn verify_finite_f32(&self, label: &str) -> Result<Vec<f32>, ErrBox> {
        let vals = self.verify_f32(label)?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "{label}: non-finite f32"
        );
        Ok(vals)
    }
    pub fn verify_finite_bf16(&self, label: &str) -> Result<Vec<u16>, ErrBox> {
        let vals = self.verify_u16(label)?;
        assert!(
            vals.iter()
                .all(|&u| bf16::from_bits(u).to_f32().is_finite()),
            "{label}: non-finite bf16"
        );
        Ok(vals)
    }
    pub fn check(&self, label: &str) -> TestResult {
        let _ = self.verify_bytes(label)?;
        Ok(())
    }
}

fn alloc_guarded<T: PodElement + Copy>(
    ctx: &MetalContext,
    vals: &[T],
    nan: T,
) -> Result<GuardedBuf, ErrBox> {
    let elem = std::mem::size_of::<T>();
    let g = GUARD_BYTES / elem;
    let mut v = Vec::with_capacity(g * 2 + vals.len());
    v.resize(g, nan);
    v.extend_from_slice(vals);
    v.resize(v.len() + g, nan);
    Ok(GuardedBuf {
        buf: ctx.buffer_from_slice(&v)?,
        payload_bytes: std::mem::size_of_val(vals),
    })
}

pub fn alloc_guarded_f32(ctx: &MetalContext, vals: &[f32]) -> Result<GuardedBuf, ErrBox> {
    alloc_guarded(ctx, vals, f32::NAN)
}

pub fn alloc_canary_out(ctx: &MetalContext, payload_bytes: usize) -> Result<CanaryBuf, ErrBox> {
    let mut init = canary_bytes(GUARD_BYTES + payload_bytes + GUARD_BYTES);
    let fill = [0xFE_u8, 0xCA, 0xBE, 0xBA];
    for (i, b) in init[GUARD_BYTES..GUARD_BYTES + payload_bytes]
        .iter_mut()
        .enumerate()
    {
        *b = fill[i & 3];
    }
    Ok(CanaryBuf {
        buf: ctx.buffer_from_slice(&init)?,
        payload_bytes,
    })
}

pub fn alloc_canary_inout(ctx: &MetalContext, payload: &[u8]) -> Result<CanaryBuf, ErrBox> {
    let mut init = canary_bytes(GUARD_BYTES + payload.len() + GUARD_BYTES);
    init[GUARD_BYTES..GUARD_BYTES + payload.len()].copy_from_slice(payload);
    Ok(CanaryBuf {
        buf: ctx.buffer_from_slice(&init)?,
        payload_bytes: payload.len(),
    })
}

pub fn verify_canary_extract(
    buf: &MetalBuffer,
    payload_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, ErrBox> {
    let total = GUARD_BYTES + payload_bytes + GUARD_BYTES;
    let raw = buf.read_vec::<u8>(0, total)?;
    let want_pre = canary_bytes(GUARD_BYTES);
    if raw[..GUARD_BYTES] != want_pre[..] {
        let pos = raw[..GUARD_BYTES]
            .iter()
            .zip(&want_pre)
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        panic!(
            "{label}: PRE-CANARY UNDERFLOW at -{}B: got 0x{:02X} want 0x{:02X}",
            GUARD_BYTES - pos,
            raw[pos],
            want_pre[pos]
        );
    }
    let post_start = GUARD_BYTES + payload_bytes;
    for (pos, &got) in raw.iter().enumerate().skip(post_start) {
        let want = CANARY_BYTES[pos & 3];
        assert_eq!(
            got,
            want,
            "{label}: POST-CANARY OVERFLOW at +{}B: got 0x{got:02X} want 0x{want:02X}",
            pos - post_start
        );
    }
    Ok(raw[GUARD_BYTES..post_start].to_vec())
}

pub fn verify_arena_moats(raw: &[u8], ranges: &[(usize, usize)], label: &str) {
    let mut cur = 0_usize;
    for (idx, &(off, len)) in ranges.iter().enumerate() {
        for (pos, &b) in raw.iter().enumerate().take(off).skip(cur) {
            assert_eq!(
                b,
                CANARY_BYTES[pos & 3],
                "{label} moat before stage {idx} corrupted at byte {pos}"
            );
        }
        cur = off + len;
    }
    for (pos, &b) in raw.iter().enumerate().skip(cur) {
        assert_eq!(
            b,
            CANARY_BYTES[pos & 3],
            "{label} trailing moat corrupted at byte {pos}"
        );
    }
}

pub fn read_f32(buf: &MetalBuffer, n: usize) -> Result<Vec<f32>, ErrBox> {
    Ok(buf.read_vec(0, n)?)
}
pub fn read_bf16_f32(buf: &MetalBuffer, n: usize) -> Result<Vec<f32>, ErrBox> {
    Ok(from_bf16_bits(&buf.read_vec::<u16>(0, n)?))
}
pub fn read_f16_f32(buf: &MetalBuffer, n: usize) -> Result<Vec<f32>, ErrBox> {
    Ok(from_f16_vec(&buf.read_vec::<f16>(0, n)?))
}

fn try_array<T, const N: usize>(
    mut f: impl FnMut() -> Result<T, ErrBox>,
) -> Result<[T; N], ErrBox> {
    let v: Vec<T> = (0..N).map(|_| f()).collect::<Result<_, _>>()?;
    v.try_into().map_err(|_| "array len mismatch".into())
}

impl SharedGpu {
    pub fn buf<T: PodElement>(&self, data: &[T]) -> Result<MetalBuffer, ErrBox> {
        Ok(self.ctx.buffer_from_slice(data)?)
    }
    pub fn bytes_buf(&self, data: &[u8]) -> Result<MetalBuffer, ErrBox> {
        Ok(self.ctx.buffer_from_bytes(data)?)
    }
    pub fn alloc(&self, bytes: usize) -> Result<MetalBuffer, ErrBox> {
        Ok(self.ctx.alloc_buffer(bytes)?)
    }
    pub fn alloc_f32(&self, n: usize) -> Result<MetalBuffer, ErrBox> {
        self.alloc(n * 4)
    }
    pub fn alloc_u16(&self, n: usize) -> Result<MetalBuffer, ErrBox> {
        self.alloc(n * 2)
    }
    pub fn alloc_u32(&self, n: usize) -> Result<MetalBuffer, ErrBox> {
        self.alloc(n * 4)
    }
    pub fn alloc_f32_n<const N: usize>(&self, n: usize) -> Result<[MetalBuffer; N], ErrBox> {
        try_array(|| self.alloc_f32(n))
    }
    pub fn alloc_u16_n<const N: usize>(&self, n: usize) -> Result<[MetalBuffer; N], ErrBox> {
        try_array(|| self.alloc_u16(n))
    }

    pub fn guarded_f32(&self, vals: &[f32]) -> Result<GuardedBuf, ErrBox> {
        alloc_guarded(&self.ctx, vals, f32::NAN)
    }
    pub fn guarded_bf16(&self, bits: &[u16]) -> Result<GuardedBuf, ErrBox> {
        alloc_guarded(&self.ctx, bits, bf16::NAN.to_bits())
    }
    pub fn guarded_f16(&self, bits: &[u16]) -> Result<GuardedBuf, ErrBox> {
        alloc_guarded(&self.ctx, bits, f16::NAN.to_bits())
    }

    pub fn canary_f32(&self, n: usize) -> Result<CanaryBuf, ErrBox> {
        alloc_canary_out(&self.ctx, n * 4)
    }
    pub fn canary_f32_n<const N: usize>(&self, n: usize) -> Result<[CanaryBuf; N], ErrBox> {
        try_array(|| self.canary_f32(n))
    }
    pub fn canary_u16(&self, n: usize) -> Result<CanaryBuf, ErrBox> {
        alloc_canary_out(&self.ctx, n * 2)
    }
    pub fn canary_u16_n<const N: usize>(&self, n: usize) -> Result<[CanaryBuf; N], ErrBox> {
        try_array(|| self.canary_u16(n))
    }
    pub fn canary_u32(&self, n: usize) -> Result<CanaryBuf, ErrBox> {
        alloc_canary_out(&self.ctx, n * 4)
    }
    pub fn canary_inout(&self, payload: &[u8]) -> Result<CanaryBuf, ErrBox> {
        alloc_canary_inout(&self.ctx, payload)
    }
    pub fn canary_inout_f32(&self, vals: &[f32]) -> Result<CanaryBuf, ErrBox> {
        self.canary_inout(&f32_to_bytes(vals))
    }
    pub fn canary_inout_u16(&self, vals: &[u16]) -> Result<CanaryBuf, ErrBox> {
        self.canary_inout(&u16_to_bytes(vals))
    }

    pub fn run<F: FnOnce(&CommandBatch) -> TestResult>(&self, f: F) -> TestResult {
        let batch = self.ctx.begin_batch()?;
        f(&batch)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    pub fn exec<F: FnOnce(&CommandBatch)>(&self, f: F) -> TestResult {
        let batch = self.ctx.begin_batch()?;
        f(&batch);
        batch.commit_and_wait()?;
        Ok(())
    }

    pub fn conv1d(
        &self,
        b: &CommandBatch,
        (x, w, y): (Slice<'_>, Slice<'_>, Slice<'_>),
        bias: Option<Slice<'_>>,
        d: (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            i32,
            usize,
        ),
    ) {
        self.audio.conv1d_f32(
            b, x, w, bias, y, d.0, d.1, d.2, d.3, d.4, d.5, d.6, d.7, d.8, d.9,
        );
    }
    pub fn dw_conv1d(
        &self,
        b: &CommandBatch,
        (x, w, y): (Slice<'_>, Slice<'_>, Slice<'_>),
        bias: Option<Slice<'_>>,
        d: (usize, usize, usize, usize, usize, usize, usize, i32),
    ) {
        self.audio
            .dw_conv1d_f32(b, x, w, bias, y, d.0, d.1, d.2, d.3, d.4, d.5, d.6, d.7);
    }
    pub fn conv_tr1d(
        &self,
        b: &CommandBatch,
        (x, w, y): (Slice<'_>, Slice<'_>, Slice<'_>),
        bias: Option<Slice<'_>>,
        d: (usize, usize, usize, usize, usize, usize, usize, usize),
    ) {
        self.audio
            .conv_transpose1d_f32(b, x, w, bias, y, d.0, d.1, d.2, d.3, d.4, d.5, d.6, d.7);
    }
    pub fn conv2d(
        &self,
        b: &CommandBatch,
        (x, w, y): (Slice<'_>, Slice<'_>, Slice<'_>),
        bias: Option<Slice<'_>>,
        d: Conv2dDims,
    ) {
        self.audio.conv2d_f32(
            b, x, w, bias, y, d.0, d.1, d.2, d.3, d.4, d.5, d.6, d.7, d.8, d.9, d.10, d.11, d.12,
        );
    }
    pub fn alloc_moated_arena(
        &self,
        cap: usize,
        sizes: &[usize],
        init0: &[u8],
    ) -> Result<(MetalBuffer, Vec<usize>, usize), ErrBox> {
        let arena = ScratchArena::new(&self.ctx, cap)?;
        let mut offs = Vec::with_capacity(sizes.len());
        for &sz in sizes {
            let _m = arena.alloc(GUARD_BYTES)?;
            offs.push(arena.alloc(sz)?);
        }
        let _tail = arena.alloc(GUARD_BYTES)?;
        let used = arena.used_bytes();
        let mut mem = canary_bytes(used);
        mem[offs[0]..offs[0] + sizes[0]].copy_from_slice(init0);
        Ok((self.buf(&mem)?, offs, used))
    }
    pub fn sdpa_full(
        &self,
        b: &CommandBatch,
        (q, k, v, o): (Slice<'_>, Slice<'_>, Slice<'_>, Slice<'_>),
        kb: Option<Slice<'_>>,
        d: (usize, usize, usize, usize, usize, usize, f32),
    ) {
        self.ops
            .sdpa_full_f32(b, q, k, v, kb, o, d.0, d.1, d.2, d.3, d.4, d.5, d.6);
    }
    pub fn sdpa_causal(
        &self,
        b: &CommandBatch,
        (q, k, v, o): (Slice<'_>, Slice<'_>, Slice<'_>, Slice<'_>),
        d: (usize, usize, usize, usize, usize, usize, f32),
    ) {
        self.ops
            .sdpa_causal_kv_f32(b, q, k, v, o, d.0, d.1, d.2, d.3, d.4, d.5, d.6);
    }
    pub fn sdpa_bf16(
        &self,
        b: &CommandBatch,
        (q, k, v, o): (Slice<'_>, Slice<'_>, Slice<'_>, Slice<'_>),
        d: (usize, usize, usize, usize, usize, f32),
    ) {
        self.ops
            .sdpa_full_d64_bf16(b, q, k, v, o, d.0, d.1, d.2, d.3, d.4, d.5);
    }
    pub fn rel_key(
        &self,
        b: &CommandBatch,
        (q, k, v, de, o): (Slice<'_>, Slice<'_>, Slice<'_>, Slice<'_>, Slice<'_>),
        d: (usize, usize, usize, usize, i32, i32, f32),
    ) {
        self.ops
            .rel_key_attn_f32(b, q, k, v, de, None, o, d.0, d.1, d.2, d.3, d.4, d.5, d.6);
    }
    pub fn rel_pos(
        &self,
        b: &CommandBatch,
        (q, k, v, p, u, vp, o): (
            Slice<'_>,
            Slice<'_>,
            Slice<'_>,
            Slice<'_>,
            Slice<'_>,
            Slice<'_>,
            Slice<'_>,
        ),
        kb: Option<Slice<'_>>,
        d: (usize, usize, usize, usize, f32),
    ) {
        self.ops
            .rel_pos_attn_f32(b, q, k, v, p, u, vp, kb, o, d.0, d.1, d.2, d.3, d.4);
    }
    pub fn kaiser_act(
        &self,
        b: &CommandBatch,
        x: Slice<'_>,
        (we, wo, wd, ea, ib): (Slice<'_>, Slice<'_>, Slice<'_>, Slice<'_>, Slice<'_>),
        y: Slice<'_>,
        (bs, t, c): (usize, usize, usize),
    ) {
        self.audio
            .kaiser_act1d_f32(b, x, we, wo, wd, ea, ib, y, bs, t, c);
    }
    pub fn kaiser_up(
        &self,
        b: &CommandBatch,
        x: Slice<'_>,
        (we, wo, ea, ib): (Slice<'_>, Slice<'_>, Slice<'_>, Slice<'_>),
        y: Slice<'_>,
        (bs, t, c): (usize, usize, usize),
    ) {
        self.audio
            .kaiser_upsample_2x_snake_f32(b, x, we, wo, ea, ib, y, bs, t, c);
    }
    pub fn asr_sdpa(
        &self,
        b: &CommandBatch,
        (q, k, v, o): (Slice<'_>, Slice<'_>, Slice<'_>, Slice<'_>),
        mask: Option<Slice<'_>>,
        (bs, lq, lk, h, hd, sc): (usize, usize, usize, usize, usize, f32),
        f16_mode: bool,
    ) {
        if f16_mode {
            self.asr
                .sdpa_full_f16(b, q, k, v, mask, o, bs, lq, lk, h, hd, sc);
        } else {
            self.asr
                .sdpa_full_f32(b, q, k, v, mask, o, bs, lq, lk, h, hd, sc);
        }
    }
    pub fn asr_ctc(
        &self,
        b: &CommandBatch,
        (inp, cols, out): (Slice<'_>, Slice<'_>, Slice<'_>),
        (bs, tt, tf, voc, nc): (usize, usize, usize, usize, usize),
        f16_mode: bool,
    ) {
        if f16_mode {
            self.asr
                .sensevoice_ctc_emissions_f16(b, inp, cols, out, bs, tt, tf, voc, nc);
        } else {
            self.asr
                .sensevoice_ctc_emissions_f32(b, inp, cols, out, bs, tt, tf, voc, nc);
        }
    }

    pub fn run_matmul_f32(
        &self,
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        (m, k, n): (usize, usize, usize),
    ) -> Result<Vec<f32>, ErrBox> {
        let (xb, wb, yb) = (self.buf(x)?, self.buf(w)?, self.alloc_f32(m * n)?);
        let bb = bias.map(|b| self.buf(b)).transpose()?;
        self.exec(|batch| {
            self.ops.matmul_f32(
                batch,
                xb.as_slice(),
                wb.as_slice(),
                bb.as_ref().map(MetalBuffer::as_slice),
                yb.as_slice(),
                m,
                k,
                n,
            );
        })?;
        read_f32(&yb, m * n)
    }

    pub fn canary_conv1d_f32(
        &self,
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        dims: (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            i32,
            usize,
        ),
        label: &str,
    ) -> Result<Vec<f32>, ErrBox> {
        let (xb, wb, out) = (
            self.guarded_f32(x)?,
            self.guarded_f32(w)?,
            self.canary_f32(dims.0 * dims.2 * dims.4)?,
        );
        let bb = bias.map(|bv| self.guarded_f32(bv)).transpose()?;
        self.run(|batch| {
            self.conv1d(
                batch,
                (xb.s()?, wb.s()?, out.s()?),
                bb.as_ref().map(GuardedBuf::s).transpose()?,
                dims,
            );
            Ok(())
        })?;
        out.verify_f32(label)
    }

    pub fn check_all(&self, items: &[(&str, &CanaryBuf)]) -> TestResult {
        for &(tag, buf) in items {
            buf.check(tag)?;
        }
        Ok(())
    }

    pub fn check_all_finite_f32(&self, items: &[(&str, &CanaryBuf)]) -> TestResult {
        for &(tag, buf) in items {
            buf.verify_finite_f32(tag)?;
        }
        Ok(())
    }
}

pub fn pack_q8_f32(
    w_src: &[f32],
    out_dim: usize,
    in_dim: usize,
    gs: usize,
) -> (Vec<u8>, Vec<f32>, Vec<f32>, Vec<f64>) {
    assert_eq!(in_dim % gs, 0);
    let ng = out_dim * (in_dim / gs);
    let (mut wq, mut scales, mut zeros, mut deq) = (
        vec![0_u8; out_dim * in_dim],
        vec![0.0_f32; ng],
        vec![0.0_f32; ng],
        vec![0.0_f64; out_dim * in_dim],
    );
    for g in 0..ng {
        let base = g * gs;
        let (mn, mx) = w_src[base..base + gs]
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| {
                (a.min(v), b.max(v))
            });
        let s = if (mx - mn).abs() < 1e-8 {
            1.0
        } else {
            (mx - mn) / 255.0
        };
        scales[g] = s;
        zeros[g] = mn;
        for i in 0..gs {
            let q = ((w_src[base + i] - mn) / s).round().clamp(0.0, 255.0) as u8;
            wq[base + i] = q;
            deq[base + i] = f64::from(q) * f64::from(s) + f64::from(mn);
        }
    }
    (wq, scales, zeros, deq)
}

pub fn dequant_q8_f64(
    wq: &[u8],
    scales: &[f32],
    zeros: &[f32],
    n: usize,
    k: usize,
    gs: usize,
) -> Vec<f64> {
    let ng = k / gs;
    let mut out = Vec::with_capacity(n * k);
    for c in 0..n {
        for kk in 0..k {
            out.push(
                f64::from(wq[c * k + kk]) * f64::from(scales[c * ng + kk / gs])
                    + f64::from(zeros[c * ng + kk / gs]),
            );
        }
    }
    out
}

pub fn snake_params(ch: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let exp_a = pseudo_f32(ch, seed, 0.5)
        .into_iter()
        .map(f32::exp)
        .collect();
    let inv_b = pseudo_f32(ch, seed + 1, 0.5)
        .into_iter()
        .map(|v| 1.0 / (v.exp() + 1e-6))
        .collect();
    (exp_a, inv_b)
}
