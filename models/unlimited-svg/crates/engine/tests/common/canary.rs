//! macOS Metal `0xDEADBEEF` OOB canary buffers, NaN-moat inputs, and guarded kernel runners.

#![forbid(unsafe_code)]

use half::bf16;
use tensa_unlimited_svg::{
    core::Precision,
    metal_runtime::{BufferView, CommandBatch, DeviceBuffer, MetalBuffer, MetalContext, ops},
};

use super::{
    TestRes, TestResult, bf16_bytes, det_bf16, f32_bytes,
    metal::{AttnCfg, MoeCfg, MoeWeights, run_batch},
    u32_bytes,
};

pub const CANARY_BYTES: [u8; 4] = 0xDEAD_BEEFu32.to_le_bytes();
pub const PRE_GUARD: usize = 264;
pub const POST_GUARD: usize = 256;

fn fill_pat(slice: &mut [u8], pat: &[u8]) {
    for (i, b) in slice.iter_mut().enumerate() {
        *b = pat[i % pat.len()];
    }
}

fn alloc_guarded(
    c: &MetalContext,
    payload: usize,
    init: Option<&[u8]>,
    guard: &[u8],
    pre: usize,
) -> Result<MetalBuffer, String> {
    let mut raw = vec![0u8; pre + payload + POST_GUARD];
    fill_pat(&mut raw[..pre], guard);
    match init {
        Some(src) => raw[pre..pre + payload].copy_from_slice(src),
        None => fill_pat(&mut raw[pre..pre + payload], guard),
    }
    fill_pat(&mut raw[pre + payload..], guard);
    c.buffer_from_slice(&raw)
        .map_err(|e| format!("guarded alloc: {e}"))
}

pub struct CanaryBuf {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
}

impl CanaryBuf {
    pub fn bf16_out(c: &MetalContext, len: usize, pre: usize) -> Result<Self, String> {
        Ok(Self {
            buf: alloc_guarded(c, len * 2, None, &CANARY_BYTES, pre)?,
            pre,
            payload: len * 2,
        })
    }
    pub fn f32_out(c: &MetalContext, len: usize, pre: usize) -> Result<Self, String> {
        Ok(Self {
            buf: alloc_guarded(c, len * 4, None, &CANARY_BYTES, pre)?,
            pre,
            payload: len * 4,
        })
    }
    pub fn u32_out(c: &MetalContext, len: usize, pre: usize) -> Result<Self, String> {
        Self::f32_out(c, len, pre)
    }
    pub fn bf16_init(c: &MetalContext, data: &[bf16], pre: usize) -> Result<Self, String> {
        let bytes = bf16_bytes(data);
        let payload = bytes.len();
        Ok(Self {
            buf: alloc_guarded(c, payload, Some(&bytes), &CANARY_BYTES, pre)?,
            pre,
            payload,
        })
    }
    pub fn view(&self) -> BufferView<'_> {
        self.buf.slice(self.pre, self.payload).expect("canary view")
    }
    fn read_chunks<const N: usize, T>(&self, f: fn([u8; N]) -> T) -> Vec<T> {
        let b = &self.buf.as_bytes().expect("as_bytes")[self.pre..self.pre + self.payload];
        b.as_chunks::<N>().0.iter().map(|&ch| f(ch)).collect()
    }
    pub fn read_bf16(&self) -> Vec<bf16> {
        self.read_chunks::<2, _>(bf16::from_le_bytes)
    }
    pub fn read_f32(&self) -> Vec<f32> {
        self.read_chunks::<4, _>(f32::from_le_bytes)
    }
    pub fn read_u32(&self) -> Vec<u32> {
        self.read_chunks::<4, _>(u32::from_le_bytes)
    }
    pub fn assert_canaries_intact(&self, label: &str) {
        let bytes = self.buf.as_bytes().expect("as_bytes");
        let end = self.pre + self.payload;
        for (region, slice) in [
            ("PRE-GUARD", &bytes[..self.pre]),
            ("POST-GUARD", &bytes[end..end + POST_GUARD]),
        ] {
            for (i, &b) in slice.iter().enumerate() {
                let exp = CANARY_BYTES[i % 4];
                assert_eq!(
                    b, exp,
                    "{label}: {region} corrupted at byte {i}: 0x{b:02X} != 0x{exp:02X}"
                );
            }
        }
    }
}

pub fn assert_canaries(pairs: &[(&str, &CanaryBuf)]) {
    for (label, buf) in pairs {
        buf.assert_canaries_intact(label);
    }
}

pub struct NanInput {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
}

impl NanInput {
    fn from_bytes(c: &MetalContext, data: &[u8], guard: &[u8], pre: usize) -> Self {
        let payload = data.len();
        let buf = alloc_guarded(c, payload, Some(data), guard, pre).expect("nan input");
        Self { buf, pre, payload }
    }
    pub fn from_bf16(c: &MetalContext, data: &[bf16], pre: usize) -> Self {
        Self::from_bytes(c, &bf16_bytes(data), &bf16::NAN.to_le_bytes(), pre)
    }
    pub fn from_f32(c: &MetalContext, data: &[f32], pre: usize) -> Self {
        Self::from_bytes(c, &f32_bytes(data), &f32::NAN.to_le_bytes(), pre)
    }
    pub fn from_u32(c: &MetalContext, data: &[u32], pre: usize) -> Self {
        Self::from_bytes(c, &u32_bytes(data), &[0xFF], pre)
    }
    pub fn det_bf16(
        c: &MetalContext,
        seed: u64,
        len: usize,
        scale: f32,
        pre: usize,
    ) -> (Vec<bf16>, Self) {
        let data = det_bf16(seed, len, scale);
        let inp = Self::from_bf16(c, &data, pre);
        (data, inp)
    }
    pub fn view(&self) -> BufferView<'_> {
        self.buf.slice(self.pre, self.payload).expect("input view")
    }
}

fn run_vocab_canary<F>(c: &MetalContext, logits: &[bf16], tag: &str, f: F) -> TestRes<u32>
where
    F: FnOnce(&mut CommandBatch, [BufferView<'_>; 4]) -> TestResult,
{
    let li = NanInput::from_bf16(c, logits, PRE_GUARD);
    let bv = CanaryBuf::f32_out(c, 256, 128)?;
    let bi = CanaryBuf::u32_out(c, 256, 256)?;
    let out = CanaryBuf::u32_out(c, 1, PRE_GUARD)?;
    run_batch(c, |b| f(b, [li.view(), bv.view(), bi.view(), out.view()]))?;
    assert_canaries(&[
        (&format!("{tag}.bv"), &bv),
        (&format!("{tag}.bi"), &bi),
        (&format!("{tag}.out"), &out),
    ]);
    Ok(out.read_u32()[0])
}

pub fn run_topp_canary(
    c: &MetalContext,
    logits: &[bf16],
    temp: f32,
    top_p: f32,
    u: f32,
) -> TestRes<u32> {
    run_vocab_canary(c, logits, "topp", |b, v| {
        ops::sample_top_p_bf16(c, b, v[0], v[1], v[2], v[3], logits.len(), temp, top_p, u)?;
        Ok(())
    })
}

pub fn run_argmax_canary(c: &MetalContext, logits: &[bf16]) -> TestRes<u32> {
    run_vocab_canary(c, logits, "argmax", |b, v| {
        ops::argmax_bf16(c, b, v[0], v[1], v[2], v[3], logits.len())?;
        Ok(())
    })
}

pub fn poison_head(
    k: &[bf16],
    v: &[bf16],
    seq: usize,
    dim: usize,
    head: usize,
    hd: usize,
) -> (Vec<bf16>, Vec<bf16>) {
    let (mut kp, mut vp) = (k.to_vec(), v.to_vec());
    for t in 0..seq {
        let off = t * dim + head * hd;
        kp[off..off + hd].fill(bf16::NAN);
        vp[off..off + hd].fill(bf16::NAN);
    }
    (kp, vp)
}

/// Reusable NaN-moat clean-vs-poisoned KV fixture for both causal and Split-KV parity checks.
pub struct PoisonAttnCase<'a> {
    c: &'a MetalContext,
    cfg: AttnCfg,
    qi: NanInput,
    kc: NanInput,
    vc: NanInput,
    kp: NanInput,
    vp: NanInput,
}

impl<'a> PoisonAttnCase<'a> {
    pub fn new(
        c: &'a MetalContext,
        cfg: AttnCfg,
        q: &[bf16],
        kv_c: (&[bf16], &[bf16]),
        kv_p: (&[bf16], &[bf16]),
    ) -> Self {
        Self {
            c,
            cfg,
            qi: NanInput::from_bf16(c, q, PRE_GUARD),
            kc: NanInput::from_bf16(c, kv_c.0, 136),
            vc: NanInput::from_bf16(c, kv_c.1, 200),
            kp: NanInput::from_bf16(c, kv_p.0, 136),
            vp: NanInput::from_bf16(c, kv_p.1, 200),
        }
    }

    pub fn causal(&self, s: usize, pos_off: usize, tag: &str) -> TestRes<(Vec<bf16>, Vec<bf16>)> {
        let oc = CanaryBuf::bf16_out(self.c, s * self.cfg.dim(), PRE_GUARD)?;
        let op = CanaryBuf::bf16_out(self.c, s * self.cfg.dim(), PRE_GUARD)?;
        run_batch(self.c, |b| {
            self.cfg.causal(
                self.c,
                b,
                [self.qi.view(), self.kc.view(), self.vc.view(), oc.view()],
                s,
                pos_off,
            )?;
            self.cfg.causal(
                self.c,
                b,
                [self.qi.view(), self.kp.view(), self.vp.view(), op.view()],
                s,
                pos_off,
            )
        })?;
        assert_canaries(&[(&format!("{tag}.c"), &oc), (&format!("{tag}.p"), &op)]);
        Ok((oc.read_bf16(), op.read_bf16()))
    }

    pub fn split_kv(
        &self,
        kv_len: usize,
        splits: usize,
        tag: &str,
    ) -> TestRes<(Vec<bf16>, Vec<bf16>)> {
        let alloc = || -> Result<[CanaryBuf; 4], String> {
            Ok([
                CanaryBuf::f32_out(self.c, self.cfg.nh * splits * self.cfg.hd, 128)?,
                CanaryBuf::f32_out(self.c, self.cfg.nh * splits, 200)?,
                CanaryBuf::f32_out(self.c, self.cfg.nh * splits, 256)?,
                CanaryBuf::bf16_out(self.c, self.cfg.dim(), PRE_GUARD)?,
            ])
        };
        let (sc, sp) = (alloc()?, alloc()?);
        run_batch(self.c, |b| {
            ops::decode_flash_attn_split_kv(
                self.c,
                b,
                self.qi.view(),
                self.kc.view(),
                self.vc.view(),
                sc[0].view(),
                sc[1].view(),
                sc[2].view(),
                sc[3].view(),
                kv_len,
                self.cfg.nh,
                self.cfg.hd,
                splits,
            )?;
            ops::decode_flash_attn_split_kv(
                self.c,
                b,
                self.qi.view(),
                self.kp.view(),
                self.vp.view(),
                sp[0].view(),
                sp[1].view(),
                sp[2].view(),
                sp[3].view(),
                kv_len,
                self.cfg.nh,
                self.cfg.hd,
                splits,
            )?;
            Ok(())
        })?;
        assert_canaries(&[
            (&format!("{tag}.po"), &sp[0]),
            (&format!("{tag}.pm"), &sp[1]),
            (&format!("{tag}.pl"), &sp[2]),
            (&format!("{tag}.out"), &sp[3]),
        ]);
        Ok((sc[3].read_bf16(), sp[3].read_bf16()))
    }
}

pub type CanaryMoeOut = (Vec<bf16>, Option<Vec<bf16>>);

pub fn run_canary_moe(
    c: &MetalContext,
    seed: u64,
    cfg: MoeCfg,
    prec: Precision,
    with_grouped: bool,
) -> TestRes<CanaryMoeOut> {
    let (_, xi) = NanInput::det_bf16(c, seed, cfg.s * cfg.d, 0.4, PRE_GUARD);
    let (_, rwi) = NanInput::det_bf16(c, seed + 1, cfg.e * cfg.d, 0.4, 136);
    let gw = det_bf16(seed + 2, cfg.e * cfg.inter * cfg.d, 0.2);
    let uw = det_bf16(seed + 3, cfg.e * cfg.inter * cfg.d, 0.2);
    let dw = det_bf16(seed + 4, cfg.e * cfg.d * cfg.inter, 0.2);
    let (_, shi) = NanInput::det_bf16(c, seed + 5, cfg.s * cfg.d, 0.3, 200);
    let h0 = det_bf16(seed + 6, cfg.s * cfg.d, 0.3);

    let w = MoeWeights::from_bf16(c, cfg, &gw, &uw, &dw, prec)?;
    let idx_o = CanaryBuf::u32_out(c, cfg.s * cfg.top_k, 128)?;
    let w_o = CanaryBuf::f32_out(c, cfg.s * cfg.top_k, 256)?;
    let inter_dec = CanaryBuf::bf16_out(c, cfg.s * cfg.top_k * cfg.inter, PRE_GUARD)?;
    let hid_dec = CanaryBuf::bf16_init(c, &h0, PRE_GUARD)?;

    let grp = if with_grouped {
        Some([
            CanaryBuf::bf16_init(c, &h0, PRE_GUARD)?,
            CanaryBuf::u32_out(c, cfg.e + 1, 128)?,
            CanaryBuf::u32_out(c, cfg.s * cfg.top_k, 200)?,
            CanaryBuf::u32_out(c, cfg.s * cfg.top_k, 256)?,
            CanaryBuf::bf16_out(c, cfg.s * cfg.top_k * cfg.d, PRE_GUARD)?,
            CanaryBuf::bf16_out(c, cfg.s * cfg.top_k * cfg.inter, 136)?,
        ])
    } else {
        None
    };

    run_batch(c, |b| {
        cfg.run_decode(
            c,
            b,
            &w,
            [
                xi.view(),
                rwi.view(),
                idx_o.view(),
                w_o.view(),
                inter_dec.view(),
                shi.view(),
                hid_dec.view(),
            ],
        )?;
        if let Some(g) = &grp {
            cfg.run_grouped(
                c,
                b,
                &w,
                [xi.view(), idx_o.view(), w_o.view(), shi.view(), g[0].view()],
                [
                    g[1].view(),
                    g[2].view(),
                    g[3].view(),
                    g[4].view(),
                    g[5].view(),
                ],
            )?;
        }
        Ok(())
    })?;

    assert_canaries(&[
        (&format!("moe_dec_i_{prec:?}"), &inter_dec),
        (&format!("moe_dec_h_{prec:?}"), &hid_dec),
    ]);
    let grp_out = grp.map(|g| {
        assert_canaries(&[
            (&format!("moe_g_off_{prec:?}"), &g[1]),
            (&format!("moe_g_srt_{prec:?}"), &g[2]),
            (&format!("moe_g_inv_{prec:?}"), &g[3]),
            (&format!("moe_g_x_{prec:?}"), &g[4]),
            (&format!("moe_g_i_{prec:?}"), &g[5]),
            (&format!("moe_g_h_{prec:?}"), &g[0]),
        ]);
        g[0].read_bf16()
    });
    Ok((hid_dec.read_bf16(), grp_out))
}
