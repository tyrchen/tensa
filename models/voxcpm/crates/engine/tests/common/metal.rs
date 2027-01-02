//! Shared macOS Metal runtime harness, canary/NaN-guarded buffers, and parameterized test runners.

#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use half::bf16;
use tensa_voxcpm::{
    core::{StreamEvent, VoxCpmError, model::metal_vae::MetalAudioVae},
    metal_runtime::{AudioVaeOps, BufferSlice, LinearWeight, MetalBuffer, MetalContext, MetalOps},
};

use super::{
    TestResult, bf16_bytes,
    cpu_ref::{
        assert_bf16_close, assert_f32_close, cpu_affine_quant_gemm_f64, cpu_conv_transpose1d_f64,
        cpu_conv1d_f64, cpu_gemm_bf16_f64,
    },
    det_f32, f32_bytes, pack_mlx_affine_u32, to_bf16, u32_bytes,
};

pub const CANARY_U32: u32 = 0xDEAD_BEEF;
pub const CANARY_BYTES: [u8; 4] = CANARY_U32.to_le_bytes();
pub const DEFAULT_PRE_GUARD: usize = 264; // non-zero, 8-byte aligned, non-256-aligned
pub const DEFAULT_POST_GUARD: usize = 256;

pub struct SharedHarness {
    pub ctx: Arc<MetalContext>,
    pub ops: MetalOps,
    pub vae: AudioVaeOps,
}

pub fn harness() -> &'static SharedHarness {
    static HARNESS: OnceLock<SharedHarness> = OnceLock::new();
    HARNESS.get_or_init(|| {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let ops = MetalOps::new(Arc::clone(&ctx)).expect("MetalOps::new");
        let vae = AudioVaeOps::new(Arc::clone(&ctx)).expect("AudioVaeOps::new");
        SharedHarness { ctx, ops, vae }
    })
}

/// Output buffer wrapped in byte-exact `0xDEADBEEF` pre/post canaries at a non-zero offset.
pub struct CanaryBuf {
    pub buf: MetalBuffer,
    pub pre: usize,
    pub payload: usize,
    pub post: usize,
}

impl CanaryBuf {
    fn fill_canaries(buf: &mut [u8]) {
        for (i, b) in buf.iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
    }

    pub fn new_output(
        ctx: &MetalContext,
        payload_bytes: usize,
        pre: usize,
    ) -> Result<Self, String> {
        let post = DEFAULT_POST_GUARD;
        let mut raw = vec![0u8; pre + payload_bytes + post];
        Self::fill_canaries(&mut raw[..pre]);
        Self::fill_canaries(&mut raw[pre..pre + payload_bytes]);
        Self::fill_canaries(&mut raw[pre + payload_bytes..]);
        let buf = ctx
            .buffer_from_bytes(&raw)
            .map_err(|e| format!("canary alloc failed: {e}"))?;
        Ok(Self {
            buf,
            pre,
            payload: payload_bytes,
            post,
        })
    }

    pub fn new_with_init(
        ctx: &MetalContext,
        init_bytes: &[u8],
        pre: usize,
    ) -> Result<Self, String> {
        let post = DEFAULT_POST_GUARD;
        let payload = init_bytes.len();
        let mut raw = vec![0u8; pre + payload + post];
        Self::fill_canaries(&mut raw[..pre]);
        raw[pre..pre + payload].copy_from_slice(init_bytes);
        Self::fill_canaries(&mut raw[pre + payload..]);
        let buf = ctx
            .buffer_from_bytes(&raw)
            .map_err(|e| format!("canary init alloc failed: {e}"))?;
        Ok(Self {
            buf,
            pre,
            payload,
            post,
        })
    }

    pub fn slice(&self) -> BufferSlice<'_> {
        self.buf
            .subslice(self.pre, self.payload)
            .expect("canary subslice")
    }

    pub fn read_bf16(&self) -> Vec<bf16> {
        assert_eq!(self.payload % 2, 0);
        self.buf
            .read_vec::<bf16>(self.pre, self.payload / 2)
            .expect("read bf16")
    }

    pub fn read_f32(&self) -> Vec<f32> {
        assert_eq!(self.payload % 4, 0);
        self.buf
            .read_vec::<f32>(self.pre, self.payload / 4)
            .expect("read f32")
    }

    pub fn assert_canaries_intact(&self, label: &str) {
        let total = self.pre + self.payload + self.post;
        let bytes = self.buf.read_vec::<u8>(0, total).expect("read all canary");
        for (i, &b) in bytes[..self.pre].iter().enumerate() {
            let expected = CANARY_BYTES[i % 4];
            assert_eq!(
                b, expected,
                "{label}: PRE-GUARD CORRUPTED at byte {i} (pre={}): got 0x{b:02X}, expected \
                 0x{expected:02X}",
                self.pre
            );
        }
        for (i, &b) in bytes[self.pre + self.payload..].iter().enumerate() {
            let expected = CANARY_BYTES[i % 4];
            assert_eq!(
                b, expected,
                "{label}: POST-GUARD CORRUPTED at post byte {i} (payload={}, pre={}): got \
                 0x{b:02X}, expected 0x{expected:02X}",
                self.payload, self.pre
            );
        }
    }
}

/// Read-only input buffer surrounded by NaN sentinels on both sides at a non-zero offset.
pub struct NanGuardedInput {
    pub buf: MetalBuffer,
    pub pre: usize,
    pub payload: usize,
}

impl NanGuardedInput {
    fn from_guarded(ctx: &MetalContext, data_bytes: &[u8], guard_unit: &[u8], pre: usize) -> Self {
        let ulen = guard_unit.len();
        assert_eq!(pre % ulen, 0);
        let post = DEFAULT_POST_GUARD;
        let payload = data_bytes.len();
        let mut raw = vec![0u8; pre + payload + post];
        for chunk in raw[..pre].chunks_exact_mut(ulen) {
            chunk.copy_from_slice(guard_unit);
        }
        raw[pre..pre + payload].copy_from_slice(data_bytes);
        for chunk in raw[pre + payload..].chunks_exact_mut(ulen) {
            chunk.copy_from_slice(guard_unit);
        }
        let buf = ctx.buffer_from_bytes(&raw).expect("nan guarded input");
        Self { buf, pre, payload }
    }

    pub fn from_bf16(ctx: &MetalContext, data: &[bf16], pre: usize) -> Self {
        Self::from_guarded(ctx, &bf16_bytes(data), &bf16::NAN.to_le_bytes(), pre)
    }

    pub fn from_f32(ctx: &MetalContext, data: &[f32], pre: usize) -> Self {
        Self::from_guarded(ctx, &f32_bytes(data), &f32::NAN.to_le_bytes(), pre)
    }

    pub fn from_u32(ctx: &MetalContext, data: &[u32], pre: usize) -> Self {
        Self::from_guarded(ctx, &u32_bytes(data), &[0xFFu8; 4], pre)
    }

    pub fn slice(&self) -> BufferSlice<'_> {
        self.buf
            .subslice(self.pre, self.payload)
            .expect("input subslice")
    }
}

/// Parameterized canary + FP64-oracle check for dense BF16 linear.
pub fn run_canary_linear_bf16(
    m: usize,
    k: usize,
    n: usize,
    with_bias: bool,
    pre_in: usize,
    pre_out: usize,
    scale_x: f32,
    scale_w: f32,
    seed_x: u64,
    seed_w: u64,
    seed_b: u64,
    tol: f64,
    label: &str,
) -> TestResult {
    let h = harness();
    let x = to_bf16(&det_f32(m * k, scale_x, seed_x));
    let w = to_bf16(&det_f32(n * k, scale_w, seed_w));
    let b = to_bf16(&det_f32(n, 0.2, seed_b));
    let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, pre_in);
    let y_out = CanaryBuf::new_output(&h.ctx, m * n * 2, pre_out)?;
    let lw = LinearWeight::Bf16 {
        weight: h.ctx.buffer_from_slice(&w)?,
        bias: with_bias.then(|| h.ctx.buffer_from_slice(&b)).transpose()?,
        in_features: k,
        out_features: n,
    };
    let batch = h.ctx.begin_batch()?;
    h.ops.linear(&batch, x_in.slice(), &lw, y_out.slice(), m)?;
    batch.commit_and_wait()?;
    y_out.assert_canaries_intact(label);
    let exp = cpu_gemm_bf16_f64(&x, &w, with_bias.then_some(&b), m, k, n);
    assert_bf16_close(&y_out.read_bf16(), &exp, tol, label);
    Ok(())
}

/// Parameterized canary + FP64-oracle check for affine Q4/Q8 quantized linear.
pub fn run_canary_linear_affine(
    m: usize,
    k: usize,
    n: usize,
    bits: usize,
    group_size: usize,
    with_bias: bool,
    pre_in: usize,
    pre_out: usize,
    scale_x: f32,
    scale_sc: f32,
    seed_base: u64,
    pack_seed: usize,
    tol: f64,
    label: &str,
) -> TestResult {
    let h = harness();
    let ng = k / group_size;
    let x = to_bf16(&det_f32(m * k, scale_x, seed_base));
    let scales = to_bf16(&det_f32(n * ng, scale_sc, seed_base + 10));
    let biases = to_bf16(&det_f32(n * ng, 0.15, seed_base + 20));
    let bias = to_bf16(&det_f32(n, 0.1, seed_base + 30));
    let (wq, raw_q) = pack_mlx_affine_u32(n, k, bits, pack_seed);
    let lw = LinearWeight::AffineQuantized {
        weight: h.ctx.buffer_from_bytes(&wq)?,
        scales: h.ctx.buffer_from_slice(&scales)?,
        biases: h.ctx.buffer_from_slice(&biases)?,
        bias: with_bias
            .then(|| h.ctx.buffer_from_slice(&bias))
            .transpose()?,
        in_features: k,
        out_features: n,
        group_size,
        bits,
    };
    let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, pre_in);
    let y_out = CanaryBuf::new_output(&h.ctx, m * n * 2, pre_out)?;
    let batch = h.ctx.begin_batch()?;
    h.ops.linear(&batch, x_in.slice(), &lw, y_out.slice(), m)?;
    batch.commit_and_wait()?;
    y_out.assert_canaries_intact(label);
    let exp = cpu_affine_quant_gemm_f64(
        &x,
        &raw_q,
        &scales,
        &biases,
        with_bias.then_some(&bias),
        m,
        k,
        n,
        group_size,
    );
    assert_bf16_close(&y_out.read_bf16(), &exp, tol, label);
    Ok(())
}

/// Parameterized future-KV NaN isolation check for causal `sdpa_causal_gqa_bf16`.
pub fn run_poison_sdpa_causal_future_kv(
    h_q: usize,
    h_kv: usize,
    hd: usize,
    l_q: usize,
    q_offset: usize,
    cut: usize,
    total_kv: usize,
    seed_base: u64,
    label: &str,
) -> TestResult {
    let h = harness();
    let scale = 1.0 / (hd as f32).sqrt();
    let q = to_bf16(&det_f32(l_q * h_q * hd, 0.5, seed_base));
    let k_clean = to_bf16(&det_f32(total_kv * h_kv * hd, 0.5, seed_base + 1));
    let v_clean = to_bf16(&det_f32(total_kv * h_kv * hd, 0.5, seed_base + 2));

    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    for t in (cut + 1)..total_kv {
        k_poison[t * h_kv * hd..(t + 1) * h_kv * hd].fill(bf16::NAN);
        v_poison[t * h_kv * hd..(t + 1) * h_kv * hd].fill(bf16::NAN);
    }

    let q_in = NanGuardedInput::from_bf16(&h.ctx, &q, DEFAULT_PRE_GUARD);
    let kc_clean = h.ctx.buffer_from_slice(&k_clean)?;
    let vc_clean = h.ctx.buffer_from_slice(&v_clean)?;
    let kc_poison = h.ctx.buffer_from_slice(&k_poison)?;
    let vc_poison = h.ctx.buffer_from_slice(&v_poison)?;
    let out_clean = CanaryBuf::new_output(&h.ctx, l_q * h_q * hd * 2, DEFAULT_PRE_GUARD)?;
    let out_poison = CanaryBuf::new_output(&h.ctx, l_q * h_q * hd * 2, DEFAULT_PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.sdpa_causal_gqa_bf16(
        &batch,
        q_in.slice(),
        &kc_clean,
        &vc_clean,
        out_clean.slice(),
        l_q,
        total_kv,
        q_offset,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    h.ops.sdpa_causal_gqa_bf16(
        &batch,
        q_in.slice(),
        &kc_poison,
        &vc_poison,
        out_poison.slice(),
        l_q,
        total_kv,
        q_offset,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    batch.commit_and_wait()?;
    out_clean.assert_canaries_intact(&format!("{label}_clean"));
    out_poison.assert_canaries_intact(&format!("{label}_poison"));

    let check_rows = if l_q == 1 { 1 } else { cut + 1 };
    let c_vals = out_clean.read_bf16();
    let p_vals = out_poison.read_bf16();
    for i in 0..(check_rows * h_q * hd) {
        assert_eq!(
            p_vals[i].to_bits(),
            c_vals[i].to_bits(),
            "{label}: causal future KV NaN leaked at element {i}"
        );
    }
    Ok(())
}

/// Parameterized batch-NaN isolation check for bidirectional `sdpa_full_bf16`.
pub fn run_poison_sdpa_full_batch(
    batch_n: usize,
    seq_len: usize,
    h_q: usize,
    h_kv: usize,
    hd: usize,
    poison_batch: usize,
    pre: usize,
    seed_base: u64,
    label: &str,
) -> TestResult {
    let h = harness();
    let scale = 1.0 / (hd as f32).sqrt();
    let q_b = seq_len * h_q * hd;
    let kv_b = seq_len * h_kv * hd;
    let q_clean = to_bf16(&det_f32(batch_n * q_b, 0.5, seed_base));
    let k_clean = to_bf16(&det_f32(batch_n * kv_b, 0.5, seed_base + 1));
    let v_clean = to_bf16(&det_f32(batch_n * kv_b, 0.5, seed_base + 2));

    let mut q_poison = q_clean.clone();
    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    q_poison[poison_batch * q_b..(poison_batch + 1) * q_b].fill(bf16::NAN);
    k_poison[poison_batch * kv_b..(poison_batch + 1) * kv_b].fill(bf16::NAN);
    v_poison[poison_batch * kv_b..(poison_batch + 1) * kv_b].fill(bf16::NAN);

    let out_clean = CanaryBuf::new_output(&h.ctx, batch_n * q_b * 2, pre)?;
    let out_poison = CanaryBuf::new_output(&h.ctx, batch_n * q_b * 2, pre)?;
    let qc = h.ctx.buffer_from_slice(&q_clean)?;
    let kc = h.ctx.buffer_from_slice(&k_clean)?;
    let vc = h.ctx.buffer_from_slice(&v_clean)?;
    let qp = h.ctx.buffer_from_slice(&q_poison)?;
    let kp = h.ctx.buffer_from_slice(&k_poison)?;
    let vp = h.ctx.buffer_from_slice(&v_poison)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.sdpa_full_bf16(
        &batch,
        qc.as_slice(),
        kc.as_slice(),
        vc.as_slice(),
        out_clean.slice(),
        batch_n,
        seq_len,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    h.ops.sdpa_full_bf16(
        &batch,
        qp.as_slice(),
        kp.as_slice(),
        vp.as_slice(),
        out_poison.slice(),
        batch_n,
        seq_len,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    batch.commit_and_wait()?;
    out_poison.assert_canaries_intact(label);

    let clean_batch = 1 - poison_batch;
    let c_vals = out_clean.read_bf16();
    let p_vals = out_poison.read_bf16();
    for i in (clean_batch * q_b)..((clean_batch + 1) * q_b) {
        assert_eq!(
            p_vals[i].to_bits(),
            c_vals[i].to_bits(),
            "{label}: batch-{poison_batch} NaN leaked into batch-{clean_batch} at element {i}"
        );
    }
    Ok(())
}

/// Parameterized batch-1 NaN isolation check for `cfm_cfg_euler_step`.
pub fn run_poison_cfm_cfg_batch1(
    count: usize,
    cfg: f32,
    dt: f32,
    zero_star: bool,
    seed_base: u64,
    label: &str,
) -> TestResult {
    let h = harness();
    let batch_n = 2;
    let x_clean = det_f32(batch_n * count, 1.0, seed_base);
    let pos_clean = to_bf16(&det_f32(batch_n * count, 0.7, seed_base + 1));
    let neg_clean = to_bf16(&det_f32(batch_n * count, 0.6, seed_base + 2));

    let mut x_poison = x_clean.clone();
    let mut pos_poison = pos_clean.clone();
    let mut neg_poison = neg_clean.clone();
    x_poison[count..].fill(f32::NAN);
    pos_poison[count..].fill(bf16::NAN);
    neg_poison[count..].fill(bf16::NAN);

    let xc = CanaryBuf::new_with_init(&h.ctx, &f32_bytes(&x_clean), DEFAULT_PRE_GUARD)?;
    let xp = CanaryBuf::new_with_init(&h.ctx, &f32_bytes(&x_poison), DEFAULT_PRE_GUARD)?;
    let pc = h.ctx.buffer_from_slice(&pos_clean)?;
    let nc = h.ctx.buffer_from_slice(&neg_clean)?;
    let pp = h.ctx.buffer_from_slice(&pos_poison)?;
    let np = h.ctx.buffer_from_slice(&neg_poison)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.cfm_cfg_euler_step(
        &batch,
        xc.slice(),
        pc.as_slice(),
        nc.as_slice(),
        batch_n,
        count,
        cfg,
        dt,
        zero_star,
    )?;
    h.ops.cfm_cfg_euler_step(
        &batch,
        xp.slice(),
        pp.as_slice(),
        np.as_slice(),
        batch_n,
        count,
        cfg,
        dt,
        zero_star,
    )?;
    batch.commit_and_wait()?;
    xp.assert_canaries_intact(label);

    let c_vals = xc.read_f32();
    let p_vals = xp.read_f32();
    for i in 0..count {
        assert_eq!(
            p_vals[i].to_bits(),
            c_vals[i].to_bits(),
            "{label}: batch-1 NaN leaked into batch-0 at {i}"
        );
    }
    Ok(())
}

/// Parameterized canary + FP64-oracle check for `AudioVaeOps::conv1d_f32`.
pub fn run_canary_vae_conv1d(
    t_in: usize,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    dil: usize,
    groups: usize,
    with_bias: bool,
    scale_x: f32,
    scale_w: f32,
    seed_x: u64,
    seed_w: u64,
    seed_b: u64,
    tol: f64,
    label: &str,
) -> TestResult {
    let h = harness();
    let eff_k = (k - 1) * dil + 1;
    let t_out = (t_in - eff_k) / stride + 1;
    let x = det_f32(t_in * c_in, scale_x, seed_x);
    let w = det_f32(c_out * k * (c_in / groups), scale_w, seed_w);
    let bias = det_f32(c_out, 0.25, seed_b);

    let x_in = NanGuardedInput::from_f32(&h.ctx, &x, DEFAULT_PRE_GUARD);
    let w_buf = h.ctx.buffer_from_slice(&w)?;
    let b_buf = h.ctx.buffer_from_slice(&bias)?;
    let y_out = CanaryBuf::new_output(&h.ctx, t_out * c_out * 4, DEFAULT_PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    let got_t = h.vae.conv1d_f32(
        &batch,
        x_in.slice(),
        &w_buf,
        with_bias.then_some(&b_buf),
        y_out.slice(),
        t_in,
        c_in,
        c_out,
        k,
        stride,
        dil,
        groups,
    )?;
    assert_eq!(got_t, t_out);
    batch.commit_and_wait()?;
    y_out.assert_canaries_intact(label);

    let exp = cpu_conv1d_f64(
        &x,
        &w,
        with_bias.then_some(&bias),
        t_in,
        c_in,
        c_out,
        k,
        stride,
        dil,
        groups,
    );
    assert_f32_close(&y_out.read_f32(), &exp, tol, label);
    Ok(())
}

/// Parameterized canary + FP64-oracle check for `AudioVaeOps::conv_transpose1d_f32`.
pub fn run_canary_vae_conv_transpose1d(
    t_in: usize,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    left_skip: usize,
    take_len: usize,
    with_bias: bool,
    scale_x: f32,
    scale_w: f32,
    seed_x: u64,
    seed_w: u64,
    seed_b: u64,
    tol: f64,
    label: &str,
) -> TestResult {
    let h = harness();
    let x = det_f32(t_in * c_in, scale_x, seed_x);
    let w = det_f32(c_out * k * c_in, scale_w, seed_w);
    let bias = det_f32(c_out, 0.25, seed_b);

    let x_in = NanGuardedInput::from_f32(&h.ctx, &x, DEFAULT_PRE_GUARD);
    let w_buf = h.ctx.buffer_from_slice(&w)?;
    let b_buf = h.ctx.buffer_from_slice(&bias)?;
    let y_out = CanaryBuf::new_output(&h.ctx, take_len * c_out * 4, DEFAULT_PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.vae.conv_transpose1d_f32(
        &batch,
        x_in.slice(),
        &w_buf,
        with_bias.then_some(&b_buf),
        y_out.slice(),
        t_in,
        take_len,
        left_skip,
        c_in,
        c_out,
        k,
        stride,
    )?;
    batch.commit_and_wait()?;
    y_out.assert_canaries_intact(label);

    let exp = cpu_conv_transpose1d_f64(
        &x,
        &w,
        with_bias.then_some(&bias),
        t_in,
        take_len,
        left_skip,
        c_in,
        c_out,
        k,
        stride,
    );
    assert_f32_close(&y_out.read_f32(), &exp, tol, label);
    Ok(())
}

/// Assert that stateful streaming `MetalAudioVae` decoding across `chunk_sizes` matches batch
/// `vae.decode` within `1e-4`.
pub fn assert_streaming_vae_matches_batch(
    vae: &MetalAudioVae,
    latents: &[f32],
    total_frames: usize,
    chunk_sizes: &[usize],
) -> TestResult {
    let batch = vae.decode(latents, total_frames)?;
    assert_eq!(batch.len(), total_frames * vae.decode_chunk_size);
    assert!(
        batch
            .iter()
            .all(|v| v.is_finite() && (-1.01..=1.01).contains(v))
    );

    let mut decoder = vae.streaming_decoder();
    let mut streamed = Vec::with_capacity(batch.len());
    let mut off = 0_usize;
    let mut idx = 0_usize;
    while off < total_frames {
        let take = chunk_sizes[idx % chunk_sizes.len()].min(total_frames - off);
        let slice = &latents[off * 8..(off + take) * 8];
        streamed.extend(decoder.decode_chunk(slice, take)?);
        off += take;
        idx += 1;
    }
    assert_eq!(streamed.len(), batch.len());
    let max_err = batch
        .iter()
        .zip(&streamed)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err < 1e-4,
        "streaming AudioVAE diverged for chunk schedule {chunk_sizes:?}: max_err={max_err}"
    );
    Ok(())
}

/// Drain a `StreamEvent` channel until `Done`, returning concatenated PCM samples and `got_done`.
pub async fn drain_stream_pcm(
    rx: &mut tokio::sync::mpsc::Receiver<StreamEvent>,
) -> Result<(Vec<f32>, bool), VoxCpmError> {
    let mut out = Vec::new();
    let mut got_done = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Chunk(c) => out.extend_from_slice(&c.samples),
            StreamEvent::Done(_) => got_done = true,
            StreamEvent::Error(err) => return Err(err),
        }
    }
    Ok((out, got_done))
}
