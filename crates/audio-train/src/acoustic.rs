//! Pure-Rust GPU `AcousticMini` full-context bidirectional Transformer acoustic model
//! (`clade:RFC-146`, `clade:DES-481`).
//!
//! 100% architecturally and numerically isomorphic to `train_tierc.py::AcousticMini`:
//! - `vocab=179`, `d=192`, `heads=4`, `head_dim=48`, `ffn=512`, `n_enc=4`, `n_dec=4`, `n_mel=80`
//! - Pre-RMSNorm + RoPE + SwiGLU + FullBidir SDPA
//! - 2-layer Conv1d(k=3) Duration Predictor + LengthRegulator + 2-domain embedding (0=synth,
//!   1=studio)
#![forbid(unsafe_code)]

use rand::{Rng, SeedableRng, rngs::StdRng};
use safetensors::SafeTensors;
use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{Im2Col1dParams, LengthRegParams, SharedAudioOps};

use crate::{
    error::Result,
    param::{GpuParam, read_f32_tensor},
    spectral::N_MEL,
};

/// Configuration for [`AcousticMini`].
#[derive(Debug, Clone, Copy)]
pub struct AcousticConfig {
    /// Phoneme vocabulary size (`179`).
    pub vocab: usize,
    /// Model hidden width (`192`).
    pub dim: usize,
    /// Number of attention heads (`4`).
    pub heads: usize,
    /// SwiGLU FFN intermediate width (`512`).
    pub ffn: usize,
    /// Number of encoder Transformer blocks (`4`).
    pub n_enc: usize,
    /// Number of decoder Transformer blocks (`4`).
    pub n_dec: usize,
    /// Output Mel bin count (`80`).
    pub n_mel: usize,
}

impl Default for AcousticConfig {
    fn default() -> Self {
        Self {
            vocab: 179,
            dim: 192,
            heads: 4,
            ffn: 512,
            n_enc: 4,
            n_dec: 4,
            n_mel: N_MEL,
        }
    }
}

/// One Pre-RMSNorm + RoPE + SwiGLU + FullBidir SDPA Transformer block.
#[derive(Debug)]
pub struct BiTransformerBlock<B: Backend> {
    /// Pre-attention RMSNorm weight `[dim]`.
    pub norm1_w: GpuParam<B>,
    /// Fused QKV projection `[3*dim, dim]`.
    pub qkv_w: GpuParam<B>,
    /// Output projection `[dim, dim]`.
    pub proj_w: GpuParam<B>,
    /// Pre-FFN RMSNorm weight `[dim]`.
    pub norm2_w: GpuParam<B>,
    /// SwiGLU gate projection `[ffn, dim]`.
    pub w_gate: GpuParam<B>,
    /// SwiGLU up projection `[ffn, dim]`.
    pub w_up: GpuParam<B>,
    /// SwiGLU down projection `[dim, ffn]`.
    pub w_down: GpuParam<B>,
}

/// Reusable GPU scratch buffers for a Transformer stack (grown lazily by `max_rows`).
struct TfStackPool<B: Backend> {
    cap_rows: usize,
    cap_bht: usize,
    x_bufs: Vec<B::Buffer>,
    scratch_qkv: B::Buffer,
    scratch_qraw: B::Buffer,
    scratch_kraw: B::Buffer,
    scratch_ffnout: B::Buffer,
    caches: Vec<TfCache<B>>,
    // Backward scratch (reused across all layers)
    b_dcur: B::Buffer,
    b_dswig: B::Buffer,
    b_dgate: B::Buffer,
    b_dup: B::Buffer,
    b_dn2: B::Buffer,
    b_dattn: B::Buffer,
    b_dbuf: B::Buffer,
    b_dq_rot: B::Buffer,
    b_dk_rot: B::Buffer,
    b_dv: B::Buffer,
    b_dq: B::Buffer,
    b_dk: B::Buffer,
    b_dqkv: B::Buffer,
    b_dn1: B::Buffer,
}

impl<B: Backend> TfStackPool<B> {
    fn alloc(
        dev: &B,
        n_blocks: usize,
        cap_rows: usize,
        cap_bht: usize,
        d: usize,
        ffn: usize,
    ) -> Result<Self> {
        let z = |n: usize| dev.buffer_from_slice(&vec![0.0f32; n.max(1)]);
        let mut x_bufs = Vec::with_capacity(n_blocks + 1);
        for _ in 0..=n_blocks {
            x_bufs.push(z(cap_rows * d)?);
        }
        let mut caches = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            caches.push(TfCache {
                n1_rstd: z(cap_rows)?,
                n1_out: z(cap_rows * d)?,
                q_rot: z(cap_rows * d)?,
                k_rot: z(cap_rows * d)?,
                v: z(cap_rows * d)?,
                attn_out: z(cap_rows * d)?,
                lse: z(cap_bht)?,
                x_mid: z(cap_rows * d)?,
                n2_rstd: z(cap_rows)?,
                n2_out: z(cap_rows * d)?,
                gate_out: z(cap_rows * ffn)?,
                up_out: z(cap_rows * ffn)?,
                swiglu_out: z(cap_rows * ffn)?,
            });
        }
        Ok(Self {
            cap_rows,
            cap_bht,
            x_bufs,
            scratch_qkv: z(cap_rows * 3 * d)?,
            scratch_qraw: z(cap_rows * d)?,
            scratch_kraw: z(cap_rows * d)?,
            scratch_ffnout: z(cap_rows * d)?,
            caches,
            b_dcur: z(cap_rows * d)?,
            b_dswig: z(cap_rows * ffn)?,
            b_dgate: z(cap_rows * ffn)?,
            b_dup: z(cap_rows * ffn)?,
            b_dn2: z(cap_rows * d)?,
            b_dattn: z(cap_rows * d)?,
            b_dbuf: z(cap_bht)?,
            b_dq_rot: z(cap_rows * d)?,
            b_dk_rot: z(cap_rows * d)?,
            b_dv: z(cap_rows * d)?,
            b_dq: z(cap_rows * d)?,
            b_dk: z(cap_rows * d)?,
            b_dqkv: z(cap_rows * 3 * d)?,
            b_dn1: z(cap_rows * d)?,
        })
    }
}

/// Pre-allocated activation cache for one [`BiTransformerBlock`].
struct TfCache<B: Backend> {
    n1_rstd: B::Buffer,
    n1_out: B::Buffer,
    q_rot: B::Buffer,
    k_rot: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    lse: B::Buffer,
    x_mid: B::Buffer,
    n2_rstd: B::Buffer,
    n2_out: B::Buffer,
    gate_out: B::Buffer,
    up_out: B::Buffer,
    swiglu_out: B::Buffer,
}

/// Full-context non-causal acoustic model on GPU.
pub struct AcousticMini<B: Backend> {
    /// Architecture configuration.
    pub cfg: AcousticConfig,
    /// Phoneme embedding table `[vocab, dim]`.
    pub emb: GpuParam<B>,
    /// Domain embedding table `[2, dim]` (`0=synth_teacher`, `1=studio_real`).
    pub domain_emb: GpuParam<B>,
    /// Encoder Transformer blocks.
    pub enc: Vec<BiTransformerBlock<B>>,
    /// Encoder final RMSNorm `[dim]`.
    pub enc_norm_w: GpuParam<B>,
    /// Duration Conv1d layer 1 weight `[dim, dim*3]` & bias `[dim]`.
    pub dur_c1_w: GpuParam<B>,
    /// Duration Conv1d layer 1 bias `[dim]`.
    pub dur_c1_b: GpuParam<B>,
    /// Duration RMSNorm 1 `[dim]`.
    pub dur_n1_w: GpuParam<B>,
    /// Duration Conv1d layer 2 weight `[dim, dim*3]`.
    pub dur_c2_w: GpuParam<B>,
    /// Duration Conv1d layer 2 bias `[dim]`.
    pub dur_c2_b: GpuParam<B>,
    /// Duration RMSNorm 2 `[dim]`.
    pub dur_n2_w: GpuParam<B>,
    /// Duration readout weight `[1, dim]`.
    pub dur_out_w: GpuParam<B>,
    /// Duration readout bias `[1]`.
    pub dur_out_b: GpuParam<B>,
    /// Relative position feature projection `[dim, 4]`.
    pub pos_proj_w: GpuParam<B>,
    /// Relative position feature bias `[dim]`.
    pub pos_proj_b: GpuParam<B>,
    /// Decoder Transformer blocks.
    pub dec: Vec<BiTransformerBlock<B>>,
    /// Decoder final RMSNorm `[dim]`.
    pub dec_norm_w: GpuParam<B>,
    /// Mel readout weight `[n_mel, dim]`.
    pub mel_head_w: GpuParam<B>,
    /// Mel readout bias `[n_mel]`.
    pub mel_head_b: GpuParam<B>,
    /// Dummy bias buffer for bias-free GEMMs.
    dummy_bias: B::Buffer,
    /// Lazily grown reusable GPU pools for encoder & decoder Transformer stacks.
    enc_pool: Option<TfStackPool<B>>,
    dec_pool: Option<TfStackPool<B>>,
}

impl<B: Backend> std::fmt::Debug for AcousticMini<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcousticMini")
            .field("cfg", &self.cfg)
            .finish_non_exhaustive()
    }
}

fn rand_uniform(rng: &mut StdRng, len: usize, bound: f32) -> Vec<f32> {
    (0..len).map(|_| rng.random_range(-bound..bound)).collect()
}

fn make_rope_tables(t_len: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| 1.0 / 10000.0f32.powf((2 * i) as f32 / head_dim as f32))
        .collect();
    let mut cos_t = Vec::with_capacity(t_len * half);
    let mut sin_t = Vec::with_capacity(t_len * half);
    for pos in 0..t_len {
        for &f in &inv {
            let a = pos as f32 * f;
            cos_t.push(a.cos());
            sin_t.push(a.sin());
        }
    }
    (cos_t, sin_t)
}

/// Computes `LengthRegulator` frame-to-token index, token starts, and 4D relative position
/// features.
#[must_use]
pub fn build_length_reg_tables(
    dur: &[u32],
    batch: usize,
    p_len: usize,
) -> (usize, Vec<u32>, Vec<u32>, Vec<f32>) {
    let mut max_t = 0usize;
    let mut starts = vec![0u32; batch * p_len];
    for b in 0..batch {
        let mut cur = 0u32;
        for p in 0..p_len {
            starts[b * p_len + p] = cur;
            cur += dur[b * p_len + p];
        }
        max_t = max_t.max(cur as usize);
    }
    let mut idx = vec![(p_len.saturating_sub(1)) as u32; batch * max_t];
    let mut pos_feat = vec![0.0f32; batch * max_t * 4];
    for b in 0..batch {
        for p in 0..p_len {
            let st = starts[b * p_len + p] as usize;
            let du = dur[b * p_len + p] as usize;
            let df = (du.max(1)) as f32;
            for r in 0..du {
                let t = st + r;
                if t >= max_t {
                    break;
                }
                idx[b * max_t + t] = p as u32;
                let rf = r as f32;
                let frac = if df > 1.0 { rf / (df - 1.0) } else { 0.0 };
                let base = (b * max_t + t) * 4;
                pos_feat[base] = frac;
                pos_feat[base + 1] = frac * frac;
                pos_feat[base + 2] = df.ln() / 4.0;
                pos_feat[base + 3] = (df - 1.0 - rf).clamp(0.0, 10.0) / 10.0;
            }
        }
    }
    (max_t, idx, starts, pos_feat)
}

impl<B: Backend> AcousticMini<B> {
    /// Creates a freshly initialized [`AcousticMini`] on `dev`.
    ///
    /// # Errors
    /// Propagates GPU allocation errors.
    pub fn new(dev: &B, cfg: AcousticConfig, seed: u64) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let d = cfg.dim;
        let ffn = cfg.ffn;
        let k_d = (1.0 / d as f32).sqrt();
        let k_f = (1.0 / ffn as f32).sqrt();

        let make_block =
            |prefix: &str, i: usize, rng: &mut StdRng| -> Result<BiTransformerBlock<B>> {
                Ok(BiTransformerBlock {
                    norm1_w: GpuParam::new(
                        dev,
                        format!("{prefix}.{i}.norm1.weight"),
                        vec![d],
                        &vec![1.0; d],
                        false,
                    )?,
                    qkv_w: GpuParam::new(
                        dev,
                        format!("{prefix}.{i}.qkv.weight"),
                        vec![3 * d, d],
                        &rand_uniform(rng, 3 * d * d, k_d),
                        true,
                    )?,
                    proj_w: GpuParam::new(
                        dev,
                        format!("{prefix}.{i}.proj.weight"),
                        vec![d, d],
                        &rand_uniform(rng, d * d, k_d),
                        true,
                    )?,
                    norm2_w: GpuParam::new(
                        dev,
                        format!("{prefix}.{i}.norm2.weight"),
                        vec![d],
                        &vec![1.0; d],
                        false,
                    )?,
                    w_gate: GpuParam::new(
                        dev,
                        format!("{prefix}.{i}.w_gate.weight"),
                        vec![ffn, d],
                        &rand_uniform(rng, ffn * d, k_d),
                        true,
                    )?,
                    w_up: GpuParam::new(
                        dev,
                        format!("{prefix}.{i}.w_up.weight"),
                        vec![ffn, d],
                        &rand_uniform(rng, ffn * d, k_d),
                        true,
                    )?,
                    w_down: GpuParam::new(
                        dev,
                        format!("{prefix}.{i}.w_down.weight"),
                        vec![d, ffn],
                        &rand_uniform(rng, d * ffn, k_f),
                        true,
                    )?,
                })
            };

        let mut enc = Vec::with_capacity(cfg.n_enc);
        for i in 0..cfg.n_enc {
            enc.push(make_block("enc", i, &mut rng)?);
        }
        let mut dec = Vec::with_capacity(cfg.n_dec);
        for i in 0..cfg.n_dec {
            dec.push(make_block("dec", i, &mut rng)?);
        }

        let k_c = (1.0 / (d * 3) as f32).sqrt();
        Ok(Self {
            cfg,
            emb: GpuParam::new(
                dev,
                "emb.weight",
                vec![cfg.vocab, d],
                &rand_uniform(&mut rng, cfg.vocab * d, 0.05),
                true,
            )?,
            domain_emb: GpuParam::new(
                dev,
                "domain_emb.weight",
                vec![2, d],
                &rand_uniform(&mut rng, 2 * d, 0.05),
                true,
            )?,
            enc,
            enc_norm_w: GpuParam::new(dev, "enc_norm.weight", vec![d], &vec![1.0; d], false)?,
            dur_c1_w: GpuParam::new(
                dev,
                "dur_c1.weight",
                vec![d, d, 3],
                &rand_uniform(&mut rng, d * d * 3, k_c),
                true,
            )?,
            dur_c1_b: GpuParam::new(dev, "dur_c1.bias", vec![d], &vec![0.0; d], false)?,
            dur_n1_w: GpuParam::new(dev, "dur_n1.weight", vec![d], &vec![1.0; d], false)?,
            dur_c2_w: GpuParam::new(
                dev,
                "dur_c2.weight",
                vec![d, d, 3],
                &rand_uniform(&mut rng, d * d * 3, k_c),
                true,
            )?,
            dur_c2_b: GpuParam::new(dev, "dur_c2.bias", vec![d], &vec![0.0; d], false)?,
            dur_n2_w: GpuParam::new(dev, "dur_n2.weight", vec![d], &vec![1.0; d], false)?,
            dur_out_w: GpuParam::new(
                dev,
                "dur_out.weight",
                vec![1, d],
                &rand_uniform(&mut rng, d, k_d),
                true,
            )?,
            dur_out_b: GpuParam::new(dev, "dur_out.bias", vec![1], &[0.0], false)?,
            pos_proj_w: GpuParam::new(
                dev,
                "pos_proj.weight",
                vec![d, 4],
                &rand_uniform(&mut rng, d * 4, 0.5),
                true,
            )?,
            pos_proj_b: GpuParam::new(dev, "pos_proj.bias", vec![d], &vec![0.0; d], false)?,
            dec,
            dec_norm_w: GpuParam::new(dev, "dec_norm.weight", vec![d], &vec![1.0; d], false)?,
            mel_head_w: GpuParam::new(
                dev,
                "mel_head.weight",
                vec![cfg.n_mel, d],
                &rand_uniform(&mut rng, cfg.n_mel * d, k_d),
                true,
            )?,
            mel_head_b: GpuParam::new(
                dev,
                "mel_head.bias",
                vec![cfg.n_mel],
                &vec![0.0; cfg.n_mel],
                false,
            )?,
            dummy_bias: dev.buffer_from_slice(&vec![0.0f32; ffn.max(3 * d)])?,
            enc_pool: None,
            dec_pool: None,
        })
    }

    /// Returns total trainable parameter count.
    #[must_use]
    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.len).sum()
    }

    /// Returns immutable references to all trainable parameters.
    #[must_use]
    pub fn params(&self) -> Vec<&GpuParam<B>> {
        let mut out = vec![&self.emb, &self.domain_emb];
        for b in &self.enc {
            out.extend([
                &b.norm1_w, &b.qkv_w, &b.proj_w, &b.norm2_w, &b.w_gate, &b.w_up, &b.w_down,
            ]);
        }
        out.extend([
            &self.enc_norm_w,
            &self.dur_c1_w,
            &self.dur_c1_b,
            &self.dur_n1_w,
            &self.dur_c2_w,
            &self.dur_c2_b,
            &self.dur_n2_w,
            &self.dur_out_w,
            &self.dur_out_b,
            &self.pos_proj_w,
            &self.pos_proj_b,
        ]);
        for b in &self.dec {
            out.extend([
                &b.norm1_w, &b.qkv_w, &b.proj_w, &b.norm2_w, &b.w_gate, &b.w_up, &b.w_down,
            ]);
        }
        out.extend([&self.dec_norm_w, &self.mel_head_w, &self.mel_head_b]);
        out
    }

    /// Returns mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut GpuParam<B>> {
        let mut out = vec![&mut self.emb, &mut self.domain_emb];
        for b in &mut self.enc {
            out.extend([
                &mut b.norm1_w,
                &mut b.qkv_w,
                &mut b.proj_w,
                &mut b.norm2_w,
                &mut b.w_gate,
                &mut b.w_up,
                &mut b.w_down,
            ]);
        }
        out.extend([
            &mut self.enc_norm_w,
            &mut self.dur_c1_w,
            &mut self.dur_c1_b,
            &mut self.dur_n1_w,
            &mut self.dur_c2_w,
            &mut self.dur_c2_b,
            &mut self.dur_n2_w,
            &mut self.dur_out_w,
            &mut self.dur_out_b,
            &mut self.pos_proj_w,
            &mut self.pos_proj_b,
        ]);
        for b in &mut self.dec {
            out.extend([
                &mut b.norm1_w,
                &mut b.qkv_w,
                &mut b.proj_w,
                &mut b.norm2_w,
                &mut b.w_gate,
                &mut b.w_up,
                &mut b.w_down,
            ]);
        }
        out.extend([
            &mut self.dec_norm_w,
            &mut self.mel_head_w,
            &mut self.mel_head_b,
        ]);
        out
    }

    /// Loads all weights from a PyTorch-exported [`SafeTensors`] archive with optional `prefix`.
    ///
    /// # Errors
    /// Propagates missing tensor or shape mismatch errors.
    pub fn load_safetensors(&mut self, dev: &B, st: &SafeTensors<'_>, prefix: &str) -> Result<()> {
        for p in self.params_mut() {
            let key = format!("{prefix}{}", p.name);
            let (_, vals) = read_f32_tensor(st, &key)?;
            p.load_host(dev, &vals)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tf_stack_fwd_pooled(
        dev: &B,
        audio: &SharedAudioOps<B>,
        cfg: AcousticConfig,
        dummy_bias: &B::Buffer,
        blocks: &[BiTransformerBlock<B>],
        pool_opt: &mut Option<TfStackPool<B>>,
        x_init: &[f32],
        mask: &[f32],
        batch: usize,
        seq_len: usize,
    ) -> Result<()> {
        let d = cfg.dim;
        let heads = cfg.heads;
        let hd = d / heads;
        let ffn = cfg.ffn;
        let rows = batch * seq_len;
        let bht = batch * heads * seq_len;
        let need_alloc = match pool_opt {
            Some(p) => p.cap_rows < rows || p.cap_bht < bht,
            None => true,
        };
        if need_alloc {
            let new_rows = rows.next_power_of_two().max(512);
            let new_bht = (new_rows * heads).max(bht);
            *pool_opt = Some(TfStackPool::alloc(
                dev,
                blocks.len(),
                new_rows,
                new_bht,
                d,
                ffn,
            )?);
        }
        let pool = pool_opt.as_mut().ok_or_else(|| {
            crate::error::AudioTrainError::InvalidArg("missing TfStackPool".into())
        })?;

        let scale = (hd as f32).sqrt().recip();
        let (cos_h, sin_h) = make_rope_tables(seq_len, hd);
        let b_cos = dev.buffer_from_slice(&cos_h)?;
        let b_sin = dev.buffer_from_slice(&sin_h)?;
        let b_mask = dev.buffer_from_slice(mask)?;
        let b_x_in = dev.buffer_from_slice(x_init)?;

        {
            let mut enc = dev.begin_batch()?;
            audio.axpby(
                &mut enc,
                b_x_in.view(),
                b_x_in.view(),
                pool.x_bufs[0].view(),
                rows * d,
                1.0,
                0.0,
            )?;
            for (i, blk) in blocks.iter().enumerate() {
                let c = &pool.caches[i];
                let bx = &pool.x_bufs[i];
                let bx_out = &pool.x_bufs[i + 1];
                audio.rmsnorm_fwd(
                    &mut enc,
                    bx.view(),
                    blk.norm1_w.w.view(),
                    c.n1_out.view(),
                    c.n1_rstd.view(),
                    rows,
                    d,
                    1e-5,
                )?;
                audio.gemm_nt(
                    &mut enc,
                    c.n1_out.view(),
                    blk.qkv_w.w.view(),
                    dummy_bias.view(),
                    pool.scratch_qkv.view(),
                    rows,
                    d,
                    3 * d,
                    false,
                    1.0,
                    0.0,
                )?;
                audio.qkv_split(
                    &mut enc,
                    pool.scratch_qkv.view(),
                    pool.scratch_qraw.view(),
                    pool.scratch_kraw.view(),
                    c.v.view(),
                    rows,
                    d,
                )?;
                audio.rope_fwd(
                    &mut enc,
                    pool.scratch_qraw.view(),
                    b_cos.view(),
                    b_sin.view(),
                    c.q_rot.view(),
                    batch,
                    seq_len,
                    heads,
                    hd,
                )?;
                audio.rope_fwd(
                    &mut enc,
                    pool.scratch_kraw.view(),
                    b_cos.view(),
                    b_sin.view(),
                    c.k_rot.view(),
                    batch,
                    seq_len,
                    heads,
                    hd,
                )?;
                audio.sdpa_fwd(
                    &mut enc,
                    c.q_rot.view(),
                    c.k_rot.view(),
                    c.v.view(),
                    b_mask.view(),
                    c.attn_out.view(),
                    c.lse.view(),
                    batch,
                    seq_len,
                    heads,
                    hd,
                    scale,
                )?;
                audio.axpby(
                    &mut enc,
                    bx.view(),
                    bx.view(),
                    c.x_mid.view(),
                    rows * d,
                    1.0,
                    0.0,
                )?;
                audio.gemm_nt(
                    &mut enc,
                    c.attn_out.view(),
                    blk.proj_w.w.view(),
                    dummy_bias.view(),
                    c.x_mid.view(),
                    rows,
                    d,
                    d,
                    false,
                    1.0,
                    1.0,
                )?;
                audio.rmsnorm_fwd(
                    &mut enc,
                    c.x_mid.view(),
                    blk.norm2_w.w.view(),
                    c.n2_out.view(),
                    c.n2_rstd.view(),
                    rows,
                    d,
                    1e-5,
                )?;
                audio.gemm_nt(
                    &mut enc,
                    c.n2_out.view(),
                    blk.w_gate.w.view(),
                    dummy_bias.view(),
                    c.gate_out.view(),
                    rows,
                    d,
                    ffn,
                    false,
                    1.0,
                    0.0,
                )?;
                audio.gemm_nt(
                    &mut enc,
                    c.n2_out.view(),
                    blk.w_up.w.view(),
                    dummy_bias.view(),
                    c.up_out.view(),
                    rows,
                    d,
                    ffn,
                    false,
                    1.0,
                    0.0,
                )?;
                audio.swiglu_fwd(
                    &mut enc,
                    c.gate_out.view(),
                    c.up_out.view(),
                    c.swiglu_out.view(),
                    rows * ffn,
                )?;
                audio.gemm_nt(
                    &mut enc,
                    c.swiglu_out.view(),
                    blk.w_down.w.view(),
                    dummy_bias.view(),
                    pool.scratch_ffnout.view(),
                    rows,
                    ffn,
                    d,
                    false,
                    1.0,
                    0.0,
                )?;
                audio.axpby(
                    &mut enc,
                    c.x_mid.view(),
                    pool.scratch_ffnout.view(),
                    bx_out.view(),
                    rows * d,
                    1.0,
                    1.0,
                )?;
            }
            enc.commit_and_wait()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tf_stack_bwd_pooled(
        dev: &B,
        audio: &SharedAudioOps<B>,
        cfg: AcousticConfig,
        blocks: &[BiTransformerBlock<B>],
        pool: &TfStackPool<B>,
        b_dout_init: &B::Buffer,
        mask: &[f32],
        batch: usize,
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        let d = cfg.dim;
        let heads = cfg.heads;
        let hd = d / heads;
        let ffn = cfg.ffn;
        let rows = batch * seq_len;
        let scale = (hd as f32).sqrt().recip();
        let (cos_h, sin_h) = make_rope_tables(seq_len, hd);
        let b_cos = dev.buffer_from_slice(&cos_h)?;
        let b_sin = dev.buffer_from_slice(&sin_h)?;
        let b_mask = dev.buffer_from_slice(mask)?;

        {
            let mut enc = dev.begin_batch()?;
            audio.axpby(
                &mut enc,
                b_dout_init.view(),
                b_dout_init.view(),
                pool.b_dcur.view(),
                rows * d,
                1.0,
                0.0,
            )?;
            for (i, blk) in blocks.iter().enumerate().rev() {
                let c = &pool.caches[i];
                let x_in = &pool.x_bufs[i];
                audio.gemm_nn(
                    &mut enc,
                    pool.b_dcur.view(),
                    blk.w_down.w.view(),
                    pool.b_dswig.view(),
                    rows,
                    d,
                    ffn,
                    1.0,
                    0.0,
                )?;
                audio.gemm_tn(
                    &mut enc,
                    pool.b_dcur.view(),
                    c.swiglu_out.view(),
                    blk.w_down.g.view(),
                    d,
                    rows,
                    ffn,
                    1.0,
                    0.0,
                )?;
                audio.swiglu_bwd(
                    &mut enc,
                    c.gate_out.view(),
                    c.up_out.view(),
                    pool.b_dswig.view(),
                    pool.b_dgate.view(),
                    pool.b_dup.view(),
                    rows * ffn,
                )?;
                audio.gemm_nn(
                    &mut enc,
                    pool.b_dgate.view(),
                    blk.w_gate.w.view(),
                    pool.b_dn2.view(),
                    rows,
                    ffn,
                    d,
                    1.0,
                    0.0,
                )?;
                audio.gemm_tn(
                    &mut enc,
                    pool.b_dgate.view(),
                    c.n2_out.view(),
                    blk.w_gate.g.view(),
                    ffn,
                    rows,
                    d,
                    1.0,
                    0.0,
                )?;
                audio.gemm_nn(
                    &mut enc,
                    pool.b_dup.view(),
                    blk.w_up.w.view(),
                    pool.b_dn2.view(),
                    rows,
                    ffn,
                    d,
                    1.0,
                    1.0,
                )?;
                audio.gemm_tn(
                    &mut enc,
                    pool.b_dup.view(),
                    c.n2_out.view(),
                    blk.w_up.g.view(),
                    ffn,
                    rows,
                    d,
                    1.0,
                    0.0,
                )?;
                audio.rmsnorm_bwd(
                    &mut enc,
                    c.x_mid.view(),
                    blk.norm2_w.w.view(),
                    c.n2_rstd.view(),
                    pool.b_dn2.view(),
                    pool.b_dcur.view(),
                    blk.norm2_w.g.view(),
                    rows,
                    d,
                    1.0,
                    0.0,
                )?;
                audio.gemm_nn(
                    &mut enc,
                    pool.b_dcur.view(),
                    blk.proj_w.w.view(),
                    pool.b_dattn.view(),
                    rows,
                    d,
                    d,
                    1.0,
                    0.0,
                )?;
                audio.gemm_tn(
                    &mut enc,
                    pool.b_dcur.view(),
                    c.attn_out.view(),
                    blk.proj_w.g.view(),
                    d,
                    rows,
                    d,
                    1.0,
                    0.0,
                )?;
                audio.sdpa_bwd(
                    &mut enc,
                    c.q_rot.view(),
                    c.k_rot.view(),
                    c.v.view(),
                    b_mask.view(),
                    c.attn_out.view(),
                    pool.b_dattn.view(),
                    c.lse.view(),
                    pool.b_dbuf.view(),
                    pool.b_dq_rot.view(),
                    pool.b_dk_rot.view(),
                    pool.b_dv.view(),
                    batch,
                    seq_len,
                    heads,
                    hd,
                    scale,
                )?;
                audio.rope_bwd(
                    &mut enc,
                    pool.b_dq_rot.view(),
                    b_cos.view(),
                    b_sin.view(),
                    pool.b_dq.view(),
                    batch,
                    seq_len,
                    heads,
                    hd,
                )?;
                audio.rope_bwd(
                    &mut enc,
                    pool.b_dk_rot.view(),
                    b_cos.view(),
                    b_sin.view(),
                    pool.b_dk.view(),
                    batch,
                    seq_len,
                    heads,
                    hd,
                )?;
                audio.qkv_merge(
                    &mut enc,
                    pool.b_dq.view(),
                    pool.b_dk.view(),
                    pool.b_dv.view(),
                    pool.b_dqkv.view(),
                    rows,
                    d,
                )?;
                audio.gemm_nn(
                    &mut enc,
                    pool.b_dqkv.view(),
                    blk.qkv_w.w.view(),
                    pool.b_dn1.view(),
                    rows,
                    3 * d,
                    d,
                    1.0,
                    0.0,
                )?;
                audio.gemm_tn(
                    &mut enc,
                    pool.b_dqkv.view(),
                    c.n1_out.view(),
                    blk.qkv_w.g.view(),
                    3 * d,
                    rows,
                    d,
                    1.0,
                    0.0,
                )?;
                audio.rmsnorm_bwd(
                    &mut enc,
                    x_in.view(),
                    blk.norm1_w.w.view(),
                    c.n1_rstd.view(),
                    pool.b_dn1.view(),
                    pool.b_dcur.view(),
                    blk.norm1_w.g.view(),
                    rows,
                    d,
                    1.0,
                    0.0,
                )?;
            }
            enc.commit_and_wait()?;
        }
        let mut out: Vec<f32> = pool.b_dcur.to_vec()?;
        out.truncate(rows * d);
        Ok(out)
    }

    /// Runs full forward + backward pass for a batch, returning `(mel_pred_cl[B,T,80],
    /// log_dur[B,P])` and populating all parameter `.g` buffers given external gradients `d_mel_cl`
    /// and `d_log_dur`.
    ///
    /// # Errors
    /// Propagates GPU dispatch or readback errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_and_backward(
        &mut self,
        dev: &B,
        audio: &SharedAudioOps<B>,
        ids: &[u32],
        dur: &[u32],
        domains: &[u32],
        pmask: &[f32],
        fmask: &[f32],
        batch: usize,
        p_len: usize,
        loss_grad_fn: impl FnOnce(&[f32], &[f32], usize) -> (Vec<f32>, Vec<f32>),
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let d = self.cfg.dim;
        let p_rows = batch * p_len;
        let emb_w = self.emb.read_w()?;
        let dom_w = self.domain_emb.read_w()?;

        // 1. Embedding lookup + domain add
        let mut x0 = vec![0.0f32; p_rows * d];
        for (b, &dom_u32) in domains.iter().enumerate().take(batch) {
            let dom = dom_u32 as usize;
            for p in 0..p_len {
                let tok = ids[b * p_len + p] as usize;
                let dst = (b * p_len + p) * d;
                for c in 0..d {
                    x0[dst + c] = emb_w[tok * d + c] + dom_w[dom * d + c];
                }
            }
        }

        // 2. Encoder stack + enc_norm (pooled, zero per-step allocation!)
        Self::run_tf_stack_fwd_pooled(
            dev,
            audio,
            self.cfg,
            &self.dummy_bias,
            &self.enc,
            &mut self.enc_pool,
            &x0,
            pmask,
            batch,
            p_len,
        )?;
        let enc_pool = self
            .enc_pool
            .as_ref()
            .ok_or_else(|| crate::error::AudioTrainError::InvalidArg("missing enc_pool".into()))?;
        let b_enc_pre = &enc_pool.x_bufs[self.enc.len()];
        let b_enc_rs = dev.buffer_from_slice(&vec![0.0f32; p_rows])?;
        let b_h = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;

        // 3. Duration predictor: c1 -> n1 -> silu -> c2 -> n2 -> silu -> dur_out
        let p_c = Im2Col1dParams {
            batch: batch as u32,
            t_in: p_len as u32,
            c_in: d as u32,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            dilation: 1,
            t_out: p_len as u32,
        };
        let b_dc1_col = dev.buffer_from_slice(&vec![0.0f32; p_rows * d * 3])?;
        let b_dc1_out = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_dn1_rs = dev.buffer_from_slice(&vec![0.0f32; p_rows])?;
        let b_dn1_out = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_ds1_out = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_dc2_col = dev.buffer_from_slice(&vec![0.0f32; p_rows * d * 3])?;
        let b_dc2_out = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_dn2_rs = dev.buffer_from_slice(&vec![0.0f32; p_rows])?;
        let b_dn2_out = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_ds2_out = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_ld = dev.buffer_from_slice(&vec![0.0f32; p_rows])?;

        {
            let mut enc = dev.begin_batch()?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_enc_pre.view(),
                self.enc_norm_w.w.view(),
                b_h.view(),
                b_enc_rs.view(),
                p_rows,
                d,
                1e-5,
            )?;
            audio.im2col_1d(&mut enc, b_h.view(), b_dc1_col.view(), p_c)?;
            audio.gemm_nt(
                &mut enc,
                b_dc1_col.view(),
                self.dur_c1_w.w.view(),
                self.dur_c1_b.w.view(),
                b_dc1_out.view(),
                p_rows,
                d * 3,
                d,
                true,
                1.0,
                0.0,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_dc1_out.view(),
                self.dur_n1_w.w.view(),
                b_dn1_out.view(),
                b_dn1_rs.view(),
                p_rows,
                d,
                1e-5,
            )?;
            audio.silu_fwd(&mut enc, b_dn1_out.view(), b_ds1_out.view(), p_rows * d)?;
            audio.im2col_1d(&mut enc, b_ds1_out.view(), b_dc2_col.view(), p_c)?;
            audio.gemm_nt(
                &mut enc,
                b_dc2_col.view(),
                self.dur_c2_w.w.view(),
                self.dur_c2_b.w.view(),
                b_dc2_out.view(),
                p_rows,
                d * 3,
                d,
                true,
                1.0,
                0.0,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_dc2_out.view(),
                self.dur_n2_w.w.view(),
                b_dn2_out.view(),
                b_dn2_rs.view(),
                p_rows,
                d,
                1e-5,
            )?;
            audio.silu_fwd(&mut enc, b_dn2_out.view(), b_ds2_out.view(), p_rows * d)?;
            audio.gemm_nt(
                &mut enc,
                b_ds2_out.view(),
                self.dur_out_w.w.view(),
                self.dur_out_b.w.view(),
                b_ld.view(),
                p_rows,
                d,
                1,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let log_dur: Vec<f32> = b_ld.to_vec()?;

        // 4. LengthRegulator + pos_proj + domain_emb
        let (t_len, lr_idx, lr_starts, pos_feat) = build_length_reg_tables(dur, batch, p_len);
        let t_rows = batch * t_len;
        let b_idx = dev.buffer_from_slice(&lr_idx)?;
        let b_starts = dev.buffer_from_slice(&lr_starts)?;
        let b_dur_u32 = dev.buffer_from_slice(dur)?;
        let b_hexp = dev.buffer_from_slice(&vec![0.0f32; t_rows * d])?;
        let b_pos = dev.buffer_from_slice(&pos_feat)?;
        let lr_p = LengthRegParams {
            batch: batch as u32,
            p_len: p_len as u32,
            t_len: t_len as u32,
            dim: d as u32,
        };
        {
            let mut enc = dev.begin_batch()?;
            audio.len_reg_fwd(&mut enc, b_h.view(), b_idx.view(), b_hexp.view(), lr_p)?;
            audio.gemm_nt(
                &mut enc,
                b_pos.view(),
                self.pos_proj_w.w.view(),
                self.pos_proj_b.w.view(),
                b_hexp.view(),
                t_rows,
                4,
                d,
                true,
                1.0,
                1.0,
            )?;
            enc.commit_and_wait()?;
        }
        let mut dec_in: Vec<f32> = b_hexp.to_vec()?;
        for (b, &dom_u32) in domains.iter().enumerate().take(batch) {
            let dom = dom_u32 as usize;
            for t in 0..t_len {
                let dst = (b * t_len + t) * d;
                for c in 0..d {
                    dec_in[dst + c] += dom_w[dom * d + c];
                }
            }
        }

        // 5. Decoder stack + dec_norm + mel_head (pooled!)
        Self::run_tf_stack_fwd_pooled(
            dev,
            audio,
            self.cfg,
            &self.dummy_bias,
            &self.dec,
            &mut self.dec_pool,
            &dec_in,
            fmask,
            batch,
            t_len,
        )?;
        let dec_pool = self
            .dec_pool
            .as_ref()
            .ok_or_else(|| crate::error::AudioTrainError::InvalidArg("missing dec_pool".into()))?;
        let b_dec_pre = &dec_pool.x_bufs[self.dec.len()];
        let b_dec_rs = dev.buffer_from_slice(&vec![0.0f32; t_rows])?;
        let b_dec_n = dev.buffer_from_slice(&vec![0.0f32; t_rows * d])?;
        let b_mel = dev.buffer_from_slice(&vec![0.0f32; t_rows * self.cfg.n_mel])?;
        {
            let mut enc = dev.begin_batch()?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_dec_pre.view(),
                self.dec_norm_w.w.view(),
                b_dec_n.view(),
                b_dec_rs.view(),
                t_rows,
                d,
                1e-5,
            )?;
            audio.gemm_nt(
                &mut enc,
                b_dec_n.view(),
                self.mel_head_w.w.view(),
                self.mel_head_b.w.view(),
                b_mel.view(),
                t_rows,
                d,
                self.cfg.n_mel,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let mel_pred: Vec<f32> = b_mel.to_vec()?;

        // 6. Compute external loss gradients
        let (d_mel, d_ld) = loss_grad_fn(&mel_pred, &log_dur, t_len);

        // 7. Backward: mel_head + dec_norm + Decoder stack
        let b_dmel = dev.buffer_from_slice(&d_mel)?;
        let b_ddec_n = dev.buffer_from_slice(&vec![0.0f32; t_rows * d])?;
        let b_ddec_pre = dev.buffer_from_slice(&vec![0.0f32; t_rows * d])?;
        {
            let mut enc = dev.begin_batch()?;
            audio.gemm_nn(
                &mut enc,
                b_dmel.view(),
                self.mel_head_w.w.view(),
                b_ddec_n.view(),
                t_rows,
                self.cfg.n_mel,
                d,
                1.0,
                0.0,
            )?;
            audio.gemm_tn(
                &mut enc,
                b_dmel.view(),
                b_dec_n.view(),
                self.mel_head_w.g.view(),
                self.cfg.n_mel,
                t_rows,
                d,
                1.0,
                0.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_dmel.view(),
                self.mel_head_b.g.view(),
                t_rows,
                self.cfg.n_mel,
                0.0,
            )?;
            audio.rmsnorm_bwd(
                &mut enc,
                b_dec_pre.view(),
                self.dec_norm_w.w.view(),
                b_dec_rs.view(),
                b_ddec_n.view(),
                b_ddec_pre.view(),
                self.dec_norm_w.g.view(),
                t_rows,
                d,
                0.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let d_dec_in = Self::run_tf_stack_bwd_pooled(
            dev,
            audio,
            self.cfg,
            &self.dec,
            dec_pool,
            &b_ddec_pre,
            fmask,
            batch,
            t_len,
        )?;

        // 8. Backward: pos_proj + LengthRegulator + Duration Predictor + enc_norm
        let b_ddec_in = dev.buffer_from_slice(&d_dec_in)?;
        let b_dh = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_dld = dev.buffer_from_slice(&d_ld)?;
        let b_dds2 = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_ddn2 = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_ddc2 = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_ddc2_col = dev.buffer_from_slice(&vec![0.0f32; p_rows * d * 3])?;
        let b_dds1 = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_ddn1 = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_ddc1 = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        let b_ddc1_col = dev.buffer_from_slice(&vec![0.0f32; p_rows * d * 3])?;
        let b_dh_dur = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;

        {
            let mut enc = dev.begin_batch()?;
            audio.gemm_tn(
                &mut enc,
                b_ddec_in.view(),
                b_pos.view(),
                self.pos_proj_w.g.view(),
                d,
                t_rows,
                4,
                1.0,
                0.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_ddec_in.view(),
                self.pos_proj_b.g.view(),
                t_rows,
                d,
                0.0,
            )?;
            audio.len_reg_bwd(
                &mut enc,
                b_ddec_in.view(),
                b_starts.view(),
                b_dur_u32.view(),
                b_dh.view(),
                lr_p,
            )?;
            // Duration head backward
            audio.gemm_nn(
                &mut enc,
                b_dld.view(),
                self.dur_out_w.w.view(),
                b_dds2.view(),
                p_rows,
                1,
                d,
                1.0,
                0.0,
            )?;
            audio.gemm_tn(
                &mut enc,
                b_dld.view(),
                b_ds2_out.view(),
                self.dur_out_w.g.view(),
                1,
                p_rows,
                d,
                1.0,
                0.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_dld.view(),
                self.dur_out_b.g.view(),
                p_rows,
                1,
                0.0,
            )?;
            audio.silu_bwd(
                &mut enc,
                b_dn2_out.view(),
                b_dds2.view(),
                b_ddn2.view(),
                p_rows * d,
            )?;
            audio.rmsnorm_bwd(
                &mut enc,
                b_dc2_out.view(),
                self.dur_n2_w.w.view(),
                b_dn2_rs.view(),
                b_ddn2.view(),
                b_ddc2.view(),
                self.dur_n2_w.g.view(),
                p_rows,
                d,
                0.0,
                0.0,
            )?;
            audio.gemm_tn(
                &mut enc,
                b_ddc2.view(),
                b_dc2_col.view(),
                self.dur_c2_w.g.view(),
                d,
                p_rows,
                d * 3,
                1.0,
                0.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_ddc2.view(),
                self.dur_c2_b.g.view(),
                p_rows,
                d,
                0.0,
            )?;
            audio.gemm_nn(
                &mut enc,
                b_ddc2.view(),
                self.dur_c2_w.w.view(),
                b_ddc2_col.view(),
                p_rows,
                d,
                d * 3,
                1.0,
                0.0,
            )?;
            audio.col2im_1d(&mut enc, b_ddc2_col.view(), b_dds1.view(), p_c)?;
            audio.silu_bwd(
                &mut enc,
                b_dn1_out.view(),
                b_dds1.view(),
                b_ddn1.view(),
                p_rows * d,
            )?;
            audio.rmsnorm_bwd(
                &mut enc,
                b_dc1_out.view(),
                self.dur_n1_w.w.view(),
                b_dn1_rs.view(),
                b_ddn1.view(),
                b_ddc1.view(),
                self.dur_n1_w.g.view(),
                p_rows,
                d,
                0.0,
                0.0,
            )?;
            audio.gemm_tn(
                &mut enc,
                b_ddc1.view(),
                b_dc1_col.view(),
                self.dur_c1_w.g.view(),
                d,
                p_rows,
                d * 3,
                1.0,
                0.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_ddc1.view(),
                self.dur_c1_b.g.view(),
                p_rows,
                d,
                0.0,
            )?;
            audio.gemm_nn(
                &mut enc,
                b_ddc1.view(),
                self.dur_c1_w.w.view(),
                b_ddc1_col.view(),
                p_rows,
                d,
                d * 3,
                1.0,
                0.0,
            )?;
            audio.col2im_1d(&mut enc, b_ddc1_col.view(), b_dh_dur.view(), p_c)?;
            enc.commit_and_wait()?;
        }

        // Sum d_h (from LengthReg) + d_h_dur (from DurationPredictor) directly on GPU, then
        // enc_norm + Encoder stack
        let b_denc_pre = dev.buffer_from_slice(&vec![0.0f32; p_rows * d])?;
        {
            let mut enc = dev.begin_batch()?;
            audio.axpby(
                &mut enc,
                b_dh.view(),
                b_dh_dur.view(),
                b_dh.view(),
                p_rows * d,
                1.0,
                1.0,
            )?;
            audio.rmsnorm_bwd(
                &mut enc,
                b_enc_pre.view(),
                self.enc_norm_w.w.view(),
                b_enc_rs.view(),
                b_dh.view(),
                b_denc_pre.view(),
                self.enc_norm_w.g.view(),
                p_rows,
                d,
                0.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let d_x0 = Self::run_tf_stack_bwd_pooled(
            dev,
            audio,
            self.cfg,
            &self.enc,
            enc_pool,
            &b_denc_pre,
            pmask,
            batch,
            p_len,
        )?;

        // 9. Scatter gradients into emb.g and domain_emb.g (encoder + decoder contributions)
        let mut d_emb = vec![0.0f32; self.cfg.vocab * d];
        let mut d_dom = vec![0.0f32; 2 * d];
        for (b, &dom_u32) in domains.iter().enumerate().take(batch) {
            let dom = dom_u32 as usize;
            for p in 0..p_len {
                let tok = ids[b * p_len + p] as usize;
                let src = (b * p_len + p) * d;
                for c in 0..d {
                    let g = d_x0[src + c];
                    d_emb[tok * d + c] += g;
                    d_dom[dom * d + c] += g;
                }
            }
            for t in 0..t_len {
                let src = (b * t_len + t) * d;
                for c in 0..d {
                    d_dom[dom * d + c] += d_dec_in[src + c];
                }
            }
        }
        // Upload emb.g and domain_emb.g
        // (Write into existing .g buffers via buffer copy)
        self.emb.g = dev.buffer_from_slice(&d_emb)?;
        self.domain_emb.g = dev.buffer_from_slice(&d_dom)?;

        Ok((mel_pred, log_dur))
    }

    /// Runs native GPU inference: `ids[P]` + `domain` -> predicted `mel_cl[T, 80]` and `dur[P]`.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    pub fn infer(
        &mut self,
        dev: &B,
        audio: &SharedAudioOps<B>,
        ids: &[u32],
        domain: u32,
    ) -> Result<(Vec<f32>, Vec<u32>)> {
        let p_len = ids.len();
        let d = self.cfg.dim;
        let emb_w = self.emb.read_w()?;
        let dom_w = self.domain_emb.read_w()?;
        let mut x0 = vec![0.0f32; p_len * d];
        for (p, &tok) in ids.iter().enumerate() {
            for c in 0..d {
                x0[p * d + c] = emb_w[tok as usize * d + c] + dom_w[domain as usize * d + c];
            }
        }
        let pmask = vec![1.0f32; p_len];
        Self::run_tf_stack_fwd_pooled(
            dev,
            audio,
            self.cfg,
            &self.dummy_bias,
            &self.enc,
            &mut self.enc_pool,
            &x0,
            &pmask,
            1,
            p_len,
        )?;
        let enc_pool = self
            .enc_pool
            .as_ref()
            .ok_or_else(|| crate::error::AudioTrainError::InvalidArg("missing enc_pool".into()))?;
        let b_enc_pre = &enc_pool.x_bufs[self.enc.len()];
        let b_enc_rs = dev.buffer_from_slice(&vec![0.0f32; p_len])?;
        let b_h = dev.buffer_from_slice(&vec![0.0f32; p_len * d])?;
        let p_c = Im2Col1dParams {
            batch: 1,
            t_in: p_len as u32,
            c_in: d as u32,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            dilation: 1,
            t_out: p_len as u32,
        };
        let b_c1_col = dev.buffer_from_slice(&vec![0.0f32; p_len * d * 3])?;
        let b_c1_out = dev.buffer_from_slice(&vec![0.0f32; p_len * d])?;
        let b_n1_rs = dev.buffer_from_slice(&vec![0.0f32; p_len])?;
        let b_n1_out = dev.buffer_from_slice(&vec![0.0f32; p_len * d])?;
        let b_s1_out = dev.buffer_from_slice(&vec![0.0f32; p_len * d])?;
        let b_c2_col = dev.buffer_from_slice(&vec![0.0f32; p_len * d * 3])?;
        let b_c2_out = dev.buffer_from_slice(&vec![0.0f32; p_len * d])?;
        let b_n2_rs = dev.buffer_from_slice(&vec![0.0f32; p_len])?;
        let b_n2_out = dev.buffer_from_slice(&vec![0.0f32; p_len * d])?;
        let b_s2_out = dev.buffer_from_slice(&vec![0.0f32; p_len * d])?;
        let b_ld = dev.buffer_from_slice(&vec![0.0f32; p_len])?;
        {
            let mut enc = dev.begin_batch()?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_enc_pre.view(),
                self.enc_norm_w.w.view(),
                b_h.view(),
                b_enc_rs.view(),
                p_len,
                d,
                1e-5,
            )?;
            audio.im2col_1d(&mut enc, b_h.view(), b_c1_col.view(), p_c)?;
            audio.gemm_nt(
                &mut enc,
                b_c1_col.view(),
                self.dur_c1_w.w.view(),
                self.dur_c1_b.w.view(),
                b_c1_out.view(),
                p_len,
                d * 3,
                d,
                true,
                1.0,
                0.0,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_c1_out.view(),
                self.dur_n1_w.w.view(),
                b_n1_out.view(),
                b_n1_rs.view(),
                p_len,
                d,
                1e-5,
            )?;
            audio.silu_fwd(&mut enc, b_n1_out.view(), b_s1_out.view(), p_len * d)?;
            audio.im2col_1d(&mut enc, b_s1_out.view(), b_c2_col.view(), p_c)?;
            audio.gemm_nt(
                &mut enc,
                b_c2_col.view(),
                self.dur_c2_w.w.view(),
                self.dur_c2_b.w.view(),
                b_c2_out.view(),
                p_len,
                d * 3,
                d,
                true,
                1.0,
                0.0,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_c2_out.view(),
                self.dur_n2_w.w.view(),
                b_n2_out.view(),
                b_n2_rs.view(),
                p_len,
                d,
                1e-5,
            )?;
            audio.silu_fwd(&mut enc, b_n2_out.view(), b_s2_out.view(), p_len * d)?;
            audio.gemm_nt(
                &mut enc,
                b_s2_out.view(),
                self.dur_out_w.w.view(),
                self.dur_out_b.w.view(),
                b_ld.view(),
                p_len,
                d,
                1,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let ld: Vec<f32> = b_ld.to_vec()?;
        let dur: Vec<u32> = ld
            .iter()
            .map(|&v| v.clamp(0.0, 4.5).exp().round().max(1.0) as u32)
            .collect();
        let (t_len, lr_idx, _, pos_feat) = build_length_reg_tables(&dur, 1, p_len);
        let b_idx = dev.buffer_from_slice(&lr_idx)?;
        let b_hexp = dev.buffer_from_slice(&vec![0.0f32; t_len * d])?;
        let b_pos = dev.buffer_from_slice(&pos_feat)?;
        let lr_p = LengthRegParams {
            batch: 1,
            p_len: p_len as u32,
            t_len: t_len as u32,
            dim: d as u32,
        };
        {
            let mut enc = dev.begin_batch()?;
            audio.len_reg_fwd(&mut enc, b_h.view(), b_idx.view(), b_hexp.view(), lr_p)?;
            audio.gemm_nt(
                &mut enc,
                b_pos.view(),
                self.pos_proj_w.w.view(),
                self.pos_proj_b.w.view(),
                b_hexp.view(),
                t_len,
                4,
                d,
                true,
                1.0,
                1.0,
            )?;
            enc.commit_and_wait()?;
        }
        let mut dec_in: Vec<f32> = b_hexp.to_vec()?;
        for t in 0..t_len {
            for c in 0..d {
                dec_in[t * d + c] += dom_w[domain as usize * d + c];
            }
        }
        let fmask = vec![1.0f32; t_len];
        Self::run_tf_stack_fwd_pooled(
            dev,
            audio,
            self.cfg,
            &self.dummy_bias,
            &self.dec,
            &mut self.dec_pool,
            &dec_in,
            &fmask,
            1,
            t_len,
        )?;
        let dec_pool = self
            .dec_pool
            .as_ref()
            .ok_or_else(|| crate::error::AudioTrainError::InvalidArg("missing dec_pool".into()))?;
        let b_dec_pre = &dec_pool.x_bufs[self.dec.len()];
        let b_dec_rs = dev.buffer_from_slice(&vec![0.0f32; t_len])?;
        let b_dec_n = dev.buffer_from_slice(&vec![0.0f32; t_len * d])?;
        let b_mel = dev.buffer_from_slice(&vec![0.0f32; t_len * self.cfg.n_mel])?;
        {
            let mut enc = dev.begin_batch()?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_dec_pre.view(),
                self.dec_norm_w.w.view(),
                b_dec_n.view(),
                b_dec_rs.view(),
                t_len,
                d,
                1e-5,
            )?;
            audio.gemm_nt(
                &mut enc,
                b_dec_n.view(),
                self.mel_head_w.w.view(),
                self.mel_head_b.w.view(),
                b_mel.view(),
                t_len,
                d,
                self.cfg.n_mel,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        Ok((b_mel.to_vec()?, dur))
    }
}
