//! Pure-Rust GPU Residual Spectral Voice Adapter (`MelVoiceAdapter`) on `tensa-ops` (Metal & CUDA).
//!
//! Converts a pretrained source TTS's 100-bin `Vocos-24kHz` log-Mel spectrogram into a target
//! speaker's studio log-Mel spectrogram via a length-invariant `ConvNeXt-1D` residual network
//! (`LayerNorm`-only, zero `InstanceNorm1d` slice drift) trained with multi-scale spectral
//! envelope + harmonic frequency-derivative (`df`) + transient temporal-derivative (`dt`) losses.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::too_many_arguments
)]

use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use safetensors::SafeTensors;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{Conv1dDwParams, Im2Col1dParams, SharedAudioOps, TrainBackend};

use crate::{
    acoustic_cfm::interpolate_f0_host,
    data::write_wav_24k,
    error::{AudioTrainError, Result},
    kokoro::{CachedProsody, KokoroModel, VoicepackBank, load_kdat},
    param::{DeviceAdamWWorkspace, GpuParam, read_f32_tensor, save_params_safetensors},
    spectral::GpuMelExtractor,
    vocos24k::{VOCOS_NFFT, VOCOS_NMEL, VOCOS_SR, Vocos24k},
};

const MELPAIR_MAGIC: &[u8; 8] = b"MELPAIR1";

fn alloc_f32<B: Backend>(dev: &B, n: usize, host: bool) -> Result<B::Buffer> {
    let bytes = n.max(1) * std::mem::size_of::<f32>();
    let placement = if host {
        Placement::Host
    } else {
        Placement::Device
    };
    Ok(dev.alloc_zeroed_buffer(bytes, placement)?)
}

fn rand_uniform(rng: &mut StdRng, len: usize, bound: f32) -> Vec<f32> {
    (0..len).map(|_| rng.random_range(-bound..bound)).collect()
}

fn cosine_warmup_lr(step: usize, total: usize, warmup: usize, min_frac: f32) -> f32 {
    let w = ((step + 1) as f32 / warmup.max(1) as f32).min(1.0);
    let frac = step as f32 / total.max(1) as f32;
    let cos = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
    w * (min_frac + (1.0 - min_frac) * cos)
}

/// Architecture hyperparameters for [`MelVoiceAdapter`].
#[derive(Debug, Clone, Copy)]
pub struct MelAdapterConfig {
    /// Mel bin count (`100` for `Vocos-24kHz`).
    pub n_mel: usize,
    /// Conditioning channels concatenated to `mel_src` (`2` = `[log_f0_norm, vuv]`).
    pub cond_ch: usize,
    /// Hidden width (`256`).
    pub dim: usize,
    /// ConvNeXt MLP width (`768`).
    pub inter: usize,
    /// Number of `ConvNeXt-1D` residual blocks (`8`).
    pub n_blocks: usize,
    /// Number of acoustic domains (`2`: `0 = distilled`, `1 = real studio`).
    pub n_domains: usize,
}

impl Default for MelAdapterConfig {
    fn default() -> Self {
        Self {
            n_mel: VOCOS_NMEL,
            cond_ch: 2,
            dim: 256,
            inter: 768,
            n_blocks: 8,
            n_domains: 2,
        }
    }
}

/// One length-invariant `ConvNeXt-1D` residual block (`dw k=7 -> LN -> pw1 GELU -> pw2 +
/// residual`).
#[derive(Debug)]
struct AdapterBlock<B: Backend> {
    dw_w: GpuParam<B>,
    dw_b: GpuParam<B>,
    ln_w: GpuParam<B>,
    ln_b: GpuParam<B>,
    pw1_w: GpuParam<B>,
    pw1_b: GpuParam<B>,
    pw2_w: GpuParam<B>,
    pw2_b: GpuParam<B>,
}

/// Per-step loss breakdown returned by [`MelVoiceAdapter::train_step`].
#[derive(Debug, Clone, Copy)]
pub struct MelAdapterLosses {
    /// Frame-wise Mel L1 loss (in normalized units).
    pub mel_l1: f32,
    /// 7-bin frequency-smoothed vocal-tract envelope L1 loss.
    pub env_l1: f32,
    /// Frequency-derivative harmonic sharpness (`∂/∂m`) L1 loss.
    pub df_l1: f32,
    /// Temporal-derivative transient (`∂/∂t`) L1 loss.
    pub dt_l1: f32,
}

/// Pure-Rust GPU Residual Spectral Voice Adapter (`~3.4M` params, `LayerNorm`-only).
#[derive(Debug)]
pub struct MelVoiceAdapter<B: Backend> {
    cfg: MelAdapterConfig,
    stem_w: GpuParam<B>,
    stem_b: GpuParam<B>,
    domain_emb: GpuParam<B>,
    stem_ln_w: GpuParam<B>,
    stem_ln_b: GpuParam<B>,
    blocks: Vec<AdapterBlock<B>>,
    final_ln_w: GpuParam<B>,
    final_ln_b: GpuParam<B>,
    out_w: GpuParam<B>,
    out_b: GpuParam<B>,
}

impl<B: Backend> MelVoiceAdapter<B> {
    /// Creates a freshly initialized `MelVoiceAdapter` with zero-initialized residual output head
    /// so step-0 output identically equals `mel_src`.
    ///
    /// # Errors
    /// Propagates GPU allocation errors.
    pub fn new(dev: &B, cfg: MelAdapterConfig, seed: u64) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let in_ch = cfg.n_mel + cfg.cond_ch;
        let d = cfg.dim;
        let inter = cfg.inter;

        let stem_k = (1.0 / (in_ch * 5) as f32).sqrt();
        let stem_w = GpuParam::new(
            dev,
            "stem.weight",
            vec![d, in_ch, 5],
            &rand_uniform(&mut rng, d * in_ch * 5, stem_k),
            false,
        )?;
        let stem_b = GpuParam::new(dev, "stem.bias", vec![d], &vec![0.0; d], false)?;
        let domain_emb = GpuParam::new(
            dev,
            "domain_emb.weight",
            vec![cfg.n_domains, d],
            &rand_uniform(&mut rng, cfg.n_domains * d, 0.02),
            false,
        )?;
        let stem_ln_w = GpuParam::new(dev, "stem_ln.weight", vec![d], &vec![1.0; d], false)?;
        let stem_ln_b = GpuParam::new(dev, "stem_ln.bias", vec![d], &vec![0.0; d], false)?;

        let dw_k = (1.0 / 7.0f32).sqrt();
        let pw1_k = (1.0 / d as f32).sqrt();
        let pw2_k = (0.25 / (inter * cfg.n_blocks.max(1)) as f32).sqrt();
        let mut blocks = Vec::with_capacity(cfg.n_blocks);
        for i in 0..cfg.n_blocks {
            let p = format!("blocks.{i}");
            blocks.push(AdapterBlock {
                dw_w: GpuParam::new(
                    dev,
                    format!("{p}.dw.weight"),
                    vec![d, 1, 7],
                    &rand_uniform(&mut rng, d * 7, dw_k),
                    false,
                )?,
                dw_b: GpuParam::new(dev, format!("{p}.dw.bias"), vec![d], &vec![0.0; d], false)?,
                ln_w: GpuParam::new(dev, format!("{p}.ln.weight"), vec![d], &vec![1.0; d], false)?,
                ln_b: GpuParam::new(dev, format!("{p}.ln.bias"), vec![d], &vec![0.0; d], false)?,
                pw1_w: GpuParam::new(
                    dev,
                    format!("{p}.pw1.weight"),
                    vec![inter, d],
                    &rand_uniform(&mut rng, inter * d, pw1_k),
                    false,
                )?,
                pw1_b: GpuParam::new(
                    dev,
                    format!("{p}.pw1.bias"),
                    vec![inter],
                    &vec![0.0; inter],
                    false,
                )?,
                pw2_w: GpuParam::new(
                    dev,
                    format!("{p}.pw2.weight"),
                    vec![d, inter],
                    &rand_uniform(&mut rng, d * inter, pw2_k),
                    false,
                )?,
                pw2_b: GpuParam::new(dev, format!("{p}.pw2.bias"), vec![d], &vec![0.0; d], false)?,
            });
        }
        let final_ln_w = GpuParam::new(dev, "final_ln.weight", vec![d], &vec![1.0; d], false)?;
        let final_ln_b = GpuParam::new(dev, "final_ln.bias", vec![d], &vec![0.0; d], false)?;
        // Zero-init residual head: at step 0, mel_out == mel_src identically!
        let out_w = GpuParam::new(
            dev,
            "out.weight",
            vec![cfg.n_mel, d, 3],
            &vec![0.0; cfg.n_mel * d * 3],
            false,
        )?;
        let out_b = GpuParam::new(
            dev,
            "out.bias",
            vec![cfg.n_mel],
            &vec![0.0; cfg.n_mel],
            false,
        )?;

        Ok(Self {
            cfg,
            stem_w,
            stem_b,
            domain_emb,
            stem_ln_w,
            stem_ln_b,
            blocks,
            final_ln_w,
            final_ln_b,
            out_w,
            out_b,
        })
    }

    /// Returns all trainable parameters in deterministic order.
    #[must_use]
    pub fn params(&self) -> Vec<&GpuParam<B>> {
        let mut out = vec![
            &self.stem_w,
            &self.stem_b,
            &self.domain_emb,
            &self.stem_ln_w,
            &self.stem_ln_b,
        ];
        for b in &self.blocks {
            out.extend([
                &b.dw_w, &b.dw_b, &b.ln_w, &b.ln_b, &b.pw1_w, &b.pw1_b, &b.pw2_w, &b.pw2_b,
            ]);
        }
        out.extend([&self.final_ln_w, &self.final_ln_b, &self.out_w, &self.out_b]);
        out
    }

    /// Total scalar parameter count.
    #[must_use]
    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.len).sum()
    }

    /// Loads saved adapter weights from safetensors.
    ///
    /// # Errors
    /// Propagates missing tensor or GPU write errors.
    pub fn load_safetensors(&mut self, st: &SafeTensors<'_>) -> Result<()> {
        let mut all = vec![
            &mut self.stem_w,
            &mut self.stem_b,
            &mut self.domain_emb,
            &mut self.stem_ln_w,
            &mut self.stem_ln_b,
        ];
        for b in &mut self.blocks {
            all.extend([
                &mut b.dw_w,
                &mut b.dw_b,
                &mut b.ln_w,
                &mut b.ln_b,
                &mut b.pw1_w,
                &mut b.pw1_b,
                &mut b.pw2_w,
                &mut b.pw2_b,
            ]);
        }
        all.extend([
            &mut self.final_ln_w,
            &mut self.final_ln_b,
            &mut self.out_w,
            &mut self.out_b,
        ]);
        for p in all {
            let (_, vals) = read_f32_tensor(st, &p.name)?;
            if vals.len() != p.len {
                return Err(AudioTrainError::InvalidArg(format!(
                    "mel_adapter tensor {} len mismatch: {} vs {}",
                    p.name,
                    vals.len(),
                    p.len
                )));
            }
            p.w.write_slice(&vals)?;
        }
        Ok(())
    }

    /// Runs one complete forward + multi-term harmonic-preserving loss + backward pass on GPU,
    /// populating parameter gradients cleanly.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    pub fn train_step(
        &mut self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        mel_src_in: &[f32], // [B, T, n_mel] (optionally noised input to backbone)
        mel_src_clean: &[f32], // [B, T, n_mel] (clean residual skip base)
        f0_cond: &[f32],    // [B, T, cond_ch]
        mel_tgt: &[f32],    // [B, T, n_mel]
        domains: &[u32],    // [B]
        batch: usize,
        t_len: usize,
    ) -> Result<MelAdapterLosses> {
        let n_mel = self.cfg.n_mel;
        let cond_ch = self.cfg.cond_ch;
        let in_ch = n_mel + cond_ch;
        let d = self.cfg.dim;
        let inter = self.cfg.inter;
        let rows = batch * t_len;

        // Build concatenated input [B, T, in_ch]
        let mut x_in = Vec::with_capacity(rows * in_ch);
        for r in 0..rows {
            x_in.extend_from_slice(&mel_src_in[r * n_mel..(r + 1) * n_mel]);
            x_in.extend_from_slice(&f0_cond[r * cond_ch..(r + 1) * cond_ch]);
        }
        let b_in = dev.buffer_from_slice(&x_in)?;
        let b_dom = dev.buffer_from_slice(domains)?;

        // Zero parameter grads
        let all_p = self.params();
        {
            let mut enc = dev.begin_batch()?;
            for p in &all_p {
                ops.fill(&mut enc, p.g.view(), p.len, 0.0)?;
            }
            enc.commit_and_wait()?;
        }

        // Allocate forward caches
        let b_stem_col = alloc_f32(dev, rows * in_ch * 5, false)?;
        let b_stem_out = alloc_f32(dev, rows * d, false)?;
        let b_stem_m = alloc_f32(dev, rows, false)?;
        let b_stem_r = alloc_f32(dev, rows, false)?;
        let mut xs = Vec::with_capacity(self.cfg.n_blocks + 1);
        for _ in 0..=self.cfg.n_blocks {
            xs.push(alloc_f32(dev, rows * d, false)?);
        }
        let mut c_dw = Vec::with_capacity(self.cfg.n_blocks);
        let mut c_lnm = Vec::with_capacity(self.cfg.n_blocks);
        let mut c_lnr = Vec::with_capacity(self.cfg.n_blocks);
        let mut c_ln = Vec::with_capacity(self.cfg.n_blocks);
        let mut c_pw1 = Vec::with_capacity(self.cfg.n_blocks);
        let mut c_gelu = Vec::with_capacity(self.cfg.n_blocks);
        let mut c_pw2 = Vec::with_capacity(self.cfg.n_blocks);
        for _ in 0..self.cfg.n_blocks {
            c_dw.push(alloc_f32(dev, rows * d, false)?);
            c_lnm.push(alloc_f32(dev, rows, false)?);
            c_lnr.push(alloc_f32(dev, rows, false)?);
            c_ln.push(alloc_f32(dev, rows * d, false)?);
            c_pw1.push(alloc_f32(dev, rows * inter, false)?);
            c_gelu.push(alloc_f32(dev, rows * inter, false)?);
            c_pw2.push(alloc_f32(dev, rows * d, false)?);
        }
        let b_fln_m = alloc_f32(dev, rows, false)?;
        let b_fln_r = alloc_f32(dev, rows, false)?;
        let b_fln = alloc_f32(dev, rows * d, false)?;
        let b_out_col = alloc_f32(dev, rows * d * 3, false)?;
        let b_delta = alloc_f32(dev, rows * n_mel, true)?;

        let p_stem = Im2Col1dParams {
            batch: batch as u32,
            t_in: t_len as u32,
            c_in: in_ch as u32,
            kernel_size: 5,
            stride: 1,
            pad: 2,
            dilation: 1,
            t_out: t_len as u32,
        };
        let p_out = Im2Col1dParams {
            batch: batch as u32,
            t_in: t_len as u32,
            c_in: d as u32,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            dilation: 1,
            t_out: t_len as u32,
        };
        let p_dw = Conv1dDwParams {
            batch: batch as u32,
            t_len: t_len as u32,
            channels: d as u32,
            kernel_size: 7,
            pad: 3,
            has_bias: 1,
            beta: 0.0,
            _pad0: 0,
        };

        // Forward command buffer
        {
            let mut enc = dev.begin_batch()?;
            ops.im2col_1d(&mut enc, b_in.view(), b_stem_col.view(), p_stem)?;
            ops.gemm_nt(
                &mut enc,
                b_stem_col.view(),
                self.stem_w.w.view(),
                self.stem_b.w.view(),
                b_stem_out.view(),
                rows,
                in_ch * 5,
                d,
                true,
                1.0,
                0.0,
            )?;
            ops.add_dom(
                &mut enc,
                self.domain_emb.w.view(),
                b_dom.view(),
                b_stem_out.view(),
                batch,
                t_len,
                d,
            )?;
            ops.layernorm_fwd(
                &mut enc,
                b_stem_out.view(),
                self.stem_ln_w.w.view(),
                self.stem_ln_b.w.view(),
                xs[0].view(),
                b_stem_m.view(),
                b_stem_r.view(),
                rows,
                d,
                1e-6,
            )?;
            for (i, blk) in self.blocks.iter().enumerate() {
                ops.conv1d_dw_fwd(
                    &mut enc,
                    xs[i].view(),
                    blk.dw_w.w.view(),
                    blk.dw_b.w.view(),
                    c_dw[i].view(),
                    p_dw,
                )?;
                ops.layernorm_fwd(
                    &mut enc,
                    c_dw[i].view(),
                    blk.ln_w.w.view(),
                    blk.ln_b.w.view(),
                    c_ln[i].view(),
                    c_lnm[i].view(),
                    c_lnr[i].view(),
                    rows,
                    d,
                    1e-6,
                )?;
                ops.gemm_nt_gelu(
                    &mut enc,
                    c_ln[i].view(),
                    blk.pw1_w.w.view(),
                    blk.pw1_b.w.view(),
                    c_pw1[i].view(),
                    c_gelu[i].view(),
                    rows,
                    d,
                    inter,
                )?;
                ops.gemm_nt(
                    &mut enc,
                    c_gelu[i].view(),
                    blk.pw2_w.w.view(),
                    blk.pw2_b.w.view(),
                    c_pw2[i].view(),
                    rows,
                    inter,
                    d,
                    true,
                    1.0,
                    0.0,
                )?;
                ops.axpby(
                    &mut enc,
                    xs[i].view(),
                    c_pw2[i].view(),
                    xs[i + 1].view(),
                    rows * d,
                    1.0,
                    1.0,
                )?;
            }
            ops.layernorm_fwd(
                &mut enc,
                xs[self.cfg.n_blocks].view(),
                self.final_ln_w.w.view(),
                self.final_ln_b.w.view(),
                b_fln.view(),
                b_fln_m.view(),
                b_fln_r.view(),
                rows,
                d,
                1e-6,
            )?;
            ops.im2col_1d(&mut enc, b_fln.view(), b_out_col.view(), p_out)?;
            ops.gemm_nt(
                &mut enc,
                b_out_col.view(),
                self.out_w.w.view(),
                self.out_b.w.view(),
                b_delta.view(),
                rows,
                d * 3,
                n_mel,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }

        // Exact multi-term harmonic-preserving loss & gradient on host:
        // L = 1.0 * L1(pred, tgt) + 1.5 * L1(box7(pred), box7(tgt)) + 1.0 * L1(df(pred), df(tgt)) +
        // 0.5 * L1(dt(pred), dt(tgt))
        let delta_h: Vec<f32> = b_delta.to_vec()?;
        let n_tot = (rows * n_mel) as f32;
        let mut pred = vec![0.0f32; rows * n_mel];
        for i in 0..pred.len() {
            pred[i] = mel_src_clean[i] + delta_h[i];
        }
        let mut d_pred = vec![0.0f32; rows * n_mel];
        let (mut l_mel, mut l_env, mut l_df, mut l_dt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

        // 1. Frame-wise Mel L1 (weight 1.0)
        let s_mel = 1.0 / n_tot;
        for i in 0..pred.len() {
            let diff = pred[i] - mel_tgt[i];
            l_mel += f64::from(diff.abs());
            if diff > 0.0 {
                d_pred[i] += s_mel;
            } else if diff < 0.0 {
                d_pred[i] -= s_mel;
            }
        }

        // 2. Smooth 7-bin vocal-tract envelope L1 (weight 1.5, radius=3 -> window 7)
        let n_env_bins = n_mel.saturating_sub(6);
        if n_env_bins > 0 {
            let n_env_tot = (rows * n_env_bins) as f32;
            let s_env = 1.5 / (n_env_tot * 7.0);
            for r in 0..rows {
                let pr = &pred[r * n_mel..(r + 1) * n_mel];
                let tr = &mel_tgt[r * n_mel..(r + 1) * n_mel];
                let dr = &mut d_pred[r * n_mel..(r + 1) * n_mel];
                for m in 0..n_env_bins {
                    let mut diff_sum = 0.0f32;
                    for k in 0..7 {
                        diff_sum += pr[m + k] - tr[m + k];
                    }
                    let diff_avg = diff_sum / 7.0;
                    l_env += f64::from(diff_avg.abs());
                    let g = if diff_avg > 0.0 {
                        s_env
                    } else if diff_avg < 0.0 {
                        -s_env
                    } else {
                        0.0
                    };
                    if g != 0.0 {
                        for k in 0..7 {
                            dr[m + k] += g;
                        }
                    }
                }
            }
        }

        // 3. Frequency-derivative harmonic sharpness L1 (weight 1.0)
        if n_mel > 1 {
            let n_df = (rows * (n_mel - 1)) as f32;
            let s_df = 1.0 / n_df;
            for r in 0..rows {
                let base = r * n_mel;
                for m in 0..n_mel - 1 {
                    let dp = pred[base + m + 1] - pred[base + m];
                    let dt = mel_tgt[base + m + 1] - mel_tgt[base + m];
                    let diff = dp - dt;
                    l_df += f64::from(diff.abs());
                    if diff > 0.0 {
                        d_pred[base + m + 1] += s_df;
                        d_pred[base + m] -= s_df;
                    } else if diff < 0.0 {
                        d_pred[base + m + 1] -= s_df;
                        d_pred[base + m] += s_df;
                    }
                }
            }
        }

        // 4. Temporal-derivative transient L1 (weight 0.5)
        if t_len > 1 {
            let n_dt = (batch * (t_len - 1) * n_mel) as f32;
            let s_dt = 0.5 / n_dt;
            for b in 0..batch {
                for t in 0..t_len - 1 {
                    let r0 = (b * t_len + t) * n_mel;
                    let r1 = (b * t_len + t + 1) * n_mel;
                    for m in 0..n_mel {
                        let dp = pred[r1 + m] - pred[r0 + m];
                        let dt = mel_tgt[r1 + m] - mel_tgt[r0 + m];
                        let diff = dp - dt;
                        l_dt += f64::from(diff.abs());
                        if diff > 0.0 {
                            d_pred[r1 + m] += s_dt;
                            d_pred[r0 + m] -= s_dt;
                        } else if diff < 0.0 {
                            d_pred[r1 + m] -= s_dt;
                            d_pred[r0 + m] += s_dt;
                        }
                    }
                }
            }
        }

        let losses = MelAdapterLosses {
            mel_l1: (l_mel / f64::from(n_tot)) as f32,
            env_l1: if n_env_bins > 0 {
                (l_env / (rows * n_env_bins) as f64) as f32
            } else {
                0.0
            },
            df_l1: if n_mel > 1 {
                (l_df / (rows * (n_mel - 1)) as f64) as f32
            } else {
                0.0
            },
            dt_l1: if t_len > 1 {
                (l_dt / (batch * (t_len - 1) * n_mel) as f64) as f32
            } else {
                0.0
            },
        };

        // Backward command buffer
        let b_ddelta = dev.buffer_from_slice(&d_pred)?;
        let b_dout_col = alloc_f32(dev, rows * d * 3, false)?;
        let b_dfln = alloc_f32(dev, rows * d, false)?;
        let b_dcur = alloc_f32(dev, rows * d, false)?;
        let b_dgelu = alloc_f32(dev, rows * inter, false)?;
        let b_dpw1 = alloc_f32(dev, rows * inter, false)?;
        let b_dln = alloc_f32(dev, rows * d, false)?;
        let b_ddw = alloc_f32(dev, rows * d, false)?;
        let b_dstem = alloc_f32(dev, rows * d, true)?;
        let mut p_dw_b = p_dw;
        p_dw_b.beta = 1.0;

        {
            let mut enc = dev.begin_batch()?;
            ops.gemm_tn(
                &mut enc,
                b_ddelta.view(),
                b_out_col.view(),
                self.out_w.g.view(),
                n_mel,
                rows,
                d * 3,
                1.0,
                1.0,
            )?;
            ops.bias_bwd(
                &mut enc,
                b_ddelta.view(),
                self.out_b.g.view(),
                rows,
                n_mel,
                1.0,
            )?;
            ops.gemm_nn(
                &mut enc,
                b_ddelta.view(),
                self.out_w.w.view(),
                b_dout_col.view(),
                rows,
                n_mel,
                d * 3,
                1.0,
                0.0,
            )?;
            ops.col2im_1d(&mut enc, b_dout_col.view(), b_dfln.view(), p_out)?;
            ops.layernorm_bwd(
                &mut enc,
                xs[self.cfg.n_blocks].view(),
                self.final_ln_w.w.view(),
                b_fln_m.view(),
                b_fln_r.view(),
                b_dfln.view(),
                b_dcur.view(),
                self.final_ln_w.g.view(),
                self.final_ln_b.g.view(),
                rows,
                d,
                0.0,
                1.0,
            )?;

            for (i, blk) in self.blocks.iter().enumerate().rev() {
                ops.gemm_tn(
                    &mut enc,
                    b_dcur.view(),
                    c_gelu[i].view(),
                    blk.pw2_w.g.view(),
                    d,
                    rows,
                    inter,
                    1.0,
                    1.0,
                )?;
                ops.bias_bwd(&mut enc, b_dcur.view(), blk.pw2_b.g.view(), rows, d, 1.0)?;
                ops.gemm_nn(
                    &mut enc,
                    b_dcur.view(),
                    blk.pw2_w.w.view(),
                    b_dgelu.view(),
                    rows,
                    d,
                    inter,
                    1.0,
                    0.0,
                )?;
                ops.gelu_bwd(
                    &mut enc,
                    c_pw1[i].view(),
                    b_dgelu.view(),
                    b_dpw1.view(),
                    rows * inter,
                )?;
                ops.gemm_tn(
                    &mut enc,
                    b_dpw1.view(),
                    c_ln[i].view(),
                    blk.pw1_w.g.view(),
                    inter,
                    rows,
                    d,
                    1.0,
                    1.0,
                )?;
                ops.bias_bwd(
                    &mut enc,
                    b_dpw1.view(),
                    blk.pw1_b.g.view(),
                    rows,
                    inter,
                    1.0,
                )?;
                ops.gemm_nn(
                    &mut enc,
                    b_dpw1.view(),
                    blk.pw1_w.w.view(),
                    b_dln.view(),
                    rows,
                    inter,
                    d,
                    1.0,
                    0.0,
                )?;
                ops.layernorm_bwd(
                    &mut enc,
                    c_dw[i].view(),
                    blk.ln_w.w.view(),
                    c_lnm[i].view(),
                    c_lnr[i].view(),
                    b_dln.view(),
                    b_ddw.view(),
                    blk.ln_w.g.view(),
                    blk.ln_b.g.view(),
                    rows,
                    d,
                    0.0,
                    1.0,
                )?;
                ops.conv1d_dw_bwd_dw(
                    &mut enc,
                    xs[i].view(),
                    b_ddw.view(),
                    blk.dw_w.g.view(),
                    blk.dw_b.g.view(),
                    p_dw_b,
                )?;
                // Accumulate residual gradient onto b_dcur (beta = 1.0)
                ops.conv1d_dw_bwd_dx(
                    &mut enc,
                    b_ddw.view(),
                    blk.dw_w.w.view(),
                    b_dcur.view(),
                    p_dw_b,
                )?;
            }

            ops.layernorm_bwd(
                &mut enc,
                b_stem_out.view(),
                self.stem_ln_w.w.view(),
                b_stem_m.view(),
                b_stem_r.view(),
                b_dcur.view(),
                b_dstem.view(),
                self.stem_ln_w.g.view(),
                self.stem_ln_b.g.view(),
                rows,
                d,
                0.0,
                1.0,
            )?;
            ops.gemm_tn(
                &mut enc,
                b_dstem.view(),
                b_stem_col.view(),
                self.stem_w.g.view(),
                d,
                rows,
                in_ch * 5,
                1.0,
                1.0,
            )?;
            ops.bias_bwd(&mut enc, b_dstem.view(), self.stem_b.g.view(), rows, d, 1.0)?;
            enc.commit_and_wait()?;
        }

        // Accumulate domain_emb grad on host (tiny: n_domains * dim)
        let dstem_h: Vec<f32> = b_dstem.to_vec()?;
        let mut d_dom = vec![0.0f32; self.cfg.n_domains * d];
        for (b, &dom) in domains.iter().enumerate().take(batch) {
            let di = (dom as usize).min(self.cfg.n_domains - 1);
            for t in 0..t_len {
                let row = &dstem_h[(b * t_len + t) * d..(b * t_len + t + 1) * d];
                for c in 0..d {
                    d_dom[di * d + c] += row[c];
                }
            }
        }
        self.domain_emb.g.write_slice(&d_dom)?;
        Ok(losses)
    }

    /// Runs single-utterance inference returning `mel_src + alpha * delta` (in normalized units).
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    pub fn infer_single(
        &self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        mel_src_norm: &[f32], // [T, n_mel]
        f0_cond: &[f32],      // [T, cond_ch]
        domain: u32,
        t_len: usize,
        alpha: f32,
    ) -> Result<Vec<f32>> {
        let n_mel = self.cfg.n_mel;
        let cond_ch = self.cfg.cond_ch;
        let in_ch = n_mel + cond_ch;
        let d = self.cfg.dim;
        let inter = self.cfg.inter;

        let mut x_in = Vec::with_capacity(t_len * in_ch);
        for t in 0..t_len {
            x_in.extend_from_slice(&mel_src_norm[t * n_mel..(t + 1) * n_mel]);
            x_in.extend_from_slice(&f0_cond[t * cond_ch..(t + 1) * cond_ch]);
        }
        let b_in = dev.buffer_from_slice(&x_in)?;
        let b_dom = dev.buffer_from_slice(&[domain])?;
        let b_stem_col = alloc_f32(dev, t_len * in_ch * 5, false)?;
        let b_stem_out = alloc_f32(dev, t_len * d, false)?;
        let b_xa = alloc_f32(dev, t_len * d, false)?;
        let b_xb = alloc_f32(dev, t_len * d, false)?;
        let b_dw = alloc_f32(dev, t_len * d, false)?;
        let b_ln = alloc_f32(dev, t_len * d, false)?;
        let b_lnm = alloc_f32(dev, t_len, false)?;
        let b_lnr = alloc_f32(dev, t_len, false)?;
        let b_pw1 = alloc_f32(dev, t_len * inter, false)?;
        let b_gelu = alloc_f32(dev, t_len * inter, false)?;
        let b_pw2 = alloc_f32(dev, t_len * d, false)?;
        let b_fln = alloc_f32(dev, t_len * d, false)?;
        let b_out_col = alloc_f32(dev, t_len * d * 3, false)?;
        let b_delta = alloc_f32(dev, t_len * n_mel, true)?;

        let p_stem = Im2Col1dParams {
            batch: 1,
            t_in: t_len as u32,
            c_in: in_ch as u32,
            kernel_size: 5,
            stride: 1,
            pad: 2,
            dilation: 1,
            t_out: t_len as u32,
        };
        let p_out = Im2Col1dParams {
            batch: 1,
            t_in: t_len as u32,
            c_in: d as u32,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            dilation: 1,
            t_out: t_len as u32,
        };
        let p_dw = Conv1dDwParams {
            batch: 1,
            t_len: t_len as u32,
            channels: d as u32,
            kernel_size: 7,
            pad: 3,
            has_bias: 1,
            beta: 0.0,
            _pad0: 0,
        };

        {
            let mut enc = dev.begin_batch()?;
            ops.im2col_1d(&mut enc, b_in.view(), b_stem_col.view(), p_stem)?;
            ops.gemm_nt(
                &mut enc,
                b_stem_col.view(),
                self.stem_w.w.view(),
                self.stem_b.w.view(),
                b_stem_out.view(),
                t_len,
                in_ch * 5,
                d,
                true,
                1.0,
                0.0,
            )?;
            ops.add_dom(
                &mut enc,
                self.domain_emb.w.view(),
                b_dom.view(),
                b_stem_out.view(),
                1,
                t_len,
                d,
            )?;
            ops.layernorm_fwd(
                &mut enc,
                b_stem_out.view(),
                self.stem_ln_w.w.view(),
                self.stem_ln_b.w.view(),
                b_xa.view(),
                b_lnm.view(),
                b_lnr.view(),
                t_len,
                d,
                1e-6,
            )?;
            for (i, blk) in self.blocks.iter().enumerate() {
                let (xi, xo) = if i % 2 == 0 {
                    (b_xa.view(), b_xb.view())
                } else {
                    (b_xb.view(), b_xa.view())
                };
                ops.conv1d_dw_fwd(
                    &mut enc,
                    xi,
                    blk.dw_w.w.view(),
                    blk.dw_b.w.view(),
                    b_dw.view(),
                    p_dw,
                )?;
                ops.layernorm_fwd(
                    &mut enc,
                    b_dw.view(),
                    blk.ln_w.w.view(),
                    blk.ln_b.w.view(),
                    b_ln.view(),
                    b_lnm.view(),
                    b_lnr.view(),
                    t_len,
                    d,
                    1e-6,
                )?;
                ops.gemm_nt_gelu(
                    &mut enc,
                    b_ln.view(),
                    blk.pw1_w.w.view(),
                    blk.pw1_b.w.view(),
                    b_pw1.view(),
                    b_gelu.view(),
                    t_len,
                    d,
                    inter,
                )?;
                ops.gemm_nt(
                    &mut enc,
                    b_gelu.view(),
                    blk.pw2_w.w.view(),
                    blk.pw2_b.w.view(),
                    b_pw2.view(),
                    t_len,
                    inter,
                    d,
                    true,
                    1.0,
                    0.0,
                )?;
                ops.axpby(&mut enc, xi, b_pw2.view(), xo, t_len * d, 1.0, 1.0)?;
            }
            let last_x = if self.cfg.n_blocks.is_multiple_of(2) {
                b_xa.view()
            } else {
                b_xb.view()
            };
            ops.layernorm_fwd(
                &mut enc,
                last_x,
                self.final_ln_w.w.view(),
                self.final_ln_b.w.view(),
                b_fln.view(),
                b_lnm.view(),
                b_lnr.view(),
                t_len,
                d,
                1e-6,
            )?;
            ops.im2col_1d(&mut enc, b_fln.view(), b_out_col.view(), p_out)?;
            ops.gemm_nt(
                &mut enc,
                b_out_col.view(),
                self.out_w.w.view(),
                self.out_b.w.view(),
                b_delta.view(),
                t_len,
                d * 3,
                n_mel,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }

        let delta: Vec<f32> = b_delta.to_vec()?;
        Ok(mel_src_norm
            .iter()
            .zip(delta.iter())
            .map(|(&s, &d)| s + alpha * d)
            .collect())
    }
}

// ============================================================================
// Frame-Aligned Mel-Pair Dataset (`MELPAIR1`) Packing, Loading & Training
// ============================================================================

/// One exact frame-aligned `(mel_src, mel_tgt, f0)` training example at `Vocos-24kHz` (`hop=256`).
#[derive(Debug, Clone)]
pub struct MelPairExample {
    /// Domain ID (`0 = distilled`, `1 = real studio`).
    pub domain: u32,
    /// Number of `hop=256` frames.
    pub t_len: usize,
    /// Quantized source log-Mel (`val * 1000`, `[T, 100]`).
    pub mel_src_q: Vec<i16>,
    /// Quantized target log-Mel (`val * 1000`, `[T, 100]`).
    pub mel_tgt_q: Vec<i16>,
    /// Continuous raw F0 in Hz (`0.0` = unvoiced, `[T]`).
    pub f0: Vec<f32>,
}

/// Loaded `MELPAIR1` dataset with global normalization statistics.
#[derive(Debug, Clone)]
pub struct MelPairDataset {
    /// Number of Mel bins (`100`).
    pub n_mel: usize,
    /// Target Mel mean.
    pub mel_mean: f32,
    /// Target Mel std.
    pub mel_std: f32,
    /// Paired utterances.
    pub items: Vec<MelPairExample>,
}

/// Loads a binary `MELPAIR1` dataset from disk.
///
/// # Errors
/// Propagates file I/O or format errors.
pub fn load_mel_pairs(path: &Path) -> Result<MelPairDataset> {
    let mut f = std::fs::File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic != MELPAIR_MAGIC {
        return Err(AudioTrainError::InvalidArg(format!(
            "invalid MELPAIR1 magic in {}",
            path.display()
        )));
    }
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr)?;
    let n = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
    let n_mel = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    let mel_mean = f32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let mel_std = f32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    let mut items = Vec::with_capacity(n);
    for _ in 0..n {
        let mut ih = [0u8; 8];
        f.read_exact(&mut ih)?;
        let domain = u32::from_le_bytes([ih[0], ih[1], ih[2], ih[3]]);
        let t_len = u32::from_le_bytes([ih[4], ih[5], ih[6], ih[7]]) as usize;
        let mel_bytes = t_len * n_mel * 2;
        let mut raw_src = vec![0u8; mel_bytes];
        let mut raw_tgt = vec![0u8; mel_bytes];
        let mut raw_f0 = vec![0u8; t_len * 4];
        f.read_exact(&mut raw_src)?;
        f.read_exact(&mut raw_tgt)?;
        f.read_exact(&mut raw_f0)?;
        let mel_src_q: Vec<i16> = raw_src
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_le_bytes(c))
            .collect();
        let mel_tgt_q: Vec<i16> = raw_tgt
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_le_bytes(c))
            .collect();
        let f0: Vec<f32> = raw_f0
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        items.push(MelPairExample {
            domain,
            t_len,
            mel_src_q,
            mel_tgt_q,
            f0,
        });
    }
    Ok(MelPairDataset {
        n_mel,
        mel_mean,
        mel_std,
        items,
    })
}

fn normalize_wav_rms(mut wav: Vec<f32>, target_rms: f32) -> Option<Vec<f32>> {
    let peak = wav.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    if peak > 2.0 {
        let denom = if peak <= 40_000.0 { 32_768.0 } else { peak };
        for v in &mut wav {
            *v /= denom;
        }
    }
    let rms = (wav.iter().map(|&x| x * x).sum::<f32>() / wav.len().max(1) as f32).sqrt();
    if rms < 1e-4 {
        return None;
    }
    let post_peak = wav.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-5);
    let gain = (target_rms / rms).clamp(0.35, 3.5).min(0.95 / post_peak);
    for v in &mut wav {
        *v *= gain;
    }
    Some(wav)
}

fn compute_kokoro_n_from_mel80(log_mel_cl: &[f32], n_frames: usize) -> Vec<f32> {
    let t_mel = log_mel_cl.len() / 80;
    let mut out = vec![-9.5f32; n_frames];
    for (t, dst) in out.iter_mut().enumerate() {
        let mt = t.min(t_mel.saturating_sub(1));
        let row = &log_mel_cl[mt * 80..(mt + 1) * 80];
        let mut sum_sq = 0.0f64;
        for &lm in row {
            let mag = f64::from(lm).exp();
            sum_sq += mag * mag;
        }
        let l2_log = sum_sq.sqrt().max(1e-5).ln() as f32;
        *dst = (1.837 * l2_log + 6.925).clamp(-10.0, 9.5);
    }
    out
}

fn resample_f0_linear(f0_old: &[f32], t_new: usize) -> Vec<f32> {
    if f0_old.is_empty() || t_new == 0 {
        return vec![0.0f32; t_new];
    }
    let t_old = f0_old.len();
    let mut out = vec![0.0f32; t_new];
    for (i, dst) in out.iter_mut().enumerate() {
        let pos = if t_new > 1 {
            (i as f32) * (t_old - 1) as f32 / (t_new - 1) as f32
        } else {
            0.0
        };
        let i0 = (pos.floor() as usize).min(t_old - 1);
        let i1 = (i0 + 1).min(t_old - 1);
        let f0 = f0_old[i0];
        let f1 = f0_old[i1];
        if f0 >= 50.0 && f1 >= 50.0 {
            let frac = pos - i0 as f32;
            *dst = (f0 * (1.0 - frac) + f1 * frac).clamp(50.0, 450.0);
        } else {
            let nn = (pos.round() as usize).min(t_old - 1);
            *dst = if f0_old[nn] >= 50.0 {
                f0_old[nn].clamp(50.0, 450.0)
            } else {
                0.0
            };
        }
    }
    out
}

/// Sakoe-Chiba banded monotone DTW aligning `mel_src [T1, M]` onto `mel_tgt [T2, M]`'s exact
/// frame grid (`10.7 ms`), returning `(warped_src [T2, M], mean_cosine_similarity)`.
fn dtw_warp_mel_src_to_tgt(
    mel_src: &[f32],
    t1: usize,
    mel_tgt: &[f32],
    t2: usize,
    n_mel: usize,
    band: usize,
) -> (Vec<f32>, f32) {
    let norm_rows = |m: &[f32], t: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; t * n_mel];
        for i in 0..t {
            let row = &m[i * n_mel..(i + 1) * n_mel];
            // Clamp deep digital silence (-16.1) to -10.0 so DTW focuses on speech formants
            let mut mean = 0.0f32;
            for &v in row {
                mean += v.max(-10.0);
            }
            mean /= n_mel as f32;
            let mut n2 = 0.0f32;
            for &v in row {
                let d = v.max(-10.0) - mean;
                n2 += d * d;
            }
            let inv = 1.0 / (n2.sqrt() + 1e-6);
            for c in 0..n_mel {
                out[i * n_mel + c] = (row[c].max(-10.0) - mean) * inv;
            }
        }
        out
    };
    let s_n = norm_rows(mel_src, t1);
    let t_n = norm_rows(mel_tgt, t2);
    let band_eff = band.max(t1.abs_diff(t2) + 4);
    let inf = 1e20f64;
    let mut dp = vec![inf; t2 * t1];
    let mut bt = vec![0u8; t2 * t1]; // 0 = diag, 1 = from (j-1, i), 2 = from (j, i-1)

    let cos_cost = |j: usize, i: usize| -> f64 {
        let mut dot = 0.0f32;
        let tr = &t_n[j * n_mel..(j + 1) * n_mel];
        let sr = &s_n[i * n_mel..(i + 1) * n_mel];
        for c in 0..n_mel {
            dot += tr[c] * sr[c];
        }
        f64::from((1.0 - dot).max(0.0))
    };

    dp[0] = cos_cost(0, 0);
    for j in 0..t2 {
        let center = (j as f64 * t1 as f64 / t2.max(1) as f64).round() as usize;
        let i_lo = center.saturating_sub(band_eff);
        let i_hi = (center + band_eff + 1).min(t1);
        for i in i_lo..i_hi {
            if j == 0 && i == 0 {
                continue;
            }
            let c = cos_cost(j, i);
            let mut best = inf;
            let mut dir = 0u8;
            if j > 0 && i > 0 {
                let v = dp[(j - 1) * t1 + (i - 1)];
                if v < best {
                    best = v;
                    dir = 0;
                }
            }
            if j > 0 {
                let v = dp[(j - 1) * t1 + i] + 0.015;
                if v < best {
                    best = v;
                    dir = 1;
                }
            }
            if i > 0 {
                let v = dp[j * t1 + (i - 1)] + 0.015;
                if v < best {
                    best = v;
                    dir = 2;
                }
            }
            if best < inf * 0.5 {
                dp[j * t1 + i] = best + c;
                bt[j * t1 + i] = dir;
            }
        }
    }

    // Backtrack path and average mapped source frames per target frame j
    let mut sum_src = vec![0.0f32; t2 * n_mel];
    let mut cnt_src = vec![0u32; t2];
    let (mut j, mut i) = (t2 - 1, t1 - 1);
    let mut path_cos = 0.0f64;
    let mut path_len = 0usize;
    loop {
        let mut dot = 0.0f32;
        for c in 0..n_mel {
            sum_src[j * n_mel + c] += mel_src[i * n_mel + c];
            dot += t_n[j * n_mel + c] * s_n[i * n_mel + c];
        }
        cnt_src[j] += 1;
        path_cos += f64::from(dot);
        path_len += 1;
        if j == 0 && i == 0 {
            break;
        }
        match bt[j * t1 + i] {
            0 if j > 0 && i > 0 => {
                j -= 1;
                i -= 1;
            }
            1 if j > 0 => {
                j -= 1;
            }
            2 if i > 0 => {
                i -= 1;
            }
            _ if j > 0 => {
                j -= 1;
            }
            _ => {
                i = i.saturating_sub(1);
            }
        }
    }
    for jj in 0..t2 {
        let inv = 1.0 / cnt_src[jj].max(1) as f32;
        for c in 0..n_mel {
            sum_src[jj * n_mel + c] *= inv;
        }
    }
    let mean_sim = (path_cos / path_len.max(1) as f64) as f32;
    (sum_src, mean_sim)
}

/// Pure-Rust GPU builder: runs untouched pretrained `Kokoro` decoder (teacher-forced with
/// `(dur_gt, f0_gt, n_gt)` from each `KDAT001` clip) + `Vocos24k::extract_mel_100` + banded
/// frame-level Mel DTW to produce exact frame-synchronized `(mel_src, mel_tgt, f0)` pairs.
///
/// # Errors
/// Propagates model loading, GPU execution, or file I/O errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn pack_kokoro_mel_pairs_default(
    kokoro_model: &Path,
    voices_path: &Path,
    anchor_voice: &str,
    vocos_model: &Path,
    inputs: &[(PathBuf, u32)],
    out_pairs: &Path,
    min_pair_sim: f32,
    on_log: &mut dyn FnMut(&str),
) -> Result<(usize, f32, f32)> {
    let dev = crate::default_audio_device()?;
    let ops = dev.load_audio_ops()?;
    let kokoro = KokoroModel::load(Arc::clone(&dev), kokoro_model)?;
    let vocos = Vocos24k::load(Arc::clone(&dev), vocos_model)?;
    let mel80 = GpuMelExtractor::new(dev.as_ref())?;
    let bank = VoicepackBank::load(voices_path)?;
    let spk_idx = bank
        .names
        .iter()
        .position(|n| n == anchor_voice)
        .ok_or_else(|| {
            AudioTrainError::InvalidArg(format!("anchor voice '{anchor_voice}' not found"))
        })?;
    let style_256 = bank.style_for(spk_idx, 128).to_vec();
    let s_ac = &style_256[..128];
    let s_pr = &style_256[128..256];

    type PairRow = (u32, usize, Vec<i16>, Vec<i16>, Vec<f32>);
    let mut rows: Vec<PairRow> = Vec::new();
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut cnt = 0usize;
    let mut sim_sum = 0.0f64;
    let mut skipped = 0usize;

    for (path, dom) in inputs {
        let exs = load_kdat(path)?;
        let mut kept = 0usize;
        for (idx, ex) in exs.iter().enumerate() {
            if ex.ids.len() < 4 || ex.dur.len() != ex.ids.len() || ex.wav.len() < VOCOS_NFFT {
                skipped += 1;
                continue;
            }
            let Some(wav_tgt) = normalize_wav_rms(ex.wav.clone(), 0.085) else {
                skipped += 1;
                continue;
            };
            let dur_gt: Vec<usize> = ex.dur.iter().map(|&d| d.max(1) as usize).collect();
            let l_frames: usize = dur_gt.iter().sum();
            if l_frames < 8 || ex.ids.len() > 480 {
                skipped += 1;
                continue;
            }
            let (_, _, asr) = kokoro.extract_frozen_features(&ex.ids, &dur_gt, s_pr)?;
            let mut f0_gt = vec![0.0f32; 2 * l_frames];
            let n_copy = (2 * l_frames).min(ex.f0.len());
            f0_gt[..n_copy].copy_from_slice(&ex.f0[..n_copy]);
            let wav_buf = dev.buffer_from_slice(&wav_tgt)?;
            let m80 = mel80.extract_host(dev.as_ref(), &ops, &wav_buf, 1, wav_tgt.len())?;
            let n_gt = compute_kokoro_n_from_mel80(&m80, 2 * l_frames);
            let pros = CachedProsody {
                asr,
                f0: f0_gt.clone(),
                n: n_gt,
                l_frames,
                pred_dur: dur_gt,
            };
            let wav_src_raw = kokoro.decode_with_style(&pros, s_ac, Some(1000 + idx as u64))?;
            let Some(wav_src) = normalize_wav_rms(wav_src_raw, 0.085) else {
                skipped += 1;
                continue;
            };

            let (mel_tgt, t_tgt) = vocos.extract_mel_100(&wav_tgt)?;
            let (mel_src, t_src) = vocos.extract_mel_100(&wav_src)?;
            if t_tgt < 16 || t_src < 16 {
                skipped += 1;
                continue;
            }
            let (mel_src_aligned, pair_sim) =
                dtw_warp_mel_src_to_tgt(&mel_src, t_src, &mel_tgt, t_tgt, VOCOS_NMEL, 14);
            if idx < 3 {
                on_log(&format!(
                    "[mel-pair diag] {}[{idx}] t_src={t_src} t_tgt={t_tgt} pair_sim={pair_sim:.3}",
                    path.file_name().unwrap_or_default().to_string_lossy()
                ));
            }
            if pair_sim < min_pair_sim {
                skipped += 1;
                continue;
            }
            let f0_r = resample_f0_linear(&f0_gt, t_tgt);

            let mut src_q = Vec::with_capacity(mel_src_aligned.len());
            let mut tgt_q = Vec::with_capacity(mel_tgt.len());
            for (&ms, &mt) in mel_src_aligned.iter().zip(mel_tgt.iter()) {
                sum += f64::from(mt);
                sum_sq += f64::from(mt) * f64::from(mt);
                cnt += 1;
                src_q.push((ms.clamp(-32.0, 32.0) * 1000.0).round() as i16);
                tgt_q.push((mt.clamp(-32.0, 32.0) * 1000.0).round() as i16);
            }
            sim_sum += f64::from(pair_sim);
            rows.push((*dom, t_tgt, src_q, tgt_q, f0_r));
            kept += 1;
            if kept.is_multiple_of(50) {
                on_log(&format!(
                    "[mel-pair] {} kept={kept}/{} mean_sim={:.3}",
                    path.file_name().unwrap_or_default().to_string_lossy(),
                    exs.len(),
                    sim_sum / rows.len() as f64
                ));
            }
        }
        on_log(&format!(
            "[mel-pair] packed {kept}/{} pairs from {} (dom={dom}, mean_sim={:.3})",
            exs.len(),
            path.display(),
            sim_sum / rows.len().max(1) as f64
        ));
    }

    if rows.is_empty() || cnt == 0 {
        return Err(AudioTrainError::InvalidArg(
            "no valid Mel pairs extracted".into(),
        ));
    }
    let mel_mean = (sum / cnt as f64) as f32;
    let mel_std = ((sum_sq / cnt as f64 - f64::from(mel_mean).powi(2))
        .max(1e-6)
        .sqrt()) as f32;

    if let Some(p) = out_pairs.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut f = std::fs::File::create(out_pairs)?;
    f.write_all(MELPAIR_MAGIC)?;
    f.write_all(&(rows.len() as u32).to_le_bytes())?;
    f.write_all(&(VOCOS_NMEL as u32).to_le_bytes())?;
    f.write_all(&mel_mean.to_le_bytes())?;
    f.write_all(&mel_std.to_le_bytes())?;
    for (dom, t_len, src_q, tgt_q, f0) in &rows {
        f.write_all(&dom.to_le_bytes())?;
        f.write_all(&(*t_len as u32).to_le_bytes())?;
        for &v in src_q {
            f.write_all(&v.to_le_bytes())?;
        }
        for &v in tgt_q {
            f.write_all(&v.to_le_bytes())?;
        }
        for &v in f0 {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    on_log(&format!(
        "[mel-pair] wrote {} pairs (skipped={skipped}, mean_sim={:.3}) -> {} (mean={mel_mean:.4}, \
         std={mel_std:.4})",
        rows.len(),
        sim_sum / rows.len() as f64,
        out_pairs.display()
    ));
    Ok((rows.len(), mel_mean, mel_std))
}

/// Configuration for training [`MelVoiceAdapter`].
#[derive(Debug, Clone)]
pub struct MelAdapterTrainConfig {
    /// Path to `MELPAIR1` dataset.
    pub pairs_data: PathBuf,
    /// Output directory for checkpoints and `mel_stats.json`.
    pub out_dir: PathBuf,
    /// Total optimizer steps (`4000` default).
    pub steps: usize,
    /// Batch size (`16` default).
    pub batch_size: usize,
    /// Fixed crop window in frames (`256` = 2.73 s @ hop=256).
    pub seg_frames: usize,
    /// Peak AdamW learning rate (`3e-4` default).
    pub lr: f32,
    /// Relative sampling probability for `domain == 1` (studio) clips (`0.45` default).
    pub studio_prob: f64,
    /// Logging interval (`200`).
    pub log_every: usize,
    /// Checkpoint interval (`1000`).
    pub save_every: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

fn df_sharp_100(mel: &[f32], t_len: usize, n_mel: usize) -> f32 {
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for t in 0..t_len {
        let row = &mel[t * n_mel..(t + 1) * n_mel];
        for m in 1..n_mel {
            sum += f64::from((row[m] - row[m - 1]).abs());
            cnt += 1;
        }
    }
    (sum / cnt.max(1) as f64) as f32
}

/// Trains [`MelVoiceAdapter`] natively on Apple Metal GPU with zero PyTorch.
///
/// # Errors
/// Propagates dataset, GPU, or checkpoint I/O errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn run_mel_adapter_training_default(
    cfg: &MelAdapterTrainConfig,
    on_log: &mut dyn FnMut(&str),
) -> Result<()> {
    std::fs::create_dir_all(&cfg.out_dir)?;
    let ds = load_mel_pairs(&cfg.pairs_data)?;
    if ds.items.is_empty() {
        return Err(AudioTrainError::InvalidArg("empty MELPAIR1 dataset".into()));
    }
    let n_mel = ds.n_mel;
    let mel_mean = ds.mel_mean;
    let mel_std = ds.mel_std.max(1e-5);
    let inv_std = 1.0 / mel_std;
    std::fs::write(
        cfg.out_dir.join("mel_stats.json"),
        format!("{{\"mel_mean\": {mel_mean}, \"mel_std\": {mel_std}, \"n_mel\": {n_mel}}}\n"),
    )?;

    let mut studio: Vec<MelPairExample> =
        ds.items.iter().filter(|x| x.domain == 1).cloned().collect();
    let mut synth: Vec<MelPairExample> =
        ds.items.iter().filter(|x| x.domain == 0).cloned().collect();
    let mut rng_sp = StdRng::seed_from_u64(1);
    studio.shuffle(&mut rng_sp);
    synth.shuffle(&mut rng_sp);

    let n_val_st = studio.len().min(8);
    let n_val_sy = synth.len().min(12);
    let val_items: Vec<MelPairExample> = studio[..n_val_st]
        .iter()
        .chain(synth[..n_val_sy].iter())
        .cloned()
        .collect();
    let tr_studio = studio[n_val_st..].to_vec();
    let tr_synth = synth[n_val_sy..].to_vec();
    if tr_studio.is_empty() && tr_synth.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "no training items after val split".into(),
        ));
    }

    let prep_f0 = |pool: &[MelPairExample]| -> Vec<(Vec<f32>, Vec<f32>)> {
        pool.iter().map(|ex| interpolate_f0_host(&ex.f0)).collect()
    };
    let f0_st = prep_f0(&tr_studio);
    let f0_sy = prep_f0(&tr_synth);
    let f0_val = prep_f0(&val_items);

    let dev = crate::default_audio_device()?;
    let ops = dev.load_audio_ops()?;
    let mut adapter = MelVoiceAdapter::new(dev.as_ref(), MelAdapterConfig::default(), cfg.seed)?;
    let opt = DeviceAdamWWorkspace::new(dev.as_ref(), adapter.params().len())?;
    let mut rng = StdRng::seed_from_u64(cfg.seed + 505);

    on_log(&format!(
        "[mel-adapter] params={:.2}M  tr_studio={} tr_synth={} val={} steps={} bs={} seg={} \
         mel_norm=({mel_mean:.3}, {mel_std:.3})",
        adapter.num_params() as f64 / 1e6,
        tr_studio.len(),
        tr_synth.len(),
        val_items.len(),
        cfg.steps,
        cfg.batch_size,
        cfg.seg_frames
    ));

    let bs = cfg.batch_size;
    let seg = cfg.seg_frames;
    let t0 = Instant::now();
    let mut mel_src_clean = vec![0.0f32; bs * seg * n_mel];
    let mut mel_src_in = vec![0.0f32; bs * seg * n_mel];
    let mut mel_tgt = vec![0.0f32; bs * seg * n_mel];
    let mut f0_cond = vec![0.0f32; bs * seg * 2];
    let mut doms = vec![0u32; bs];

    for step in 0..cfg.steps {
        for (b, dom_slot) in doms.iter_mut().enumerate().take(bs) {
            let use_st =
                !tr_studio.is_empty() && (tr_synth.is_empty() || rng.random_bool(cfg.studio_prob));
            let (ex, (lf0, vuv)) = if use_st {
                let i = rng.random_range(0..tr_studio.len());
                (&tr_studio[i], &f0_st[i])
            } else {
                let i = rng.random_range(0..tr_synth.len());
                (&tr_synth[i], &f0_sy[i])
            };
            *dom_slot = ex.domain;
            let st_t = if ex.t_len > seg {
                rng.random_range(0..=(ex.t_len - seg))
            } else {
                0
            };
            for t in 0..seg {
                let src_t = (st_t + t).min(ex.t_len - 1);
                let r = b * seg + t;
                f0_cond[r * 2] = lf0[src_t];
                f0_cond[r * 2 + 1] = vuv[src_t];
                for m in 0..n_mel {
                    let ms =
                        (f32::from(ex.mel_src_q[src_t * n_mel + m]) * 1e-3 - mel_mean) * inv_std;
                    let mt =
                        (f32::from(ex.mel_tgt_q[src_t * n_mel + m]) * 1e-3 - mel_mean) * inv_std;
                    let u1: f32 = rng.random_range(1e-6f32..1.0f32);
                    let u2: f32 = rng.random_range(0.0f32..1.0f32);
                    let noise =
                        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos() * 0.04;
                    mel_src_clean[r * n_mel + m] = ms;
                    mel_src_in[r * n_mel + m] = ms + noise;
                    mel_tgt[r * n_mel + m] = mt;
                }
            }
        }

        let losses = adapter.train_step(
            dev.as_ref(),
            &ops,
            &mel_src_in,
            &mel_src_clean,
            &f0_cond,
            &mel_tgt,
            &doms,
            bs,
            seg,
        )?;
        let lr = cfg.lr * cosine_warmup_lr(step, cfg.steps, cfg.steps.min(200), 0.05);
        let ap = adapter.params();
        {
            let mut enc = dev.begin_batch()?;
            opt.encode_step(
                &mut enc,
                &ops,
                &ap,
                (step + 1) as u64,
                lr,
                0.9,
                0.98,
                1e-8,
                1e-2,
                5.0,
            )?;
            enc.commit_and_wait()?;
        }

        let is_log = step == 0 || (step + 1) % cfg.log_every == 0 || step + 1 == cfg.steps;
        let is_save =
            (cfg.save_every > 0 && (step + 1) % cfg.save_every == 0) || step + 1 == cfg.steps;
        if is_log {
            let dt = t0.elapsed().as_secs_f64() / (step + 1) as f64;
            on_log(&format!(
                "[mel-adapter] {:4}/{} [{dt:.3}s/it] mel={:.4} env={:.4} df={:.4} dt={:.4}",
                step + 1,
                cfg.steps,
                losses.mel_l1,
                losses.env_l1,
                losses.df_l1,
                losses.dt_l1
            ));
        }
        if is_save {
            // Compute held-out validation L1 and df_sharp
            let (mut val_l1, mut val_df, mut gt_df, mut src_l1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (vi, ex) in val_items.iter().enumerate() {
                let (lf0, vuv) = &f0_val[vi];
                let ms: Vec<f32> = ex
                    .mel_src_q
                    .iter()
                    .map(|&q| (f32::from(q) * 1e-3 - mel_mean) * inv_std)
                    .collect();
                let mt_raw: Vec<f32> = ex.mel_tgt_q.iter().map(|&q| f32::from(q) * 1e-3).collect();
                let ms_raw: Vec<f32> = ex.mel_src_q.iter().map(|&q| f32::from(q) * 1e-3).collect();
                let mut fc = vec![0.0f32; ex.t_len * 2];
                for t in 0..ex.t_len {
                    fc[t * 2] = lf0[t];
                    fc[t * 2 + 1] = vuv[t];
                }
                let pred_n =
                    adapter.infer_single(dev.as_ref(), &ops, &ms, &fc, ex.domain, ex.t_len, 1.0)?;
                let pred_raw: Vec<f32> = pred_n.iter().map(|&v| v * mel_std + mel_mean).collect();
                let l1: f32 = pred_raw
                    .iter()
                    .zip(mt_raw.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f32>()
                    / mt_raw.len() as f32;
                let sl1: f32 = ms_raw
                    .iter()
                    .zip(mt_raw.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f32>()
                    / mt_raw.len() as f32;
                val_l1 += f64::from(l1);
                src_l1 += f64::from(sl1);
                val_df += f64::from(df_sharp_100(&pred_raw, ex.t_len, n_mel));
                gt_df += f64::from(df_sharp_100(&mt_raw, ex.t_len, n_mel));
            }
            let nv = val_items.len().max(1) as f64;
            let tag = if step + 1 == cfg.steps {
                "final".to_string()
            } else {
                format!("s{}", step + 1)
            };
            let ck = cfg.out_dir.join(format!("mel_adapter_{tag}.safetensors"));
            save_params_safetensors(&ck, &adapter.params())?;
            on_log(&format!(
                "  [VAL {tag}] mel_L1={:.4} (src_base={:.4}) df_sharp={:.3} (GT={:.3}) -> {}",
                val_l1 / nv,
                src_l1 / nv,
                val_df / nv,
                gt_df / nv,
                ck.display()
            ));
        }
    }
    Ok(())
}

/// Pure-Rust GPU E2E synthesis: runs `Kokoro` (Stage 1 prosody + base decoder) ->
/// `Vocos24k::extract_mel_100` -> `MelVoiceAdapter` -> `Vocos24k::decode_mel_100` on a batch of
/// `(name, ids)` utterances and writes 24 kHz WAVs.
///
/// # Errors
/// Propagates model loading, GPU execution, or WAV I/O errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn synthesize_kokoro_mel_adapter_batch_default(
    kokoro_model: &Path,
    voices_path: &Path,
    anchor_voice: &str,
    adapter_ckpt: &Path,
    vocos_model: &Path,
    mel_mean: f32,
    mel_std: f32,
    items: &[(String, Vec<i32>)],
    domain: u32,
    speed: f32,
    alpha: f32,
    out_dir: &Path,
    on_log: &mut dyn FnMut(&str),
) -> Result<()> {
    let dev = crate::default_audio_device()?;
    let ops = dev.load_audio_ops()?;
    let kokoro = KokoroModel::load(Arc::clone(&dev), kokoro_model)?;
    let vocos = Vocos24k::load(Arc::clone(&dev), vocos_model)?;
    let bank = VoicepackBank::load(voices_path)?;
    let spk_idx = bank
        .names
        .iter()
        .position(|n| n == anchor_voice)
        .ok_or_else(|| {
            AudioTrainError::InvalidArg(format!("anchor voice '{anchor_voice}' not found"))
        })?;
    let mut adapter = MelVoiceAdapter::new(dev.as_ref(), MelAdapterConfig::default(), 0)?;
    let abytes = std::fs::read(adapter_ckpt)?;
    let ast = SafeTensors::deserialize(&abytes)
        .map_err(|e| AudioTrainError::SafeTensors(format!("mel_adapter parse: {e}")))?;
    adapter.load_safetensors(&ast)?;

    std::fs::create_dir_all(out_dir)?;
    let inv_std = 1.0 / mel_std.max(1e-5);
    let t0 = Instant::now();
    let mut tot_sec = 0.0f64;

    for (idx, (name, ids)) in items.iter().enumerate() {
        let style_256 = bank.style_for(spk_idx, ids.len());
        let (wav_src_raw, pros) =
            kokoro.synthesize_tokens(ids, style_256, speed, Some(42 + idx as u64))?;
        let wav_src = normalize_wav_rms(wav_src_raw, 0.085).ok_or_else(|| {
            AudioTrainError::InvalidArg(format!("silent kokoro output for {name}"))
        })?;
        let (mel_src, t_frames) = vocos.extract_mel_100(&wav_src)?;
        let f0_r = resample_f0_linear(&pros.f0, t_frames);
        let (lf0, vuv) = interpolate_f0_host(&f0_r);
        let mut fc = vec![0.0f32; t_frames * 2];
        for t in 0..t_frames {
            fc[t * 2] = lf0[t];
            fc[t * 2 + 1] = vuv[t];
        }
        let ms_norm: Vec<f32> = mel_src.iter().map(|&v| (v - mel_mean) * inv_std).collect();
        let pred_norm =
            adapter.infer_single(dev.as_ref(), &ops, &ms_norm, &fc, domain, t_frames, alpha)?;
        let pred_mel: Vec<f32> = pred_norm.iter().map(|&v| v * mel_std + mel_mean).collect();
        let wav_out = vocos.decode_mel_100(&pred_mel, t_frames)?;
        tot_sec += wav_out.len() as f64 / VOCOS_SR as f64;
        write_wav_24k(&out_dir.join(format!("{name}.wav")), &wav_out)?;
    }

    let dt = t0.elapsed().as_secs_f64();
    on_log(&format!(
        "[kokoro+mel-adapter+vocos24k] synthesized {} clips ({tot_sec:.1}s audio) in {dt:.2}s \
         ({:.1}x RT, dom={domain}, speed={speed:.2}, alpha={alpha:.2}) -> {}",
        items.len(),
        tot_sec / dt.max(1e-6),
        out_dir.display()
    ));
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn eval_loss_only(
        dev: &tensa_metal::MetalContext,
        ops: &SharedAudioOps<tensa_metal::MetalContext>,
        ad: &MelVoiceAdapter<tensa_metal::MetalContext>,
        mel_src: &[f32],
        f0_cond: &[f32],
        mel_tgt: &[f32],
        dom: u32,
        t_len: usize,
    ) -> f32 {
        let pred = ad
            .infer_single(dev, ops, mel_src, f0_cond, dom, t_len, 1.0)
            .unwrap();
        let n_mel = ad.cfg.n_mel;
        let n_tot = (t_len * n_mel) as f32;
        let mut l = 0.0f32;
        for i in 0..pred.len() {
            l += (pred[i] - mel_tgt[i]).abs() / n_tot;
        }
        let n_eb = n_mel.saturating_sub(6);
        if n_eb > 0 {
            for t in 0..t_len {
                for m in 0..n_eb {
                    let mut s = 0.0f32;
                    for k in 0..7 {
                        s += pred[t * n_mel + m + k] - mel_tgt[t * n_mel + m + k];
                    }
                    l += 1.5 * (s / 7.0).abs() / (t_len * n_eb) as f32;
                }
            }
        }
        for t in 0..t_len {
            for m in 0..n_mel - 1 {
                let dp = pred[t * n_mel + m + 1] - pred[t * n_mel + m];
                let dt = mel_tgt[t * n_mel + m + 1] - mel_tgt[t * n_mel + m];
                l += (dp - dt).abs() / (t_len * (n_mel - 1)) as f32;
            }
        }
        for t in 0..t_len - 1 {
            for m in 0..n_mel {
                let dp = pred[(t + 1) * n_mel + m] - pred[t * n_mel + m];
                let dt = mel_tgt[(t + 1) * n_mel + m] - mel_tgt[t * n_mel + m];
                l += 0.5 * (dp - dt).abs() / ((t_len - 1) * n_mel) as f32;
            }
        }
        l
    }

    #[test]
    fn test_mel_adapter_gradcheck() {
        let dev = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
        let ops = dev.load_audio_ops().expect("ops");
        let cfg = MelAdapterConfig {
            n_mel: 12,
            cond_ch: 2,
            dim: 16,
            inter: 32,
            n_blocks: 2,
            n_domains: 2,
        };
        let mut ad = MelVoiceAdapter::new(dev.as_ref(), cfg, 7).expect("init");
        // Perturb zero-init out_w slightly so gradients flow cleanly through all blocks
        let mut rng = StdRng::seed_from_u64(99);
        ad.out_w
            .w
            .write_slice(&rand_uniform(&mut rng, ad.out_w.len, 0.1))
            .unwrap();

        let t_len = 16usize;
        let mel_src = rand_uniform(&mut rng, t_len * cfg.n_mel, 1.0);
        let mel_tgt = rand_uniform(&mut rng, t_len * cfg.n_mel, 1.0);
        let f0_cond = rand_uniform(&mut rng, t_len * cfg.cond_ch, 1.0);
        let _ = ad
            .train_step(
                dev.as_ref(),
                &ops,
                &mel_src,
                &mel_src,
                &f0_cond,
                &mel_tgt,
                &[1],
                1,
                t_len,
            )
            .unwrap();

        let eps = 1e-3f32;
        let targets: Vec<(String, Vec<f32>, usize)> = [
            &ad.out_w,
            &ad.blocks[1].pw2_w,
            &ad.blocks[0].dw_w,
            &ad.domain_emb,
            &ad.stem_w,
        ]
        .iter()
        .map(|p| {
            (
                p.name.clone(),
                p.g.to_vec().unwrap(),
                (p.len / 3).min(p.len - 1),
            )
        })
        .collect();
        for (name, g_ana, idx) in targets {
            let get_w = |ad: &MelVoiceAdapter<tensa_metal::MetalContext>| -> Vec<f32> {
                match name.as_str() {
                    "out.weight" => ad.out_w.w.to_vec().unwrap(),
                    "blocks.1.pw2.weight" => ad.blocks[1].pw2_w.w.to_vec().unwrap(),
                    "blocks.0.dw.weight" => ad.blocks[0].dw_w.w.to_vec().unwrap(),
                    "domain_emb.weight" => ad.domain_emb.w.to_vec().unwrap(),
                    "stem.weight" => ad.stem_w.w.to_vec().unwrap(),
                    _ => unreachable!(),
                }
            };
            let set_w =
                |ad: &mut MelVoiceAdapter<tensa_metal::MetalContext>, vals: &[f32]| match name
                    .as_str()
                {
                    "out.weight" => ad.out_w.w.write_slice(vals).unwrap(),
                    "blocks.1.pw2.weight" => ad.blocks[1].pw2_w.w.write_slice(vals).unwrap(),
                    "blocks.0.dw.weight" => ad.blocks[0].dw_w.w.write_slice(vals).unwrap(),
                    "domain_emb.weight" => ad.domain_emb.w.write_slice(vals).unwrap(),
                    "stem.weight" => ad.stem_w.w.write_slice(vals).unwrap(),
                    _ => unreachable!(),
                };
            let mut w = get_w(&ad);
            let orig = w[idx];
            w[idx] = orig + eps;
            set_w(&mut ad, &w);
            let lp = eval_loss_only(
                dev.as_ref(),
                &ops,
                &ad,
                &mel_src,
                &f0_cond,
                &mel_tgt,
                1,
                t_len,
            );
            w[idx] = orig - eps;
            set_w(&mut ad, &w);
            let lm = eval_loss_only(
                dev.as_ref(),
                &ops,
                &ad,
                &mel_src,
                &f0_cond,
                &mel_tgt,
                1,
                t_len,
            );
            w[idx] = orig;
            set_w(&mut ad, &w);
            let g_num = (lp - lm) / (2.0 * eps);
            let err = (g_ana[idx] - g_num).abs();
            let tol = 3e-3 + 2e-2 * g_num.abs();
            eprintln!(
                "[mel-adapter gradcheck] {name}[{idx}]: ana={:.6} num={:.6} err={err:.6}",
                g_ana[idx], g_num
            );
            assert!(
                err <= tol,
                "gradcheck failed on {name}[{idx}]: ana={} num={} err={err}",
                g_ana[idx],
                g_num
            );
        }
    }
}
