//! Native zero-PyTorch GPU Rank-`r` LoRA trainer for `FontDiffuser` (`clade:DES-491` Phase 2).
//!
//! Trains all 293 Rank-`r` LoRA adapters (`279` UNet + `14` StyleEncoder) on Apple Metal or
//! NVIDIA CUDA with:
//! - Exact Stage 9 CFG=1.0 objective (`MSE(eps_pred, noise) + 0.25 * offset_out_sum`)
//! - 10% unconditional white (`+1.0`) classifier-free dropout
//! - 75% uniform `t in [0, 1000)` + 25% fine stroke-tip `t in [0, 350)` timestep sampling
//! - Optional multi-font anti-forgetting replay mixing (`72%` master / `28%` replay)
//! - Gradient accumulation (`micro_batch * grad_accum = effective_batch`) for `< 2 GiB` VRAM
//! - Global L2 gradient norm clipping (`1.0`), cosine LR schedule with linear warmup, AdamW, and
//!   EMA export directly to Stage 9 `.safetensors` format.

pub mod lora;
pub mod style_enc;
pub mod unet;

use std::{path::Path, sync::Arc};

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{
    SharedTrainOps, SharedVisionOps, SharedVisionTrainOps, TrainBackend, VisionBackend,
    VisionTrainBackend,
};

use crate::{
    config::FontDiffuserConfig,
    dpm_solver::{NoiseScheduleVP, deterministic_randn},
    encoders::ContentEncoder,
    error::{FontDiffuserError, Result},
    train::{
        lora::{LoraBank, TrainScratch, read_host_f32_slice},
        style_enc::TrainableStyleEncoder,
        unet::TrainableUNet,
    },
    weights::WeightStore,
};

/// Hyperparameters for native zero-PyTorch `FontDiffuser` LoRA training.
#[derive(Debug, Clone)]
pub struct LoraTrainConfig {
    /// LoRA adapter rank (Stage 9 default: `32`).
    pub rank: usize,
    /// LoRA alpha (`scale = alpha / rank`; Stage 9 default: `32.0`).
    pub alpha: f32,
    /// Total optimizer steps (Stage 9 default: `600`, or `350` for sparse `<100`-glyph masters).
    pub steps: usize,
    /// Micro-batch size per GPU forward/backward pass (default: `4`).
    pub micro_batch: usize,
    /// Number of micro-batches accumulated before each optimizer step (`4 * 4 = 16`).
    pub grad_accum: usize,
    /// Peak AdamW learning rate (Stage 9 default: `1.5e-4`).
    pub lr: f32,
    /// AdamW weight decay (Stage 9 default: `1e-2`).
    pub weight_decay: f32,
    /// Global L2 gradient norm clip threshold (Stage 9 default: `1.0`).
    pub max_grad_norm: f32,
    /// Offset L1 regularization weight (Stage 9 default: `0.25`).
    pub offset_loss_weight: f32,
    /// Probability of replacing `(content, style)` with unconditional white `+1.0` (`0.10`).
    pub cfg_drop_prob: f32,
    /// Probability of sampling fine stroke-tip timestep `t in [0, 350)` (`0.25`).
    pub fine_t_prob: f32,
    /// Probability of drawing from master dataset vs anti-forgetting replay (`0.72` when replay
    /// is provided).
    pub master_prob: f32,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Export EMA weights as FP16 (`true` matches Stage 9 ~24 MB compact safetensors).
    pub export_fp16: bool,
}

impl Default for LoraTrainConfig {
    fn default() -> Self {
        Self {
            rank: 32,
            alpha: 32.0,
            steps: 600,
            micro_batch: 4,
            grad_accum: 4,
            lr: 1.5e-4,
            weight_decay: 1e-2,
            max_grad_norm: 1.0,
            offset_loss_weight: 0.25,
            cfg_drop_prob: 0.10,
            fine_t_prob: 0.25,
            master_prob: 0.72,
            seed: 77,
            export_fp16: true,
        }
    }
}

/// Paired `(content_u8, target_u8)` 96×96 grayscale sample for LoRA training.
#[derive(Debug, Clone)]
pub struct GlyphPair {
    /// Content glyph (`96 * 96` grayscale `u8`, black ink on white).
    pub content_u8: Vec<u8>,
    /// Target master glyph (`96 * 96` grayscale `u8`, black ink on white).
    pub target_u8: Vec<u8>,
}

/// Complete training dataset for one master font (plus optional multi-font anti-forgetting replay).
#[derive(Debug, Clone)]
pub struct LoraTrainDataset {
    /// Paired `(content, target)` training glyphs for the target master/handwriting style.
    pub master_pairs: Vec<GlyphPair>,
    /// Style reference glyphs (`96 * 96` grayscale `u8` each) sampled randomly as style condition.
    pub style_refs_u8: Vec<Vec<u8>>,
    /// Optional anti-forgetting replay groups: each group is one reference font's `(content,
    /// target)` pairs (sampled with distinct target & style glyphs from the same font).
    pub replay_fonts: Vec<Vec<GlyphPair>>,
}

/// Telemetry emitted after each optimizer step.
#[derive(Debug, Clone, Copy)]
pub struct LoraTrainStepReport {
    /// 1-based optimizer step index.
    pub step: usize,
    /// Mean total loss (`mse + offset_loss_weight * off_sum`) across micro-batches.
    pub loss: f32,
    /// Mean diffusion noise MSE loss.
    pub mse_loss: f32,
    /// Mean deformable offset L1 loss term.
    pub offset_loss: f32,
    /// Global L2 gradient norm before clipping.
    pub grad_norm: f32,
    /// Active learning rate for this step.
    pub lr: f32,
}

/// End-to-end pure-Rust GPU `FontDiffuser` LoRA trainer (Apple Metal + NVIDIA CUDA).
#[derive(Debug)]
pub struct FontDiffuserLoraTrainer<B: Backend> {
    dev: Arc<B>,
    fwd: SharedVisionOps<B>,
    vtrain: SharedVisionTrainOps<B>,
    train_ops: SharedTrainOps<B>,
    cfg: FontDiffuserConfig,
    train_cfg: LoraTrainConfig,
    schedule: NoiseScheduleVP,
    content_enc: ContentEncoder<B>,
    style_enc: TrainableStyleEncoder<B>,
    unet: TrainableUNet<B>,
    bank: LoraBank<B>,
    scratch: TrainScratch<B>,
    rng_state: u64,
}

struct SampledMicrobatch {
    noisy_t: Vec<f32>,
    noise: Vec<f32>,
    content_rgb: Vec<f32>,
    style_rgb: Vec<f32>,
    timesteps: Vec<f32>,
}

impl<B: Backend + VisionBackend + VisionTrainBackend + TrainBackend> FontDiffuserLoraTrainer<B> {
    /// Loads the unified FP32 base checkpoint (`fontdiffuser_base_fp32.safetensors`), freezes base
    /// weights, and initializes all 293 Rank-`r` LoRA adapters + AdamW/EMA states on GPU.
    ///
    /// # Errors
    ///
    /// Propagates checkpoint loading, missing tensor, or GPU allocation errors.
    pub fn load(
        dev: Arc<B>,
        base_safetensors: &Path,
        cfg: FontDiffuserConfig,
        train_cfg: LoraTrainConfig,
    ) -> Result<Self> {
        let fwd = dev.load_vision_ops()?;
        let vtrain = dev.load_vision_train_ops()?;
        let train_ops = dev.load_train_ops()?;
        let store = WeightStore::from_safetensors_file(base_safetensors)?;

        let mut bank = LoraBank::new(train_cfg.seed);
        let content_enc = ContentEncoder::load(dev.as_ref(), &store)?;
        let style_enc = TrainableStyleEncoder::load(
            dev.as_ref(),
            &store,
            &mut bank,
            train_cfg.rank,
            train_cfg.alpha,
        )?;
        let unet = TrainableUNet::load(
            dev.as_ref(),
            &store,
            &mut bank,
            train_cfg.rank,
            train_cfg.alpha,
        )?;
        let scratch = TrainScratch::allocate(
            dev.as_ref(),
            train_cfg.micro_batch.max(2),
            cfg.resolution,
            train_cfg.rank,
        )?;

        Ok(Self {
            dev,
            fwd,
            vtrain,
            train_ops,
            cfg,
            train_cfg: train_cfg.clone(),
            schedule: NoiseScheduleVP::fontdiffuser_default(),
            content_enc,
            style_enc,
            unet,
            bank,
            scratch,
            rng_state: train_cfg.seed.wrapping_add(0x243f_6a88_85a3_08d3),
        })
    }

    /// Reference to the LoRA parameter bank (for inspection, parity checks, or custom export).
    #[must_use]
    pub const fn lora_bank(&self) -> &LoraBank<B> {
        &self.bank
    }

    /// Mutable reference to the LoRA parameter bank.
    pub const fn lora_bank_mut(&mut self) -> &mut LoraBank<B> {
        &mut self.bank
    }

    /// Runs a single explicit forward + backward micro-batch (accumulating gradients into
    /// `lora_bank`), returning `(total_loss, mse_loss, offset_loss)`.
    ///
    /// Inputs are normalized RGB NCHW `[-1, 1]` slices of length `batch * 3 * res * res`:
    /// `noisy_t`, `noise_target`, `content_rgb`, `style_rgb`, plus `timesteps` of length `batch`.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch or readback errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_microbatch(
        &self,
        noisy_t: &[f32],
        noise_target: &[f32],
        content_rgb: &[f32],
        style_rgb: &[f32],
        timesteps: &[f32],
    ) -> Result<(f32, f32, f32)> {
        let batch = timesteps.len();
        let res = self.cfg.resolution;
        let expected = batch * 3 * res * res;
        if noisy_t.len() != expected
            || noise_target.len() != expected
            || content_rgb.len() != expected
            || style_rgb.len() != expected
        {
            return Err(FontDiffuserError::InvalidArg(format!(
                "microbatch tensor length mismatch (expected {expected} for batch={batch})"
            )));
        }

        let noisy_buf = WeightStore::upload_slice(self.dev.as_ref(), noisy_t)?;
        let target_buf = WeightStore::upload_slice(self.dev.as_ref(), noise_target)?;
        let content_buf = WeightStore::upload_slice(self.dev.as_ref(), content_rgb)?;
        let style_buf = WeightStore::upload_slice(self.dev.as_ref(), style_rgb)?;

        // 1. Frozen ContentEncoder for both content_rgb and style_rgb
        let c_pyr = self.content_enc.forward(
            self.dev.as_ref(),
            &self.fwd,
            &content_buf,
            batch,
            res,
            &self.scratch.col,
            &self.scratch.gemm,
        )?;
        let sc_pyr = self.content_enc.forward(
            self.dev.as_ref(),
            &self.fwd,
            &style_buf,
            batch,
            res,
            &self.scratch.col,
            &self.scratch.gemm,
        )?;

        // 2. Differentiable StyleEncoder forward
        let (style_hid, style_tape) = self.style_enc.forward(
            self.dev.as_ref(),
            &self.fwd,
            &self.vtrain,
            &self.bank,
            &self.scratch,
            &style_buf,
            batch,
            res,
        )?;

        // 3. Differentiable UNet forward
        let (eps_pred, offset_sum, unet_tape) = self.unet.forward(
            self.dev.as_ref(),
            &self.fwd,
            &self.vtrain,
            &self.bank,
            &self.scratch,
            &noisy_buf,
            timesteps,
            &style_hid,
            &c_pyr.pyramid,
            &sc_pyr.pyramid,
            res,
        )?;

        // 4. MSE loss + gradient d_eps
        let d_eps = self.dev.alloc_buffer(expected * 4, Placement::Device)?;
        let blocks = expected.div_ceil(256).clamp(1, 256);
        let mut cmd = self.dev.begin_batch()?;
        self.vtrain.mse_loss_bwd_f32(
            &mut cmd,
            eps_pred.view(),
            target_buf.view(),
            d_eps.view(),
            self.scratch.partial_sq.view(),
            expected,
            blocks,
        )?;
        cmd.commit_and_wait()?;
        let partials = read_host_f32_slice::<B>(&self.scratch.partial_sq, blocks)?;
        let mse_loss =
            (partials.iter().map(|&v| f64::from(v)).sum::<f64>() / (expected as f64)) as f32;
        let off_loss = self.train_cfg.offset_loss_weight * (offset_sum as f32);
        let total_loss = mse_loss + off_loss;
        if !total_loss.is_finite() {
            return Err(FontDiffuserError::InvalidArg(format!(
                "non-finite training loss (mse={mse_loss}, off={off_loss})"
            )));
        }

        // 5. Differentiable UNet backward -> d_style_hid
        let d_style_hid = self.unet.backward(
            self.dev.as_ref(),
            &self.fwd,
            &self.vtrain,
            &self.bank,
            &self.scratch,
            &unet_tape,
            &d_eps,
            self.train_cfg.offset_loss_weight,
        )?;

        // 6. Differentiable StyleEncoder backward
        self.style_enc.backward(
            self.dev.as_ref(),
            &self.fwd,
            &self.vtrain,
            &self.bank,
            &self.scratch,
            &style_tape,
            &d_style_hid,
            batch,
        )?;

        Ok((total_loss, mse_loss, off_loss))
    }

    /// Runs the complete Stage 9 Rank-`r` LoRA training loop on `dataset`, invoking `on_step`
    /// after each optimizer step, and exports the EMA LoRA adapter to `out_safetensors`.
    ///
    /// # Errors
    ///
    /// Returns an error if `dataset` is empty, loss becomes non-finite, or GPU/IO fails.
    pub fn train_and_export<F>(
        &mut self,
        dataset: &LoraTrainDataset,
        out_safetensors: &Path,
        mut on_step: F,
    ) -> Result<LoraTrainStepReport>
    where
        F: FnMut(LoraTrainStepReport),
    {
        if dataset.master_pairs.is_empty() || dataset.style_refs_u8.is_empty() {
            return Err(FontDiffuserError::InvalidArg(
                "dataset must have non-empty master_pairs and style_refs_u8".to_owned(),
            ));
        }

        let res = self.cfg.resolution;
        let n_steps = self.train_cfg.steps.max(1);
        let micro_b = self.train_cfg.micro_batch.max(1);
        let accum = self.train_cfg.grad_accum.max(1);
        let has_replay = dataset.replay_fonts.iter().any(|g| g.len() >= 2);
        let master_prob = if has_replay {
            self.train_cfg.master_prob
        } else {
            1.0
        };
        let warmup = (n_steps / 10).clamp(1, 40);

        let mut last_report = LoraTrainStepReport {
            step: 0,
            loss: 0.0,
            mse_loss: 0.0,
            offset_loss: 0.0,
            grad_norm: 0.0,
            lr: self.train_cfg.lr,
        };

        for step in 1..=n_steps {
            self.bank.zero_grads()?;
            let mut sum_loss = 0.0_f32;
            let mut sum_mse = 0.0_f32;
            let mut sum_off = 0.0_f32;

            for _ in 0..accum {
                let mb = self.sample_microbatch(dataset, micro_b, res, master_prob);
                let (tl, ml, ol) = self.forward_backward_microbatch(
                    &mb.noisy_t,
                    &mb.noise,
                    &mb.content_rgb,
                    &mb.style_rgb,
                    &mb.timesteps,
                )?;
                sum_loss += tl;
                sum_mse += ml;
                sum_off += ol;
            }

            let inv_accum = 1.0_f32 / (accum as f32);
            let raw_norm = self.bank.global_grad_norm(
                self.dev.as_ref(),
                &self.train_ops,
                &self.scratch.partial_sq,
            )?;
            let eff_norm = raw_norm * inv_accum;
            let clip_factor = if eff_norm > self.train_cfg.max_grad_norm && eff_norm > 0.0 {
                self.train_cfg.max_grad_norm / eff_norm
            } else {
                1.0
            };
            let grad_scale = inv_accum * clip_factor;

            let lr_mult = if step <= warmup {
                (step as f32) / (warmup as f32)
            } else {
                let prog = ((step - warmup) as f32) / ((n_steps - warmup).max(1) as f32);
                0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
            };
            let lr = self.train_cfg.lr * lr_mult;
            let ema_decay = ((1.0 + step as f32) / (10.0 + step as f32)).min(0.99);

            self.bank.adamw_and_ema_step(
                self.dev.as_ref(),
                &self.train_ops,
                &self.vtrain,
                &self.scratch.dummy_bf16,
                lr,
                self.train_cfg.weight_decay,
                grad_scale,
                step,
                ema_decay,
            )?;

            last_report = LoraTrainStepReport {
                step,
                loss: sum_loss * inv_accum,
                mse_loss: sum_mse * inv_accum,
                offset_loss: sum_off * inv_accum,
                grad_norm: eff_norm,
                lr,
            };
            on_step(last_report);
        }

        self.bank
            .save_safetensors(out_safetensors, true, self.train_cfg.export_fp16)?;
        Ok(last_report)
    }

    fn next_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }

    fn sample_microbatch(
        &mut self,
        dataset: &LoraTrainDataset,
        batch: usize,
        res: usize,
        master_prob: f32,
    ) -> SampledMicrobatch {
        let plane = res * res;
        let img_len = 3 * plane;
        let mut content_rgb = Vec::with_capacity(batch * img_len);
        let mut style_rgb = Vec::with_capacity(batch * img_len);
        let mut target_rgb = Vec::with_capacity(batch * img_len);
        let mut timesteps = Vec::with_capacity(batch);

        let valid_replays: Vec<usize> = dataset
            .replay_fonts
            .iter()
            .enumerate()
            .filter_map(|(i, g)| (g.len() >= 2).then_some(i))
            .collect();

        for _ in 0..batch {
            let (c_u8, t_u8, s_u8) = if valid_replays.is_empty() || self.next_f32() < master_prob {
                let ti = self.next_usize(dataset.master_pairs.len());
                let ri = self.next_usize(dataset.style_refs_u8.len());
                (
                    &dataset.master_pairs[ti].content_u8,
                    &dataset.master_pairs[ti].target_u8,
                    &dataset.style_refs_u8[ri],
                )
            } else {
                let r_idx = valid_replays[self.next_usize(valid_replays.len())];
                let group = &dataset.replay_fonts[r_idx];
                let i1 = self.next_usize(group.len());
                let mut i2 = self.next_usize(group.len() - 1);
                if i2 >= i1 {
                    i2 += 1;
                }
                (
                    &group[i1].content_u8,
                    &group[i1].target_u8,
                    &group[i2].target_u8,
                )
            };

            let drop_cfg = self.next_f32() < self.train_cfg.cfg_drop_prob;
            if drop_cfg {
                content_rgb.extend(std::iter::repeat_n(1.0_f32, img_len));
                style_rgb.extend(std::iter::repeat_n(1.0_f32, img_len));
            } else {
                push_u8_gray_as_norm_rgb(&mut content_rgb, c_u8);
                push_u8_gray_as_norm_rgb(&mut style_rgb, s_u8);
            }
            push_u8_gray_as_norm_rgb(&mut target_rgb, t_u8);

            let t_idx = if self.next_f32() < self.train_cfg.fine_t_prob {
                self.next_usize(350)
            } else {
                self.next_usize(1000)
            };
            timesteps.push(t_idx as f32);
        }

        let noise_seed = self.next_u64();
        let noise = deterministic_randn(batch * img_len, noise_seed);
        let mut noisy_t = Vec::with_capacity(batch * img_len);
        for (bi, &t_f) in timesteps.iter().enumerate() {
            let t_cont = (f64::from(t_f) + 1.0) / (self.schedule.total_n as f64);
            let alpha = self.schedule.marginal_alpha(t_cont) as f32;
            let sigma = self.schedule.marginal_std(t_cont) as f32;
            let off = bi * img_len;
            for j in 0..img_len {
                noisy_t.push(alpha * target_rgb[off + j] + sigma * noise[off + j]);
            }
        }
        SampledMicrobatch {
            noisy_t,
            noise,
            content_rgb,
            style_rgb,
            timesteps,
        }
    }
}

fn push_u8_gray_as_norm_rgb(dst: &mut Vec<f32>, gray: &[u8]) {
    let base = dst.len();
    dst.reserve(gray.len() * 3);
    for &px in gray {
        dst.push((f32::from(px) / 255.0) * 2.0 - 1.0);
    }
    let plane_len = gray.len();
    for _ in 0..2 {
        for i in 0..plane_len {
            let v = dst[base + i];
            dst.push(v);
        }
    }
}
