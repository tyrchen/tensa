//! Span-infilling OT-CFM training and CFG-baked trajectory distillation losses for [`F5DiT`].

use rand::{Rng, rngs::StdRng};
use tensa_audio_train::{AudioTrainError, Result};
use tensa_autograd::{Variable, no_grad};
use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use super::{F5DiT, epss_timesteps, sample_randn_vec};

impl<B: PrimBackend> F5DiT<B> {
    /// Computes exact F5-TTS span-infilling OT-CFM training loss (`frac_lengths in [0.7, 1.0]`,
    /// `audio_drop_prob = 0.3`, `cond_drop_prob = 0.2`) for LoRA or full fine-tuning.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn cfm_infill_loss(
        &self,
        target_mel: &Tensor<B>,
        raw_text_ids: &[Vec<i32>],
        valid_lens: &[usize],
        rng: &mut StdRng,
    ) -> Result<Variable<B>> {
        let dev = target_mel.device();
        let dims = target_mel.dims();
        if dims.len() != 3 || dims[0] == 0 || dims[1] == 0 || dims[2] != self.cfg.mel_dim {
            return Err(AudioTrainError::InvalidArg(format!(
                "cfm_infill_loss expects target_mel [B, T, {}] with B,T > 0, got {dims:?}",
                self.cfg.mel_dim
            )));
        }
        let (bsz, seq_len) = (dims[0], dims[1]);
        if raw_text_ids.len() != bsz {
            return Err(AudioTrainError::InvalidArg(format!(
                "raw_text_ids length ({}) must match batch size ({bsz})",
                raw_text_ids.len()
            )));
        }
        if valid_lens.len() != bsz {
            return Err(AudioTrainError::InvalidArg(format!(
                "valid_lens length ({}) must match batch size ({bsz})",
                valid_lens.len()
            )));
        }
        for (bi, &vlen) in valid_lens.iter().enumerate() {
            if vlen == 0 || vlen > seq_len {
                return Err(AudioTrainError::InvalidArg(format!(
                    "valid_lens[{bi}]={vlen} must be in 1..={seq_len}"
                )));
            }
        }

        let mut valid_mask_v = vec![0.0_f32; bsz * seq_len];
        let mut span_mask_v = vec![0.0_f32; bsz * seq_len];
        let mut keep_cond_v = vec![0.0_f32; bsz * seq_len];
        for (bi, &vl) in valid_lens.iter().enumerate() {
            let frac: f32 = rng.random_range(0.7_f32..=1.0_f32);
            let span_len = ((vl as f32 * frac) as usize).clamp(1, vl);
            let start = if vl > span_len {
                rng.random_range(0..=(vl - span_len))
            } else {
                0
            };
            let end = start + span_len;
            for t in 0..vl {
                valid_mask_v[bi * seq_len + t] = 1.0;
                if t >= start && t < end {
                    span_mask_v[bi * seq_len + t] = 1.0;
                } else {
                    keep_cond_v[bi * seq_len + t] = 1.0;
                }
            }
        }

        let mut drop_audio_cond = rng.random_range(0.0_f32..1.0_f32) < 0.30;
        let drop_text = if rng.random_range(0.0_f32..1.0_f32) < 0.20 {
            drop_audio_cond = true;
            true
        } else {
            false
        };

        let cond_t = if drop_audio_cond {
            Tensor::zeros(dev, [bsz, seq_len, self.cfg.mel_dim], DType::F32)?
        } else {
            let kc = Tensor::from_slice_f32(dev, &keep_cond_v, [bsz, seq_len, 1])?;
            target_mel.mul(&kc)?
        };

        let mut t_vals = Vec::with_capacity(bsz);
        for bi in 0..bsz {
            let u: f32 = rng.random_range(0.0_f32..1.0_f32);
            t_vals.push(((bi as f32 + u) / bsz as f32).clamp(1e-4, 1.0 - 1e-4));
        }
        let x0_v = sample_randn_vec(bsz * seq_len * self.cfg.mel_dim, rng);
        let x0 = Tensor::from_slice_f32(dev, &x0_v, [bsz, seq_len, self.cfg.mel_dim])?;
        let t_t = Tensor::from_slice_f32(dev, &t_vals, [bsz, 1, 1])?;
        let one_minus_t = t_t.mul_scalar(-1.0)?.add_scalar(1.0)?;
        let x_t = x0.mul(&one_minus_t)?.add(&target_mel.mul(&t_t)?)?;
        let flow = target_mel.sub(&x0)?;

        let text_emb = self.encode_text_embed(dev, raw_text_ids, seq_len, drop_text)?;
        // When all samples in the micro-batch share identical length, skip padding bias so
        // `sdpa_bshd` hits the Metal 4 NAX FlashAttention-2 fast path during training too!
        let all_full = valid_lens.iter().all(|&vl| vl >= seq_len);
        let valid_m = if all_full {
            None
        } else {
            Some(Variable::constant(Tensor::from_slice_f32(
                dev,
                &valid_mask_v,
                [bsz, seq_len],
            )?))
        };
        let v_pred = self.forward_with_text_embed(
            &Variable::constant(x_t),
            &Variable::constant(cond_t),
            &text_emb,
            &t_vals,
            valid_m.as_ref(),
        )?;

        let span_m3 = Variable::constant(Tensor::from_slice_f32(
            dev,
            &span_mask_v,
            [bsz, seq_len, 1],
        )?);
        let diff_sq = v_pred.sub(&Variable::constant(flow))?.square()?;
        let num = diff_sq.mul(&span_m3)?.sum_all()?;
        let denom = span_m3
            .sum_all()?
            .clamp(1.0, f32::MAX)?
            .mul_scalar(self.cfg.mel_dim as f32)?;
        Ok(num.div(&denom)?)
    }

    /// Computes CFG-baked few-step trajectory distillation loss (`B=1` conditional student LoRA
    /// matching `teacher_substeps` CFG-guided Euler sub-steps of a frozen `teacher` along the
    /// target `student_steps` Sway/EPSS schedule).
    ///
    /// At inference time, the distilled LoRA runs with `steps = student_steps` and `cfg = 0.0`
    /// (`B = 1` conditional only), cutting total NFEs by `4x-6x` (e.g. 6 NFEs vs 32 NFEs).
    ///
    /// # Errors
    /// Propagates validation or GPU execution errors.
    pub fn cfm_distill_loss(
        &self,
        teacher: &Self,
        target_mel: &Tensor<B>,
        raw_text_ids: &[Vec<i32>],
        valid_lens: &[usize],
        student_steps: usize,
        teacher_substeps: usize,
        teacher_cfg: f32,
        sway_coef: f32,
        use_epss: bool,
        rng: &mut StdRng,
    ) -> Result<Variable<B>> {
        let dev = target_mel.device();
        let dims = target_mel.dims();
        if dims.len() != 3 || dims[0] == 0 || dims[1] == 0 || dims[2] != self.cfg.mel_dim {
            return Err(AudioTrainError::InvalidArg(format!(
                "cfm_distill_loss expects target_mel [B, T, {}] with B,T > 0, got {dims:?}",
                self.cfg.mel_dim
            )));
        }
        let (bsz, seq_len) = (dims[0], dims[1]);
        if raw_text_ids.len() != bsz || valid_lens.len() != bsz {
            return Err(AudioTrainError::InvalidArg(format!(
                "batch size mismatch: target={bsz}, text={}, lens={}",
                raw_text_ids.len(),
                valid_lens.len()
            )));
        }
        if student_steps == 0 || teacher_substeps == 0 {
            return Err(AudioTrainError::InvalidArg(
                "student_steps and teacher_substeps must be >= 1".into(),
            ));
        }
        if !teacher_cfg.is_finite() || teacher_cfg < 0.0 {
            return Err(AudioTrainError::InvalidArg(format!(
                "teacher_cfg must be finite and >= 0.0, got {teacher_cfg}"
            )));
        }
        for (bi, &vlen) in valid_lens.iter().enumerate() {
            if vlen == 0 || vlen > seq_len {
                return Err(AudioTrainError::InvalidArg(format!(
                    "valid_lens[{bi}]={vlen} must be in 1..={seq_len}"
                )));
            }
        }

        let mut valid_mask_v = vec![0.0_f32; bsz * seq_len];
        let mut span_mask_v = vec![0.0_f32; bsz * seq_len];
        let mut keep_cond_v = vec![0.0_f32; bsz * seq_len];
        for (bi, &vl) in valid_lens.iter().enumerate() {
            let frac: f32 = rng.random_range(0.7_f32..=1.0_f32);
            let span_len = ((vl as f32 * frac) as usize).clamp(1, vl);
            let start = if vl > span_len {
                rng.random_range(0..=(vl - span_len))
            } else {
                0
            };
            let end = start + span_len;
            for t in 0..vl {
                valid_mask_v[bi * seq_len + t] = 1.0;
                if t >= start && t < end {
                    span_mask_v[bi * seq_len + t] = 1.0;
                } else {
                    keep_cond_v[bi * seq_len + t] = 1.0;
                }
            }
        }

        let kc = Tensor::from_slice_f32(dev, &keep_cond_v, [bsz, seq_len, 1])?;
        let cond_t = target_mel.mul(&kc)?;

        // Sample one student interval `[t_start, t_end]` on the exact inference Sway/EPSS schedule
        // (shared across the micro-batch so teacher sub-steps run vectorized in lockstep).
        let ts = epss_timesteps(student_steps, use_epss, sway_coef);
        let n_intervals = ts.len().saturating_sub(1).max(1);
        let k_idx = rng.random_range(0..n_intervals);
        let t_start = ts[k_idx];
        let t_end = ts[k_idx + 1];
        let dt = (t_end - t_start).max(1e-4);
        let sub_dt = dt / (teacher_substeps as f32);

        let x0_v = sample_randn_vec(bsz * seq_len * self.cfg.mel_dim, rng);
        let x0 = Tensor::from_slice_f32(dev, &x0_v, [bsz, seq_len, self.cfg.mel_dim])?;
        let x_start = x0
            .mul_scalar(1.0 - t_start)?
            .add(&target_mel.mul_scalar(t_start)?)?;

        let all_full = valid_lens.iter().all(|&vl| vl >= seq_len);
        let valid_m = if all_full {
            None
        } else {
            Some(Variable::constant(Tensor::from_slice_f32(
                dev,
                &valid_mask_v,
                [bsz, seq_len],
            )?))
        };

        // Frozen teacher executes `teacher_substeps` CFG-guided Euler steps from `t_start -> t_end`
        let v_target = no_grad(|| -> Result<Tensor<B>> {
            let zero_cond = Variable::constant(Tensor::zeros(
                dev,
                [bsz, seq_len, self.cfg.mel_dim],
                DType::F32,
            )?);
            let cond_v = Variable::constant(cond_t.clone());
            let t_text_cond = teacher.encode_text_embed(dev, raw_text_ids, seq_len, false)?;
            let use_cfg = teacher_cfg > 1e-5;
            let (cond_pair, text_pair, valid_pair) = if use_cfg {
                let t_text_uncond = teacher.encode_text_embed(dev, raw_text_ids, seq_len, true)?;
                let vp = match valid_m.as_ref() {
                    Some(vm) => Some(Variable::cat(&[vm, vm], 0)?),
                    None => None,
                };
                (
                    Some(Variable::cat(&[&cond_v, &zero_cond], 0)?),
                    Some(Variable::cat(&[&t_text_cond, &t_text_uncond], 0)?),
                    vp,
                )
            } else {
                (None, None, None)
            };

            let (rope_cos, rope_sin) = teacher.rope_cos_sin(dev, seq_len)?;
            let mut x_cur = Variable::constant(x_start.clone());
            for s in 0..teacher_substeps {
                let t_sub = (t_start + (s as f32) * sub_dt).clamp(0.0, 1.0);
                let v_step = if use_cfg
                    && let (Some(cp), Some(tp)) = (cond_pair.as_ref(), text_pair.as_ref())
                {
                    let x_pair = Variable::cat(&[&x_cur, &x_cur], 0)?;
                    let t_vals_2b = vec![t_sub; bsz * 2];
                    let t_emb = teacher.time_embed.forward_scalars(dev, &t_vals_2b)?;
                    let vp = teacher.forward_core(
                        &x_pair,
                        cp,
                        tp,
                        &t_emb,
                        &rope_cos,
                        &rope_sin,
                        valid_pair.as_ref(),
                    )?;
                    let pred = vp.narrow(0, 0, bsz)?;
                    let null_pred = vp.narrow(0, bsz, bsz)?;
                    pred.add(&pred.sub(&null_pred)?.mul_scalar(teacher_cfg)?)?
                } else {
                    let t_vals_b = vec![t_sub; bsz];
                    let t_emb = teacher.time_embed.forward_scalars(dev, &t_vals_b)?;
                    teacher.forward_core(
                        &x_cur,
                        &cond_v,
                        &t_text_cond,
                        &t_emb,
                        &rope_cos,
                        &rope_sin,
                        valid_m.as_ref(),
                    )?
                };
                x_cur = x_cur.add(&v_step.mul_scalar(sub_dt)?)?;
            }
            let delta = x_cur.data().sub(&x_start)?;
            Ok(delta.mul_scalar(1.0 / dt)?)
        })?;

        // Student runs a single conditional (`B = bsz`) forward pass at `t_start`
        let student_text_emb = self.encode_text_embed(dev, raw_text_ids, seq_len, false)?;
        let t_vals = vec![t_start; bsz];
        let v_pred = self.forward_with_text_embed(
            &Variable::constant(x_start),
            &Variable::constant(cond_t),
            &student_text_emb,
            &t_vals,
            valid_m.as_ref(),
        )?;

        let span_m3 = Variable::constant(Tensor::from_slice_f32(
            dev,
            &span_mask_v,
            [bsz, seq_len, 1],
        )?);
        let diff_sq = v_pred.sub(&Variable::constant(v_target))?.square()?;
        let num = diff_sq.mul(&span_m3)?.sum_all()?;
        let denom = span_m3
            .sum_all()?
            .clamp(1.0, f32::MAX)?
            .mul_scalar(self.cfg.mel_dim as f32)?;
        Ok(num.div(&denom)?)
    }
}
