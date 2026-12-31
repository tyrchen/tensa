//! ODE Euler sampling (with EPSS, Sway warping, Tail CFG-Skip, and TeaCache) and per-component
//! step profiling for [`F5DiT`].

use std::time::Instant;

use rand::{SeedableRng, rngs::StdRng};
use tensa_audio_train::{AudioTrainError, Result};
use tensa_autograd::{
    Variable, adaln_modulate, gate_residual_add, gelu_mlp_bias, layer_norm, no_grad,
    rope_interleaved_bshd, sdpa_bshd,
};
use tensa_core::DType;
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{F5DiT, SampleOptions, SampleProfile, epss_timesteps, sample_randn_vec};

impl<B: PrimBackend> F5DiT<B> {
    /// Profiles a single CFG (`B=2, S=seq_len`) forward step with per-component GPU flushes,
    /// returning `(conv_pos_ms, adaln_ln_ms, qkv_ms, rope_ms, sdpa_ms, out_ms, mlp_ms)`.
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    pub fn profile_one_step(
        &self,
        dev: &Device<B>,
        seq_len: usize,
    ) -> Result<(f32, f32, f32, f32, f32, f32, f32)> {
        no_grad(|| {
            let bsz = 2usize;
            let d = self.cfg.dim;
            let x = Variable::constant(Tensor::zeros(
                dev,
                [bsz, seq_len, self.cfg.mel_dim],
                DType::F32,
            )?);
            let cond = Variable::constant(Tensor::zeros(
                dev,
                [bsz, seq_len, self.cfg.mel_dim],
                DType::F32,
            )?);
            let text_emb = Variable::constant(Tensor::zeros(
                dev,
                [bsz, seq_len, self.cfg.text_dim],
                DType::F32,
            )?);
            let t_emb = self.time_embed.forward_scalars(dev, &[0.5, 0.5])?;
            let t_silu = t_emb.silu()?;
            let (rope_cos, rope_sin) = self.rope_cos_sin(dev, seq_len)?;
            dev.flush()?;

            let t0 = Instant::now();
            let inp = Variable::cat(&[&x, &cond, &text_emb], -1)?;
            let x0 = self.input_proj.forward(&inp)?;
            let mut pos_h = self.conv_pos_0.forward_maybe_mish(&x0, true)?;
            pos_h = self.conv_pos_2.forward_maybe_mish(&pos_h, true)?;
            let mut h = x0.add(&pos_h)?;
            dev.flush()?;
            let conv_pos_ms = t0.elapsed().as_secs_f32() * 1000.0;

            let (mut adaln_ms, mut qkv_ms, mut rope_ms, mut sdpa_ms, mut out_ms, mut mlp_ms) =
                (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            // Precompute all 22 block modulations once (matching ODE sampling)
            let pre_mods: Vec<Variable<B>> = self
                .blocks
                .iter()
                .map(|blk| Ok(blk.attn_norm_linear.forward(&t_silu)?))
                .collect::<Result<Vec<_>>>()?;
            dev.flush()?;
            for (blk, mod_all) in self.blocks.iter().zip(pre_mods.iter()) {
                let ta = Instant::now();
                let norm_x = layer_norm(&h, None, None, 1e-6)?;
                let norm = adaln_modulate(&norm_x, mod_all, 0, d)?;
                dev.flush()?;
                adaln_ms += ta.elapsed().as_secs_f32() * 1000.0;

                let tq = Instant::now();
                let (q4, k4, v4) = if let Some(ref cache) = blk.infer_cache {
                    let norm2d = norm.data().contiguous()?.reshape([bsz * seq_len, d])?;
                    let qkv_out = norm2d
                        .linear_nt_bias(&cache.qkv_weight, &cache.qkv_bias)?
                        .reshape([bsz, seq_len, 3 * d])?;
                    let qv = Variable::constant(qkv_out);
                    (
                        qv.narrow(-1, 0, d)?
                            .reshape([bsz, seq_len, blk.heads, blk.head_dim])?,
                        qv.narrow(-1, d, d)?
                            .reshape([bsz, seq_len, blk.heads, blk.head_dim])?,
                        qv.narrow(-1, 2 * d, d)?.reshape([
                            bsz,
                            seq_len,
                            blk.heads,
                            blk.head_dim,
                        ])?,
                    )
                } else {
                    (
                        blk.to_q.forward(&norm)?.reshape([
                            bsz,
                            seq_len,
                            blk.heads,
                            blk.head_dim,
                        ])?,
                        blk.to_k.forward(&norm)?.reshape([
                            bsz,
                            seq_len,
                            blk.heads,
                            blk.head_dim,
                        ])?,
                        blk.to_v.forward(&norm)?.reshape([
                            bsz,
                            seq_len,
                            blk.heads,
                            blk.head_dim,
                        ])?,
                    )
                };
                dev.flush()?;
                qkv_ms += tq.elapsed().as_secs_f32() * 1000.0;

                let tr = Instant::now();
                let q = rope_interleaved_bshd(&q4, &rope_cos, &rope_sin)?;
                let k = rope_interleaved_bshd(&k4, &rope_cos, &rope_sin)?;
                dev.flush()?;
                rope_ms += tr.elapsed().as_secs_f32() * 1000.0;

                let ts = Instant::now();
                let use_bf16_sdpa = blk
                    .infer_cache
                    .as_ref()
                    .is_some_and(|c| c.qkv_weight.dtype() == DType::BF16)
                    && q.data()
                        .device()
                        .prim_ops()
                        .has_sdpa_bshd_nax_bf16(blk.head_dim);
                let y4 = if use_bf16_sdpa {
                    let scale = 1.0_f32 / (blk.head_dim as f32).sqrt();
                    let q_bf16 = q.data().to_dtype(DType::BF16)?;
                    let k_bf16 = k.data().to_dtype(DType::BF16)?;
                    let v_bf16 = v4.data().to_dtype(DType::BF16)?;
                    let (o, _) =
                        Tensor::sdpa_bshd_nax_fwd(&q_bf16, &k_bf16, &v_bf16, false, scale)?;
                    Variable::constant(o)
                } else {
                    sdpa_bshd(&q, &k, &v4, None, false, None)?
                };
                dev.flush()?;
                sdpa_ms += ts.elapsed().as_secs_f32() * 1000.0;

                let to = Instant::now();
                let y = y4.reshape([bsz, seq_len, d])?;
                let attn_out = if let Some(ref cache) = blk.infer_cache
                    && let Some(b_out) = blk.to_out.base.bias.as_ref()
                {
                    let y2d = y.data().contiguous()?.reshape([bsz * seq_len, d])?;
                    let w_out = cache
                        .out_weight
                        .as_ref()
                        .cloned()
                        .unwrap_or_else(|| blk.to_out.base.weight.data());
                    Variable::constant(
                        y2d.linear_nt_bias(&w_out, &b_out.data())?
                            .reshape([bsz, seq_len, d])?,
                    )
                } else {
                    blk.to_out.forward(&y)?
                };
                let x_next = gate_residual_add(&h, &attn_out, mod_all, 2 * d)?;
                let norm_ff_base = layer_norm(&x_next, None, None, 1e-6)?;
                let norm_ff = adaln_modulate(&norm_ff_base, mod_all, 3 * d, 4 * d)?;
                dev.flush()?;
                out_ms += to.elapsed().as_secs_f32() * 1000.0;

                let tm = Instant::now();
                let ff_out = if let (Some(b1), Some(b2)) =
                    (blk.ff0.base.bias.as_ref(), blk.ff2.base.bias.as_ref())
                {
                    let w1 = blk
                        .infer_cache
                        .as_ref()
                        .and_then(|c| c.ff0_weight.as_ref())
                        .map(|w| Variable::constant(w.clone()))
                        .unwrap_or_else(|| blk.ff0.base.weight.var());
                    let w2 = blk
                        .infer_cache
                        .as_ref()
                        .and_then(|c| c.ff2_weight.as_ref())
                        .map(|w| Variable::constant(w.clone()))
                        .unwrap_or_else(|| blk.ff2.base.weight.var());
                    gelu_mlp_bias(&norm_ff, &w1, &b1.var(), &w2, &b2.var())?
                } else {
                    blk.ff2.forward(&blk.ff0.forward(&norm_ff)?.gelu()?)?
                };
                h = gate_residual_add(&x_next, &ff_out, mod_all, 5 * d)?;
                dev.flush()?;
                mlp_ms += tm.elapsed().as_secs_f32() * 1000.0;
            }
            Ok((
                conv_pos_ms,
                adaln_ms,
                qkv_ms,
                rope_ms,
                sdpa_ms,
                out_ms,
                mlp_ms,
            ))
        })
    }

    /// Generates target 100-bin Log-Mel `[1, gen_len, 100]` using F5-TTS Sway/EPSS Euler ODE
    /// + Classifier-Free Guidance (`pred + (pred - null) * cfg_strength`), slicing off the prompt.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn sample_mel(
        &self,
        ref_mel: &Tensor<B>,
        full_text_ids: &[i32],
        total_duration: usize,
        n_steps: usize,
        cfg_strength: f32,
        sway_coef: f32,
        seed: u64,
    ) -> Result<Variable<B>> {
        let (mel, _) = self.sample_mel_profiled(
            ref_mel,
            full_text_ids,
            total_duration,
            n_steps,
            cfg_strength,
            sway_coef,
            true,
            seed,
        )?;
        Ok(mel)
    }

    /// High-throughput ODE sampling with explicit EPSS toggle and stage timing profile.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn sample_mel_profiled(
        &self,
        ref_mel: &Tensor<B>,
        full_text_ids: &[i32],
        total_duration: usize,
        n_steps: usize,
        cfg_strength: f32,
        sway_coef: f32,
        use_epss: bool,
        seed: u64,
    ) -> Result<(Variable<B>, SampleProfile)> {
        self.sample_mel_with_options(
            ref_mel,
            full_text_ids,
            total_duration,
            n_steps,
            cfg_strength,
            sway_coef,
            SampleOptions {
                use_epss,
                ..SampleOptions::default()
            },
            seed,
        )
    }

    /// High-throughput ODE sampling supporting precomputed timestep modulations, Tail CFG-Skip,
    /// and TeaCache residual reuse across smooth DiT steps.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn sample_mel_with_options(
        &self,
        ref_mel: &Tensor<B>,
        full_text_ids: &[i32],
        total_duration: usize,
        n_steps: usize,
        cfg_strength: f32,
        sway_coef: f32,
        opts: SampleOptions,
        seed: u64,
    ) -> Result<(Variable<B>, SampleProfile)> {
        no_grad(|| {
            let t_prep = Instant::now();
            let ref_dims = ref_mel.dims();
            if ref_dims.len() != 3 || ref_dims[0] != 1 || ref_dims[2] != self.cfg.mel_dim {
                return Err(AudioTrainError::InvalidArg(format!(
                    "sample_mel expects ref_mel [1, T_ref, {}], got {ref_dims:?}",
                    self.cfg.mel_dim
                )));
            }
            if n_steps == 0 {
                return Err(AudioTrainError::InvalidArg(
                    "sample_mel requires n_steps >= 1".into(),
                ));
            }
            let dev = ref_mel.device();
            let ref_len = ref_dims[1];
            let duration = total_duration
                .max(ref_len + 16)
                .max(full_text_ids.len() + 2);

            let pad_after = duration - ref_len;
            let cond_full = ref_mel.pad(&[(0, 0), (0, pad_after), (0, 0)], 0.0)?;
            let cond_v = Variable::constant(cond_full);
            let zero_cond = Variable::constant(Tensor::zeros(
                dev,
                [1, duration, self.cfg.mel_dim],
                DType::F32,
            )?);

            let ids_batch = vec![full_text_ids.to_vec()];
            let text_cond = self.encode_text_embed(dev, &ids_batch, duration, false)?;
            let use_cfg = cfg_strength > 1e-5;
            let (cond_pair, text_pair) = if use_cfg {
                let text_uncond = self.encode_text_embed(dev, &ids_batch, duration, true)?;
                (
                    Some(Variable::cat(&[&cond_v, &zero_cond], 0)?),
                    Some(Variable::cat(&[&text_cond, &text_uncond], 0)?),
                )
            } else {
                (None, None)
            };

            // Precompute RoPE tables, timestep embeddings, and ALL 22 blocks' `attn_norm_linear`
            // modulations ONCE outside the ODE loop (16x less DRAM traffic for modulation weights).
            let (rope_cos, rope_sin) = self.rope_cos_sin(dev, duration)?;
            let ts = epss_timesteps(n_steps, opts.use_epss, sway_coef);
            let actual_steps = ts.len().saturating_sub(1);
            let step_t_vals: Vec<f32> = ts[..actual_steps].to_vec();
            let all_t_emb = self.time_embed.forward_scalars(dev, &step_t_vals)?;
            let all_t_silu = all_t_emb.silu()?;
            let pre_mods: Vec<Variable<B>> = self
                .blocks
                .iter()
                .map(|blk| Ok(blk.attn_norm_linear.forward(&all_t_silu)?))
                .collect::<Result<Vec<_>>>()?;
            let pre_norm_out = self.norm_out_linear.forward(&all_t_silu)?;

            let mut rng = StdRng::seed_from_u64(seed);
            let y0 = sample_randn_vec(duration * self.cfg.mel_dim, &mut rng);
            let mut x = Variable::constant(Tensor::from_slice_f32(
                dev,
                &y0,
                [1, duration, self.cfg.mel_dim],
            )?);
            let prep_ms = t_prep.elapsed().as_secs_f32() * 1000.0;

            let t_ode = Instant::now();
            let mut prev_mod_inp0: Option<Tensor<B>> = None;
            let mut prev_residual: Option<Tensor<B>> = None;
            let mut prev_batch: usize = 0;
            let mut accum_rel_l1 = 0.0_f32;
            let mut tea_skipped = 0usize;
            let mut cfg_skipped = 0usize;
            let d = self.cfg.dim;

            for i in 0..actual_steps {
                let dt = ts[i + 1] - ts[i];
                if dt <= 1e-6 {
                    continue;
                }
                let step_use_cfg = use_cfg && (i == 0 || i + opts.cfg_skip_tail < actual_steps);
                if use_cfg && !step_use_cfg {
                    cfg_skipped += 1;
                }
                let (x_in, c_in, txt_in, bsz) = if step_use_cfg
                    && let (Some(cp), Some(tp)) = (cond_pair.as_ref(), text_pair.as_ref())
                {
                    (Variable::cat(&[&x, &x], 0)?, cp.clone(), tp.clone(), 2usize)
                } else {
                    (x.clone(), cond_v.clone(), text_cond.clone(), 1usize)
                };

                // Input projection + BF16 NAX ConvPositionEmbedding
                let inp = Variable::cat(&[&x_in, &c_in, &txt_in], -1)?;
                let x0 = self.input_proj.forward(&inp)?;
                let mut pos_h = self.conv_pos_0.forward_maybe_mish(&x0, true)?;
                pos_h = self.conv_pos_2.forward_maybe_mish(&pos_h, true)?;
                let h_in = x0.add(&pos_h)?;

                // Slice precomputed block-0 modulation (when depth > 0)
                let m0 = if let Some(pm0) = pre_mods.first() {
                    let m0_1 = pm0.narrow(0, i, 1)?;
                    Some(if bsz == 2 {
                        Variable::cat(&[&m0_1, &m0_1], 0)?
                    } else {
                        m0_1
                    })
                } else {
                    None
                };

                // Optional TeaCache check on block-0 modulated input (never skip step 0 or last)
                let allow_tea = opts.tea_cache_thresh > 0.0 && i > 0 && i + 1 < actual_steps;
                let mut pre_norm_b0: Option<Variable<B>> = None;
                let mut reused = false;
                let h_out = if allow_tea && let Some(m0_ref) = m0.as_ref() {
                    let norm_x0 = layer_norm(&h_in, None, None, 1e-6)?;
                    let mod_inp0 = adaln_modulate(&norm_x0, m0_ref, 0, d)?;
                    let reused_h = if prev_batch == bsz
                        && let (Some(prev_m), Some(res)) =
                            (prev_mod_inp0.as_ref(), prev_residual.as_ref())
                    {
                        let diff_mean =
                            mod_inp0.data().sub(prev_m)?.abs()?.mean_all()?.item_f32()?;
                        let base_mean = prev_m.abs()?.mean_all()?.item_f32()?.max(1e-6);
                        let rel_l1 = diff_mean / base_mean;
                        if accum_rel_l1 + rel_l1 < opts.tea_cache_thresh {
                            accum_rel_l1 += rel_l1;
                            prev_mod_inp0 = Some(mod_inp0.data().clone());
                            tea_skipped += 1;
                            reused = true;
                            Some(Variable::constant(h_in.data().add(res)?))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(cached_h) = reused_h {
                        cached_h
                    } else {
                        pre_norm_b0 = Some(mod_inp0);
                        h_in.clone()
                    }
                } else {
                    h_in.clone()
                };

                let h_final = if reused {
                    h_out
                } else {
                    let mut h = h_in.clone();
                    for (bi, blk) in self.blocks.iter().enumerate() {
                        let mod_all = if bi == 0
                            && let Some(m0_val) = m0.as_ref()
                        {
                            m0_val.clone()
                        } else {
                            let m1 = pre_mods[bi].narrow(0, i, 1)?;
                            if bsz == 2 {
                                Variable::cat(&[&m1, &m1], 0)?
                            } else {
                                m1
                            }
                        };
                        let pre_n = if bi == 0 { pre_norm_b0.as_ref() } else { None };
                        h = blk.forward_with_mod(
                            &h, &mod_all, pre_n, &rope_cos, &rope_sin, None, None,
                        )?;
                    }
                    if opts.tea_cache_thresh > 0.0
                        && let Some(ref m0_ref) = m0
                    {
                        let mod_inp0_save = if let Some(pn) = pre_norm_b0 {
                            pn.data().clone()
                        } else {
                            let norm_x0 = layer_norm(&h_in, None, None, 1e-6)?;
                            adaln_modulate(&norm_x0, m0_ref, 0, d)?.data().clone()
                        };
                        prev_residual = Some(h.data().sub(h_in.data())?);
                        prev_mod_inp0 = Some(mod_inp0_save);
                        prev_batch = bsz;
                        accum_rel_l1 = 0.0;
                    }
                    h
                };

                let mo_1 = pre_norm_out.narrow(0, i, 1)?;
                let mod_out = if bsz == 2 {
                    Variable::cat(&[&mo_1, &mo_1], 0)?
                } else {
                    mo_1
                };
                let h_ln = layer_norm(&h_final, None, None, 1e-6)?;
                let h_norm = adaln_modulate(&h_ln, &mod_out, d, 0)?;
                let vp = self.proj_out.forward(&h_norm)?;

                let v = if step_use_cfg {
                    let pred = vp.narrow(0, 0, 1)?;
                    let null_pred = vp.narrow(0, 1, 1)?;
                    pred.add(&pred.sub(&null_pred)?.mul_scalar(cfg_strength)?)?
                } else {
                    vp
                };
                x = x.add(&v.mul_scalar(dt)?)?;
            }
            let out = x.narrow(1, ref_len, duration - ref_len)?;
            // Flush device so `ode_ms` reflects actual GPU completion time
            let _ = out.data().device().flush();
            let ode_ms = t_ode.elapsed().as_secs_f32() * 1000.0;
            Ok((
                out,
                SampleProfile {
                    prep_ms,
                    ode_ms,
                    steps: actual_steps,
                    total_frames: duration,
                    tea_skipped,
                    cfg_skipped,
                },
            ))
        })
    }
}
