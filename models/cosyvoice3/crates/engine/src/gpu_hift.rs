//! GPU-resident `CausalHiFTGenerator` 24 kHz NSF + MRF + iSTFT vocoder on `CosyGpuRuntime<B>`
//! (`clade:DES-526`, `clade:REV-64` Phase 6).
//!
//! Preserves exact FP64 `CausalConvRNNF0Predictor` pitch accuracy while executing:
//! - `SineGen2` harmonic excitation on GPU (`SharedAudioInferOps::nsf_sine_source_f32`)
//! - `conv_pre`, `ups`, `source_resblocks`, `resblocks`, and `conv_post` on GPU
//!   (`SharedAudioInferOps::causal_conv1d_step_f32`) with per-layer causal `Conv1d` history caches
//!   persisted in [`HiFtStreamState::conv_caches`] for seamless streaming chunk boundaries.
#![forbid(unsafe_code)]

use std::{f64::consts::PI, fmt, sync::Arc};

use tensa_core::{Backend, CommandList as _, DeviceBuffer as _};
use tensa_ops::AudioInferNsfSineParams;

use crate::{
    config::{CosyVoice3Config, HiFiGanConfig},
    error::{CosyVoice3Error, Result},
    gpu::{CosyGpuRuntime, GpuConv1d},
    hift::HiFtStreamState,
    weights::WeightStore,
};

struct HostConv1d {
    weight: Vec<f32>,
    bias: Vec<f32>,
    c_out: usize,
    c_in: usize,
    kernel_size: usize,
}

struct GpuResBlock<B: Backend> {
    convs1: Vec<(GpuConv1d<B>, usize)>, // (conv, dilation)
    convs2: Vec<GpuConv1d<B>>,
    alphas1: Vec<Vec<f32>>,
    alphas2: Vec<Vec<f32>>,
}

/// GPU-resident `CausalHiFTGenerator` vocoder.
pub struct GpuCausalHiFT<B: Backend> {
    gpu: Arc<CosyGpuRuntime<B>>,
    cfg: HiFiGanConfig,
    f0_layers: Vec<HostConv1d>,
    f0_classifier_w: Vec<f32>,
    f0_classifier_b: f32,
    source_linear_w: Vec<f32>,
    source_linear_b: f32,
    conv_pre: GpuConv1d<B>,
    ups: Vec<GpuConv1d<B>>,
    source_downs: Vec<(HostConv1d, usize)>,
    source_resblocks: Vec<GpuResBlock<B>>,
    resblocks: Vec<GpuResBlock<B>>,
    conv_post: GpuConv1d<B>,
    hann_window: Vec<f64>,
    rand_ini: Vec<f64>,
}

impl<B: Backend> fmt::Debug for GpuCausalHiFT<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuCausalHiFT")
            .field("sampling_rate", &self.cfg.sampling_rate)
            .field("ups", &self.ups.len())
            .field("resblocks", &self.resblocks.len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GpuCausalHiFT<B> {
    /// Uploads `CausalHiFTGenerator` weights onto GPU VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on missing tensors, shape mismatch, or device upload failure.
    pub fn from_weights(
        gpu: Arc<CosyGpuRuntime<B>>,
        store: &WeightStore,
        root_cfg: &CosyVoice3Config,
    ) -> Result<Self> {
        let cfg = &root_cfg.hifigan;
        let pfx = if store.contains("hifigan.conv_pre.weight")
            || store.contains("hifigan.conv_pre.conv.weight")
        {
            "hifigan."
        } else {
            ""
        };
        let cond_ch = cfg.base_channels;
        let mut f0_layers = Vec::with_capacity(5);
        for i in 0..5 {
            let cin = if i == 0 { cfg.in_channels } else { cond_ch };
            let k = if i == 0 { 4 } else { 3 };
            let pt = format!("{pfx}f0_predictor.condnet.{}", i * 2);
            let mlx = format!("{pfx}f0_predictor.condnet_{}", i * 2);
            f0_layers.push(load_host_conv1d_any(store, &[&pt, &mlx], cond_ch, cin, k)?);
        }
        let f0_classifier_w = get_2d(
            store,
            &format!("{pfx}f0_predictor.classifier.weight"),
            1,
            cond_ch,
        )?;
        let f0_classifier_b = get_1d(store, &format!("{pfx}f0_predictor.classifier.bias"), 1)?[0];

        let n_harm = cfg.nb_harmonics + 1;
        let source_linear_w = get_2d(store, &format!("{pfx}m_source.l_linear.weight"), 1, n_harm)?;
        let source_linear_b = get_1d(store, &format!("{pfx}m_source.l_linear.bias"), 1)?[0];

        let conv_pre = load_gpu_conv1d(
            &gpu,
            store,
            &format!("{pfx}conv_pre"),
            cfg.base_channels,
            cfg.in_channels,
            cfg.conv_pre_look_right + 1,
        )?;

        let mut ups = Vec::with_capacity(cfg.upsample_rates.len());
        let mut cur_ch = cfg.base_channels;
        for (i, &k) in cfg.upsample_kernel_sizes.iter().enumerate() {
            let next_ch = cur_ch / 2;
            ups.push(load_gpu_conv1d(
                &gpu,
                store,
                &format!("{pfx}ups.{i}"),
                next_ch,
                cur_ch,
                k,
            )?);
            cur_ch = next_ch;
        }

        let stft_ch = cfg.istft_n_fft + 2;
        let mut source_downs = Vec::with_capacity(cfg.upsample_rates.len());
        let mut source_resblocks = Vec::with_capacity(cfg.upsample_rates.len());
        for i in 0..cfg.upsample_rates.len() {
            let ch = cfg.base_channels >> (i + 1);
            let down_rate: usize = cfg.upsample_rates[i + 1..].iter().product();
            let k_down = if down_rate == 1 { 1 } else { down_rate * 2 };
            source_downs.push((
                load_host_conv1d(
                    store,
                    &format!("{pfx}source_downs.{i}"),
                    ch,
                    stft_ch,
                    k_down,
                )?,
                down_rate,
            ));
            let s_k = cfg
                .source_resblock_kernel_sizes
                .get(i)
                .copied()
                .unwrap_or(7);
            let s_d = cfg
                .source_resblock_dilation_sizes
                .get(i)
                .cloned()
                .unwrap_or_else(|| vec![1, 3, 5]);
            source_resblocks.push(load_gpu_resblock(
                &gpu,
                store,
                &format!("{pfx}source_resblocks.{i}"),
                ch,
                s_k,
                &s_d,
            )?);
        }

        let mut resblocks =
            Vec::with_capacity(cfg.upsample_rates.len() * cfg.resblock_kernel_sizes.len());
        for i in 0..cfg.upsample_rates.len() {
            let ch = cfg.base_channels >> (i + 1);
            for (j, &k) in cfg.resblock_kernel_sizes.iter().enumerate() {
                let dils = &cfg.resblock_dilation_sizes[j];
                let rb_idx = i * cfg.resblock_kernel_sizes.len() + j;
                resblocks.push(load_gpu_resblock(
                    &gpu,
                    store,
                    &format!("{pfx}resblocks.{rb_idx}"),
                    ch,
                    k,
                    dils,
                )?);
            }
        }

        let last_ch = cfg.base_channels >> cfg.upsample_rates.len();
        let conv_post =
            load_gpu_conv1d(&gpu, store, &format!("{pfx}conv_post"), stft_ch, last_ch, 7)?;

        #[allow(clippy::cast_precision_loss)]
        let hann_window: Vec<f64> = (0..cfg.istft_n_fft)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * (n as f64) / (cfg.istft_n_fft as f64)).cos()))
            .collect();
        let mut rand_ini = vec![0.0_f64; n_harm];
        for (h, slot) in rand_ini.iter_mut().enumerate().skip(1) {
            #[allow(clippy::cast_precision_loss)]
            {
                *slot = ((h * 37) % 100) as f64 / 100.0;
            }
        }

        Ok(Self {
            gpu,
            cfg: cfg.clone(),
            f0_layers,
            f0_classifier_w,
            f0_classifier_b,
            source_linear_w,
            source_linear_b,
            conv_pre,
            ups,
            source_downs,
            source_resblocks,
            resblocks,
            conv_post,
            hann_window,
            rand_ini,
        })
    }

    /// Synthesizes 24 kHz mono PCM from `[n_frames, in_channels]` mel using GPU NSF + GPU causal
    /// Conv1d with per-layer streaming conv state continuity.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on invalid mel dimensions or GPU dispatch failure.
    pub fn synthesize(
        &self,
        mel_tc: &[f32],
        n_frames: usize,
        finalize: bool,
        mut stream_state: Option<&mut HiFtStreamState>,
    ) -> Result<Vec<f32>> {
        let in_ch = self.cfg.in_channels;
        if n_frames == 0 || mel_tc.len() != n_frames * in_ch {
            return Err(CosyVoice3Error::validation(
                "mel",
                format!("expected [{n_frames}, {in_ch}], got len={}", mel_tc.len()),
            ));
        }

        let upsample_prod: usize = self.cfg.upsample_rates.iter().product();
        let upsample_scale = upsample_prod * self.cfg.istft_hop_len;
        let has_prev_overlap = stream_state.as_ref().is_some_and(|st| {
            st.overlap_mel.len() == in_ch && st.overlap_tail.len() == upsample_scale
        });
        let total_frames = n_frames + usize::from(has_prev_overlap);
        let commit_frames = if stream_state.is_some() && !finalize {
            total_frames.saturating_sub(1)
        } else {
            total_frames
        };

        let mut mel_ct = vec![0.0_f32; in_ch * total_frames];
        if has_prev_overlap && let Some(st) = stream_state.as_ref() {
            for c in 0..in_ch {
                mel_ct[c * total_frames] = st.overlap_mel[c];
            }
        }
        let dst_offset = usize::from(has_prev_overlap);
        for t in 0..n_frames {
            for c in 0..in_ch {
                mel_ct[c * total_frames + dst_offset + t] = mel_tc[t * in_ch + c];
            }
        }

        // 1. FP64 F0 predictor (exact pitch precision)
        let f0_frames = self.predict_f0_fp64(&mel_ct, total_frames);

        // 2. GPU NSF harmonic excitation (`audio_infer_nsf_sine_source_f32`)
        let source_wav = self.generate_nsf_source_gpu(
            &f0_frames,
            upsample_scale,
            commit_frames,
            stream_state.as_deref_mut(),
        )?;

        // 3. Centered STFT(n_fft=16, hop=4) -> [n_fft + 2, n_stft_frames]
        let (s_stft, n_stft) = self.stft_1d(&source_wav);

        // 4. GPU `conv_pre` (right-pad lookahead)
        let mut x = self.run_gpu_conv1d(
            &self.conv_pre,
            &mel_ct,
            total_frames,
            commit_frames,
            1,
            true,
            None,
        )?;
        let mut cur_t = total_frames;
        let mut cur_commit_t = commit_frames;
        let num_kernels = self.cfg.resblock_kernel_sizes.len();

        // 5. Upsample stages (`NearestUpsample + GPU CausalConv1d + source fusion + GPU MRF`)
        for (i, &rate) in self.cfg.upsample_rates.iter().enumerate() {
            for v in &mut x {
                if *v < 0.0 {
                    *v *= 0.1;
                }
            }
            let cur_ch = self.cfg.base_channels >> i;
            let up_t = cur_t * rate;
            let up_commit_t = cur_commit_t * rate;
            let mut up_x = vec![0.0_f32; cur_ch * up_t];
            for c in 0..cur_ch {
                let src = &x[c * cur_t..(c + 1) * cur_t];
                let dst = &mut up_x[c * up_t..(c + 1) * up_t];
                for (ti, &val) in src.iter().enumerate() {
                    for r in 0..rate {
                        dst[ti * rate + r] = val;
                    }
                }
            }
            let next_ch = cur_ch / 2;
            let up_key = format!("ups.{i}");
            x = self.run_gpu_conv1d(
                &self.ups[i],
                &up_x,
                up_t,
                up_commit_t,
                1,
                false,
                stream_state.as_deref_mut().map(|s| (s, up_key.as_str())),
            )?;
            cur_t = up_t;
            cur_commit_t = up_commit_t;

            // Source branch fusion
            let (ref s_down, d_stride) = self.source_downs[i];
            let s_d = causal_conv1d_downsample_ct(&s_stft, n_stft, s_down, d_stride);
            let s_t = s_d.len() / next_ch;
            let s_commit_t = cur_commit_t.min(s_t);
            let s_rb = self.run_gpu_resblock(
                &self.source_resblocks[i],
                &s_d,
                next_ch,
                s_t,
                s_commit_t,
                &format!("srb.{i}"),
                stream_state.as_deref_mut(),
            )?;
            let fuse_t = cur_t.min(s_t);
            for c in 0..next_ch {
                for t in 0..fuse_t {
                    x[c * cur_t + t] += s_rb[c * s_t + t];
                }
            }

            // MRF ResBlocks on GPU
            let mut acc = vec![0.0_f32; next_ch * cur_t];
            for j in 0..num_kernels {
                let rb_idx = i * num_kernels + j;
                let rb = self.run_gpu_resblock(
                    &self.resblocks[rb_idx],
                    &x,
                    next_ch,
                    cur_t,
                    cur_commit_t,
                    &format!("rb.{rb_idx}"),
                    stream_state.as_deref_mut(),
                )?;
                for (a, &r) in acc.iter_mut().zip(&rb) {
                    *a += r;
                }
            }
            #[allow(clippy::cast_precision_loss)]
            let inv_k = 1.0_f32 / (num_kernels as f32);
            for a in &mut acc {
                *a *= inv_k;
            }
            x = acc;
        }

        // 6. Final LeakyReLU(0.01) -> GPU `conv_post` -> iSTFT -> clamp + same-interval cross-fade
        for v in &mut x {
            if *v < 0.0 {
                *v *= 0.01;
            }
        }
        let spec = self.run_gpu_conv1d(
            &self.conv_post,
            &x,
            cur_t,
            cur_commit_t,
            1,
            false,
            stream_state.as_deref_mut().map(|s| (s, "conv_post")),
        )?;
        let n_bins = self.cfg.istft_n_fft / 2 + 1;
        let mut real = vec![0.0_f64; n_bins * cur_t];
        let mut imag = vec![0.0_f64; n_bins * cur_t];
        for b in 0..n_bins {
            for t in 0..cur_t {
                let mag = f64::from(spec[b * cur_t + t]).exp().min(100.0);
                let phase = f64::from(spec[(n_bins + b) * cur_t + t]).sin();
                let (s, c) = phase.sin_cos();
                real[b * cur_t + t] = mag * c;
                imag[b * cur_t + t] = mag * s;
            }
        }
        let mut wav = self.istft_1d(&real, &imag, cur_t);
        for s in &mut wav {
            *s = s.clamp(-self.cfg.audio_limit, self.cfg.audio_limit);
        }

        if let Some(st) = stream_state {
            const FADE_SAMPLES: usize = 96; // 4 ms @ 24 kHz
            if has_prev_overlap {
                let prev_tail = std::mem::take(&mut st.overlap_tail);
                let fade = FADE_SAMPLES.min(prev_tail.len()).min(wav.len());
                for (i, &prev) in prev_tail.iter().enumerate().take(fade) {
                    #[allow(clippy::cast_precision_loss)]
                    let alpha = 0.5_f32
                        * (1.0_f32 - (std::f32::consts::PI * (i as f32) / (fade as f32)).cos());
                    wav[i] = prev * (1.0 - alpha) + wav[i] * alpha;
                }
            }
            if finalize {
                st.overlap_tail.clear();
                st.overlap_mel.clear();
            } else {
                st.overlap_mel = mel_tc[(n_frames - 1) * in_ch..n_frames * in_ch].to_vec();
                let split = wav.len().saturating_sub(upsample_scale);
                st.overlap_tail = wav.split_off(split);
            }
        }

        Ok(wav)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gpu_conv1d(
        &self,
        conv: &GpuConv1d<B>,
        x_ct: &[f32],
        seq_len: usize,
        commit_len: usize,
        dilation: usize,
        right_pad: bool,
        stream_cache: Option<(&mut HiFtStreamState, &str)>,
    ) -> Result<Vec<f32>> {
        let bx = self.gpu.upload_f32(x_ct)?;
        let by = self.gpu.alloc_host_f32(conv.c_out() * seq_len)?;
        let need_cache = if right_pad {
            0
        } else {
            dilation * conv.kernel_size().saturating_sub(1)
        };

        let cache_buf = if need_cache > 0
            && let Some((st, key)) = &stream_cache
            && let Some(prev) = st.conv_caches.get(*key)
            && prev.len() == conv.c_in() * need_cache
        {
            Some(self.gpu.upload_f32(prev)?)
        } else {
            None
        };

        let mut batch = self.gpu.backend().begin_batch()?;
        conv.encode_f32(
            &self.gpu,
            &mut batch,
            bx.view(),
            cache_buf.as_ref().map(|b| (b.view(), need_cache)),
            by.view(),
            seq_len,
            dilation,
            right_pad,
        )?;
        batch.commit_and_wait()?;

        // Persist trailing `need_cache` input samples ending at `commit_len` per channel into
        // `HiFtStreamState` so the next chunk resumes exactly at the start of the overlap frame.
        let commit_len = commit_len.min(seq_len);
        if need_cache > 0
            && commit_len > 0
            && let Some((st, key)) = stream_cache
        {
            let cin = conv.c_in();
            let mut next_cache = vec![0.0_f32; cin * need_cache];
            if commit_len >= need_cache {
                let start = commit_len - need_cache;
                for c in 0..cin {
                    next_cache[c * need_cache..(c + 1) * need_cache]
                        .copy_from_slice(&x_ct[c * seq_len + start..c * seq_len + commit_len]);
                }
            } else {
                let keep = need_cache - commit_len;
                let prev_opt = st.conv_caches.get(key).cloned();
                for c in 0..cin {
                    if let Some(ref prev) = prev_opt
                        && prev.len() == cin * need_cache
                    {
                        next_cache[c * need_cache..c * need_cache + keep].copy_from_slice(
                            &prev[c * need_cache + commit_len..(c + 1) * need_cache],
                        );
                    }
                    next_cache[c * need_cache + keep..(c + 1) * need_cache]
                        .copy_from_slice(&x_ct[c * seq_len..c * seq_len + commit_len]);
                }
            }
            st.conv_caches.insert(key.to_owned(), next_cache);
        }

        self.gpu.read_f32(&by, conv.c_out() * seq_len)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gpu_resblock(
        &self,
        rb: &GpuResBlock<B>,
        x_in: &[f32],
        ch: usize,
        t: usize,
        commit_t: usize,
        key_prefix: &str,
        mut stream_state: Option<&mut HiFtStreamState>,
    ) -> Result<Vec<f32>> {
        let mut x = x_in.to_vec();
        for idx in 0..rb.convs1.len() {
            let mut xt = snake_activation(&x, ch, t, &rb.alphas1[idx]);
            let (ref c1, dil) = rb.convs1[idx];
            let k1 = format!("{key_prefix}.c1.{idx}");
            xt = self.run_gpu_conv1d(
                c1,
                &xt,
                t,
                commit_t,
                dil,
                false,
                stream_state.as_deref_mut().map(|s| (s, k1.as_str())),
            )?;
            xt = snake_activation(&xt, ch, t, &rb.alphas2[idx]);
            let k2 = format!("{key_prefix}.c2.{idx}");
            xt = self.run_gpu_conv1d(
                &rb.convs2[idx],
                &xt,
                t,
                commit_t,
                1,
                false,
                stream_state.as_deref_mut().map(|s| (s, k2.as_str())),
            )?;
            for (dst, &delta) in x.iter_mut().zip(&xt) {
                *dst += delta;
            }
        }
        Ok(x)
    }

    fn predict_f0_fp64(&self, mel_ct: &[f32], n_frames: usize) -> Vec<f64> {
        let mut cur: Vec<f64> = mel_ct.iter().map(|&v| f64::from(v)).collect();
        for (idx, layer) in self.f0_layers.iter().enumerate() {
            let right_pad = idx == 0;
            cur = causal_conv1d_ct_f64(&cur, n_frames, layer, right_pad);
            for v in &mut cur {
                if *v < 0.0 {
                    *v = v.exp() - 1.0;
                }
            }
        }
        let ch = self.cfg.base_channels;
        let mut f0 = vec![0.0_f64; n_frames];
        for t in 0..n_frames {
            let mut acc = f64::from(self.f0_classifier_b);
            for c in 0..ch {
                acc += cur[c * n_frames + t] * f64::from(self.f0_classifier_w[c]);
            }
            f0[t] = acc.abs();
        }
        f0
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn generate_nsf_source_gpu(
        &self,
        f0_frames: &[f64],
        upsample_scale: usize,
        commit_frames: usize,
        stream_state: Option<&mut HiFtStreamState>,
    ) -> Result<Vec<f32>> {
        let n_frames = f0_frames.len();
        let n_harm = self.cfg.nb_harmonics + 1;
        let total = n_frames * upsample_scale;
        let sr = f64::from(self.cfg.sampling_rate);

        let mut phase = match &stream_state {
            Some(st) if st.phase_cycles.len() == n_harm => st.phase_cycles.clone(),
            _ => self.rand_ini.clone(),
        };
        let mut prng = stream_state
            .as_ref()
            .map_or(0x5EED_CAFE_BABE_1234_u64, |st| st.prng_state);

        // Compute per-frame starting phase in radians [n_frames, n_harm] in FP64 so long streams
        // never drift in FP32 phase precision. Snapshot state at `commit_frames` so the next
        // chunk re-synthesizes the 1-frame overlap interval with identical harmonic phase.
        let mut saved_phase = phase.clone();
        let mut phase_rad = vec![0.0_f32; n_frames * n_harm];
        let f0_f32: Vec<f32> = f0_frames.iter().map(|&v| v as f32).collect();
        for (fr, &f0) in f0_frames.iter().enumerate() {
            if fr == commit_frames {
                saved_phase.clone_from(&phase);
            }
            for h in 0..n_harm {
                phase_rad[fr * n_harm + h] = (2.0 * PI * phase[h]) as f32;
                let df = f0 * ((h + 1) as f64) * (upsample_scale as f64) / sr;
                phase[h] = (phase[h] + df).rem_euclid(1.0);
            }
        }
        if commit_frames >= n_frames {
            saved_phase = phase;
        }

        // Box-Muller Gaussian N(0, 1) excitation noise
        let commit_noise_elems = commit_frames.min(n_frames) * upsample_scale * n_harm;
        let mut saved_prng = prng;
        let mut noise = vec![0.0_f32; total * n_harm];
        let next_u = |state: &mut u64| -> f64 {
            *state ^= *state >> 12;
            *state ^= *state << 25;
            *state ^= *state >> 27;
            let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
            ((bits as f64) + 1.0) / (f64::from(1u32 << 24) + 2.0)
        };
        for (idx, slot) in noise.iter_mut().enumerate() {
            if idx == commit_noise_elems {
                saved_prng = prng;
            }
            let u1 = next_u(&mut prng).max(1e-12);
            let u2 = next_u(&mut prng);
            *slot = ((-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()) as f32;
        }
        if commit_noise_elems >= noise.len() {
            saved_prng = prng;
        }
        if let Some(st) = stream_state {
            st.phase_cycles = saved_phase;
            st.prng_state = saved_prng;
        }

        let bf0 = self.gpu.upload_f32(&f0_f32)?;
        let bp = self.gpu.upload_f32(&phase_rad)?;
        let bn = self.gpu.upload_f32(&noise)?;
        let bsine = self.gpu.alloc_host_f32(total * n_harm)?;
        let buv = self.gpu.alloc_device_f32(total)?;

        let mut batch = self.gpu.backend().begin_batch()?;
        self.gpu.audio().nsf_sine_source_f32(
            &mut batch,
            bf0.view(),
            bp.view(),
            bn.view(),
            bsine.view(),
            buv.view(),
            AudioInferNsfSineParams {
                n_frames: n_frames as u32,
                upsample_scale: upsample_scale as u32,
                n_harmonics: n_harm as u32,
                sample_rate: self.cfg.sampling_rate as f32,
                sine_amp: self.cfg.nsf_alpha,
                noise_std: self.cfg.nsf_sigma,
                voiced_threshold: self.cfg.nsf_voiced_threshold,
                pad: 0,
            },
        )?;
        batch.commit_and_wait()?;
        let sine_mat = self.gpu.read_f32(&bsine, total * n_harm)?;

        let mut source = vec![0.0_f32; total];
        for s in 0..total {
            let row = &sine_mat[s * n_harm..(s + 1) * n_harm];
            let mut acc = self.source_linear_b;
            for (&val, &w) in row.iter().zip(&self.source_linear_w) {
                acc = val.mul_add(w, acc);
            }
            source[s] = acc.tanh();
        }
        Ok(source)
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn stft_1d(&self, x: &[f32]) -> (Vec<f32>, usize) {
        let n_fft = self.cfg.istft_n_fft;
        let hop = self.cfg.istft_hop_len;
        let n_bins = n_fft / 2 + 1;
        let pad = n_fft / 2;
        let padded_len = x.len() + 2 * pad;
        let n_frames = (padded_len.saturating_sub(n_fft)) / hop + 1;
        let mut out = vec![0.0_f32; (n_bins * 2) * n_frames];

        for fr in 0..n_frames {
            let start = fr * hop;
            for k in 0..n_bins {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let omega = -2.0 * PI * (k as f64) / (n_fft as f64);
                for (n, &win) in self.hann_window.iter().enumerate().take(n_fft) {
                    let pos = start + n;
                    let sample = if pos >= pad && pos - pad < x.len() {
                        f64::from(x[pos - pad])
                    } else {
                        0.0
                    };
                    let (s, c) = (omega * (n as f64)).sin_cos();
                    re += sample * win * c;
                    im += sample * win * s;
                }
                out[k * n_frames + fr] = re as f32;
                out[(n_bins + k) * n_frames + fr] = im as f32;
            }
        }
        (out, n_frames)
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn istft_1d(&self, real: &[f64], imag: &[f64], n_frames: usize) -> Vec<f32> {
        let n_fft = self.cfg.istft_n_fft;
        let hop = self.cfg.istft_hop_len;
        let n_bins = n_fft / 2 + 1;
        let pad = n_fft / 2;
        let out_padded = n_fft + hop * n_frames.saturating_sub(1);
        let mut buf = vec![0.0_f64; out_padded];
        let mut win_sq = vec![0.0_f64; out_padded];

        for fr in 0..n_frames {
            let start = fr * hop;
            for n in 0..n_fft {
                let mut acc = 0.0_f64;
                let omega = 2.0 * PI * (n as f64) / (n_fft as f64);
                for k in 0..n_bins {
                    let re = real[k * n_frames + fr];
                    let im = imag[k * n_frames + fr];
                    let (s, c) = (omega * (k as f64)).sin_cos();
                    let term = re * c - im * s;
                    let mult = if k == 0 || k == n_bins - 1 { 1.0 } else { 2.0 };
                    acc += mult * term;
                }
                let sample = acc / (n_fft as f64);
                let w = self.hann_window[n];
                buf[start + n] += sample * w;
                win_sq[start + n] += w * w;
            }
        }

        let target_len = n_frames * hop;
        let mut wav = vec![0.0_f32; target_len];
        for (i, slot) in wav.iter_mut().enumerate() {
            let p = i + pad;
            if p < out_padded && win_sq[p] > 1e-8 {
                *slot = (buf[p] / win_sq[p]) as f32;
            }
        }
        wav
    }
}

fn snake_activation(x: &[f32], ch: usize, t: usize, alpha: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; ch * t];
    for c in 0..ch {
        let a = alpha[c].max(1e-6);
        let inv_a = 1.0 / a;
        let src = &x[c * t..(c + 1) * t];
        let dst = &mut out[c * t..(c + 1) * t];
        for (o, &v) in dst.iter_mut().zip(src) {
            let s = (a * v).sin();
            *o = v + inv_a * s * s;
        }
    }
    out
}

fn causal_conv1d_ct_f64(x: &[f64], t: usize, conv: &HostConv1d, right_pad: bool) -> Vec<f64> {
    let mut out = vec![0.0_f64; conv.c_out * t];
    let pad = conv.kernel_size.saturating_sub(1);
    for oc in 0..conv.c_out {
        let b = f64::from(conv.bias[oc]);
        let w_oc = oc * conv.c_in * conv.kernel_size;
        for ti in 0..t {
            let mut acc = b;
            for ic in 0..conv.c_in {
                let x_row = ic * t;
                let w_row = w_oc + ic * conv.kernel_size;
                for k in 0..conv.kernel_size {
                    let pos = if right_pad {
                        ti + k
                    } else if ti + k >= pad {
                        ti + k - pad
                    } else {
                        continue;
                    };
                    if pos < t {
                        acc += x[x_row + pos] * f64::from(conv.weight[w_row + k]);
                    }
                }
            }
            out[oc * t + ti] = acc;
        }
    }
    out
}

fn causal_conv1d_downsample_ct(
    x: &[f32],
    t_in: usize,
    conv: &HostConv1d,
    stride: usize,
) -> Vec<f32> {
    let left_pad = if stride == 1 {
        conv.kernel_size.saturating_sub(1)
    } else {
        conv.kernel_size.saturating_sub(stride)
    };
    let t_padded = t_in + left_pad;
    let t_out = if t_padded >= conv.kernel_size {
        (t_padded - conv.kernel_size) / stride + 1
    } else {
        1
    };
    let mut out = vec![0.0_f32; conv.c_out * t_out];
    for oc in 0..conv.c_out {
        let b = conv.bias[oc];
        let w_oc = oc * conv.c_in * conv.kernel_size;
        for to in 0..t_out {
            let mut acc = b;
            for ic in 0..conv.c_in {
                let x_row = ic * t_in;
                let w_row = w_oc + ic * conv.kernel_size;
                for k in 0..conv.kernel_size {
                    let p_idx = to * stride + k;
                    if p_idx >= left_pad && p_idx - left_pad < t_in {
                        acc = x[x_row + (p_idx - left_pad)].mul_add(conv.weight[w_row + k], acc);
                    }
                }
            }
            out[oc * t_out + to] = acc;
        }
    }
    out
}

fn load_host_conv1d_any(
    store: &WeightStore,
    prefixes: &[&str],
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<HostConv1d> {
    for &prefix in prefixes {
        for suffix in ["", ".conv"] {
            let wk = format!("{prefix}{suffix}.weight");
            let bk = format!("{prefix}{suffix}.bias");
            if store.contains(&wk) {
                let weight = store.get_conv1d_oik(&wk, c_out, c_in, k)?;
                let bias = if store.contains(&bk) {
                    get_1d(store, &bk, c_out)?
                } else {
                    vec![0.0; c_out]
                };
                return Ok(HostConv1d {
                    weight,
                    bias,
                    c_out,
                    c_in,
                    kernel_size: k,
                });
            }
        }
    }
    Err(CosyVoice3Error::weight(
        prefixes.join(" | "),
        format!("missing Conv1d [{c_out}, {c_in}, {k}]"),
    ))
}

fn load_host_conv1d(
    store: &WeightStore,
    prefix: &str,
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<HostConv1d> {
    load_host_conv1d_any(store, &[prefix], c_out, c_in, k)
}

fn load_gpu_conv1d<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefix: &str,
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<GpuConv1d<B>> {
    let host = load_host_conv1d_any(store, &[prefix], c_out, c_in, k)?;
    GpuConv1d::upload(gpu, &host.weight, &host.bias, c_out, c_in, k, 1)
}

fn load_gpu_resblock<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefix: &str,
    ch: usize,
    k: usize,
    dilations: &[usize],
) -> Result<GpuResBlock<B>> {
    let mut convs1 = Vec::with_capacity(dilations.len());
    let mut convs2 = Vec::with_capacity(dilations.len());
    let mut alphas1 = Vec::with_capacity(dilations.len());
    let mut alphas2 = Vec::with_capacity(dilations.len());
    for (i, &dil) in dilations.iter().enumerate() {
        convs1.push((
            load_gpu_conv1d(gpu, store, &format!("{prefix}.convs1.{i}"), ch, ch, k)?,
            dil,
        ));
        convs2.push(load_gpu_conv1d(
            gpu,
            store,
            &format!("{prefix}.convs2.{i}"),
            ch,
            ch,
            k,
        )?);
        alphas1.push(load_snake_alpha(
            store,
            &format!("{prefix}.activations1.{i}.alpha"),
            ch,
        )?);
        alphas2.push(load_snake_alpha(
            store,
            &format!("{prefix}.activations2.{i}.alpha"),
            ch,
        )?);
    }
    Ok(GpuResBlock {
        convs1,
        convs2,
        alphas1,
        alphas2,
    })
}

fn load_snake_alpha(store: &WeightStore, key: &str, ch: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.data.len() != ch {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected {ch} snake alpha params, got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

fn get_1d(store: &WeightStore, key: &str, len: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [len] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{len}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

fn get_2d(store: &WeightStore, key: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [rows, cols] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{rows}, {cols}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}
