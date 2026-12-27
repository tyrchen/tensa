//! `CausalHiFTGenerator`: FP64 `CausalConvRNNF0Predictor` + `SourceModuleHnNSF` (`SineGen2`) +
//! `CausalConv1dUpsample` (`[8, 5, 3]`) + `Snake` MRF `ResBlock`s + `iSTFT(n_fft=16, hop=4)`
//! producing 24 kHz mono PCM waveforms (`clade:DES-526` §3.1).
#![forbid(unsafe_code)]

use std::f64::consts::PI;

use crate::{
    audio::reflect_index,
    config::{CosyVoice3Config, HiFiGanConfig},
    error::{CosyVoice3Error, Result},
    weights::WeightStore,
};

#[derive(Debug, Clone)]
struct Conv1dParams {
    weight: Vec<f32>, // [c_out, c_in, k]
    bias: Vec<f32>,   // [c_out]
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
}

#[derive(Debug, Clone)]
struct ResBlockWeights {
    convs1: Vec<(Conv1dParams, usize)>, // (params, dilation)
    convs2: Vec<Conv1dParams>,
    alphas1: Vec<Vec<f32>>, // Snake alpha [channels]
    alphas2: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
struct F0PredictorWeights {
    /// 5 causal conv layers (`condnet.0, 2, 4, 6, 8`): first is right-pad k=4, rest left-pad k=3.
    layers: Vec<Conv1dParams>,
    classifier_w: Vec<f32>, // [1, cond_channels]
    classifier_b: f32,
}

/// Number of committed mel frames retained as sliding receptive-field context across streaming
/// HiFT chunks (`32` frames = `0.64 s` = `15,360` samples, exceeding HiFT's full causal
/// receptive field so every layer runs seamlessly without boundary artifacts).
pub const HIFT_STREAM_CONTEXT_FRAMES: usize = 32;

/// Persistent streaming phase & overlap state across causal HiFT chunks (`clade:DES-526` §6.2).
#[derive(Debug, Clone)]
pub struct HiFtStreamState {
    /// Accumulated per-harmonic phase (in cycles `[0, 1)`) at the start of `context_mel[0]` (or
    /// the next uncommitted frame when `context_mel` is empty).
    pub phase_cycles: Vec<f64>,
    /// Trailing 4 ms (`96` samples) PCM waveform from the previous nonfinal chunk, cross-faded
    /// against the re-synthesized same time interval at the start of the next chunk.
    pub overlap_tail: Vec<f32>,
    /// Trailing uncommitted lookahead mel frames from the previous nonfinal chunk (`lookahead`
    /// frames × `in_channels`).
    pub overlap_mel: Vec<f32>,
    /// Sliding window of the trailing committed mel frames (up to [`HIFT_STREAM_CONTEXT_FRAMES`])
    /// prepended to the next chunk so F0, NSF STFT, `source_downs`, `ups`, `resblocks`, and
    /// `conv_post` share genuine continuous receptive-field history with zero chunk-boundary
    /// reflection or zero-pad artifacts.
    pub context_mel: Vec<f32>,
    /// Persistent PRNG state aligned with `phase_cycles` for seamless NSF excitation continuity.
    pub prng_state: u64,
    /// Optional auxiliary conv cache map retained for API compatibility.
    pub conv_caches: std::collections::HashMap<String, Vec<f32>>,
}

impl HiFtStreamState {
    pub(crate) const INITIAL_PRNG_SEED: u64 = 0x5EED_CAFE_BABE_1234;

    /// Creates a fresh zero-initialized streaming state for `n_harmonics` (`nb_harmonics + 1`).
    #[must_use]
    pub fn new(n_harmonics: usize) -> Self {
        Self {
            phase_cycles: vec![0.0_f64; n_harmonics],
            overlap_tail: Vec::new(),
            overlap_mel: Vec::new(),
            context_mel: Vec::new(),
            prng_state: Self::INITIAL_PRNG_SEED,
            conv_caches: std::collections::HashMap::new(),
        }
    }

    /// Resets all phase, PRNG, sliding context, and tail overlap state cleanly between
    /// utterances.
    pub fn reset(&mut self) {
        self.phase_cycles.fill(0.0);
        self.overlap_tail.clear();
        self.overlap_mel.clear();
        self.context_mel.clear();
        self.prng_state = Self::INITIAL_PRNG_SEED;
        self.conv_caches.clear();
    }
}

/// Complete `CausalHiFTGenerator` neural vocoder (`50 Hz 80-bin mel -> 24 kHz PCM`).
#[derive(Debug, Clone)]
pub struct CausalHiFTGenerator {
    cfg: HiFiGanConfig,
    f0_predictor: F0PredictorWeights,
    source_linear_w: Vec<f32>, // [1, nb_harmonics + 1]
    source_linear_b: f32,
    conv_pre: Conv1dParams,
    ups: Vec<(Conv1dParams, usize)>, // (params, stride)
    source_downs: Vec<(Conv1dParams, usize)>,
    source_resblocks: Vec<ResBlockWeights>,
    resblocks: Vec<ResBlockWeights>,
    conv_post: Conv1dParams,
    hann_window: Vec<f64>,
    rand_ini: Vec<f64>,
}

impl CausalHiFTGenerator {
    /// Loads `CausalHiFTGenerator` weights from a [`WeightStore`] (accepting both `hifigan.*`
    /// MLX prefix and bare `conv_pre.*` official `hift.pt` keys).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] on missing keys or shape mismatch.
    pub fn from_weights(store: &WeightStore, root_cfg: &CosyVoice3Config) -> Result<Self> {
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
        for i in 0..5usize {
            let cin = if i == 0 { cfg.in_channels } else { cond_ch };
            let k = if i == 0 { 4 } else { 3 };
            let key_pt = format!("{pfx}f0_predictor.condnet.{}", i * 2);
            let key_mlx = format!("{pfx}f0_predictor.condnet_{}", i * 2);
            f0_layers.push(load_conv_any(store, &[&key_pt, &key_mlx], cond_ch, cin, k)?);
        }
        let cls_w = get_2d(
            store,
            &format!("{pfx}f0_predictor.classifier.weight"),
            1,
            cond_ch,
        )?;
        let cls_b = get_1d(store, &format!("{pfx}f0_predictor.classifier.bias"), 1)?[0];

        let n_harm = cfg.nb_harmonics + 1;
        let source_linear_w = get_2d(store, &format!("{pfx}m_source.l_linear.weight"), 1, n_harm)?;
        let source_linear_b = get_1d(store, &format!("{pfx}m_source.l_linear.bias"), 1)?[0];

        let conv_pre = load_conv_any(
            store,
            &[&format!("{pfx}conv_pre")],
            cfg.base_channels,
            cfg.in_channels,
            cfg.conv_pre_look_right + 1,
        )?;

        let mut ups = Vec::with_capacity(cfg.upsample_rates.len());
        for (i, (&u, &k)) in cfg
            .upsample_rates
            .iter()
            .zip(&cfg.upsample_kernel_sizes)
            .enumerate()
        {
            let cin = cfg.base_channels >> i;
            let cout = cfg.base_channels >> (i + 1);
            let c = load_conv_any(store, &[&format!("{pfx}ups.{i}")], cout, cin, k)?;
            ups.push((c, u));
        }

        // Source downsampling rates mirror upstream `downsample_cum_rates[::-1]`
        let mut down_rates = vec![1usize];
        for &u in cfg
            .upsample_rates
            .iter()
            .rev()
            .take(cfg.upsample_rates.len().saturating_sub(1))
        {
            let prev = *down_rates.last().unwrap_or(&1);
            down_rates.push(prev * u);
        }
        down_rates.reverse();

        let stft_ch = cfg.istft_n_fft + 2;
        let mut source_downs = Vec::with_capacity(down_rates.len());
        let mut source_resblocks = Vec::with_capacity(down_rates.len());
        for (i, ((&u, &sk), sd)) in down_rates
            .iter()
            .zip(&cfg.source_resblock_kernel_sizes)
            .zip(&cfg.source_resblock_dilation_sizes)
            .enumerate()
        {
            let cout = cfg.base_channels >> (i + 1);
            let k = if u == 1 { 1 } else { u * 2 };
            let c = load_conv_any(
                store,
                &[&format!("{pfx}source_downs.{i}")],
                cout,
                stft_ch,
                k,
            )?;
            source_downs.push((c, u));
            source_resblocks.push(load_resblock(
                store,
                &format!("{pfx}source_resblocks.{i}"),
                cout,
                sk,
                sd,
            )?);
        }

        let mut resblocks = Vec::new();
        for i in 0..cfg.upsample_rates.len() {
            let ch = cfg.base_channels >> (i + 1);
            for (j, (&rk, rd)) in cfg
                .resblock_kernel_sizes
                .iter()
                .zip(&cfg.resblock_dilation_sizes)
                .enumerate()
            {
                let idx = i * cfg.resblock_kernel_sizes.len() + j;
                resblocks.push(load_resblock(
                    store,
                    &format!("{pfx}resblocks.{idx}"),
                    ch,
                    rk,
                    rd,
                )?);
            }
        }

        let last_ch = cfg.base_channels >> cfg.upsample_rates.len();
        let conv_post = load_conv_any(store, &[&format!("{pfx}conv_post")], stft_ch, last_ch, 7)?;

        #[allow(clippy::cast_precision_loss)]
        let hann_window: Vec<f64> = (0..cfg.istft_n_fft)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64) / (cfg.istft_n_fft as f64)).cos())
            .collect();
        let mut rand_ini = vec![0.0_f64; n_harm];
        // Deterministic initial harmonic phases (fundamental = 0.0 per SineGen2)
        for (h, slot) in rand_ini.iter_mut().enumerate().skip(1) {
            #[allow(clippy::cast_precision_loss)]
            {
                *slot = ((h * 37 % 100) as f64) / 100.0;
            }
        }

        Ok(Self {
            cfg: cfg.clone(),
            f0_predictor: F0PredictorWeights {
                layers: f0_layers,
                classifier_w: cls_w,
                classifier_b: cls_b,
            },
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

    /// Synthesizes 24 kHz mono PCM from 50 Hz 80-bin mel frames `[n_frames, 80]`.
    ///
    /// When `stream_state` is provided, phase accumulation and boundary overlap-add cross-fade
    /// (`96` samples = 4 ms) are applied seamlessly across chunks.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] if `mel` is empty or misaligned.
    pub fn synthesize(
        &self,
        mel_t80: &[f32],
        n_frames: usize,
        finalize: bool,
        mut stream_state: Option<&mut HiFtStreamState>,
    ) -> Result<Vec<f32>> {
        let in_ch = self.cfg.in_channels;
        let ctx_frames = stream_state
            .as_ref()
            .filter(|st| st.context_mel.len().is_multiple_of(in_ch))
            .map_or(0, |st| st.context_mel.len() / in_ch);
        let prev_pending_frames = stream_state
            .as_ref()
            .filter(|st| st.overlap_mel.len().is_multiple_of(in_ch))
            .map_or(0, |st| st.overlap_mel.len() / in_ch);
        if mel_t80.len() != n_frames.saturating_mul(in_ch)
            || (n_frames == 0 && (!finalize || prev_pending_frames == 0))
        {
            return Err(CosyVoice3Error::validation(
                "mel",
                format!("expected [{n_frames}, {in_ch}], got len={}", mel_t80.len()),
            ));
        }

        let ups_prod: usize = self.cfg.upsample_rates.iter().product();
        let upsample_scale = ups_prod * self.cfg.istft_hop_len;
        let lookahead = self.conv_pre.kernel_size.saturating_sub(1).max(2);
        let new_total_frames = prev_pending_frames + n_frames;

        if !finalize
            && new_total_frames <= lookahead
            && let Some(st) = stream_state
        {
            st.overlap_mel.extend_from_slice(mel_t80);
            return Ok(Vec::new());
        }

        let total_frames = ctx_frames + new_total_frames;
        let mut full_mel_tc = Vec::with_capacity(total_frames * in_ch);
        if ctx_frames > 0
            && let Some(st) = stream_state.as_ref()
        {
            full_mel_tc.extend_from_slice(&st.context_mel[..ctx_frames * in_ch]);
        }
        if prev_pending_frames > 0
            && let Some(st) = stream_state.as_ref()
        {
            full_mel_tc.extend_from_slice(&st.overlap_mel[..prev_pending_frames * in_ch]);
        }
        full_mel_tc.extend_from_slice(mel_t80);

        let commit_new_frames = if stream_state.is_some() && !finalize {
            new_total_frames.saturating_sub(lookahead)
        } else {
            new_total_frames
        };
        let committed_end_frame = ctx_frames + commit_new_frames;
        let next_ctx_start_frame = committed_end_frame.saturating_sub(HIFT_STREAM_CONTEXT_FRAMES);

        // Transpose [total_frames, in_ch] -> channel-major [in_ch, total_frames]
        let mut mel_ct = vec![0.0_f32; in_ch * total_frames];
        for t in 0..total_frames {
            for c in 0..in_ch {
                mel_ct[c * total_frames + t] = full_mel_tc[t * in_ch + c];
            }
        }

        // 1. FP64 F0 prediction (upstream explicitly notes FP64 prevents phase drift!)
        let f0 = self.predict_f0_fp64(&mel_ct, total_frames);

        // 2. SourceModuleHnNSF (SineGen2) -> 24 kHz excitation waveform
        let source = self.generate_nsf_source(
            &f0,
            upsample_scale,
            next_ctx_start_frame,
            stream_state.as_deref_mut(),
        );

        // 3. STFT(source, n_fft=16, hop=4) -> [18, T_stft]
        let (s_stft, s_frames) = self.stft_1d(&source);

        // 4. Causal conv_pre (right-pad lookahead)
        let mut x = causal_conv1d_ct(&mel_ct, total_frames, &self.conv_pre, 1, true);
        let mut cur_t = total_frames;
        let mut cur_ch = self.cfg.base_channels;

        // 5. Upsample stages + source fusion + MRF Snake ResBlocks
        let num_kernels = self.cfg.resblock_kernel_sizes.len();
        for (i, (up_conv, stride)) in self.ups.iter().enumerate() {
            for v in &mut x {
                if *v < 0.0 {
                    *v *= self.cfg.lrelu_slope;
                }
            }
            // Nearest-neighbor upsample + left-causal conv1d
            let up_x = nearest_upsample_ct(&x, cur_ch, cur_t, *stride);
            cur_t *= *stride;
            cur_ch = up_conv.c_out;
            x = causal_conv1d_ct(&up_x, cur_t, up_conv, 1, false);

            if i + 1 == self.ups.len() {
                x = reflect_pad_left_1_ct(&x, cur_ch, cur_t);
                cur_t += 1;
            }

            // Source downsample + source ResBlock fusion
            let (s_down_conv, s_stride) = &self.source_downs[i];
            let si_down = causal_conv1d_downsample_ct(&s_stft, s_frames, s_down_conv, *s_stride);
            let si_t = si_down.len() / cur_ch;
            let si = forward_resblock(&si_down, cur_ch, si_t, &self.source_resblocks[i]);
            let mix_t = cur_t.min(si_t);
            for c in 0..cur_ch {
                for t in 0..mix_t {
                    x[c * cur_t + t] += si[c * si_t + t];
                }
            }

            // Average over MRF kernels
            let mut acc = vec![0.0_f32; cur_ch * cur_t];
            for j in 0..num_kernels {
                let rb = forward_resblock(&x, cur_ch, cur_t, &self.resblocks[i * num_kernels + j]);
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

        // 6. Final LeakyReLU(0.01) -> conv_post -> mag/phase -> iSTFT -> clamp
        for v in &mut x {
            if *v < 0.0 {
                *v *= 0.01;
            }
        }
        let spec = causal_conv1d_ct(&x, cur_t, &self.conv_post, 1, false);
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

        // Genuine same-time-interval 4 ms Hann cross-fade over the committed/withheld boundary
        // while slicing off the sliding warm-up context prefix.
        if let Some(st) = stream_state {
            const FADE_SAMPLES: usize = 96; // 4 ms @ 24 kHz
            let start_sample = (ctx_frames * upsample_scale).min(wav.len());
            let commit_end_sample = if finalize {
                wav.len()
            } else {
                (committed_end_frame * upsample_scale).min(wav.len())
            };
            let mut emitted = wav[start_sample..commit_end_sample].to_vec();
            if !st.overlap_tail.is_empty() {
                let prev_tail = std::mem::take(&mut st.overlap_tail);
                let fade = FADE_SAMPLES.min(prev_tail.len()).min(emitted.len());
                for (i, &prev) in prev_tail.iter().enumerate().take(fade) {
                    #[allow(clippy::cast_precision_loss)]
                    let alpha = 0.5_f32
                        * (1.0_f32 - (std::f32::consts::PI * (i as f32) / (fade as f32)).cos());
                    emitted[i] = prev * (1.0 - alpha) + emitted[i] * alpha;
                }
            }
            if finalize {
                st.overlap_tail.clear();
                st.overlap_mel.clear();
                st.context_mel.clear();
            } else {
                st.context_mel =
                    full_mel_tc[next_ctx_start_frame * in_ch..committed_end_frame * in_ch].to_vec();
                st.overlap_mel = full_mel_tc[committed_end_frame * in_ch..].to_vec();
                let tail_end = (commit_end_sample + FADE_SAMPLES).min(wav.len());
                st.overlap_tail = wav[commit_end_sample..tail_end].to_vec();
            }
            return Ok(emitted);
        }

        Ok(wav)
    }

    fn predict_f0_fp64(&self, mel_ct: &[f32], n_frames: usize) -> Vec<f64> {
        let mut cur: Vec<f64> = mel_ct.iter().map(|&v| f64::from(v)).collect();
        for (idx, layer) in self.f0_predictor.layers.iter().enumerate() {
            let right_pad = idx == 0;
            cur = causal_conv1d_ct_f64(&cur, n_frames, layer, right_pad);
            // ELU(x) = x if x > 0 else exp(x) - 1
            for v in &mut cur {
                if *v < 0.0 {
                    *v = v.exp() - 1.0;
                }
            }
        }
        let ch = self.cfg.base_channels;
        let mut f0 = vec![0.0_f64; n_frames];
        for t in 0..n_frames {
            let mut acc = f64::from(self.f0_predictor.classifier_b);
            for c in 0..ch {
                acc += cur[c * n_frames + t] * f64::from(self.f0_predictor.classifier_w[c]);
            }
            f0[t] = acc.abs();
        }
        f0
    }

    #[allow(clippy::cast_possible_truncation)]
    fn generate_nsf_source(
        &self,
        f0_frames: &[f64],
        upsample_scale: usize,
        commit_frames: usize,
        stream_state: Option<&mut HiFtStreamState>,
    ) -> Vec<f32> {
        generate_causal_sinegen2_source(
            f0_frames,
            upsample_scale,
            commit_frames,
            &self.cfg,
            &self.rand_ini,
            &self.source_linear_w,
            self.source_linear_b,
            stream_state,
        )
    }

    /// Short-window centered STFT (`n_fft=16, hop=4`) returning `[n_fft + 2, n_frames]`.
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
                    let sample = if x.is_empty() {
                        0.0
                    } else if pos < pad {
                        let off = pad - pos;
                        f64::from(x[reflect_index(off, x.len())])
                    } else if pos - pad >= x.len() {
                        let off = (pos - pad) - (x.len() - 1);
                        f64::from(x[x.len() - 1 - reflect_index(off, x.len())])
                    } else {
                        f64::from(x[pos - pad])
                    };
                    let w = sample * win;
                    let (s, c) = (omega * (n as f64)).sin_cos();
                    re += w * c;
                    im += w * s;
                }
                out[k * n_frames + fr] = re as f32;
                out[(n_bins + k) * n_frames + fr] = im as f32;
            }
        }
        (out, n_frames)
    }

    /// Inverse STFT (`n_fft=16, hop=4`) matching `torch.istft(..., center=True)`.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn istft_1d(&self, real: &[f64], imag: &[f64], n_frames: usize) -> Vec<f32> {
        let n_fft = self.cfg.istft_n_fft;
        let hop = self.cfg.istft_hop_len;
        let n_bins = n_fft / 2 + 1;
        let out_padded = (n_frames.saturating_sub(1)) * hop + n_fft;
        let mut num = vec![0.0_f64; out_padded];
        let mut den = vec![0.0_f64; out_padded];
        let inv_n = 1.0 / (n_fft as f64);

        for fr in 0..n_frames {
            let start = fr * hop;
            for n in 0..n_fft {
                let mut val = real[fr]; // k = 0 DC bin
                let nyq = n_bins - 1;
                let nyq_sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                val += real[nyq * n_frames + fr] * nyq_sign;
                for k in 1..nyq {
                    let angle = 2.0 * PI * (k as f64) * (n as f64) * inv_n;
                    let (s, c) = angle.sin_cos();
                    val += 2.0 * (real[k * n_frames + fr] * c - imag[k * n_frames + fr] * s);
                }
                let w = self.hann_window[n];
                num[start + n] += (val * inv_n) * w;
                den[start + n] += w * w;
            }
        }

        let pad = n_fft / 2;
        let valid_end = out_padded.saturating_sub(pad);
        let mut wav = Vec::with_capacity(valid_end.saturating_sub(pad));
        for i in pad..valid_end {
            let v = if den[i] > 1e-8 { num[i] / den[i] } else { 0.0 };
            wav.push(v as f32);
        }
        wav
    }
}

/// Generates the exact upstream `FunAudioLLM/CosyVoice` `CausalHiFTGenerator` `SineGen2(...,
/// causal=True)` + `SourceModuleHnNSF` excitation waveform (`mode="nearest"` 50 Hz phase
/// upsampling), shared identically by CPU [`CausalHiFTGenerator`] and GPU
/// [`crate::gpu_hift::GpuCausalHiFT`].
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_arguments
)]
pub(crate) fn generate_causal_sinegen2_source(
    f0_frames: &[f64],
    upsample_scale: usize,
    commit_frames: usize,
    cfg: &HiFiGanConfig,
    rand_ini: &[f64],
    source_linear_w: &[f32],
    source_linear_b: f32,
    stream_state: Option<&mut HiFtStreamState>,
) -> Vec<f32> {
    let n_frames = f0_frames.len();
    let n_harm = cfg.nb_harmonics + 1;
    let total = n_frames * upsample_scale;
    let sr = f64::from(cfg.sampling_rate);
    let alpha = f64::from(cfg.nsf_alpha);
    let sigma = f64::from(cfg.nsf_sigma);
    let thresh = f64::from(cfg.nsf_voiced_threshold);

    let mut phase = match &stream_state {
        Some(st) if st.phase_cycles.len() == n_harm => st.phase_cycles.clone(),
        _ => rand_ini.to_vec(),
    };
    let mut prng = stream_state
        .as_ref()
        .map_or(HiFtStreamState::INITIAL_PRNG_SEED, |st| st.prng_state);

    let mut saved_phase = phase.clone();
    let mut saved_prng = prng;
    let mut source = vec![0.0_f32; total];
    let mut frame_sine = vec![0.0_f64; n_harm];

    for (fr, &f0) in f0_frames.iter().enumerate() {
        if fr == commit_frames {
            saved_phase.clone_from(&phase);
            saved_prng = prng;
        }
        let uv = if f0 > thresh { 1.0_f64 } else { 0.0_f64 };
        let noise_amp = uv * sigma + (1.0 - uv) * (alpha / 3.0);
        for h in 0..n_harm {
            let rad = (f0 * ((h + 1) as f64) / sr).rem_euclid(1.0);
            phase[h] = (phase[h] + rad).rem_euclid(1.0);
            let ph = phase[h] * (upsample_scale as f64) * 2.0 * PI;
            frame_sine[h] = ph.sin() * alpha * uv;
        }
        let base = fr * upsample_scale;
        for sub in 0..upsample_scale {
            let mut lin = f64::from(source_linear_b);
            for h in 0..n_harm {
                let v = frame_sine[h] + noise_amp * next_gauss_f64(&mut prng);
                lin += v * f64::from(source_linear_w[h]);
            }
            source[base + sub] = lin.tanh() as f32;
        }
    }
    if commit_frames >= n_frames {
        saved_phase = phase;
        saved_prng = prng;
    }
    if let Some(st) = stream_state {
        st.phase_cycles = saved_phase;
        st.prng_state = saved_prng;
    }
    source
}

#[allow(clippy::cast_precision_loss)]
fn next_gauss_f64(prng: &mut u64) -> f64 {
    let mut next_u = || -> f64 {
        *prng ^= *prng >> 12;
        *prng ^= *prng << 25;
        *prng ^= *prng >> 27;
        let bits = prng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        ((bits as f64) + 1.0) / (f64::from(1u32 << 24) + 2.0)
    };
    let u1 = next_u().max(1e-12);
    let u2 = next_u();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

fn forward_resblock(x: &[f32], ch: usize, t: usize, rb: &ResBlockWeights) -> Vec<f32> {
    let mut cur = x.to_vec();
    for idx in 0..rb.convs1.len() {
        let mut xt = apply_snake_ct(&cur, &rb.alphas1[idx], ch, t);
        xt = causal_conv1d_ct(&xt, t, &rb.convs1[idx].0, rb.convs1[idx].1, false);
        xt = apply_snake_ct(&xt, &rb.alphas2[idx], ch, t);
        xt = causal_conv1d_ct(&xt, t, &rb.convs2[idx], 1, false);
        for (c_slot, &xv) in cur.iter_mut().zip(&xt) {
            *c_slot += xv;
        }
    }
    cur
}

fn apply_snake_ct(x: &[f32], alpha: &[f32], ch: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; ch * t];
    for c in 0..ch {
        let a = alpha[c];
        let inv_a = 1.0_f32 / (a + 1e-9);
        let row = &x[c * t..(c + 1) * t];
        let dst = &mut out[c * t..(c + 1) * t];
        for (d, &v) in dst.iter_mut().zip(row) {
            let s = (a * v).sin();
            *d = v + inv_a * s * s;
        }
    }
    out
}

fn nearest_upsample_ct(x: &[f32], ch: usize, t: usize, stride: usize) -> Vec<f32> {
    let t_out = t * stride;
    let mut out = vec![0.0_f32; ch * t_out];
    for c in 0..ch {
        for ti in 0..t {
            let v = x[c * t + ti];
            for s in 0..stride {
                out[c * t_out + ti * stride + s] = v;
            }
        }
    }
    out
}

fn reflect_pad_left_1_ct(x: &[f32], ch: usize, t: usize) -> Vec<f32> {
    let t_out = t + 1;
    let mut out = vec![0.0_f32; ch * t_out];
    for c in 0..ch {
        let src = &x[c * t..(c + 1) * t];
        let dst = &mut out[c * t_out..(c + 1) * t_out];
        dst[0] = if t > 1 { src[1] } else { src[0] };
        dst[1..].copy_from_slice(src);
    }
    out
}

fn causal_conv1d_ct(
    x: &[f32],
    t: usize,
    conv: &Conv1dParams,
    dilation: usize,
    right_pad: bool,
) -> Vec<f32> {
    let pad = (conv.kernel_size - 1) * dilation;
    let mut out = vec![0.0_f32; conv.c_out * t];
    for oc in 0..conv.c_out {
        let b = conv.bias[oc];
        for ti in 0..t {
            let mut acc = b;
            let w_oc = oc * conv.c_in * conv.kernel_size;
            for ic in 0..conv.c_in {
                let x_row = ic * t;
                let w_row = w_oc + ic * conv.kernel_size;
                for k in 0..conv.kernel_size {
                    let pos = if right_pad {
                        ti + k * dilation
                    } else {
                        (ti + k * dilation).wrapping_sub(pad)
                    };
                    if pos < t {
                        acc = x[x_row + pos].mul_add(conv.weight[w_row + k], acc);
                    }
                }
            }
            out[oc * t + ti] = acc;
        }
    }
    out
}

fn causal_conv1d_ct_f64(x: &[f64], t: usize, conv: &Conv1dParams, right_pad: bool) -> Vec<f64> {
    let pad = conv.kernel_size - 1;
    let mut out = vec![0.0_f64; conv.c_out * t];
    for oc in 0..conv.c_out {
        let b = f64::from(conv.bias[oc]);
        for ti in 0..t {
            let mut acc = b;
            let w_oc = oc * conv.c_in * conv.kernel_size;
            for ic in 0..conv.c_in {
                let x_row = ic * t;
                let w_row = w_oc + ic * conv.kernel_size;
                for k in 0..conv.kernel_size {
                    let pos = if right_pad {
                        ti + k
                    } else {
                        (ti + k).wrapping_sub(pad)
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
    conv: &Conv1dParams,
    stride: usize,
) -> Vec<f32> {
    if stride == 1 {
        return causal_conv1d_ct(x, t_in, conv, 1, false);
    }
    // Upstream `CausalConv1dDownSample` (`cosyvoice/transformer/convolution.py`) uses
    // `causal_padding = stride - 1`.
    let left_pad = stride.saturating_sub(1);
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

fn load_conv_any(
    store: &WeightStore,
    prefixes: &[&str],
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<Conv1dParams> {
    for &p in prefixes {
        for suffix in ["", ".conv"] {
            let wk = format!("{p}{suffix}.weight");
            let bk = format!("{p}{suffix}.bias");
            if store.contains(&wk) {
                let weight = store.get_conv1d_oik(&wk, c_out, c_in, k)?;
                let bias = if store.contains(&bk) {
                    get_1d(store, &bk, c_out)?
                } else {
                    vec![0.0; c_out]
                };
                return Ok(Conv1dParams {
                    weight,
                    bias,
                    c_in,
                    c_out,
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

fn load_resblock(
    store: &WeightStore,
    prefix: &str,
    ch: usize,
    k: usize,
    dilations: &[usize],
) -> Result<ResBlockWeights> {
    let mut convs1 = Vec::with_capacity(dilations.len());
    let mut convs2 = Vec::with_capacity(dilations.len());
    let mut alphas1 = Vec::with_capacity(dilations.len());
    let mut alphas2 = Vec::with_capacity(dilations.len());
    for (i, &d) in dilations.iter().enumerate() {
        convs1.push((
            load_conv_any(store, &[&format!("{prefix}.convs1.{i}")], ch, ch, k)?,
            d,
        ));
        convs2.push(load_conv_any(
            store,
            &[&format!("{prefix}.convs2.{i}")],
            ch,
            ch,
            k,
        )?);
        alphas1.push(load_alpha(
            store,
            &format!("{prefix}.activations1.{i}.alpha"),
            ch,
        )?);
        alphas2.push(load_alpha(
            store,
            &format!("{prefix}.activations2.{i}.alpha"),
            ch,
        )?);
    }
    Ok(ResBlockWeights {
        convs1,
        convs2,
        alphas1,
        alphas2,
    })
}

fn load_alpha(store: &WeightStore, key: &str, ch: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.data.len() != ch {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected {ch} Snake alpha entries, got {:?}", t.shape),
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
