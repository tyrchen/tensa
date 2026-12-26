//! GPU-resident `CausalHiFTGenerator` 24 kHz NSF + MRF + iSTFT vocoder on `CosyGpuRuntime<B>`
//! (`clade:DES-526`, `clade:REV-64` Phase 6).
//!
//! Preserves exact FP64 `CausalConvRNNF0Predictor` pitch accuracy while executing:
//! - `SineGen2` harmonic excitation on GPU (`SharedAudioInferOps::nsf_sine_source_f32`)
//! - `conv_pre`, `ups`, `source_resblocks`, `resblocks`, and `conv_post` on GPU
//!   (`SharedAudioInferOps::causal_conv1d_step_f32`) with per-layer causal `Conv1d` history caches
//!   persisted in [`HiFtStreamState::conv_caches`] for seamless streaming chunk boundaries.
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    f64::consts::PI,
    fmt,
    sync::{Arc, Mutex},
};

use tensa_core::{
    ARENA_ALIGN, Backend, CommandList as _, DeviceBuffer as _, Placement, ScratchArena,
};
use tensa_ops::{
    AudioInferAddCtParams, AudioInferCacheExtractParams, AudioInferElemActParams,
    AudioInferNsfSineParams, AudioInferSnakeParams, AudioInferStridedConv1dParams,
    AudioInferUpsampleParams,
};

use crate::{
    config::{CosyVoice3Config, HiFiGanConfig},
    error::{CosyVoice3Error, Result},
    gpu::{CosyGpuRuntime, GpuConv1d},
    gpu_hift_weights::{
        GpuResBlock, GpuStridedConv1d, get_1d, get_2d, load_gpu_conv1d, load_gpu_conv1d_any,
        load_gpu_resblock, load_gpu_strided_conv1d,
    },
    hift::HiFtStreamState,
    weights::WeightStore,
};

/// GPU-resident `CausalHiFTGenerator` vocoder.
pub struct GpuCausalHiFT<B: Backend> {
    gpu: Arc<CosyGpuRuntime<B>>,
    cfg: HiFiGanConfig,
    f0_layers: Vec<GpuConv1d<B>>,
    f0_classifier_w: Vec<f32>,
    f0_classifier_b: f32,
    source_linear_w: Vec<f32>,
    source_linear_b: f32,
    conv_pre: GpuConv1d<B>,
    ups: Vec<GpuConv1d<B>>,
    source_downs: Vec<GpuStridedConv1d<B>>,
    source_resblocks: Vec<GpuResBlock<B>>,
    resblocks: Vec<GpuResBlock<B>>,
    conv_post: GpuConv1d<B>,
    hann_window: Vec<f64>,
    hann_sq: Vec<f64>,
    stft_cos: Vec<f64>,  // [n_bins * n_fft] (weighted by hann_window)
    stft_sin: Vec<f64>,  // [n_bins * n_fft] (weighted by hann_window)
    istft_cos: Vec<f64>, // [n_bins * n_fft] (weighted by mult / n_fft)
    istft_sin: Vec<f64>, // [n_bins * n_fft] (weighted by mult / n_fft)
    rand_ini: Vec<f64>,
    scratch: Mutex<Option<ScratchArena<B>>>,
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
            f0_layers.push(load_gpu_conv1d_any(
                &gpu,
                store,
                &[&pt, &mlx],
                cond_ch,
                cin,
                k,
            )?);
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
            source_downs.push(load_gpu_strided_conv1d(
                &gpu,
                store,
                &format!("{pfx}source_downs.{i}"),
                ch,
                stft_ch,
                k_down,
                down_rate,
            )?);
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

        let n_fft = cfg.istft_n_fft;
        let n_bins = n_fft / 2 + 1;
        #[allow(clippy::cast_precision_loss)]
        let hann_window: Vec<f64> = (0..n_fft)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * (n as f64) / (n_fft as f64)).cos()))
            .collect();
        let hann_sq: Vec<f64> = hann_window.iter().map(|&w| w * w).collect();
        let mut stft_cos = vec![0.0_f64; n_bins * n_fft];
        let mut stft_sin = vec![0.0_f64; n_bins * n_fft];
        let mut istft_cos = vec![0.0_f64; n_bins * n_fft];
        let mut istft_sin = vec![0.0_f64; n_bins * n_fft];
        #[allow(clippy::cast_precision_loss)]
        for k in 0..n_bins {
            let mult = if k == 0 || k + 1 == n_bins { 1.0 } else { 2.0 } / (n_fft as f64);
            for n in 0..n_fft {
                let angle = 2.0 * PI * (k as f64) * (n as f64) / (n_fft as f64);
                let (s, c) = angle.sin_cos();
                let w = hann_window[n];
                stft_cos[k * n_fft + n] = w * c;
                stft_sin[k * n_fft + n] = -w * s;
                istft_cos[k * n_fft + n] = mult * c;
                istft_sin[k * n_fft + n] = mult * s;
            }
        }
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
            hann_sq,
            stft_cos,
            stft_sin,
            istft_cos,
            istft_sin,
            rand_ini,
            scratch: Mutex::new(None),
        })
    }

    /// Appends all GPU weight buffers owned by this vocoder into `out` for `ResidencySet` wiring.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        for f0 in &self.f0_layers {
            f0.collect_buffers(out);
        }
        self.conv_pre.collect_buffers(out);
        for up in &self.ups {
            up.collect_buffers(out);
        }
        for sd in &self.source_downs {
            out.push(&sd.weight_f32);
            out.push(&sd.bias_f32);
        }
        for rb in self.source_resblocks.iter().chain(self.resblocks.iter()) {
            for (c1, _) in &rb.convs1 {
                c1.collect_buffers(out);
            }
            for c2 in &rb.convs2 {
                c2.collect_buffers(out);
            }
            for a in rb.alphas1.iter().chain(rb.alphas2.iter()) {
                out.push(a);
            }
        }
        self.conv_post.collect_buffers(out);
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

        // 1. GPU F0 predictor (5 causal convs + ELU in 1 batch) + exact FP64 classifier & phase
        let b_mel = self.gpu.upload_f32(&mel_ct)?;
        let f0_frames = self.predict_f0_gpu(&b_mel, total_frames)?;

        // 2. GPU NSF harmonic excitation (`audio_infer_nsf_sine_source_f32`)
        let source_wav = self.generate_nsf_source_gpu(
            &f0_frames,
            upsample_scale,
            commit_frames,
            stream_state.as_deref_mut(),
        )?;

        // 3. Fast LUT centered STFT(n_fft=16, hop=4) -> upload once; `source_downs` runs on GPU!
        let (s_stft, n_stft) = self.stft_1d(&source_wav);
        let b_stft = self.gpu.upload_f32(&s_stft)?;

        let mut max_stage_elems = self.cfg.base_channels * total_frames;
        let mut max_up_elems = max_stage_elems;
        let mut stage_s_t = Vec::with_capacity(self.source_downs.len());
        {
            let mut sim_t = total_frames;
            for (i, &rate) in self.cfg.upsample_rates.iter().enumerate() {
                let cur_ch = self.cfg.base_channels >> i;
                let next_ch = cur_ch / 2;
                let up_t = sim_t * rate;
                max_up_elems = max_up_elems.max(cur_ch * up_t);
                let sd = &self.source_downs[i];
                let left_pad = if sd.stride == 1 {
                    sd.kernel_size.saturating_sub(1)
                } else {
                    sd.kernel_size.saturating_sub(sd.stride)
                };
                let t_padded = n_stft + left_pad;
                let s_t = if t_padded >= sd.kernel_size {
                    (t_padded - sd.kernel_size) / sd.stride + 1
                } else {
                    1
                };
                max_stage_elems = max_stage_elems.max(next_ch * up_t).max(next_ch * s_t);
                stage_s_t.push((s_t, left_pad));
                sim_t = up_t;
            }
        }
        let final_t = total_frames * upsample_prod;
        let stft_ch = self.cfg.istft_n_fft + 2;

        // Upload any existing streaming conv caches up front and allocate tiny staging buffers for
        // next-chunk cache extraction inside the SAME single CommandBatch.
        let mut prev_cache_bufs: HashMap<String, B::Buffer> = HashMap::new();
        let mut next_cache_staging: Vec<(String, usize, B::Buffer)> = Vec::new();
        if let Some(st) = stream_state.as_ref() {
            for (k, vals) in &st.conv_caches {
                prev_cache_bufs.insert(k.clone(), self.gpu.upload_f32(vals)?);
            }
        }

        let b_spec = self.gpu.alloc_host_f32(stft_ch * final_t)?;

        let need_arena =
            align_up(max_stage_elems * 4) * 6 + align_up(max_up_elems * 4) + ARENA_ALIGN * 8;
        let mut guard = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard
            .as_ref()
            .is_none_or(|a| a.capacity_bytes() < need_arena)
        {
            *guard = Some(ScratchArena::new(
                self.gpu.backend().as_ref(),
                need_arena,
                Placement::Device,
            )?);
        }
        let arena = guard
            .as_mut()
            .ok_or_else(|| CosyVoice3Error::Audio("HiFT ScratchArena unavailable".to_owned()))?;
        arena.reset();
        let x_slot = arena.reserve(max_stage_elems * 4)?;
        let up_slot = arena.reserve(max_up_elems * 4)?;
        let s_down_slot = arena.reserve(max_stage_elems * 4)?;
        let acc_slot = arena.reserve(max_stage_elems * 4)?;
        let rb_x_slot = arena.reserve(max_stage_elems * 4)?;
        let rb_t1_slot = arena.reserve(max_stage_elems * 4)?;
        let rb_t2_slot = arena.reserve(max_stage_elems * 4)?;

        let is_streaming = stream_state.is_some();
        let audio = self.gpu.audio();
        let mut batch = self.gpu.backend().begin_batch()?;

        // 4. GPU `conv_pre` (right-pad lookahead)
        self.conv_pre.encode_f32(
            &self.gpu,
            &mut batch,
            b_mel.view(),
            None,
            arena.view(x_slot)?,
            total_frames,
            1,
            true,
        )?;
        let mut cur_t = total_frames;
        let mut cur_commit_t = commit_frames;
        let num_kernels = self.cfg.resblock_kernel_sizes.len();

        // 5. All upsample stages + source ResBlocks + MRF ResBlocks in ONE GPU CommandBatch
        for (i, &rate) in self.cfg.upsample_rates.iter().enumerate() {
            let cur_ch = self.cfg.base_channels >> i;
            let next_ch = cur_ch / 2;
            let up_t = cur_t * rate;
            let up_commit_t = cur_commit_t * rate;

            audio.elem_act_f32(
                &mut batch,
                arena.view(x_slot)?,
                arena.view(x_slot)?,
                AudioInferElemActParams {
                    count: (cur_ch * cur_t) as u32,
                    mode: 2, // LeakyReLU(0.1)
                    alpha: 0.1,
                    pad: 0,
                },
            )?;
            audio.nearest_upsample_ct_f32(
                &mut batch,
                arena.view(x_slot)?,
                arena.view(up_slot)?,
                AudioInferUpsampleParams {
                    channels: cur_ch as u32,
                    in_len: cur_t as u32,
                    stride: rate as u32,
                    pad: 0,
                },
            )?;

            let up_key = format!("ups.{i}");
            self.encode_stateful_conv1d(
                &mut batch,
                &self.ups[i],
                arena.view(up_slot)?,
                arena.view(x_slot)?,
                up_t,
                up_commit_t,
                1,
                is_streaming.then_some(up_key.as_str()),
                &prev_cache_bufs,
                &mut next_cache_staging,
            )?;
            cur_t = up_t;
            cur_commit_t = up_commit_t;

            // Source branch strided Conv1d downsample + ResBlock + fusion on GPU
            let sd = &self.source_downs[i];
            let (s_t, left_pad) = stage_s_t[i];
            audio.strided_conv1d_f32(
                &mut batch,
                b_stft.view(),
                sd.weight_f32.view(),
                sd.bias_f32.view(),
                arena.view(s_down_slot)?,
                AudioInferStridedConv1dParams {
                    c_in: sd.c_in as u32,
                    c_out: sd.c_out as u32,
                    t_in: n_stft as u32,
                    t_out: s_t as u32,
                    kernel_size: sd.kernel_size as u32,
                    stride: sd.stride as u32,
                    left_pad: left_pad as u32,
                },
            )?;
            let s_commit_t = cur_commit_t.min(s_t);
            self.encode_gpu_resblock(
                &mut batch,
                &self.source_resblocks[i],
                arena.view(s_down_slot)?,
                arena.view(rb_x_slot)?,
                arena.view(rb_t1_slot)?,
                arena.view(rb_t2_slot)?,
                next_ch,
                s_t,
                s_commit_t,
                &format!("srb.{i}"),
                is_streaming,
                &prev_cache_bufs,
                &mut next_cache_staging,
            )?;
            audio.add_ct_f32(
                &mut batch,
                arena.view(x_slot)?,
                arena.view(rb_x_slot)?,
                AudioInferAddCtParams {
                    channels: next_ch as u32,
                    dst_t: cur_t as u32,
                    src_t: s_t as u32,
                    copy_t: cur_t.min(s_t) as u32,
                },
            )?;

            // MRF ResBlocks averaged into `acc_slot`, then swapped into `x_slot`
            let stage_elems = (next_ch * cur_t) as u32;
            audio.elem_act_f32(
                &mut batch,
                arena.view(acc_slot)?,
                arena.view(acc_slot)?,
                AudioInferElemActParams {
                    count: stage_elems,
                    mode: 4, // zero-fill
                    alpha: 0.0,
                    pad: 0,
                },
            )?;
            #[allow(clippy::cast_precision_loss)]
            let inv_k = 1.0_f32 / (num_kernels as f32);
            for j in 0..num_kernels {
                let rb_idx = i * num_kernels + j;
                self.encode_gpu_resblock(
                    &mut batch,
                    &self.resblocks[rb_idx],
                    arena.view(x_slot)?,
                    arena.view(rb_x_slot)?,
                    arena.view(rb_t1_slot)?,
                    arena.view(rb_t2_slot)?,
                    next_ch,
                    cur_t,
                    cur_commit_t,
                    &format!("rb.{rb_idx}"),
                    is_streaming,
                    &prev_cache_bufs,
                    &mut next_cache_staging,
                )?;
                audio.elem_act_f32(
                    &mut batch,
                    arena.view(rb_x_slot)?,
                    arena.view(acc_slot)?,
                    AudioInferElemActParams {
                        count: stage_elems,
                        mode: 3, // acc += inv_k * rb
                        alpha: inv_k,
                        pad: 0,
                    },
                )?;
            }
            // Copy `acc_slot` -> `x_slot` via zero + add
            audio.elem_act_f32(
                &mut batch,
                arena.view(x_slot)?,
                arena.view(x_slot)?,
                AudioInferElemActParams {
                    count: stage_elems,
                    mode: 4,
                    alpha: 0.0,
                    pad: 0,
                },
            )?;
            audio.elem_act_f32(
                &mut batch,
                arena.view(acc_slot)?,
                arena.view(x_slot)?,
                AudioInferElemActParams {
                    count: stage_elems,
                    mode: 3,
                    alpha: 1.0,
                    pad: 0,
                },
            )?;
        }

        // 6. Final LeakyReLU(0.01) -> GPU `conv_post` -> ONE SINGLE commit_and_wait!
        let last_ch = self.cfg.base_channels >> self.cfg.upsample_rates.len();
        audio.elem_act_f32(
            &mut batch,
            arena.view(x_slot)?,
            arena.view(x_slot)?,
            AudioInferElemActParams {
                count: (last_ch * cur_t) as u32,
                mode: 2, // LeakyReLU(0.01)
                alpha: 0.01,
                pad: 0,
            },
        )?;
        self.encode_stateful_conv1d(
            &mut batch,
            &self.conv_post,
            arena.view(x_slot)?,
            b_spec.view(),
            cur_t,
            cur_commit_t,
            1,
            is_streaming.then_some("conv_post"),
            &prev_cache_bufs,
            &mut next_cache_staging,
        )?;

        batch.commit_and_wait()?;

        // Persist extracted streaming conv caches back into `HiFtStreamState`.
        if let Some(st) = stream_state.as_deref_mut() {
            for (key, len, buf) in next_cache_staging {
                st.conv_caches.insert(key, self.gpu.read_f32(&buf, len)?);
            }
        }
        let spec = self.gpu.read_f32(&b_spec, stft_ch * cur_t)?;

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
    fn encode_stateful_conv1d<'a>(
        &'a self,
        batch: &mut B::Batch,
        conv: &'a GpuConv1d<B>,
        x_view: B::View<'a>,
        y_view: B::View<'a>,
        seq_len: usize,
        commit_len: usize,
        dilation: usize,
        cache_key: Option<&str>,
        prev_cache_bufs: &'a HashMap<String, B::Buffer>,
        next_cache_staging: &mut Vec<(String, usize, B::Buffer)>,
    ) -> Result<()> {
        let need_cache = dilation * conv.kernel_size().saturating_sub(1);
        let prev_buf = cache_key.and_then(|k| {
            prev_cache_bufs
                .get(k)
                .filter(|b| b.len_bytes() >= conv.c_in() * need_cache * 4)
        });
        conv.encode_f32(
            &self.gpu,
            batch,
            x_view,
            prev_buf.map(|b| (b.view(), need_cache)),
            y_view,
            seq_len,
            dilation,
            false,
        )?;
        let commit_len = commit_len.min(seq_len);
        if need_cache > 0
            && commit_len > 0
            && let Some(key) = cache_key
        {
            let cache_elems = conv.c_in() * need_cache;
            let dst_buf = self.gpu.alloc_host_f32(cache_elems)?;
            self.gpu.audio().extract_conv_cache_f32(
                batch,
                x_view,
                prev_buf.map_or_else(|| self.gpu.zero_view(), |b| b.view()),
                dst_buf.view(),
                AudioInferCacheExtractParams {
                    c_in: conv.c_in() as u32,
                    seq_len: seq_len as u32,
                    commit_len: commit_len as u32,
                    cache_len: need_cache as u32,
                    has_prev: u32::from(prev_buf.is_some()),
                    pad: 0,
                },
            )?;
            next_cache_staging.push((key.to_owned(), cache_elems, dst_buf));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gpu_resblock<'a>(
        &'a self,
        batch: &mut B::Batch,
        rb: &'a GpuResBlock<B>,
        x_in: B::View<'a>,
        x_cur: B::View<'a>,
        t1: B::View<'a>,
        t2: B::View<'a>,
        ch: usize,
        t: usize,
        commit_t: usize,
        key_prefix: &str,
        is_streaming: bool,
        prev_cache_bufs: &'a HashMap<String, B::Buffer>,
        next_cache_staging: &mut Vec<(String, usize, B::Buffer)>,
    ) -> Result<()> {
        let elems = (ch * t) as u32;
        let audio = self.gpu.audio();
        // Initialize `x_cur = x_in`
        audio.elem_act_f32(
            batch,
            x_cur,
            x_cur,
            AudioInferElemActParams {
                count: elems,
                mode: 4,
                alpha: 0.0,
                pad: 0,
            },
        )?;
        audio.elem_act_f32(
            batch,
            x_in,
            x_cur,
            AudioInferElemActParams {
                count: elems,
                mode: 3,
                alpha: 1.0,
                pad: 0,
            },
        )?;
        for idx in 0..rb.convs1.len() {
            audio.snake_f32(
                batch,
                x_cur,
                rb.alphas1[idx].view(),
                t1,
                AudioInferSnakeParams {
                    channels: ch as u32,
                    seq_len: t as u32,
                },
            )?;
            let (ref c1, dil) = rb.convs1[idx];
            let k1 = format!("{key_prefix}.c1.{idx}");
            self.encode_stateful_conv1d(
                batch,
                c1,
                t1,
                t2,
                t,
                commit_t,
                dil,
                is_streaming.then_some(k1.as_str()),
                prev_cache_bufs,
                next_cache_staging,
            )?;
            audio.snake_f32(
                batch,
                t2,
                rb.alphas2[idx].view(),
                t1,
                AudioInferSnakeParams {
                    channels: ch as u32,
                    seq_len: t as u32,
                },
            )?;
            let k2 = format!("{key_prefix}.c2.{idx}");
            self.encode_stateful_conv1d(
                batch,
                &rb.convs2[idx],
                t1,
                t2,
                t,
                commit_t,
                1,
                is_streaming.then_some(k2.as_str()),
                prev_cache_bufs,
                next_cache_staging,
            )?;
            audio.elem_act_f32(
                batch,
                t2,
                x_cur,
                AudioInferElemActParams {
                    count: elems,
                    mode: 3,
                    alpha: 1.0,
                    pad: 0,
                },
            )?;
        }
        Ok(())
    }

    fn predict_f0_gpu(&self, b_mel: &B::Buffer, n_frames: usize) -> Result<Vec<f64>> {
        let ch = self.cfg.base_channels;
        let elems = ch * n_frames;
        let buf_a = self.gpu.alloc_host_f32(elems)?;
        let buf_b = self.gpu.alloc_host_f32(elems)?;
        let audio = self.gpu.audio();
        let mut batch = self.gpu.backend().begin_batch()?;
        for (idx, layer) in self.f0_layers.iter().enumerate() {
            let right_pad = idx == 0;
            let (src, dst) = if idx == 0 {
                (b_mel.view(), buf_a.view())
            } else if idx % 2 == 1 {
                (buf_a.view(), buf_b.view())
            } else {
                (buf_b.view(), buf_a.view())
            };
            layer.encode_f32(
                &self.gpu, &mut batch, src, None, dst, n_frames, 1, right_pad,
            )?;
            audio.elem_act_f32(
                &mut batch,
                dst,
                dst,
                AudioInferElemActParams {
                    count: elems as u32,
                    mode: 5, // ELU
                    alpha: 1.0,
                    pad: 0,
                },
            )?;
        }
        batch.commit_and_wait()?;
        let final_buf = if self.f0_layers.len() % 2 == 1 {
            &buf_a
        } else {
            &buf_b
        };
        let feat = self.gpu.read_f32(final_buf, elems)?;
        let mut f0 = vec![0.0_f64; n_frames];
        for t in 0..n_frames {
            let mut acc = f64::from(self.f0_classifier_b);
            for c in 0..ch {
                acc += f64::from(feat[c * n_frames + t]) * f64::from(self.f0_classifier_w[c]);
            }
            f0[t] = acc.abs();
        }
        Ok(f0)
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
        let mut frame_buf = vec![0.0_f64; n_fft];

        for fr in 0..n_frames {
            let start = fr * hop;
            for (n, slot) in frame_buf.iter_mut().enumerate().take(n_fft) {
                let pos = start + n;
                *slot = if pos >= pad && pos - pad < x.len() {
                    f64::from(x[pos - pad])
                } else {
                    0.0
                };
            }
            for k in 0..n_bins {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let cos_row = &self.stft_cos[k * n_fft..(k + 1) * n_fft];
                let sin_row = &self.stft_sin[k * n_fft..(k + 1) * n_fft];
                for n in 0..n_fft {
                    let s = frame_buf[n];
                    re += s * cos_row[n];
                    im += s * sin_row[n];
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
                for k in 0..n_bins {
                    let re = real[k * n_frames + fr];
                    let im = imag[k * n_frames + fr];
                    acc += re * self.istft_cos[k * n_fft + n] - im * self.istft_sin[k * n_fft + n];
                }
                buf[start + n] += acc * self.hann_window[n];
                win_sq[start + n] += self.hann_sq[n];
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

const fn align_up(bytes: usize) -> usize {
    let mask = ARENA_ALIGN - 1;
    let clamped = if bytes < 16 { 16 } else { bytes };
    clamped.saturating_add(mask) & !mask
}
