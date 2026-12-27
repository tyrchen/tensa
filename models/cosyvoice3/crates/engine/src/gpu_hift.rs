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
    fmt,
    sync::{Arc, Mutex},
};

use tensa_core::{
    ARENA_ALIGN, Backend, CommandList as _, DeviceBuffer as _, Placement, ScratchArena,
};
use tensa_ops::{
    AudioInferAddCtParams, AudioInferCacheExtractParams, AudioInferElemActParams,
    AudioInferNsfSineParams, AudioInferReflectPad1Params, AudioInferSnakeParams,
    AudioInferStridedConv1dParams, AudioInferUpsampleParams,
};

const HIFT_CONV_COL_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
const HIFT_CONV_Y_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

use crate::{
    config::{CosyVoice3Config, HiFiGanConfig},
    error::{CosyVoice3Error, Result},
    gpu::{CosyGpuRuntime, GpuConv1d},
    gpu_hift_weights::{
        GpuResBlock, GpuStridedConv1d, StftLut, get_1d, get_2d, load_gpu_conv1d,
        load_gpu_conv1d_any, load_gpu_resblock, load_gpu_strided_conv1d,
        prepare_nsf_phase_and_noise,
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
    stft_lut: StftLut,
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

        let stft_lut = StftLut::new(cfg.istft_n_fft, cfg.istft_hop_len);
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
            stft_lut,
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
        let prev_pending_frames = stream_state
            .as_ref()
            .filter(|st| st.overlap_mel.len().is_multiple_of(in_ch))
            .map_or(0, |st| st.overlap_mel.len() / in_ch);
        if mel_tc.len() != n_frames.saturating_mul(in_ch)
            || (n_frames == 0 && (!finalize || prev_pending_frames == 0))
        {
            return Err(CosyVoice3Error::validation(
                "mel",
                format!("expected [{n_frames}, {in_ch}], got len={}", mel_tc.len()),
            ));
        }

        let upsample_prod: usize = self.cfg.upsample_rates.iter().product();
        let upsample_scale = upsample_prod * self.cfg.istft_hop_len;
        let lookahead = self.conv_pre.kernel_size().saturating_sub(1).max(2);
        let total_frames = n_frames + prev_pending_frames;
        let mut full_mel_tc = Vec::with_capacity(total_frames * in_ch);
        if prev_pending_frames > 0
            && let Some(st) = stream_state.as_ref()
        {
            full_mel_tc.extend_from_slice(&st.overlap_mel[..prev_pending_frames * in_ch]);
        }
        full_mel_tc.extend_from_slice(mel_tc);

        if !finalize
            && total_frames <= lookahead
            && let Some(st) = stream_state
        {
            st.overlap_mel = full_mel_tc;
            return Ok(Vec::new());
        }

        let commit_frames = if stream_state.is_some() && !finalize {
            total_frames.saturating_sub(lookahead)
        } else {
            total_frames
        };

        let mut mel_ct = vec![0.0_f32; in_ch * total_frames];
        for t in 0..total_frames {
            for c in 0..in_ch {
                mel_ct[c * total_frames + t] = full_mel_tc[t * in_ch + c];
            }
        }

        // Upload any existing streaming conv caches up front (shared by F0 predictor & vocoder).
        let is_streaming = stream_state.is_some();
        let mut prev_cache_bufs: HashMap<String, B::Buffer> = HashMap::new();
        let mut next_cache_staging: Vec<(String, usize, B::Buffer)> = Vec::new();
        if let Some(st) = stream_state.as_ref() {
            for (k, vals) in &st.conv_caches {
                prev_cache_bufs.insert(k.clone(), self.gpu.upload_f32(vals)?);
            }
        }

        // 1. GPU F0 predictor (5 causal convs + ELU in 1 batch, preserving F0 conv caches)
        let b_mel = self.gpu.upload_f32(&mel_ct)?;
        let f0_frames = self.predict_f0_gpu(
            &b_mel,
            total_frames,
            commit_frames,
            is_streaming,
            &prev_cache_bufs,
            &mut next_cache_staging,
        )?;

        // 2. GPU NSF harmonic excitation (`audio_infer_nsf_sine_source_f32`)
        let source_wav = self.generate_nsf_source_gpu(
            &f0_frames,
            upsample_scale,
            commit_frames,
            stream_state.as_deref_mut(),
        )?;

        // 3. Fast LUT centered STFT(n_fft=16, hop=4) -> upload once; `source_downs` runs on GPU!
        let (s_stft, n_stft) = self.stft_lut.stft_1d(&source_wav);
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
                let stage_t = if i + 1 == self.cfg.upsample_rates.len() {
                    up_t + 1
                } else {
                    up_t
                };
                max_up_elems = max_up_elems.max(cur_ch * up_t).max(next_ch * stage_t);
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
                max_stage_elems = max_stage_elems.max(next_ch * stage_t).max(next_ch * s_t);
                stage_s_t.push((s_t, left_pad));
                sim_t = stage_t;
            }
        }
        let final_t = total_frames * upsample_prod + 1;
        let stft_ch = self.cfg.istft_n_fft + 2;
        let b_spec = self.gpu.alloc_host_f32(stft_ch * final_t)?;

        let need_arena = align_up(max_stage_elems * 4) * 6
            + align_up(max_up_elems * 4)
            + align_up(HIFT_CONV_COL_SCRATCH_BYTES)
            + align_up(HIFT_CONV_Y_SCRATCH_BYTES)
            + ARENA_ALIGN * 10;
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
        let col_slot = arena.reserve(HIFT_CONV_COL_SCRATCH_BYTES)?;
        let y_act_slot = arena.reserve(HIFT_CONV_Y_SCRATCH_BYTES)?;

        let audio = self.gpu.audio();
        let mut batch = self.gpu.backend().begin_batch()?;

        // 4. GPU `conv_pre` (right-pad lookahead via hardware-matrix GEMM Conv1d)
        self.conv_pre.encode_f32_gemm(
            &self.gpu,
            &mut batch,
            b_mel.view(),
            None,
            arena.view(x_slot)?,
            arena.view(col_slot)?,
            HIFT_CONV_COL_SCRATCH_BYTES,
            arena.view(y_act_slot)?,
            HIFT_CONV_Y_SCRATCH_BYTES,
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
                arena.view(col_slot)?,
                arena.view(y_act_slot)?,
                up_t,
                up_commit_t,
                1,
                is_streaming.then_some(up_key.as_str()),
                &prev_cache_bufs,
                &mut next_cache_staging,
            )?;
            cur_t = up_t;
            cur_commit_t = up_commit_t;

            // Final upsample stage: 1-frame left reflection pad matching CPU `hift.rs:338-340`
            // so `cur_t == final_t + 1 == s_t` aligns frame-for-frame with centered source STFT.
            if i + 1 == self.cfg.upsample_rates.len() {
                let padded_t = cur_t + 1;
                audio.reflect_pad_left_1_ct_f32(
                    &mut batch,
                    arena.view(x_slot)?,
                    arena.view(up_slot)?,
                    AudioInferReflectPad1Params {
                        channels: next_ch as u32,
                        seq_len: cur_t as u32,
                    },
                )?;
                let pad_elems = (next_ch * padded_t) as u32;
                audio.elem_act_f32(
                    &mut batch,
                    arena.view(x_slot)?,
                    arena.view(x_slot)?,
                    AudioInferElemActParams {
                        count: pad_elems,
                        mode: 4,
                        alpha: 0.0,
                        pad: 0,
                    },
                )?;
                audio.elem_act_f32(
                    &mut batch,
                    arena.view(up_slot)?,
                    arena.view(x_slot)?,
                    AudioInferElemActParams {
                        count: pad_elems,
                        mode: 3,
                        alpha: 1.0,
                        pad: 0,
                    },
                )?;
                cur_t = padded_t;
                cur_commit_t += 1;
            }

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
                arena.view(col_slot)?,
                arena.view(y_act_slot)?,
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
                    arena.view(col_slot)?,
                    arena.view(y_act_slot)?,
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
            arena.view(col_slot)?,
            arena.view(y_act_slot)?,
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
        let mut wav = self.stft_lut.istft_1d(&real, &imag, cur_t);
        for s in &mut wav {
            *s = s.clamp(-self.cfg.audio_limit, self.cfg.audio_limit);
        }

        if let Some(st) = stream_state {
            const FADE_SAMPLES: usize = 96; // 4 ms @ 24 kHz
            if !st.overlap_tail.is_empty() {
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
                st.overlap_mel = full_mel_tc[commit_frames * in_ch..].to_vec();
                let commit_samples = (commit_frames * upsample_scale).min(wav.len());
                let tail_end = (commit_samples + FADE_SAMPLES).min(wav.len());
                st.overlap_tail = wav[commit_samples..tail_end].to_vec();
                wav.truncate(commit_samples);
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
        col_view: B::View<'a>,
        y_act_view: B::View<'a>,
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
        conv.encode_f32_gemm(
            &self.gpu,
            batch,
            x_view,
            prev_buf.map(|b| (b.view(), need_cache)),
            y_view,
            col_view,
            HIFT_CONV_COL_SCRATCH_BYTES,
            y_act_view,
            HIFT_CONV_Y_SCRATCH_BYTES,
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
        col_view: B::View<'a>,
        y_act_view: B::View<'a>,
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
                col_view,
                y_act_view,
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
                col_view,
                y_act_view,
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

    #[allow(clippy::too_many_arguments)]
    fn predict_f0_gpu(
        &self,
        b_mel: &B::Buffer,
        n_frames: usize,
        commit_frames: usize,
        is_streaming: bool,
        prev_cache_bufs: &HashMap<String, B::Buffer>,
        next_cache_staging: &mut Vec<(String, usize, B::Buffer)>,
    ) -> Result<Vec<f64>> {
        let ch = self.cfg.base_channels;
        let elems = ch * n_frames;
        let buf_a = self.gpu.alloc_host_f32(elems)?;
        let buf_b = self.gpu.alloc_host_f32(elems)?;
        let audio = self.gpu.audio();
        let mut batch = self.gpu.backend().begin_batch()?;
        let commit_len = commit_frames.min(n_frames);
        for (idx, layer) in self.f0_layers.iter().enumerate() {
            let right_pad = idx == 0;
            let (src, dst) = if idx == 0 {
                (b_mel.view(), buf_a.view())
            } else if idx % 2 == 1 {
                (buf_a.view(), buf_b.view())
            } else {
                (buf_b.view(), buf_a.view())
            };
            let need_cache = if right_pad {
                0
            } else {
                layer.kernel_size().saturating_sub(1)
            };
            let cache_key = format!("f0.{idx}");
            let prev_buf = if is_streaming && need_cache > 0 {
                prev_cache_bufs
                    .get(&cache_key)
                    .filter(|b| b.len_bytes() >= layer.c_in() * need_cache * 4)
            } else {
                None
            };
            layer.encode_f32(
                &self.gpu,
                &mut batch,
                src,
                prev_buf.map(|b| (b.view(), need_cache)),
                dst,
                n_frames,
                1,
                right_pad,
            )?;
            if is_streaming && need_cache > 0 && commit_len > 0 {
                let cache_elems = layer.c_in() * need_cache;
                let dst_buf = self.gpu.alloc_host_f32(cache_elems)?;
                audio.extract_conv_cache_f32(
                    &mut batch,
                    src,
                    prev_buf.map_or_else(|| self.gpu.zero_view(), |b| b.view()),
                    dst_buf.view(),
                    AudioInferCacheExtractParams {
                        c_in: layer.c_in() as u32,
                        seq_len: n_frames as u32,
                        commit_len: commit_len as u32,
                        cache_len: need_cache as u32,
                        has_prev: u32::from(prev_buf.is_some()),
                        pad: 0,
                    },
                )?;
                next_cache_staging.push((cache_key, cache_elems, dst_buf));
            }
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
        let (f0_f32, phase_rad, noise) = prepare_nsf_phase_and_noise(
            f0_frames,
            &self.rand_ini,
            n_harm,
            upsample_scale,
            self.cfg.sampling_rate,
            commit_frames,
            stream_state,
        );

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
}

const fn align_up(bytes: usize) -> usize {
    let mask = ARENA_ALIGN - 1;
    let clamped = if bytes < 16 { 16 } else { bytes };
    clamped.saturating_add(mask) & !mask
}
