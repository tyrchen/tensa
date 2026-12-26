//! `AuT` 3-layer Conv2d + Windowed `AudioTower` Transformer encoder with two-level incremental
//! audio caching (L1 1.0 s CNN chunk cache + L2 8.0 s `AudioTower` window cache).

use half::f16;
use tensa_core::{ArenaSlot, Backend, BackendError, CommandList, DeviceBuffer};
use tensa_ops::{
    AudioInferBiasActParams, AudioInferConvReorderParams, AudioInferIm2ColParams,
    AudioInferNormParams, AudioInferPosEmbChunkParams, AudioInferWindowedMhaParams,
};

use crate::{
    config::{AsrAudioConfig, asr_feat_out_len},
    engine::{
        CNN_CHUNK_BATCH, Qwen3Asr, encode_dense_gemm, encode_lora_pair, encode_quant_matmul,
        read_host_vec,
    },
    error::Result,
    weights::{AudioLayerWeights, DenseLinear},
};

/// Two-level incremental audio feature cache (L1 1.0 s CNN chunks + L2 8.0 s `AudioTower`
/// windows).
#[derive(Debug, Default, Clone)]
pub struct AsrAudioCache {
    mel_max: f32,
    cnn_chunks: usize,
    cnn_feats: Vec<f16>,
    full_windows: usize,
    window_feats: Vec<f16>,
}

impl AsrAudioCache {
    /// Creates an empty incremental audio cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mel_max: 0.0,
            cnn_chunks: 0,
            cnn_feats: Vec::new(),
            full_windows: 0,
            window_feats: Vec::new(),
        }
    }

    /// Clears all cached L1 CNN chunks and L2 `AudioTower` windows.
    pub fn reset(&mut self) {
        self.mel_max = 0.0;
        self.cnn_chunks = 0;
        self.cnn_feats.clear();
        self.full_windows = 0;
        self.window_feats.clear();
    }
}

impl<B: Backend> Qwen3Asr<B> {
    /// Encodes `[num_mel_bins, feat_len]` row-major `f32` log-mel into `[seq_len, output_dim]`
    /// FP16 audio features using L1 (1.0 s CNN chunk) + L2 (8.0 s `AudioTower` window) incremental
    /// caching.
    ///
    /// # Errors
    ///
    /// Returns [`crate::AsrError`] if `feat_len == 0` or GPU execution fails.
    pub fn encode_audio_f32(
        &mut self,
        mel_128_by_t: &[f32],
        feat_len: usize,
        mel_max: f32,
        mut cache: Option<&mut AsrAudioCache>,
    ) -> Result<(Vec<f16>, usize)> {
        if feat_len == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Asr::encode_audio_f32",
                reason: "empty mel spectrogram".to_owned(),
            }
            .into());
        }
        let required_mel = self
            .cfg
            .audio
            .num_mel_bins
            .checked_mul(feat_len)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "Qwen3Asr::encode_audio_f32",
                reason: "mel spectrogram dimensions overflow".to_owned(),
            })?;
        if mel_128_by_t.len() < required_mel {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Asr::encode_audio_f32",
                reason: format!(
                    "mel buffer too small: got {}, expected at least {required_mel} ({} x \
                     {feat_len})",
                    mel_128_by_t.len(),
                    self.cfg.audio.num_mel_bins
                ),
            }
            .into());
        }
        let layout = AudioWindowLayout::from_cfg(&self.cfg.audio, feat_len);

        if let Some(c) = cache.as_deref_mut()
            && (c.full_windows > layout.full_windows
                || c.cnn_chunks > layout.full_chunks
                || ((c.cnn_chunks > 0 || c.full_windows > 0) && (mel_max - c.mel_max).abs() > 0.05))
        {
            c.reset();
        }

        let reused_windows = cache.as_deref().map_or(0, |c| c.full_windows);
        let tail_cnn_feats = self.compute_tail_cnn_feats(
            mel_128_by_t,
            feat_len,
            mel_max,
            layout,
            reused_windows,
            cache.as_deref_mut(),
        )?;

        let tail_seq_len = tail_cnn_feats.len() / layout.d_model;
        let tail_out = if tail_seq_len > 0 {
            self.run_audio_transformer_windows(&tail_cnn_feats, tail_seq_len, layout.win_cnn)?
        } else {
            Vec::new()
        };

        let mut full_out =
            Vec::with_capacity((reused_windows * layout.win_cnn + tail_seq_len) * layout.out_dim);
        if let Some(c) = cache.as_deref()
            && reused_windows > 0
        {
            full_out.extend_from_slice(&c.window_feats);
        }
        full_out.extend_from_slice(&tail_out);
        let total_seq = full_out.len() / layout.out_dim;

        if let Some(c) = cache
            && layout.full_windows > c.full_windows
        {
            let keep_elems = layout.full_windows * layout.win_cnn * layout.out_dim;
            if keep_elems <= full_out.len() {
                c.window_feats.clear();
                c.window_feats.extend_from_slice(&full_out[..keep_elems]);
                c.full_windows = layout.full_windows;
                c.mel_max = mel_max;
            }
        }

        Ok((full_out, total_seq))
    }

    fn compute_tail_cnn_feats(
        &mut self,
        mel_128_by_t: &[f32],
        feat_len: usize,
        mel_max: f32,
        layout: AudioWindowLayout,
        reused_windows: usize,
        cache: Option<&mut AsrAudioCache>,
    ) -> Result<Vec<f16>> {
        let reused_cnn_chunks = cache.as_deref().map_or(0, |c| {
            c.cnn_chunks.max(reused_windows * layout.chunks_per_win)
        });
        let tail_start_chunk = reused_windows * layout.chunks_per_win;
        let mut tail_cnn_feats: Vec<f16> = Vec::new();
        if let Some(c) = cache.as_deref()
            && reused_cnn_chunks > tail_start_chunk
        {
            let keep_from = tail_start_chunk * layout.chunk_cnn * layout.d_model;
            let keep_to = reused_cnn_chunks * layout.chunk_cnn * layout.d_model;
            if keep_to <= c.cnn_feats.len() {
                tail_cnn_feats.extend_from_slice(&c.cnn_feats[keep_from..keep_to]);
            }
        }

        let compute_from_chunk = if tail_cnn_feats.is_empty() {
            tail_start_chunk
        } else {
            reused_cnn_chunks
        };
        let mut newly_computed_full_cnn: Vec<f16> = Vec::new();
        let mut newly_computed_full_count = 0usize;

        let max_chunk_len = if layout.num_chunks > 1 {
            layout.chunk_size
        } else {
            feat_len
        };
        let mut c_idx = compute_from_chunk;
        while c_idx < layout.num_chunks {
            let batch_end = (c_idx + CNN_CHUNK_BATCH).min(layout.num_chunks);
            let b = batch_end - c_idx;
            let last_clen = ((batch_end * layout.chunk_size).min(feat_len))
                - (batch_end - 1) * layout.chunk_size;
            let req = CnnChunkBatchRequest {
                mel_128_by_t,
                feat_len,
                start_chunk: c_idx,
                batch_chunks: b,
                chunk_size: layout.chunk_size,
                w_in: max_chunk_len,
                last_valid_t: asr_feat_out_len(last_clen),
            };
            let batch_feats = self.run_cnn_chunk_batch(req)?;
            tail_cnn_feats.extend_from_slice(&batch_feats);

            for local_i in 0..b {
                let global_c = c_idx + local_i;
                if global_c < layout.full_chunks {
                    let off = local_i * layout.chunk_cnn * layout.d_model;
                    let end = off + layout.chunk_cnn * layout.d_model;
                    if end <= batch_feats.len() {
                        newly_computed_full_cnn.extend_from_slice(&batch_feats[off..end]);
                        newly_computed_full_count += 1;
                    }
                }
            }
            c_idx = batch_end;
        }

        if let Some(c) = cache
            && newly_computed_full_count > 0
        {
            if compute_from_chunk == 0 {
                c.cnn_feats = newly_computed_full_cnn;
                c.cnn_chunks = newly_computed_full_count;
            } else if compute_from_chunk == c.cnn_chunks {
                c.cnn_feats.extend_from_slice(&newly_computed_full_cnn);
                c.cnn_chunks += newly_computed_full_count;
            }
            c.mel_max = mel_max;
        }
        Ok(tail_cnn_feats)
    }

    fn run_cnn_chunk_batch(&mut self, req: CnnChunkBatchRequest<'_>) -> Result<Vec<f16>> {
        self.ensure_audio_arena()?;
        let b = req.batch_chunks;
        let w_in = req.w_in;
        let n_mels = self.cfg.audio.num_mel_bins;
        let c_hid = self.cfg.audio.downsample_hidden_size;
        let d_model = self.cfg.audio.d_model;

        self.pack_mel_chunks(req, n_mels)?;
        let dims = CnnStageDims::new(n_mels, w_in);
        let total_valid = if b > 1 {
            (b - 1) * dims.w3 + req.last_valid_t
        } else {
            req.last_valid_t
        };

        let slots = self.alloc_cnn_scratch_slots(b, dims)?;
        let arena = self
            .audio_arena
            .as_ref()
            .ok_or_else(|| BackendError::Execution("audio scratch arena missing".to_owned()))?;
        let v_col1 = arena.view(slots.col1)?;
        let v_c1 = arena.view(slots.c1)?;
        let v_col2 = arena.view(slots.col2)?;
        let v_c2 = arena.view(slots.c2)?;
        let v_col3 = arena.view(slots.col3)?;
        let v_c3 = arena.view(slots.c3)?;
        let v_reord = arena.view(slots.reord)?;
        let v_proj = arena.view(slots.proj)?;

        let mut batch = self.ctx.begin_batch()?;
        let stages = [
            (
                self.mel_in_buf.view(),
                v_col1,
                v_c1,
                self.conv[0],
                Conv2dStageSpec {
                    b,
                    h_in: n_mels,
                    w_in,
                    c_in: 1,
                    h_out: dims.h1,
                    w_out: dims.w1,
                },
            ),
            (
                v_c1,
                v_col2,
                v_c2,
                self.conv[1],
                Conv2dStageSpec {
                    b,
                    h_in: dims.h1,
                    w_in: dims.w1,
                    c_in: c_hid,
                    h_out: dims.h2,
                    w_out: dims.w2,
                },
            ),
            (
                v_c2,
                v_col3,
                v_c3,
                self.conv[2],
                Conv2dStageSpec {
                    b,
                    h_in: dims.h2,
                    w_in: dims.w2,
                    c_in: c_hid,
                    h_out: dims.h3,
                    w_out: dims.w3,
                },
            ),
        ];
        for (inp, col, out, linear, spec) in stages {
            self.encode_conv2d_stage(&mut batch, inp, col, out, linear, spec)?;
        }

        self.encode_cnn_proj_and_pos_emb(
            &mut batch,
            v_c3,
            v_reord,
            v_proj,
            b,
            dims,
            req.last_valid_t,
        )?;

        batch.commit_and_wait()?;
        read_host_vec::<B, f16>(&self.cnn_out_buf, total_valid * d_model)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_cnn_proj_and_pos_emb(
        &self,
        batch: &mut B::Batch,
        v_c3: B::View<'_>,
        v_reord: B::View<'_>,
        v_proj: B::View<'_>,
        b: usize,
        dims: CnnStageDims,
        last_valid_t: usize,
    ) -> Result<()> {
        let c_hid = self.cfg.audio.downsample_hidden_size;
        let d_model = self.cfg.audio.d_model;
        self.audio_ops.conv_reorder(
            batch,
            v_c3,
            v_reord,
            AudioInferConvReorderParams {
                b: u32::try_from(b).unwrap_or(1),
                f: u32::try_from(dims.h3).unwrap_or(16),
                t: u32::try_from(dims.w3).unwrap_or(13),
                c: u32::try_from(c_hid).unwrap_or(480),
            },
        )?;
        encode_quant_matmul(
            &self.infer_ops,
            batch,
            v_reord,
            &self.weight_arena,
            &self.conv_out,
            v_proj,
            b * dims.w3,
            false,
            false,
        )?;
        self.audio_ops.add_pos_emb_chunks(
            batch,
            v_proj,
            self.pos_emb_buf.view(),
            self.cnn_out_buf.view(),
            AudioInferPosEmbChunkParams {
                b: u32::try_from(b).unwrap_or(1),
                t: u32::try_from(dims.w3).unwrap_or(13),
                d: u32::try_from(d_model).unwrap_or(1024),
                last_valid_t: u32::try_from(last_valid_t).unwrap_or(1),
            },
        )?;
        Ok(())
    }

    fn alloc_cnn_scratch_slots(&mut self, b: usize, d: CnnStageDims) -> Result<CnnScratchSlots> {
        let c_hid = self.cfg.audio.downsample_hidden_size;
        let d_model = self.cfg.audio.d_model;
        let arena = self
            .audio_arena
            .as_mut()
            .ok_or_else(|| BackendError::Execution("audio scratch arena missing".to_owned()))?;
        arena.reset();
        Ok(CnnScratchSlots {
            col1: arena.reserve(b * d.h1 * d.w1 * 9 * 2)?,
            c1: arena.reserve(b * d.h1 * d.w1 * c_hid * 2)?,
            col2: arena.reserve(b * d.h2 * d.w2 * 9 * c_hid * 2)?,
            c2: arena.reserve(b * d.h2 * d.w2 * c_hid * 2)?,
            col3: arena.reserve(b * d.h3 * d.w3 * 9 * c_hid * 2)?,
            c3: arena.reserve(b * d.h3 * d.w3 * c_hid * 2)?,
            reord: arena.reserve(b * d.w3 * (c_hid * d.h3) * 2)?,
            proj: arena.reserve(b * d.w3 * d_model * 2)?,
        })
    }

    fn pack_mel_chunks(&mut self, req: CnnChunkBatchRequest<'_>, n_mels: usize) -> Result<()> {
        let mut host_mel = vec![f16::ZERO; req.batch_chunks * n_mels * req.w_in];
        for bi in 0..req.batch_chunks {
            let t0 = (req.start_chunk + bi) * req.chunk_size;
            let t1 = (t0 + req.chunk_size).min(req.feat_len);
            let clen = t1 - t0;
            for f in 0..n_mels {
                let src_row =
                    &req.mel_128_by_t[f * req.feat_len + t0..f * req.feat_len + t0 + clen];
                let dst_off = (bi * n_mels + f) * req.w_in;
                for (t, &v) in src_row.iter().enumerate() {
                    host_mel[dst_off + t] = f16::from_f32(v);
                }
            }
        }
        self.mel_in_buf.write_slice(&host_mel)?;
        Ok(())
    }

    fn encode_conv2d_stage(
        &self,
        batch: &mut B::Batch,
        input: B::View<'_>,
        col_buf: B::View<'_>,
        output: B::View<'_>,
        linear: DenseLinear,
        spec: Conv2dStageSpec,
    ) -> Result<()> {
        let params = AudioInferIm2ColParams {
            b: u32::try_from(spec.b).unwrap_or(1),
            h_in: u32::try_from(spec.h_in).unwrap_or(1),
            w_in: u32::try_from(spec.w_in).unwrap_or(1),
            c_in: u32::try_from(spec.c_in).unwrap_or(1),
            h_out: u32::try_from(spec.h_out).unwrap_or(1),
            w_out: u32::try_from(spec.w_out).unwrap_or(1),
        };
        let rows = spec.b * spec.h_out * spec.w_out;
        self.audio_ops
            .im2col_3x3_s2_p1(batch, input, col_buf, params)?;
        encode_dense_gemm(
            &self.audio_ops,
            batch,
            col_buf,
            &self.weight_arena,
            linear,
            output,
            rows,
            true,
            false,
        )
    }

    fn run_audio_transformer_windows(
        &mut self,
        cnn_feats: &[f16],
        seq_len: usize,
        win_cnn: usize,
    ) -> Result<Vec<f16>> {
        self.ensure_audio_arena()?;
        let d_model = self.cfg.audio.d_model;
        let out_dim = self.cfg.audio.output_dim;
        let max_batch_frames = win_cnn * 4;
        let mut all_out = Vec::with_capacity(seq_len * out_dim);
        let mut frame_off = 0usize;

        while frame_off < seq_len {
            let s = (seq_len - frame_off).min(max_batch_frames);
            let slice = &cnn_feats[frame_off * d_model..(frame_off + s) * d_model];
            let chunk_out = self.run_audio_transformer_batch(slice, s, win_cnn)?;
            all_out.extend_from_slice(&chunk_out);
            frame_off += s;
        }
        Ok(all_out)
    }

    fn run_audio_transformer_batch(
        &mut self,
        slice: &[f16],
        s: usize,
        win_cnn: usize,
    ) -> Result<Vec<f16>> {
        let d_model = self.cfg.audio.d_model;
        let out_dim = self.cfg.audio.output_dim;
        self.audio_io_buf.write_slice(slice)?;

        let slots = self.alloc_audio_window_slots(s)?;
        let arena = self
            .audio_arena
            .as_ref()
            .ok_or_else(|| BackendError::Execution("audio scratch arena missing".to_owned()))?;
        let views = AudioScratchViews {
            h: arena.view(slots.h)?,
            norm: arena.view(slots.norm)?,
            qkv: arena.view(slots.qkv)?,
            attn: arena.view(slots.attn)?,
            tmp: arena.view(slots.tmp)?,
            ff1: arena.view(slots.ff1)?,
            p1: arena.view(slots.p1)?,
            lora: slots.lora.map(|sl| arena.view(sl)).transpose()?,
        };
        let lp = AudioLayerParams::new(&self.cfg.audio, s, win_cnn);
        let wa = &self.weight_arena;
        let mut batch = self.ctx.begin_batch()?;

        let copy_n = u32::try_from(s * d_model).unwrap_or(1);
        self.infer_ops
            .copy(&mut batch, self.audio_io_buf.view(), views.h, copy_n)?;

        for layer in &self.audio_layers {
            self.encode_audio_layer(&mut batch, layer, lp, &views)?;
        }

        self.audio_ops.layer_norm(
            &mut batch,
            views.h,
            self.ln_post_w.view::<B>(wa)?,
            self.ln_post_b.view::<B>(wa)?,
            views.norm,
            lp.ln_p,
        )?;
        encode_dense_gemm(
            &self.audio_ops,
            &mut batch,
            views.norm,
            wa,
            self.proj1,
            views.p1,
            s,
            true,
            false,
        )?;
        encode_dense_gemm(
            &self.audio_ops,
            &mut batch,
            views.p1,
            wa,
            self.proj2,
            self.audio_io_buf.view(),
            s,
            false,
            false,
        )?;

        batch.commit_and_wait()?;
        read_host_vec::<B, f16>(&self.audio_io_buf, s * out_dim)
    }

    fn alloc_audio_window_slots(&mut self, s: usize) -> Result<AudioScratchSlots> {
        let d_model = self.cfg.audio.d_model;
        let ffn_dim = self.cfg.audio.encoder_ffn_dim;
        let arena = self
            .audio_arena
            .as_mut()
            .ok_or_else(|| BackendError::Execution("audio scratch arena missing".to_owned()))?;
        arena.reset();
        Ok(AudioScratchSlots {
            h: arena.reserve(s * d_model * 2)?,
            norm: arena.reserve(s * d_model * 2)?,
            qkv: arena.reserve(s * d_model * 3 * 2)?,
            attn: arena.reserve(s * d_model * 2)?,
            tmp: arena.reserve(s * d_model * 2)?,
            ff1: arena.reserve(s * ffn_dim * 2)?,
            p1: arena.reserve(s * d_model * 2)?,
            lora: if self.max_lora_rank > 0 {
                Some(arena.reserve(s * self.max_lora_rank * 4)?)
            } else {
                None
            },
        })
    }

    fn encode_audio_layer(
        &self,
        batch: &mut B::Batch,
        layer: &AudioLayerWeights,
        lp: AudioLayerParams,
        v: &AudioScratchViews<'_, B>,
    ) -> Result<()> {
        let wa = &self.weight_arena;
        let s = lp.s;

        self.audio_ops.layer_norm(
            batch,
            v.h,
            layer.attn_ln_w.view::<B>(wa)?,
            layer.attn_ln_b.view::<B>(wa)?,
            v.norm,
            lp.ln_p,
        )?;
        encode_quant_matmul(
            &self.infer_ops,
            batch,
            v.norm,
            wa,
            &layer.qkv_proj,
            v.qkv,
            s,
            false,
            false,
        )?;
        self.audio_ops.add_bias_act(
            batch,
            v.qkv,
            layer.qkv_bias.view::<B>(wa)?,
            v.qkv,
            lp.bias_qkv_p,
        )?;

        if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora) {
            for (pairs, col_offset) in [
                (&layer.q_loras, 0),
                (&layer.k_loras, lp.d_u32),
                (&layer.v_loras, lp.d_u32 * 2),
            ] {
                for &pair in pairs {
                    encode_lora_pair(
                        &self.infer_ops,
                        batch,
                        v.norm,
                        la,
                        pair,
                        low,
                        v.qkv,
                        s,
                        lp.d_u32 * 3,
                        col_offset,
                        1,
                    )?;
                }
            }
        }

        self.audio_ops
            .windowed_mha(batch, v.qkv, v.attn, lp.mha_p)?;
        encode_quant_matmul(
            &self.infer_ops,
            batch,
            v.attn,
            wa,
            &layer.out_proj,
            v.tmp,
            s,
            false,
            false,
        )?;
        if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora) {
            for &pair in &layer.out_loras {
                encode_lora_pair(
                    &self.infer_ops,
                    batch,
                    v.attn,
                    la,
                    pair,
                    low,
                    v.tmp,
                    s,
                    lp.d_u32,
                    0,
                    1,
                )?;
            }
        }
        self.audio_ops.add_bias_act(
            batch,
            v.h,
            layer.out_bias.view::<B>(wa)?,
            v.tmp,
            lp.bias_res_p,
        )?;

        self.encode_audio_ffn(batch, layer, lp, v)
    }

    fn encode_audio_ffn(
        &self,
        batch: &mut B::Batch,
        layer: &AudioLayerWeights,
        lp: AudioLayerParams,
        v: &AudioScratchViews<'_, B>,
    ) -> Result<()> {
        let wa = &self.weight_arena;
        let s = lp.s;

        self.audio_ops.layer_norm(
            batch,
            v.h,
            layer.final_ln_w.view::<B>(wa)?,
            layer.final_ln_b.view::<B>(wa)?,
            v.norm,
            lp.ln_p,
        )?;
        encode_quant_matmul(
            &self.infer_ops,
            batch,
            v.norm,
            wa,
            &layer.fc1,
            v.ff1,
            s,
            false,
            false,
        )?;
        self.audio_ops.add_bias_act(
            batch,
            v.ff1,
            layer.fc1_bias.view::<B>(wa)?,
            v.ff1,
            lp.bias_gelu_p,
        )?;
        encode_quant_matmul(
            &self.infer_ops,
            batch,
            v.ff1,
            wa,
            &layer.fc2,
            v.tmp,
            s,
            false,
            false,
        )?;
        self.audio_ops.add_bias_act(
            batch,
            v.h,
            layer.fc2_bias.view::<B>(wa)?,
            v.tmp,
            lp.bias_res_p,
        )?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct CnnStageDims {
    h1: usize,
    w1: usize,
    h2: usize,
    w2: usize,
    h3: usize,
    w3: usize,
}

impl CnnStageDims {
    const fn new(n_mels: usize, w_in: usize) -> Self {
        let h1 = (n_mels - 1) / 2 + 1;
        let w1 = (w_in - 1) / 2 + 1;
        let h2 = (h1 - 1) / 2 + 1;
        let w2 = (w1 - 1) / 2 + 1;
        let h3 = (h2 - 1) / 2 + 1;
        let w3 = (w2 - 1) / 2 + 1;
        Self {
            h1,
            w1,
            h2,
            w2,
            h3,
            w3,
        }
    }
}

struct CnnScratchSlots {
    col1: ArenaSlot,
    c1: ArenaSlot,
    col2: ArenaSlot,
    c2: ArenaSlot,
    col3: ArenaSlot,
    c3: ArenaSlot,
    reord: ArenaSlot,
    proj: ArenaSlot,
}

struct AudioScratchSlots {
    h: ArenaSlot,
    norm: ArenaSlot,
    qkv: ArenaSlot,
    attn: ArenaSlot,
    tmp: ArenaSlot,
    ff1: ArenaSlot,
    p1: ArenaSlot,
    lora: Option<ArenaSlot>,
}

#[derive(Clone, Copy)]
struct AudioWindowLayout {
    chunk_size: usize,
    chunks_per_win: usize,
    chunk_cnn: usize,
    win_cnn: usize,
    d_model: usize,
    out_dim: usize,
    num_chunks: usize,
    full_chunks: usize,
    full_windows: usize,
}

impl AudioWindowLayout {
    fn from_cfg(audio: &AsrAudioConfig, feat_len: usize) -> Self {
        let chunk_size = audio.n_window * 2;
        let win_mel = audio.n_window_infer;
        let chunks_per_win = (win_mel / chunk_size).max(1);
        let chunk_cnn = asr_feat_out_len(chunk_size);
        Self {
            chunk_size,
            chunks_per_win,
            chunk_cnn,
            win_cnn: chunk_cnn * chunks_per_win,
            d_model: audio.d_model,
            out_dim: audio.output_dim,
            num_chunks: feat_len.div_ceil(chunk_size),
            full_chunks: feat_len.saturating_sub(2) / chunk_size,
            full_windows: feat_len.saturating_sub(2) / win_mel,
        }
    }
}

#[derive(Clone, Copy)]
struct CnnChunkBatchRequest<'a> {
    mel_128_by_t: &'a [f32],
    feat_len: usize,
    start_chunk: usize,
    batch_chunks: usize,
    chunk_size: usize,
    w_in: usize,
    last_valid_t: usize,
}

#[derive(Clone, Copy)]
struct Conv2dStageSpec {
    b: usize,
    h_in: usize,
    w_in: usize,
    c_in: usize,
    h_out: usize,
    w_out: usize,
}

struct AudioScratchViews<'a, B: Backend> {
    h: B::View<'a>,
    norm: B::View<'a>,
    qkv: B::View<'a>,
    attn: B::View<'a>,
    tmp: B::View<'a>,
    ff1: B::View<'a>,
    p1: B::View<'a>,
    lora: Option<B::View<'a>>,
}

#[derive(Clone, Copy)]
struct AudioLayerParams {
    s: usize,
    d_u32: u32,
    ln_p: AudioInferNormParams,
    mha_p: AudioInferWindowedMhaParams,
    bias_qkv_p: AudioInferBiasActParams,
    bias_res_p: AudioInferBiasActParams,
    bias_gelu_p: AudioInferBiasActParams,
}

impl AudioLayerParams {
    #[allow(clippy::cast_precision_loss)]
    fn new(audio: &AsrAudioConfig, s: usize, win_cnn: usize) -> Self {
        let d_model = audio.d_model;
        let ffn_dim = audio.encoder_ffn_dim;
        let n_heads = audio.encoder_attention_heads;
        let head_dim = d_model / n_heads;
        let s_u32 = u32::try_from(s).unwrap_or(1);
        let d_u32 = u32::try_from(d_model).unwrap_or(1024);
        let ffn_u32 = u32::try_from(ffn_dim).unwrap_or(4096);
        Self {
            s,
            d_u32,
            ln_p: AudioInferNormParams {
                m: s_u32,
                d: d_u32,
                eps: 1e-5,
            },
            mha_p: AudioInferWindowedMhaParams {
                seq_len: s_u32,
                n_heads: u32::try_from(n_heads).unwrap_or(16),
                head_dim: u32::try_from(head_dim).unwrap_or(64),
                win_size: u32::try_from(win_cnn).unwrap_or(104),
                scale: 1.0_f32 / (head_dim as f32).sqrt(),
            },
            bias_qkv_p: AudioInferBiasActParams {
                m: s_u32,
                n: d_u32 * 3,
                mode: 0,
            },
            bias_res_p: AudioInferBiasActParams {
                m: s_u32,
                n: d_u32,
                mode: 2,
            },
            bias_gelu_p: AudioInferBiasActParams {
                m: s_u32,
                n: ffn_u32,
                mode: 1,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asr_audio_cache_reset_clears_all_levels() {
        let mut cache = AsrAudioCache::new();
        cache.mel_max = 1.25;
        cache.cnn_chunks = 4;
        cache.cnn_feats.push(f16::ONE);
        cache.full_windows = 1;
        cache.window_feats.push(f16::ONE);

        cache.reset();
        assert!(cache.mel_max.abs() < f32::EPSILON);
        assert_eq!(cache.cnn_chunks, 0);
        assert!(cache.cnn_feats.is_empty());
        assert_eq!(cache.full_windows, 0);
        assert!(cache.window_feats.is_empty());
    }
}
