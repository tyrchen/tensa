//! GPU-accelerated 54-layer `MovieRollDiffusionTransformer` executing on Apple Silicon Metal
//! and NVIDIA CUDA Tensor Cores (`clade:RFC-170`, `clade:DES-578` §4).
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use crate::{
    backend::{AttentionPolicy, silu},
    core::{
        config::MovieRollArchConfig,
        error::{MovieRollError, Result},
        kv_cache::HieraKvCache,
        quant::AdaLnBasis,
        rope::CompactRopeTable,
    },
    dit::{
        ByT5Mapper, MovieRollDit, MovieRollDitEngine, MovieRollKvState, SingleTokenRefiner,
        TextCondition, TimestepEmbedder, add_cond_type_emb,
        gpu_block::{
            GpuBlockSlot, GpuDoubleBlock, GpuKvChunk, upload_linear_full, upload_linear_row_slice,
        },
        prepare_modulation_vec,
        weights::{StreamingSafetensors, load_dit_header_modules, load_single_double_block},
    },
    gpu::{BufferSlice, GpuLinear, MovieRollGpu, SharedBuffer},
};

/// GPU-backed `MovieRoll-16164-MMDiT` with optional suffix block offloading (`resident_blocks`).
#[derive(Debug)]
pub struct GpuMovieRollDit {
    gpu: Arc<MovieRollGpu>,
    arch: MovieRollArchConfig,
    full_history_block_num: usize,
    adaln_basis: Option<AdaLnBasis>,
    img_in_proj: GpuLinear,
    time_in: TimestepEmbedder,
    txt_in: SingleTokenRefiner,
    byt5_in: Option<ByT5Mapper>,
    cond_type_emb: [Vec<f32>; 2],
    blocks: Vec<GpuBlockSlot>,
    final_shift: GpuLinear,
    final_scale: GpuLinear,
    final_proj: GpuLinear,
}

impl GpuMovieRollDit {
    /// Streams a `.safetensors` MovieRoll checkpoint directly onto `gpu`, keeping blocks
    /// `0..resident_blocks` resident in VRAM and staging remaining suffix blocks in host RAM.
    ///
    /// Peak host RAM during loading is bounded to a single block (~150 MiB).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on I/O, shape mismatch, or GPU allocation failure.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn from_safetensors_file(
        gpu: Arc<MovieRollGpu>,
        path: &Path,
        arch: MovieRollArchConfig,
        full_history_block_num: usize,
        resident_blocks: usize,
    ) -> Result<Self> {
        arch.validate()?;
        if full_history_block_num > arch.mm_double_blocks_depth {
            return Err(MovieRollError::InvalidConfig(format!(
                "full_history_block_num ({full_history_block_num}) exceeds depth ({})",
                arch.mm_double_blocks_depth
            )));
        }
        let file = std::fs::File::open(path).map_err(|source| MovieRollError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut st = StreamingSafetensors::open(file)?;
        let header = load_dit_header_modules(&mut st, &arch)?;
        let mod_in_dim = header
            .adaln_basis
            .as_ref()
            .map_or(arch.hidden_size, |b| b.rank);
        let h = arch.hidden_size;

        let img_in_proj = upload_linear_full(&gpu, &header.img_in.proj)?;
        let final_shift = upload_linear_row_slice(&gpu, &header.final_layer.adaln_mod, 0, h)?;
        let final_scale = upload_linear_row_slice(&gpu, &header.final_layer.adaln_mod, h, 2 * h)?;
        let final_proj = upload_linear_full(&gpu, &header.final_layer.linear)?;

        let mut blocks = Vec::with_capacity(arch.mm_double_blocks_depth);
        for idx in 0..arch.mm_double_blocks_depth {
            let host_blk = load_single_double_block(&mut st, &arch, idx, mod_in_dim)?;
            if idx < resident_blocks {
                let gpu_blk = GpuDoubleBlock::from_cpu(&gpu, &host_blk)?;
                blocks.push(GpuBlockSlot::Resident(Box::new(gpu_blk)));
            } else {
                blocks.push(GpuBlockSlot::HostStaged(Box::new(host_blk)));
            }
        }

        Ok(Self {
            gpu,
            arch,
            full_history_block_num,
            adaln_basis: header.adaln_basis,
            img_in_proj,
            time_in: header.time_in,
            txt_in: header.txt_in,
            byt5_in: header.byt5_in,
            cond_type_emb: header.cond_type_emb,
            blocks,
            final_shift,
            final_scale,
            final_proj,
        })
    }

    /// Uploads an existing CPU [`MovieRollDit`] onto `gpu` with `resident_blocks` VRAM residency.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on GPU allocation failure.
    pub fn from_cpu_dit(
        gpu: Arc<MovieRollGpu>,
        cpu: &MovieRollDit,
        resident_blocks: usize,
    ) -> Result<Self> {
        let h = cpu.arch.hidden_size;
        let img_in_proj = upload_linear_full(&gpu, &cpu.img_in.proj)?;
        let final_shift = upload_linear_row_slice(&gpu, &cpu.final_layer.adaln_mod, 0, h)?;
        let final_scale = upload_linear_row_slice(&gpu, &cpu.final_layer.adaln_mod, h, 2 * h)?;
        let final_proj = upload_linear_full(&gpu, &cpu.final_layer.linear)?;

        let mut blocks = Vec::with_capacity(cpu.double_blocks.len());
        for (idx, blk) in cpu.double_blocks.iter().enumerate() {
            if idx < resident_blocks {
                blocks.push(GpuBlockSlot::Resident(Box::new(GpuDoubleBlock::from_cpu(
                    &gpu, blk,
                )?)));
            } else {
                blocks.push(GpuBlockSlot::HostStaged(Box::new(blk.clone())));
            }
        }

        Ok(Self {
            gpu,
            arch: cpu.arch.clone(),
            full_history_block_num: cpu.full_history_block_num,
            adaln_basis: cpu.adaln_basis.clone(),
            img_in_proj,
            time_in: cpu.time_in.clone(),
            txt_in: cpu.txt_in.clone(),
            byt5_in: cpu.byt5_in.clone(),
            cond_type_emb: cpu.cond_type_emb.clone(),
            blocks,
            final_shift,
            final_scale,
            final_proj,
        })
    }

    /// Total GPU VRAM currently occupied by resident DiT weights in bytes.
    #[must_use]
    pub fn resident_vram_bytes(&self) -> usize {
        let blocks_bytes: usize = self.blocks.iter().map(GpuBlockSlot::vram_bytes).sum();
        self.img_in_proj.memory_bytes()
            + self.final_shift.memory_bytes()
            + self.final_scale.memory_bytes()
            + self.final_proj.memory_bytes()
            + blocks_bytes
    }

    fn embed_latents_gpu(&self, latents: &[f32], num_tokens: usize) -> Result<SharedBuffer> {
        let c = self.arch.in_channels;
        let in_c = 2 * c + 1;
        if latents.len() != num_tokens * c {
            return Err(MovieRollError::Invariant(format!(
                "latent length ({}) != num_tokens ({num_tokens}) * in_channels ({c})",
                latents.len()
            )));
        }
        let mut padded = vec![0.0_f32; num_tokens * in_c];
        for t in 0..num_tokens {
            if let (Some(src), Some(dst)) = (
                latents.get(t * c..(t + 1) * c),
                padded.get_mut(t * in_c..t * in_c + c),
            ) {
                dst.copy_from_slice(src);
            }
        }
        let x_buf = self.gpu.buffer_from_f32_as_bf16(&padded)?;
        let out = self
            .gpu
            .alloc_buffer(num_tokens * self.arch.hidden_size * 2)?;
        let batch = self.gpu.begin_batch()?;
        self.img_in_proj.forward(
            &self.gpu,
            &batch,
            BufferSlice::whole(&x_buf),
            BufferSlice::whole(&out),
            num_tokens,
        )?;
        batch.commit_and_wait()?;
        Ok(out)
    }

    fn run_final_layer_gpu(
        &self,
        img: &SharedBuffer,
        img_vec_raw: &[f32],
        img_tokens: usize,
        img_frames: usize,
    ) -> Result<Vec<f32>> {
        let h = self.arch.hidden_size;
        let tpf = img_tokens / img_frames.max(1);
        let silu_vec: Vec<f32> = img_vec_raw.iter().copied().map(silu).collect();
        let vec_buf = self.gpu.buffer_from_f32_as_bf16(&silu_vec)?;
        let shift = self.gpu.alloc_buffer(img_frames * h * 2)?;
        let scale = self.gpu.alloc_buffer(img_frames * h * 2)?;
        let normed = self.gpu.alloc_buffer(img_tokens * h * 2)?;
        let out = self
            .gpu
            .alloc_buffer(img_tokens * self.arch.out_channels * 2)?;
        let batch = self.gpu.begin_batch()?;
        self.final_shift.forward(
            &self.gpu,
            &batch,
            BufferSlice::whole(&vec_buf),
            BufferSlice::whole(&shift),
            img_frames,
        )?;
        self.final_scale.forward(
            &self.gpu,
            &batch,
            BufferSlice::whole(&vec_buf),
            BufferSlice::whole(&scale),
            img_frames,
        )?;
        self.gpu.adaln_modulate_bf16(
            &batch,
            BufferSlice::whole(img),
            BufferSlice::whole(&shift),
            BufferSlice::whole(&scale),
            BufferSlice::whole(&normed),
            img_tokens,
            h,
            tpf,
            1e-6,
        )?;
        self.final_proj.forward(
            &self.gpu,
            &batch,
            BufferSlice::whole(&normed),
            BufferSlice::whole(&out),
            img_tokens,
        )?;
        batch.commit_and_wait()?;
        self.gpu
            .read_bf16_as_f32(&out, img_tokens * self.arch.out_channels)
    }
}

impl MovieRollDitEngine for GpuMovieRollDit {
    fn arch(&self) -> &MovieRollArchConfig {
        &self.arch
    }

    fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    fn full_history_block_num(&self) -> usize {
        self.full_history_block_num
    }

    fn has_byt5(&self) -> bool {
        self.byt5_in.is_some()
    }

    fn new_kv_state(&self, recompute_threshold: usize) -> Result<MovieRollKvState> {
        Ok(MovieRollKvState::Gpu(HieraKvCache::new(
            self.blocks.len(),
            self.full_history_block_num,
            recompute_threshold,
        )?))
    }

    fn denoise_window(
        &self,
        window_latents: &[f32],
        window_frames: usize,
        frame_timesteps: &[f32],
        text_cond: &TextCondition<'_>,
        rope_table: &CompactRopeTable,
        kv_state: &MovieRollKvState,
        _policy: AttentionPolicy,
        _event_transition: bool,
    ) -> Result<Vec<f32>> {
        let MovieRollKvState::Gpu(kv_cache) = kv_state else {
            return Err(MovieRollError::Invariant(
                "GpuMovieRollDit requires MovieRollKvState::Gpu".to_owned(),
            ));
        };
        if kv_cache.num_layers() != self.blocks.len()
            || kv_cache.full_history_block_num() != self.full_history_block_num
        {
            return Err(MovieRollError::Invariant(format!(
                "HieraKvCache mismatch: cache has ({} layers, {} full), GpuMovieRollDit has ({} \
                 layers, {} full)",
                kv_cache.num_layers(),
                kv_cache.full_history_block_num(),
                self.blocks.len(),
                self.full_history_block_num
            )));
        }
        if frame_timesteps.len() != window_frames {
            return Err(MovieRollError::Invariant(format!(
                "frame_timesteps len ({}) != window_frames ({window_frames})",
                frame_timesteps.len()
            )));
        }
        let tpf = rope_table.tokens_per_frame();
        let img_tokens = window_frames * tpf;
        let h = self.arch.hidden_size;

        let mut img = self.embed_latents_gpu(window_latents, img_tokens)?;
        let img_vec = self.time_in.forward(frame_timesteps)?;
        let img_vec_ready =
            prepare_modulation_vec(&img_vec, window_frames, h, self.adaln_basis.as_ref())?;
        let img_vec_buf = self.gpu.buffer_from_f32_as_bf16(&img_vec_ready)?;

        let txt_t = frame_timesteps.first().copied().unwrap_or(0.0);
        let txt_vec = self.time_in.forward(&[txt_t])?;
        let txt_vec_ready = prepare_modulation_vec(&txt_vec, 1, h, self.adaln_basis.as_ref())?;
        let txt_vec_buf = self.gpu.buffer_from_f32_as_bf16(&txt_vec_ready)?;

        let mut llm_refined =
            self.txt_in
                .forward(text_cond.llm_states, text_cond.llm_valid_len, txt_t)?;
        add_cond_type_emb(
            &mut llm_refined,
            &self.cond_type_emb[0],
            text_cond.llm_valid_len,
            h,
        );
        let (txt_host, valid_txt_len) = if let (Some(mapper), Some(b_states)) =
            (&self.byt5_in, text_cond.byt5_states)
            && text_cond.byt5_valid_len > 0
        {
            let mut byt5_mapped = mapper.forward(b_states, text_cond.byt5_valid_len)?;
            add_cond_type_emb(
                &mut byt5_mapped,
                &self.cond_type_emb[1],
                text_cond.byt5_valid_len,
                h,
            );
            let mut combined = Vec::with_capacity(byt5_mapped.len() + llm_refined.len());
            combined.extend_from_slice(&byt5_mapped);
            combined.extend_from_slice(&llm_refined);
            (combined, text_cond.byt5_valid_len + text_cond.llm_valid_len)
        } else {
            (llm_refined, text_cond.llm_valid_len)
        };
        let mut txt = self.gpu.buffer_from_f32_as_bf16(&txt_host)?;

        for (layer_idx, slot) in self.blocks.iter().enumerate() {
            let cache_frames = kv_cache.layer_cached_frames(layer_idx)?;
            let (q_rope, k_rope) =
                rope_table.inference_window_slices(cache_frames, window_frames)?;
            let history = kv_cache.layer_payloads(layer_idx)?;
            let (next_img, next_txt) = slot.with_gpu_block(&self.gpu, |blk| {
                blk.forward_denoise(
                    &self.gpu,
                    &img,
                    &txt,
                    &img_vec_buf,
                    &txt_vec_buf,
                    img_tokens,
                    window_frames,
                    valid_txt_len,
                    q_rope,
                    k_rope,
                    &history,
                )
            })?;
            img = next_img;
            txt = next_txt;
        }

        self.run_final_layer_gpu(&img, &img_vec, img_tokens, window_frames)
    }

    fn encode_clean_chunk_to_kv(
        &self,
        clean_chunk_latents: &[f32],
        chunk_frames: usize,
        rope_table: &CompactRopeTable,
        kv_state: &mut MovieRollKvState,
    ) -> Result<()> {
        let MovieRollKvState::Gpu(kv_cache) = kv_state else {
            return Err(MovieRollError::Invariant(
                "GpuMovieRollDit requires MovieRollKvState::Gpu".to_owned(),
            ));
        };
        if kv_cache.num_layers() != self.blocks.len()
            || kv_cache.full_history_block_num() != self.full_history_block_num
        {
            return Err(MovieRollError::Invariant(format!(
                "HieraKvCache mismatch: cache has ({} layers, {} full), GpuMovieRollDit has ({} \
                 layers, {} full)",
                kv_cache.num_layers(),
                kv_cache.full_history_block_num(),
                self.blocks.len(),
                self.full_history_block_num
            )));
        }
        let tpf = rope_table.tokens_per_frame();
        let img_tokens = chunk_frames * tpf;
        let h = self.arch.hidden_size;

        let mut img = self.embed_latents_gpu(clean_chunk_latents, img_tokens)?;
        let zero_ts = vec![0.0_f32; chunk_frames];
        let img_vec = self.time_in.forward(&zero_ts)?;
        let img_vec_ready =
            prepare_modulation_vec(&img_vec, chunk_frames, h, self.adaln_basis.as_ref())?;
        let img_vec_buf = self.gpu.buffer_from_f32_as_bf16(&img_vec_ready)?;

        let last_idx = self.blocks.len().saturating_sub(1);
        for (layer_idx, slot) in self.blocks.iter().enumerate() {
            let pre_frames = if layer_idx >= self.full_history_block_num {
                let ranges = kv_cache.layer_frame_ranges(layer_idx)?;
                ranges.first().map_or(0, |r| r.num_frames())
            } else {
                kv_cache.layer_cached_frames(layer_idx)?
            };
            let (q_rope, k_rope) = rope_table.inference_window_slices(pre_frames, chunk_frames)?;
            let (next_img, new_kv) = {
                let history_all = kv_cache.layer_payloads(layer_idx)?;
                let visible_history: Vec<&GpuKvChunk> = if layer_idx >= self.full_history_block_num
                {
                    history_all.into_iter().take(1).collect()
                } else {
                    history_all
                };
                slot.with_gpu_block(&self.gpu, |blk| {
                    blk.forward_encode_clean(
                        &self.gpu,
                        &img,
                        &img_vec_buf,
                        img_tokens,
                        chunk_frames,
                        q_rope,
                        k_rope,
                        &visible_history,
                        layer_idx == last_idx,
                    )
                })?
            };
            kv_cache.append_clean_chunk(layer_idx, chunk_frames, new_kv)?;
            img = next_img;
        }
        Ok(())
    }

    fn recompute_kv_cache(
        &self,
        selected_chunks: &[(&[f32], usize)],
        rope_table: &CompactRopeTable,
        kv_state: &mut MovieRollKvState,
    ) -> Result<()> {
        let MovieRollKvState::Gpu(kv_cache) = kv_state else {
            return Err(MovieRollError::Invariant(
                "GpuMovieRollDit requires MovieRollKvState::Gpu".to_owned(),
            ));
        };
        if kv_cache.num_layers() != self.blocks.len()
            || kv_cache.full_history_block_num() != self.full_history_block_num
        {
            return Err(MovieRollError::Invariant(format!(
                "HieraKvCache mismatch: cache has ({} layers, {} full), GpuMovieRollDit has ({} \
                 layers, {} full)",
                kv_cache.num_layers(),
                kv_cache.full_history_block_num(),
                self.blocks.len(),
                self.full_history_block_num
            )));
        }
        if selected_chunks.is_empty() {
            return Err(MovieRollError::Invariant(
                "recompute_kv_cache requires at least 1 chunk".to_owned(),
            ));
        }
        let tpf = rope_table.tokens_per_frame();
        let h = self.arch.hidden_size;
        let frame_counts: Vec<usize> = selected_chunks.iter().map(|&(_, f)| f).collect();
        let total_frames: usize = frame_counts.iter().sum();
        let total_tokens = total_frames * tpf;

        let mut concat_latents = Vec::with_capacity(total_tokens * self.arch.in_channels);
        for &(data, _) in selected_chunks {
            concat_latents.extend_from_slice(data);
        }

        let mut img = self.embed_latents_gpu(&concat_latents, total_tokens)?;
        let zero_ts = vec![0.0_f32; total_frames];
        let img_vec = self.time_in.forward(&zero_ts)?;
        let img_vec_ready =
            prepare_modulation_vec(&img_vec, total_frames, h, self.adaln_basis.as_ref())?;
        let img_vec_buf = self.gpu.buffer_from_f32_as_bf16(&img_vec_ready)?;

        let full_rope = rope_table.slice_frames(0, total_frames)?;
        let last_idx = self.blocks.len().saturating_sub(1);
        let mut staged_layers: Vec<Vec<(usize, GpuKvChunk)>> =
            Vec::with_capacity(self.blocks.len());

        for layer_idx in 0..self.full_history_block_num {
            let slot = self
                .blocks
                .get(layer_idx)
                .ok_or_else(|| MovieRollError::Invariant("full-history block OOB".to_owned()))?;
            let (next_img, saved) = slot.with_gpu_block(&self.gpu, |blk| {
                blk.forward_kv_recompute(
                    &self.gpu,
                    &img,
                    &img_vec_buf,
                    &frame_counts,
                    tpf,
                    full_rope,
                    layer_idx == last_idx,
                )
            })?;
            staged_layers.push(frame_counts.iter().copied().zip(saved).collect());
            img = next_img;
        }

        if self.full_history_block_num < self.blocks.len() {
            let sink_frames = *frame_counts
                .first()
                .ok_or_else(|| MovieRollError::Invariant("missing sink chunk".to_owned()))?;
            let sink_tokens = sink_frames * tpf;
            let (sr_frame_counts, mut cur_sr_img, sr_vec_buf) = if frame_counts.len() == 1 {
                (vec![sink_frames], img, img_vec_buf)
            } else {
                let recent_frames = *frame_counts
                    .last()
                    .ok_or_else(|| MovieRollError::Invariant("missing recent chunk".to_owned()))?;
                let recent_tokens = recent_frames * tpf;
                let recent_tok_start = total_tokens - recent_tokens;
                let sliced_img = self
                    .gpu
                    .alloc_buffer((sink_tokens + recent_tokens) * h * 2)?;
                let batch = self.gpu.begin_batch()?;
                self.gpu.copy_bf16(
                    &batch,
                    BufferSlice::whole(&img).subslice(0, sink_tokens * h * 2)?,
                    BufferSlice::whole(&sliced_img).subslice(0, sink_tokens * h * 2)?,
                    sink_tokens * h,
                )?;
                self.gpu.copy_bf16(
                    &batch,
                    BufferSlice::whole(&img)
                        .subslice(recent_tok_start * h * 2, recent_tokens * h * 2)?,
                    BufferSlice::whole(&sliced_img)
                        .subslice(sink_tokens * h * 2, recent_tokens * h * 2)?,
                    recent_tokens * h,
                )?;
                batch.commit_and_wait()?;

                let vec_dim = self.adaln_basis.as_ref().map_or(h, |b| b.rank);
                let recent_frame_start = total_frames - recent_frames;
                let mut sliced_vec = Vec::with_capacity((sink_frames + recent_frames) * vec_dim);
                let sink_v = img_vec_ready
                    .get(0..sink_frames * vec_dim)
                    .ok_or_else(|| MovieRollError::Invariant("sink vec OOB".to_owned()))?;
                let recent_v = img_vec_ready
                    .get(recent_frame_start * vec_dim..total_frames * vec_dim)
                    .ok_or_else(|| MovieRollError::Invariant("recent vec OOB".to_owned()))?;
                sliced_vec.extend_from_slice(sink_v);
                sliced_vec.extend_from_slice(recent_v);
                let vec_buf = self.gpu.buffer_from_f32_as_bf16(&sliced_vec)?;
                (vec![sink_frames, recent_frames], sliced_img, vec_buf)
            };

            let sr_total_frames: usize = sr_frame_counts.iter().sum();
            let sr_rope = rope_table.slice_frames(0, sr_total_frames)?;
            for layer_idx in self.full_history_block_num..self.blocks.len() {
                let slot = self
                    .blocks
                    .get(layer_idx)
                    .ok_or_else(|| MovieRollError::Invariant("sink-recent block OOB".to_owned()))?;
                let (next_img, saved) = slot.with_gpu_block(&self.gpu, |blk| {
                    blk.forward_kv_recompute(
                        &self.gpu,
                        &cur_sr_img,
                        &sr_vec_buf,
                        &sr_frame_counts,
                        tpf,
                        sr_rope,
                        layer_idx == last_idx,
                    )
                })?;
                staged_layers.push(sr_frame_counts.iter().copied().zip(saved).collect());
                cur_sr_img = next_img;
            }
        }

        for (layer_idx, pairs) in staged_layers.into_iter().enumerate() {
            kv_cache.replace_recomputed(layer_idx, pairs)?;
        }
        Ok(())
    }

    fn clear_scratch(&self) {
        self.gpu.clear_scratch();
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::gpu::ActiveBackend;

    #[test]
    fn test_gpu_dit_matches_cpu_dit_for_int8_adaln_and_offload() {
        let Ok(ctx) = ActiveBackend::new() else {
            return;
        };
        let gpu =
            Arc::new(MovieRollGpu::from_shared(Arc::new(ctx)).unwrap_or_else(|_| unreachable!()));
        let arch = MovieRollArchConfig {
            hidden_size: 32,
            heads_num: 2,
            mlp_width_ratio: 2,
            mm_double_blocks_depth: 4,
            in_channels: 4,
            out_channels: 4,
            text_states_dim: 16,
            rope_dim_list: [4, 6, 6],
            ..MovieRollArchConfig::default()
        };
        let mut cpu_dit =
            MovieRollDit::new_synthetic(arch.clone(), 2, true).unwrap_or_else(|_| unreachable!());
        cpu_dit
            .fold_adaln_in_place(8)
            .unwrap_or_else(|_| unreachable!());
        let gpu_dit =
            GpuMovieRollDit::from_cpu_dit(gpu, &cpu_dit, 2).unwrap_or_else(|_| unreachable!());
        assert!(gpu_dit.resident_vram_bytes() > 0);

        let lh = 2;
        let lw = 2;
        let tpf = lh * lw;
        let rope = CompactRopeTable::new(16, lh, lw, arch.rope_dim_list, arch.rope_theta as f32)
            .unwrap_or_else(|_| unreachable!());

        let cpu_eng: &dyn MovieRollDitEngine = &cpu_dit;
        let gpu_eng: &dyn MovieRollDitEngine = &gpu_dit;
        let mut cpu_kv = cpu_eng.new_kv_state(8).unwrap_or_else(|_| unreachable!());
        let mut gpu_kv = gpu_eng.new_kv_state(8).unwrap_or_else(|_| unreachable!());

        let chunk0: Vec<f32> = (0..(2 * tpf * 4))
            .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.1)
            .collect();
        let chunk1: Vec<f32> = (0..(2 * tpf * 4))
            .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.1)
            .collect();
        cpu_eng
            .encode_clean_chunk_to_kv(&chunk0, 2, &rope, &mut cpu_kv)
            .unwrap_or_else(|_| unreachable!());
        gpu_eng
            .encode_clean_chunk_to_kv(&chunk0, 2, &rope, &mut gpu_kv)
            .unwrap_or_else(|_| unreachable!());
        cpu_eng
            .encode_clean_chunk_to_kv(&chunk1, 2, &rope, &mut cpu_kv)
            .unwrap_or_else(|_| unreachable!());
        gpu_eng
            .encode_clean_chunk_to_kv(&chunk1, 2, &rope, &mut gpu_kv)
            .unwrap_or_else(|_| unreachable!());

        let win: Vec<f32> = (0..(2 * tpf * 4))
            .map(|i| ((i * 13 % 23) as f32 - 11.0) * 0.1)
            .collect();
        let llm: Vec<f32> = (0..(4 * 16))
            .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1)
            .collect();
        let cond = TextCondition {
            llm_states: &llm,
            llm_valid_len: 4,
            byt5_states: None,
            byt5_valid_len: 0,
        };
        let cpu_vel = cpu_eng
            .denoise_window(
                &win,
                2,
                &[400.0, 800.0],
                &cond,
                &rope,
                &cpu_kv,
                AttentionPolicy::Dense,
                false,
            )
            .unwrap_or_else(|_| unreachable!());
        let gpu_vel = gpu_eng
            .denoise_window(
                &win,
                2,
                &[400.0, 800.0],
                &cond,
                &rope,
                &gpu_kv,
                AttentionPolicy::Dense,
                false,
            )
            .unwrap_or_else(|_| unreachable!());
        assert_eq!(cpu_vel.len(), gpu_vel.len());
        for (&a, &b) in cpu_vel.iter().zip(gpu_vel.iter()) {
            assert!(
                (a - b).abs() < 3e-2,
                "GpuMovieRollDit vs CPU denoise mismatch: cpu={a}, gpu={b}"
            );
        }

        let kept = [(chunk0.as_slice(), 2usize), (chunk1.as_slice(), 2usize)];
        cpu_eng
            .recompute_kv_cache(&kept, &rope, &mut cpu_kv)
            .unwrap_or_else(|_| unreachable!());
        gpu_eng
            .recompute_kv_cache(&kept, &rope, &mut gpu_kv)
            .unwrap_or_else(|_| unreachable!());
        let cpu_vel2 = cpu_eng
            .denoise_window(
                &win,
                2,
                &[200.0, 600.0],
                &cond,
                &rope,
                &cpu_kv,
                AttentionPolicy::Dense,
                false,
            )
            .unwrap_or_else(|_| unreachable!());
        let gpu_vel2 = gpu_eng
            .denoise_window(
                &win,
                2,
                &[200.0, 600.0],
                &cond,
                &rope,
                &gpu_kv,
                AttentionPolicy::Dense,
                false,
            )
            .unwrap_or_else(|_| unreachable!());
        for (&a, &b) in cpu_vel2.iter().zip(gpu_vel2.iter()) {
            assert!(
                (a - b).abs() < 3e-2,
                "GpuMovieRollDit vs CPU post-recompute mismatch: cpu={a}, gpu={b}"
            );
        }
    }
}
