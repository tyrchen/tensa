//! GPU-accelerated 54-layer `MovieRollDiffusionTransformer` executing on Apple Silicon Metal
//! and NVIDIA CUDA Tensor Cores in a single asynchronous command batch (`clade:RFC-170`,
//! `clade:DES-578` §4).
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::{
    backend::AttentionPolicy,
    core::{
        config::MovieRollArchConfig,
        error::{MovieRollError, Result},
        kv_cache::HieraKvCache,
        quant::AdaLnBasis,
        rope::CompactRopeTable,
    },
    dit::{
        MovieRollDit, MovieRollDitEngine, MovieRollKvState, TextCondition, TimestepEmbedder,
        gpu_block::{
            DitStepScratch, GpuBlockSlot, GpuDoubleBlock, GpuKvChunk, RopeGpuBufs,
            upload_linear_full, upload_linear_row_slice,
        },
        gpu_refiner::{GpuByT5Mapper, GpuSingleTokenRefiner, silu_vec},
        prepare_modulation_vec,
        weights::{StreamingSafetensors, load_dit_header_modules, load_single_double_block},
    },
    gpu::{BufferSlice, GpuLinear, MovieRollGpu, ScopedBatch, SharedBuffer},
};

/// Cached GPU RoPE cos/sin table pair `(full_window_rope, local_window_rope)`.
type RopePair = (Arc<RopeGpuBufs>, Arc<RopeGpuBufs>);
/// Cache keyed by `(tokens_per_frame, cache_frames, window_frames)` to avoid re-uploading
/// deterministic RoPE tables on every denoising step.
type RopeBufCache = HashMap<(usize, usize, usize), RopePair>;

/// GPU-backed `MovieRoll-16164-MMDiT` with single-batch execution, reusable scratch arena, GPU
/// text refiner, and optional suffix block offloading (`resident_blocks`).
#[derive(Debug)]
pub struct GpuMovieRollDit {
    gpu: Arc<MovieRollGpu>,
    arch: MovieRollArchConfig,
    full_history_block_num: usize,
    adaln_basis: Option<AdaLnBasis>,
    img_in_proj: GpuLinear,
    time_in: TimestepEmbedder,
    txt_in: GpuSingleTokenRefiner,
    byt5_in: Option<GpuByT5Mapper>,
    cond_type_emb: [SharedBuffer; 2],
    blocks: Vec<GpuBlockSlot>,
    final_shift: GpuLinear,
    final_scale: GpuLinear,
    final_proj: GpuLinear,
    step_scratch: Mutex<Option<DitStepScratch>>,
    rope_buf_cache: Mutex<RopeBufCache>,
    last_sage_active: AtomicBool,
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
        let txt_in = GpuSingleTokenRefiner::from_cpu(&gpu, &header.txt_in)?;
        let byt5_in = match &header.byt5_in {
            Some(m) => Some(GpuByT5Mapper::from_cpu(&gpu, m)?),
            None => None,
        };
        let cond_type_emb = [
            gpu.buffer_from_f32_as_bf16(&header.cond_type_emb[0])?,
            gpu.buffer_from_f32_as_bf16(&header.cond_type_emb[1])?,
        ];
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
            txt_in,
            byt5_in,
            cond_type_emb,
            blocks,
            final_shift,
            final_scale,
            final_proj,
            step_scratch: Mutex::new(None),
            rope_buf_cache: Mutex::new(HashMap::new()),
            last_sage_active: AtomicBool::new(false),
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
        let txt_in = GpuSingleTokenRefiner::from_cpu(&gpu, &cpu.txt_in)?;
        let byt5_in = match &cpu.byt5_in {
            Some(m) => Some(GpuByT5Mapper::from_cpu(&gpu, m)?),
            None => None,
        };
        let cond_type_emb = [
            gpu.buffer_from_f32_as_bf16(&cpu.cond_type_emb[0])?,
            gpu.buffer_from_f32_as_bf16(&cpu.cond_type_emb[1])?,
        ];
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
            txt_in,
            byt5_in,
            cond_type_emb,
            blocks,
            final_shift,
            final_scale,
            final_proj,
            step_scratch: Mutex::new(None),
            rope_buf_cache: Mutex::new(HashMap::new()),
            last_sage_active: AtomicBool::new(false),
        })
    }

    /// Total GPU VRAM currently occupied by resident DiT weights in bytes.
    #[must_use]
    pub fn resident_vram_bytes(&self) -> usize {
        let blocks_bytes: usize = self.blocks.iter().map(GpuBlockSlot::vram_bytes).sum();
        self.img_in_proj.memory_bytes()
            + self.txt_in.memory_bytes()
            + self.byt5_in.as_ref().map_or(0, GpuByT5Mapper::memory_bytes)
            + self.cond_type_emb[0].byte_len()
            + self.cond_type_emb[1].byte_len()
            + self.final_shift.memory_bytes()
            + self.final_scale.memory_bytes()
            + self.final_proj.memory_bytes()
            + blocks_bytes
    }

    fn upload_padded_latents(&self, latents: &[f32], num_tokens: usize) -> Result<SharedBuffer> {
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
        self.gpu.buffer_from_f32_as_bf16(&padded)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_final_layer(
        &self,
        batch: &ScopedBatch,
        img: BufferSlice<'_>,
        img_vec_silu: &SharedBuffer,
        shift: &SharedBuffer,
        scale: &SharedBuffer,
        normed: BufferSlice<'_>,
        out: &SharedBuffer,
        img_tokens: usize,
        img_frames: usize,
    ) -> Result<()> {
        let h = self.arch.hidden_size;
        let tpf = img_tokens / img_frames.max(1);
        self.final_shift.forward(
            &self.gpu,
            batch,
            BufferSlice::whole(img_vec_silu),
            BufferSlice::whole(shift),
            img_frames,
        )?;
        self.final_scale.forward(
            &self.gpu,
            batch,
            BufferSlice::whole(img_vec_silu),
            BufferSlice::whole(scale),
            img_frames,
        )?;
        self.gpu.adaln_modulate_bf16(
            batch,
            img,
            BufferSlice::whole(shift),
            BufferSlice::whole(scale),
            normed,
            img_tokens,
            h,
            tpf,
            1e-6,
        )?;
        self.final_proj.forward(
            &self.gpu,
            batch,
            normed,
            BufferSlice::whole(out),
            img_tokens,
        )
    }

    fn upload_rope_pair(
        &self,
        rope_table: &CompactRopeTable,
        cache_frames: usize,
        window_frames: usize,
    ) -> Result<(Arc<RopeGpuBufs>, Arc<RopeGpuBufs>)> {
        let key = (rope_table.tokens_per_frame(), cache_frames, window_frames);
        {
            let guard = self.rope_buf_cache.lock().map_err(|_| {
                MovieRollError::Invariant("rope_buf_cache mutex poisoned".to_owned())
            })?;
            if let Some((q, k)) = guard.get(&key) {
                return Ok((Arc::clone(q), Arc::clone(k)));
            }
        }
        let (q_r, k_r) = rope_table.inference_window_slices(cache_frames, window_frames)?;
        let pair = (
            Arc::new(RopeGpuBufs {
                cos: self.gpu.buffer_from_slice(q_r.cos)?,
                sin: self.gpu.buffer_from_slice(q_r.sin)?,
            }),
            Arc::new(RopeGpuBufs {
                cos: self.gpu.buffer_from_slice(k_r.cos)?,
                sin: self.gpu.buffer_from_slice(k_r.sin)?,
            }),
        );
        let mut guard = self
            .rope_buf_cache
            .lock()
            .map_err(|_| MovieRollError::Invariant("rope_buf_cache mutex poisoned".to_owned()))?;
        if guard.len() >= 64 {
            guard.clear();
        }
        guard.insert(key, (Arc::clone(&pair.0), Arc::clone(&pair.1)));
        Ok(pair)
    }

    fn mlp_hidden(&self) -> usize {
        self.arch.hidden_size * self.arch.mlp_width_ratio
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
        policy: AttentionPolicy,
        event_transition: bool,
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

        let has_active_byt5 = self.byt5_in.is_some()
            && text_cond.byt5_states.is_some()
            && text_cond.byt5_valid_len > 0;
        let byt5_len = if has_active_byt5 {
            text_cond.byt5_valid_len
        } else {
            0
        };
        let valid_txt_len = byt5_len + text_cond.llm_valid_len;

        let mut max_past_tokens = 0usize;
        let mut rope_cache: HashMap<usize, (Arc<RopeGpuBufs>, Arc<RopeGpuBufs>)> = HashMap::new();
        for layer_idx in 0..self.blocks.len() {
            let cf = kv_cache.layer_cached_frames(layer_idx)?;
            max_past_tokens = max_past_tokens.max(cf * tpf);
            if let std::collections::hash_map::Entry::Vacant(e) = rope_cache.entry(cf) {
                e.insert(self.upload_rope_pair(rope_table, cf, window_frames)?);
            }
        }
        let max_total_kv = max_past_tokens + img_tokens + valid_txt_len;

        let x_lat_buf = self.upload_padded_latents(window_latents, img_tokens)?;
        let img_vec = self.time_in.forward(frame_timesteps)?;
        let img_vec_ready =
            prepare_modulation_vec(&img_vec, window_frames, h, self.adaln_basis.as_ref())?;
        let img_vec_buf = self.gpu.buffer_from_f32_as_bf16(&img_vec_ready)?;
        let img_vec_silu_buf = self.gpu.buffer_from_f32_as_bf16(&silu_vec(&img_vec))?;

        let txt_t = frame_timesteps.first().copied().unwrap_or(0.0);
        let txt_vec = self.time_in.forward(&[txt_t])?;
        let txt_vec_ready = prepare_modulation_vec(&txt_vec, 1, h, self.adaln_basis.as_ref())?;
        let txt_vec_buf = self.gpu.buffer_from_f32_as_bf16(&txt_vec_ready)?;

        let final_shift_buf = self.gpu.alloc_buffer(window_frames * h * 2)?;
        let final_scale_buf = self.gpu.alloc_buffer(window_frames * h * 2)?;
        let final_out_buf = self
            .gpu
            .alloc_buffer(img_tokens * self.arch.out_channels * 2)?;
        let mut keep_alive: Vec<SharedBuffer> = Vec::new();

        let mut scratch_guard = self
            .step_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("step_scratch mutex poisoned".to_owned()))?;
        let s = DitStepScratch::ensure(
            &mut scratch_guard,
            &self.gpu,
            img_tokens,
            window_frames,
            valid_txt_len,
            max_total_kv,
            h,
            self.mlp_hidden(),
        )?;

        let img_bytes = img_tokens * h * 2;
        let txt_bytes = valid_txt_len * h * 2;

        // Open ONE asynchronous command batch for img_in + txt_in + all resident blocks + final.
        let mut batch = self.gpu.begin_batch()?;
        self.img_in_proj.forward(
            &self.gpu,
            &batch,
            BufferSlice::whole(&x_lat_buf),
            BufferSlice::whole(&s.img_a).subslice(0, img_bytes)?,
            img_tokens,
        )?;
        if let (Some(mapper), Some(b_states)) = (&self.byt5_in, text_cond.byt5_states)
            && byt5_len > 0
        {
            mapper.encode(
                &self.gpu,
                &batch,
                b_states,
                byt5_len,
                &self.cond_type_emb[1],
                BufferSlice::whole(&s.txt_a).subslice(0, byt5_len * h * 2)?,
                &mut keep_alive,
            )?;
        }
        self.txt_in.encode(
            &self.gpu,
            &batch,
            text_cond.llm_states,
            text_cond.llm_valid_len,
            txt_t,
            &self.cond_type_emb[0],
            BufferSlice::whole(&s.txt_a)
                .subslice(byt5_len * h * 2, text_cond.llm_valid_len * h * 2)?,
            &mut keep_alive,
        )?;

        let sage_sparge_topk = match policy {
            AttentionPolicy::Dense => {
                self.last_sage_active.store(false, Ordering::Relaxed);
                None
            }
            AttentionPolicy::ProtectedBlockSparse { topk_ratio, .. } => {
                self.last_sage_active.store(true, Ordering::Relaxed);
                if event_transition {
                    // Run dense SageAttention2 (`topk = 1.0`) rather than slow BF16 Dense on
                    // event transitions: pixel-indistinguishable PSNR while cutting transition
                    // latency ~2x (`clade:DES-592`).
                    Some(1.0)
                } else {
                    let ratio = topk_ratio.clamp(0.05, 1.0);
                    // Step-0 high-noise layout guard (`clade:DES-592` §2): `frame_timesteps` are
                    // physical FlowMatch timesteps in `[0, 1000]`, so `sigma >= 0.98` is `>= 980`.
                    let step0 = frame_timesteps.first().copied().unwrap_or(0.0) >= 980.0;
                    if ratio < 0.999 && step0 {
                        Some((ratio * 1.6).clamp(0.40, 1.0))
                    } else {
                        Some(ratio)
                    }
                }
            }
        };

        let mut cur_is_a = true;
        for (layer_idx, slot) in self.blocks.iter().enumerate() {
            let cf = kv_cache.layer_cached_frames(layer_idx)?;
            let (q_rope, _k_rope) = rope_cache
                .get(&cf)
                .ok_or_else(|| MovieRollError::Invariant("missing rope cache entry".to_owned()))?;
            let history = kv_cache.layer_payloads(layer_idx)?;
            let (img_in, img_out, txt_in, txt_out) = if cur_is_a {
                (
                    BufferSlice::whole(&s.img_a).subslice(0, img_bytes)?,
                    BufferSlice::whole(&s.img_b).subslice(0, img_bytes)?,
                    BufferSlice::whole(&s.txt_a).subslice(0, txt_bytes)?,
                    BufferSlice::whole(&s.txt_b).subslice(0, txt_bytes)?,
                )
            } else {
                (
                    BufferSlice::whole(&s.img_b).subslice(0, img_bytes)?,
                    BufferSlice::whole(&s.img_a).subslice(0, img_bytes)?,
                    BufferSlice::whole(&s.txt_b).subslice(0, txt_bytes)?,
                    BufferSlice::whole(&s.txt_a).subslice(0, txt_bytes)?,
                )
            };

            match slot {
                GpuBlockSlot::Resident(blk) => {
                    blk.encode_denoise(
                        &self.gpu,
                        &batch,
                        s,
                        img_in,
                        txt_in,
                        img_out,
                        txt_out,
                        &img_vec_buf,
                        &txt_vec_buf,
                        img_tokens,
                        window_frames,
                        valid_txt_len,
                        q_rope,
                        &history,
                        sage_sparge_topk,
                    )?;
                }
                GpuBlockSlot::HostStaged(host) => {
                    batch.commit_and_wait()?;
                    let staged = GpuDoubleBlock::from_cpu(&self.gpu, host)?;
                    let off_batch = self.gpu.begin_batch()?;
                    staged.encode_denoise(
                        &self.gpu,
                        &off_batch,
                        s,
                        img_in,
                        txt_in,
                        img_out,
                        txt_out,
                        &img_vec_buf,
                        &txt_vec_buf,
                        img_tokens,
                        window_frames,
                        valid_txt_len,
                        q_rope,
                        &history,
                        sage_sparge_topk,
                    )?;
                    off_batch.commit_and_wait()?;
                    batch = self.gpu.begin_batch()?;
                }
            }
            cur_is_a = !cur_is_a;
        }

        let final_img = if cur_is_a {
            BufferSlice::whole(&s.img_a).subslice(0, img_bytes)?
        } else {
            BufferSlice::whole(&s.img_b).subslice(0, img_bytes)?
        };
        self.encode_final_layer(
            &batch,
            final_img,
            &img_vec_silu_buf,
            &final_shift_buf,
            &final_scale_buf,
            BufferSlice::whole(&s.img_normed).subslice(0, img_bytes)?,
            &final_out_buf,
            img_tokens,
            window_frames,
        )?;
        batch.commit_and_wait()?;
        drop(keep_alive);
        drop(scratch_guard);

        self.gpu
            .read_bf16_as_f32(&final_out_buf, img_tokens * self.arch.out_channels)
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
        let img_bytes = img_tokens * h * 2;

        let mut max_pre_tokens = 0usize;
        let mut rope_cache: HashMap<usize, (Arc<RopeGpuBufs>, Arc<RopeGpuBufs>)> = HashMap::new();
        for layer_idx in 0..self.blocks.len() {
            let pre_frames = if layer_idx >= self.full_history_block_num {
                let ranges = kv_cache.layer_frame_ranges(layer_idx)?;
                ranges.first().map_or(0, |r| r.num_frames())
            } else {
                kv_cache.layer_cached_frames(layer_idx)?
            };
            max_pre_tokens = max_pre_tokens.max(pre_frames * tpf);
            if let std::collections::hash_map::Entry::Vacant(e) = rope_cache.entry(pre_frames) {
                e.insert(self.upload_rope_pair(rope_table, pre_frames, chunk_frames)?);
            }
        }

        let x_lat_buf = self.upload_padded_latents(clean_chunk_latents, img_tokens)?;
        let zero_ts = vec![0.0_f32; chunk_frames];
        let img_vec = self.time_in.forward(&zero_ts)?;
        let img_vec_ready =
            prepare_modulation_vec(&img_vec, chunk_frames, h, self.adaln_basis.as_ref())?;
        let img_vec_buf = self.gpu.buffer_from_f32_as_bf16(&img_vec_ready)?;

        let mut scratch_guard = self
            .step_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("step_scratch mutex poisoned".to_owned()))?;
        let s = DitStepScratch::ensure(
            &mut scratch_guard,
            &self.gpu,
            img_tokens,
            chunk_frames,
            1,
            max_pre_tokens + img_tokens,
            h,
            self.mlp_hidden(),
        )?;

        let mut batch = self.gpu.begin_batch()?;
        self.img_in_proj.forward(
            &self.gpu,
            &batch,
            BufferSlice::whole(&x_lat_buf),
            BufferSlice::whole(&s.img_a).subslice(0, img_bytes)?,
            img_tokens,
        )?;

        let last_idx = self.blocks.len().saturating_sub(1);
        let use_sage_dense = self.last_sage_active.load(Ordering::Relaxed);
        let mut new_chunks = Vec::with_capacity(self.blocks.len());
        let mut cur_is_a = true;
        for (layer_idx, slot) in self.blocks.iter().enumerate() {
            let pre_frames = if layer_idx >= self.full_history_block_num {
                let ranges = kv_cache.layer_frame_ranges(layer_idx)?;
                ranges.first().map_or(0, |r| r.num_frames())
            } else {
                kv_cache.layer_cached_frames(layer_idx)?
            };
            let (q_rope, _k_rope) = rope_cache
                .get(&pre_frames)
                .ok_or_else(|| MovieRollError::Invariant("missing rope cache entry".to_owned()))?;
            let history_all = kv_cache.layer_payloads(layer_idx)?;
            let visible_history: Vec<&GpuKvChunk> = if layer_idx >= self.full_history_block_num {
                history_all.into_iter().take(1).collect()
            } else {
                history_all
            };
            let (img_in, img_out) = if cur_is_a {
                (
                    BufferSlice::whole(&s.img_a).subslice(0, img_bytes)?,
                    BufferSlice::whole(&s.img_b).subslice(0, img_bytes)?,
                )
            } else {
                (
                    BufferSlice::whole(&s.img_b).subslice(0, img_bytes)?,
                    BufferSlice::whole(&s.img_a).subslice(0, img_bytes)?,
                )
            };

            let new_kv = match slot {
                GpuBlockSlot::Resident(blk) => blk.encode_clean(
                    &self.gpu,
                    &batch,
                    s,
                    img_in,
                    img_out,
                    &img_vec_buf,
                    img_tokens,
                    chunk_frames,
                    q_rope,
                    &visible_history,
                    layer_idx == last_idx,
                    use_sage_dense,
                )?,
                GpuBlockSlot::HostStaged(host) => {
                    batch.commit_and_wait()?;
                    let staged = GpuDoubleBlock::from_cpu(&self.gpu, host)?;
                    let off_batch = self.gpu.begin_batch()?;
                    let kv = staged.encode_clean(
                        &self.gpu,
                        &off_batch,
                        s,
                        img_in,
                        img_out,
                        &img_vec_buf,
                        img_tokens,
                        chunk_frames,
                        q_rope,
                        &visible_history,
                        layer_idx == last_idx,
                        use_sage_dense,
                    )?;
                    off_batch.commit_and_wait()?;
                    batch = self.gpu.begin_batch()?;
                    kv
                }
            };
            new_chunks.push(new_kv);
            cur_is_a = !cur_is_a;
        }
        batch.commit_and_wait()?;
        drop(scratch_guard);

        for (layer_idx, new_kv) in new_chunks.into_iter().enumerate() {
            kv_cache.append_clean_chunk(layer_idx, chunk_frames, new_kv)?;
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
        let full_bytes = total_tokens * h * 2;
        // Release the superseded KV cache (and oversized/old scratch when expanding beyond a
        // normal 12-frame denoising window) before allocating the recomputed chunks so long
        // multi-event rollouts on 40 GiB GPUs never hold old + new caches simultaneously.
        {
            use tensa_core::Backend as _;
            self.gpu.shared_backend().with_autoreleasepool(|| {
                kv_cache.clear();
                if total_frames > 12 {
                    self.clear_scratch();
                }
            });
        }

        let mut concat_latents = Vec::with_capacity(total_tokens * self.arch.in_channels);
        for &(data, _) in selected_chunks {
            concat_latents.extend_from_slice(data);
        }

        let x_lat_buf = self.upload_padded_latents(&concat_latents, total_tokens)?;
        let zero_ts = vec![0.0_f32; total_frames];
        let img_vec = self.time_in.forward(&zero_ts)?;
        let img_vec_ready =
            prepare_modulation_vec(&img_vec, total_frames, h, self.adaln_basis.as_ref())?;
        let img_vec_buf = self.gpu.buffer_from_f32_as_bf16(&img_vec_ready)?;

        let full_r = rope_table.slice_frames(0, total_frames)?;
        let full_rope = RopeGpuBufs {
            cos: self.gpu.buffer_from_slice(full_r.cos)?,
            sin: self.gpu.buffer_from_slice(full_r.sin)?,
        };

        let mut scratch_guard = self
            .step_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("step_scratch mutex poisoned".to_owned()))?;
        let s = DitStepScratch::ensure(
            &mut scratch_guard,
            &self.gpu,
            total_tokens,
            total_frames,
            1,
            total_tokens,
            h,
            self.mlp_hidden(),
        )?;

        let last_idx = self.blocks.len().saturating_sub(1);
        let use_sage_dense = self.last_sage_active.load(Ordering::Relaxed);
        let mut staged_layers: Vec<Vec<(usize, GpuKvChunk)>> =
            Vec::with_capacity(self.blocks.len());
        let mut keep_alive: Vec<SharedBuffer> = Vec::new();
        let mut batch = self.gpu.begin_batch()?;

        self.img_in_proj.forward(
            &self.gpu,
            &batch,
            BufferSlice::whole(&x_lat_buf),
            BufferSlice::whole(&s.img_a).subslice(0, full_bytes)?,
            total_tokens,
        )?;

        let mut cur_is_a = true;
        for layer_idx in 0..self.full_history_block_num {
            let slot = self
                .blocks
                .get(layer_idx)
                .ok_or_else(|| MovieRollError::Invariant("full-history block OOB".to_owned()))?;
            let (img_in, img_out) = if cur_is_a {
                (
                    BufferSlice::whole(&s.img_a).subslice(0, full_bytes)?,
                    BufferSlice::whole(&s.img_b).subslice(0, full_bytes)?,
                )
            } else {
                (
                    BufferSlice::whole(&s.img_b).subslice(0, full_bytes)?,
                    BufferSlice::whole(&s.img_a).subslice(0, full_bytes)?,
                )
            };
            let saved = match slot {
                GpuBlockSlot::Resident(blk) => blk.encode_kv_recompute(
                    &self.gpu,
                    &batch,
                    s,
                    img_in,
                    img_out,
                    &img_vec_buf,
                    &frame_counts,
                    tpf,
                    &full_rope,
                    layer_idx == last_idx,
                    use_sage_dense,
                )?,
                GpuBlockSlot::HostStaged(host) => {
                    batch.commit_and_wait()?;
                    let staged = GpuDoubleBlock::from_cpu(&self.gpu, host)?;
                    let off_batch = self.gpu.begin_batch()?;
                    let chunks = staged.encode_kv_recompute(
                        &self.gpu,
                        &off_batch,
                        s,
                        img_in,
                        img_out,
                        &img_vec_buf,
                        &frame_counts,
                        tpf,
                        &full_rope,
                        layer_idx == last_idx,
                        use_sage_dense,
                    )?;
                    off_batch.commit_and_wait()?;
                    batch = self.gpu.begin_batch()?;
                    chunks
                }
            };
            staged_layers.push(frame_counts.iter().copied().zip(saved).collect());
            cur_is_a = !cur_is_a;
        }

        if self.full_history_block_num < self.blocks.len() {
            let sink_frames = *frame_counts
                .first()
                .ok_or_else(|| MovieRollError::Invariant("missing sink chunk".to_owned()))?;
            let sink_tokens = sink_frames * tpf;
            let (sr_frame_counts, sr_tokens, sr_vec_buf, sr_rope) = if frame_counts.len() == 1 {
                (vec![sink_frames], sink_tokens, img_vec_buf, full_rope)
            } else {
                let recent_frames = *frame_counts
                    .last()
                    .ok_or_else(|| MovieRollError::Invariant("missing recent chunk".to_owned()))?;
                let recent_tokens = recent_frames * tpf;
                let recent_tok_start = total_tokens - recent_tokens;
                let sr_toks = sink_tokens + recent_tokens;
                let (src_buf, dst_buf) = if cur_is_a {
                    (&s.img_a, &s.img_b)
                } else {
                    (&s.img_b, &s.img_a)
                };
                self.gpu.copy_bf16(
                    &batch,
                    BufferSlice::whole(src_buf).subslice(0, sink_tokens * h * 2)?,
                    BufferSlice::whole(dst_buf).subslice(0, sink_tokens * h * 2)?,
                    sink_tokens * h,
                )?;
                self.gpu.copy_bf16(
                    &batch,
                    BufferSlice::whole(src_buf)
                        .subslice(recent_tok_start * h * 2, recent_tokens * h * 2)?,
                    BufferSlice::whole(dst_buf)
                        .subslice(sink_tokens * h * 2, recent_tokens * h * 2)?,
                    recent_tokens * h,
                )?;
                cur_is_a = !cur_is_a;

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

                let sr_r = rope_table.slice_frames(0, sink_frames + recent_frames)?;
                let sr_rope_bufs = RopeGpuBufs {
                    cos: self.gpu.buffer_from_slice(sr_r.cos)?,
                    sin: self.gpu.buffer_from_slice(sr_r.sin)?,
                };
                (
                    vec![sink_frames, recent_frames],
                    sr_toks,
                    vec_buf,
                    sr_rope_bufs,
                )
            };

            let sr_bytes = sr_tokens * h * 2;
            for layer_idx in self.full_history_block_num..self.blocks.len() {
                let slot = self
                    .blocks
                    .get(layer_idx)
                    .ok_or_else(|| MovieRollError::Invariant("sink-recent block OOB".to_owned()))?;
                let (img_in, img_out) = if cur_is_a {
                    (
                        BufferSlice::whole(&s.img_a).subslice(0, sr_bytes)?,
                        BufferSlice::whole(&s.img_b).subslice(0, sr_bytes)?,
                    )
                } else {
                    (
                        BufferSlice::whole(&s.img_b).subslice(0, sr_bytes)?,
                        BufferSlice::whole(&s.img_a).subslice(0, sr_bytes)?,
                    )
                };
                let saved = match slot {
                    GpuBlockSlot::Resident(blk) => blk.encode_kv_recompute(
                        &self.gpu,
                        &batch,
                        s,
                        img_in,
                        img_out,
                        &sr_vec_buf,
                        &sr_frame_counts,
                        tpf,
                        &sr_rope,
                        layer_idx == last_idx,
                        use_sage_dense,
                    )?,
                    GpuBlockSlot::HostStaged(host) => {
                        batch.commit_and_wait()?;
                        let staged = GpuDoubleBlock::from_cpu(&self.gpu, host)?;
                        let off_batch = self.gpu.begin_batch()?;
                        let chunks = staged.encode_kv_recompute(
                            &self.gpu,
                            &off_batch,
                            s,
                            img_in,
                            img_out,
                            &sr_vec_buf,
                            &sr_frame_counts,
                            tpf,
                            &sr_rope,
                            layer_idx == last_idx,
                            use_sage_dense,
                        )?;
                        off_batch.commit_and_wait()?;
                        batch = self.gpu.begin_batch()?;
                        chunks
                    }
                };
                staged_layers.push(sr_frame_counts.iter().copied().zip(saved).collect());
                cur_is_a = !cur_is_a;
            }
            keep_alive.extend([sr_vec_buf, sr_rope.cos, sr_rope.sin]);
        }

        batch.commit_and_wait()?;
        drop(keep_alive);
        drop(scratch_guard);

        for (layer_idx, pairs) in staged_layers.into_iter().enumerate() {
            kv_cache.replace_recomputed(layer_idx, pairs)?;
        }
        // `recompute_kv_cache` expands `DitStepScratch` + `Int8W8A8Scratch` to `total_frames`
        // (up to ~30 frames / ~5.3 GiB across 4 events), whereas normal `denoise_window` only
        // needs 12 frames (~2.4 GiB). Release the oversized scratch immediately so subsequent
        // VAE decoding and denoising steps do not retain ~2.9 GiB of permanent bloat.
        if total_frames > 24 {
            use tensa_core::Backend as _;
            self.gpu
                .shared_backend()
                .with_autoreleasepool(|| self.clear_scratch());
        }
        Ok(())
    }

    fn clear_scratch(&self) {
        if let Ok(mut guard) = self.step_scratch.lock() {
            *guard = None;
        }
        self.gpu.clear_scratch();
    }
}
