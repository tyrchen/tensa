//! Wan 2.2 3D Diffusion Transformer (`Wan2.2-I2V-A14B`, `Wan2.2-T2V-A14B`, `Wan2.2-TI2V-5B`) with
//! native FP8 (`F8E4M3`) projections, 3D Factorized RoPE, AdaLN-Zero modulation, Cross-Attention,
//! and MoE high-noise / low-noise expert switching (`clade:DES-460`, §2.2).
mod block;
mod expert;

use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use half::bf16;
use tensa_core::SafetensorsRepo;

use self::block::{PreloadedDitBlock, SplitMod, upload_block_mods};
pub use self::{
    block::{WanDitBlock, WanDitScratch},
    expert::WanDualExpertDit,
};
use crate::core::{
    LoraMergeScratch, Result, SharedBuffer, WanDitConfig, WanError, WanGpu, WanLinear, WanLoraSet,
    build_wan_rope_3d_tables, sinusoidal_timestep_embedding,
};

/// Reusable per-shape scratch and 3D RoPE tables cached across denoising steps of a loaded
/// [`WanDitModel`] expert (automatically freed when the expert drops).
#[derive(Debug)]
pub(super) struct DitExecCache {
    gt: usize,
    gh: usize,
    gw: usize,
    text_len: usize,
    cos_buf: SharedBuffer,
    sin_buf: SharedBuffer,
    scratch: WanDitScratch,
}

/// Complete single-expert Wan 2.2 DiT model (either high-noise expert, low-noise expert, or
/// unified TI2V-5B model).
#[derive(Debug)]
pub struct WanDitModel {
    cfg: WanDitConfig,
    /// Patchify projection reshaped from `[dim, in_dim, p_t, p_h, p_w]` -> `[dim, in_dim * p_t *
    /// p_h * p_w]`.
    patch_proj: WanLinear,
    time_embed_0: WanLinear,
    time_embed_2: WanLinear,
    time_proj: WanLinear,
    text_embed_0: WanLinear,
    text_embed_2: WanLinear,
    blocks: Vec<WanDitBlock>,
    /// Final head modulation `[2, dim]` (`shift, scale`).
    head_modulation: Vec<f32>,
    head_proj: WanLinear,
    exec_cache: Arc<Mutex<Option<DitExecCache>>>,
}

impl WanDitModel {
    /// Loads a Wan 2.2 DiT checkpoint from safetensors shard(s), optionally merging a distilled
    /// LoRA (`LightX2V` / `CausVid`) directly into the GPU weights.
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] on missing or malformed tensors.
    pub fn load(
        gpu: &WanGpu,
        cfg: WanDitConfig,
        paths: &[PathBuf],
        lora: Option<&WanLoraSet>,
    ) -> Result<Self> {
        cfg.validate()?;
        let repo = SafetensorsRepo::open_files(paths)?;

        // Patch embedding: `[dim, in_dim, p_t, p_h, p_w]` -> 2D `[dim, patch_in_features]`.
        let patch_w_f32 = repo.load_f32_vec("patch_embedding.weight")?;
        let patch_b_f32 = repo.load_f32_vec("patch_embedding.bias")?;
        let patch_in = cfg.in_dim * cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2];
        let patch_proj =
            WanLinear::from_f32_as_bf16(gpu, &patch_w_f32, Some(&patch_b_f32), cfg.dim, patch_in)?;

        let mut lora_scratch = LoraMergeScratch::default();
        let mut load_lin =
            |key: &str| WanLinear::load_with_scratch(gpu, &repo, key, lora, &mut lora_scratch);
        let time_embed_0 = load_lin("time_embedding.0")?;
        let time_embed_2 = load_lin("time_embedding.2")?;
        let time_proj = load_lin("time_projection.1")?;
        let text_embed_0 = load_lin("text_embedding.0")?;
        let text_embed_2 = load_lin("text_embedding.2")?;

        // Multi-threaded producer-consumer loader: up to 4 CPU reader threads pread raw
        // safetensors weights and prepare LoRA factors concurrently while the GPU thread streams
        // async DMA uploads + GPU LoRA merges with bounded host staging RAM (~700 MiB).
        let num_layers = cfg.num_layers;
        let mut block_slots: Vec<Option<WanDitBlock>> = (0..num_layers).map(|_| None).collect();
        let next_layer = std::sync::atomic::AtomicUsize::new(0);
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<PreloadedDitBlock>>(2);
        let num_workers = 4usize.min(num_layers.max(1));

        std::thread::scope(|s| -> Result<()> {
            for _ in 0..num_workers {
                let tx_w = tx.clone();
                let repo_ref = &repo;
                let counter = &next_layer;
                s.spawn(move || {
                    loop {
                        let i = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= num_layers {
                            break;
                        }
                        if tx_w
                            .send(PreloadedDitBlock::read(repo_ref, i, lora))
                            .is_err()
                        {
                            break;
                        }
                    }
                });
            }
            drop(tx);

            for item in rx {
                let pb = item?;
                let idx = pb.idx;
                block_slots[idx] = Some(pb.upload(gpu, &mut lora_scratch)?);
            }
            Ok(())
        })?;

        let blocks: Vec<WanDitBlock> = block_slots
            .into_iter()
            .enumerate()
            .map(|(i, opt)| {
                opt.ok_or_else(|| WanError::Weight(format!("missing loaded DiT block {i}")))
            })
            .collect::<Result<Vec<_>>>()?;

        let head_modulation = repo.load_f32_vec("head.modulation")?;
        let head_proj =
            WanLinear::load_with_scratch(gpu, &repo, "head.head", lora, &mut lora_scratch)?;
        // Single GPU synchronization for all async LoRA merges before releasing scratch.
        lora_scratch.finish(gpu)?;

        tracing::info!(
            variant = ?cfg.variant,
            layers = blocks.len(),
            dim = cfg.dim,
            gpu_mib = (patch_proj.memory_bytes()
                + blocks.iter().map(WanDitBlock::memory_bytes).sum::<usize>())
                / (1024 * 1024),
            "loaded Wan 2.2 DiT expert"
        );
        Ok(Self {
            cfg,
            patch_proj,
            time_embed_0,
            time_embed_2,
            time_proj,
            text_embed_0,
            text_embed_2,
            blocks,
            head_modulation,
            head_proj,
            exec_cache: Arc::new(Mutex::new(None)),
        })
    }

    /// Replaces the execution scratch cache with a shared handle (used by [`WanDualExpertDit`]
    /// so `HighNoise` and `LowNoise` experts reuse a single scratch + 3D RoPE allocation).
    #[must_use]
    pub(super) fn with_shared_exec_cache(
        mut self,
        exec_cache: Arc<Mutex<Option<DitExecCache>>>,
    ) -> Self {
        self.exec_cache = exec_cache;
        self
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &WanDitConfig {
        &self.cfg
    }

    /// Total GPU memory bytes held by this DiT expert.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.patch_proj.memory_bytes()
            + self.time_embed_0.memory_bytes()
            + self.time_embed_2.memory_bytes()
            + self.time_proj.memory_bytes()
            + self.text_embed_0.memory_bytes()
            + self.text_embed_2.memory_bytes()
            + self.head_proj.memory_bytes()
            + self
                .blocks
                .iter()
                .map(WanDitBlock::memory_bytes)
                .sum::<usize>()
    }

    fn upload_head_mod(&self, gpu: &WanGpu, e_f32: &[f32]) -> Result<SharedBuffer> {
        let d = self.cfg.dim;
        let mut head_mod = vec![0.0_f32; 2 * d];
        for i in 0..d {
            head_mod[i] = self.head_modulation[i] + e_f32[i];
            head_mod[d + i] = self.head_modulation[d + i] + e_f32[i];
        }
        gpu.buffer_from_slice(&head_mod)
    }

    /// Runs one DiT forward pass predicting flow velocity `[out_dim, t_lat, h_lat, w_lat]` from
    /// input latent `[in_dim, t_lat, h_lat, w_lat]`, continuous timestep `t ∈ [0, 1000]`, and
    /// UMT5 text embeddings `[text_len, 4096]` (BF16 on GPU).
    ///
    /// # Errors
    /// Returns [`WanError`] on shape mismatch or GPU failure.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        gpu: &WanGpu,
        latent_in: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        timestep: f32,
        text_embeds_bf16: &SharedBuffer,
        text_len: usize,
    ) -> Result<Vec<f32>> {
        self.forward_with_options(
            gpu,
            latent_in,
            t_lat,
            h_lat,
            w_lat,
            timestep,
            text_embeds_bf16,
            text_len,
            false,
        )
    }

    /// Runs one DiT forward pass with optional `first_frame_zero_t` (`true` for `Wan2.2-TI2V-5B`
    /// I2V mode, where latent frame `0` tokens receive `t = 0.0` while frames `1..` receive
    /// `timestep`, matching `WanTI2V.i2v`).
    ///
    /// # Errors
    /// Returns [`WanError`] on shape mismatch or GPU failure.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_options(
        &self,
        gpu: &WanGpu,
        latent_in: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        timestep: f32,
        text_embeds_bf16: &SharedBuffer,
        text_len: usize,
        first_frame_zero_t: bool,
    ) -> Result<Vec<f32>> {
        let [pt, ph, pw] = self.cfg.patch_size;
        if !t_lat.is_multiple_of(pt) || !h_lat.is_multiple_of(ph) || !w_lat.is_multiple_of(pw) {
            return Err(WanError::InvalidInput(format!(
                "latent grid ({t_lat}, {h_lat}, {w_lat}) not divisible by patch_size ({pt}, {ph}, \
                 {pw})"
            )));
        }
        let expected_in = self.cfg.in_dim * t_lat * h_lat * w_lat;
        if latent_in.len() != expected_in {
            return Err(WanError::InvalidInput(format!(
                "latent_in len {} != expected {}",
                latent_in.len(),
                expected_in
            )));
        }

        let (gt, gh, gw) = (t_lat / pt, h_lat / ph, w_lat / pw);
        let (seq_len, d) = (gt * gh * gw, self.cfg.dim);

        // 1. Patchify `[in_dim, t_lat, h_lat, w_lat]` -> `[seq_len, patch_in]` in BF16.
        let patches_bf16 = patchify_latents(
            latent_in,
            self.cfg.in_dim,
            t_lat,
            h_lat,
            w_lat,
            [pt, ph, pw],
        );
        let patches_buf = gpu.buffer_from_slice(&patches_bf16)?;
        let x_buf = gpu.alloc_buffer(seq_len * d * 2)?;

        // 2. Patch projection, batched time embeddings (1 row, or 2 rows when `zero_prefix > 0` to
        //    compute `t` and `t = 0.0` in a single GPU batch), and text embeddings.
        let zero_prefix = if first_frame_zero_t && gt > 1 {
            gh * gw
        } else {
            0
        };
        let t_rows = if zero_prefix > 0 { 2 } else { 1 };
        let mut t_sin_f32 = sinusoidal_timestep_embedding(timestep, self.cfg.freq_dim);
        if t_rows == 2 {
            t_sin_f32.extend(sinusoidal_timestep_embedding(0.0, self.cfg.freq_dim));
        }
        let t_sin_buf = gpu.buffer_from_f32_as_bf16(&t_sin_f32)?;
        let t_mid_buf = gpu.alloc_buffer(t_rows * d * 2)?;
        let t_emb_buf = gpu.alloc_buffer(t_rows * d * 2)?;
        let t_act_buf = gpu.alloc_buffer(t_rows * d * 2)?;
        let e0_buf = gpu.alloc_buffer(t_rows * 6 * d * 2)?;
        let ctx_mid_buf = gpu.alloc_buffer(text_len * d * 2)?;
        let ctx_buf = gpu.alloc_buffer(text_len * d * 2)?;

        let batch = gpu.begin_batch()?;
        self.patch_proj.forward(
            gpu,
            &batch,
            patches_buf.as_slice(),
            x_buf.as_slice(),
            seq_len,
        )?;
        self.time_embed_0.forward(
            gpu,
            &batch,
            t_sin_buf.as_slice(),
            t_mid_buf.as_slice(),
            t_rows,
        )?;
        gpu.ops().silu_bf16(
            &batch,
            t_mid_buf.as_slice(),
            t_mid_buf.as_slice(),
            t_rows * d,
        )?;
        self.time_embed_2.forward(
            gpu,
            &batch,
            t_mid_buf.as_slice(),
            t_emb_buf.as_slice(),
            t_rows,
        )?;
        gpu.ops().silu_bf16(
            &batch,
            t_emb_buf.as_slice(),
            t_act_buf.as_slice(),
            t_rows * d,
        )?;
        self.time_proj
            .forward(gpu, &batch, t_act_buf.as_slice(), e0_buf.as_slice(), t_rows)?;
        self.text_embed_0.forward(
            gpu,
            &batch,
            text_embeds_bf16.as_slice(),
            ctx_mid_buf.as_slice(),
            text_len,
        )?;
        gpu.gelu_tanh_bf16(
            &batch,
            ctx_mid_buf.as_slice(),
            ctx_mid_buf.as_slice(),
            text_len * d,
        )?;
        self.text_embed_2.forward(
            gpu,
            &batch,
            ctx_mid_buf.as_slice(),
            ctx_buf.as_slice(),
            text_len,
        )?;
        batch.commit_and_wait()?;

        let e_all = gpu.read_bf16_as_f32(&t_emb_buf, t_rows * d)?;
        let e0_all = gpu.read_bf16_as_f32(&e0_buf, t_rows * 6 * d)?;
        let (e_f32, e_zero_f32) = (&e_all[..d], (t_rows == 2).then(|| &e_all[d..]));
        let (e0_f32, e0_zero_f32) = (&e0_all[..6 * d], (t_rows == 2).then(|| &e0_all[6 * d..]));

        // 3. Reuse cached 3D RoPE tables + scratch buffers across denoising steps.
        let mut cache_guard = self
            .exec_cache
            .lock()
            .map_err(|_| WanError::InvalidInput("DiT exec_cache mutex poisoned".to_owned()))?;
        if cache_guard
            .as_ref()
            .is_none_or(|c| c.gt != gt || c.gh != gh || c.gw != gw || c.text_len != text_len)
        {
            let (cos_tbl, sin_tbl) =
                build_wan_rope_3d_tables(gt, gh, gw, self.cfg.head_dim, self.cfg.rope_theta)?;
            *cache_guard = Some(DitExecCache {
                gt,
                gh,
                gw,
                text_len,
                cos_buf: gpu.buffer_from_slice(&cos_tbl)?,
                sin_buf: gpu.buffer_from_slice(&sin_tbl)?,
                scratch: WanDitScratch::alloc(gpu, &self.cfg, seq_len, text_len)?,
            });
        }
        let exec = cache_guard
            .as_ref()
            .ok_or_else(|| WanError::InvalidInput("DiT exec_cache missing".to_owned()))?;

        // 4. Upload all block modulation vectors in ONE contiguous GPU buffer and pipeline all
        //    30/40 transformer blocks asynchronously without per-layer host sync bubbles.
        let block_refs: Vec<&WanDitBlock> = self.blocks.iter().collect();
        let all_mods_buf = upload_block_mods(gpu, &block_refs, e0_f32, d)?;
        let all_mods_zero_buf = match e0_zero_f32 {
            Some(ez) if zero_prefix > 0 && zero_prefix < seq_len => {
                Some(upload_block_mods(gpu, &block_refs, ez, d)?)
            }
            _ => None,
        };
        let layer_mod_bytes = 6 * d * 4;

        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let mod_off = layer_idx * layer_mod_bytes;
            let split_mod = SplitMod {
                mod_t: &all_mods_buf,
                base_bytes: mod_off,
                mod_zero: all_mods_zero_buf.as_ref().map(|b| (b, mod_off)),
                zero_prefix,
                seq_len,
                dim: d,
            };
            block.forward_in_place_preuploaded(
                gpu,
                &self.cfg,
                &x_buf,
                &ctx_buf,
                &exec.cos_buf,
                &exec.sin_buf,
                split_mod,
                text_len,
                &exec.scratch,
                false,
            )?;
        }

        // 5. Final head: AdaLN(x, head_modulation + e) -> head.head -> unpatchify (single final
        //    host sync).
        let head_mod_buf = self.upload_head_mod(gpu, e_f32)?;
        let head_mod_zero_buf = match e_zero_f32 {
            Some(ez) if zero_prefix > 0 => Some(self.upload_head_mod(gpu, ez)?),
            _ => None,
        };
        let patch_out = self.cfg.out_dim * pt * ph * pw;
        let out_patches_buf = gpu.alloc_buffer(seq_len * patch_out * 2)?;

        let batch = gpu.begin_batch()?;
        let head_split = SplitMod {
            mod_t: &head_mod_buf,
            base_bytes: 0,
            mod_zero: head_mod_zero_buf.as_ref().map(|b| (b, 0)),
            zero_prefix,
            seq_len,
            dim: d,
        };
        head_split.encode_adaln(
            gpu,
            &batch,
            &x_buf,
            &exec.scratch.norm,
            (0, 1),
            self.cfg.eps,
        )?;
        self.head_proj.forward(
            gpu,
            &batch,
            exec.scratch.norm.as_slice(),
            out_patches_buf.as_slice(),
            seq_len,
        )?;
        batch.commit_and_wait()?;

        let out_patches = gpu.read_bf16_as_f32(&out_patches_buf, seq_len * patch_out)?;
        Ok(unpatchify_latents(
            &out_patches,
            self.cfg.out_dim,
            t_lat,
            h_lat,
            w_lat,
            [pt, ph, pw],
        ))
    }
}

fn patchify_latents(
    latent_in: &[f32],
    in_dim: usize,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    [pt, ph, pw]: [usize; 3],
) -> Vec<u16> {
    let (gt, gh, gw) = (t_lat / pt, h_lat / ph, w_lat / pw);
    let patch_in = in_dim * pt * ph * pw;
    let mut patches_bf16 = vec![0u16; gt * gh * gw * patch_in];
    for ti in 0..gt {
        for hi in 0..gh {
            for wi in 0..gw {
                let tok = (ti * gh + hi) * gw + wi;
                let dst = &mut patches_bf16[tok * patch_in..(tok + 1) * patch_in];
                let mut idx = 0;
                for c in 0..in_dim {
                    for dt in 0..pt {
                        let tt = ti * pt + dt;
                        for dh in 0..ph {
                            let hh = hi * ph + dh;
                            for dw in 0..pw {
                                let ww = wi * pw + dw;
                                let src_idx = ((c * t_lat + tt) * h_lat + hh) * w_lat + ww;
                                dst[idx] = bf16::from_f32(latent_in[src_idx]).to_bits();
                                idx += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    patches_bf16
}

/// Unpatchifies `[seq_len, pt * ph * pw * out_dim]` -> `[out_dim, t_lat, h_lat, w_lat]`, matching
/// upstream `u.view(f, h, w, pt, ph, pw, c)` + `einsum('fhwpqrc->cfphqwr', u)`.
fn unpatchify_latents(
    out_patches: &[f32],
    out_dim: usize,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    [pt, ph, pw]: [usize; 3],
) -> Vec<f32> {
    let (gt, gh, gw) = (t_lat / pt, h_lat / ph, w_lat / pw);
    let patch_out = out_dim * pt * ph * pw;
    let mut out_vol = vec![0.0_f32; out_dim * t_lat * h_lat * w_lat];
    for ti in 0..gt {
        for hi in 0..gh {
            for wi in 0..gw {
                let tok = (ti * gh + hi) * gw + wi;
                let src = &out_patches[tok * patch_out..(tok + 1) * patch_out];
                let mut idx = 0;
                for dt in 0..pt {
                    let tt = ti * pt + dt;
                    for dh in 0..ph {
                        let hh = hi * ph + dh;
                        for dw in 0..pw {
                            let ww = wi * pw + dw;
                            for c in 0..out_dim {
                                out_vol[((c * t_lat + tt) * h_lat + hh) * w_lat + ww] = src[idx];
                                idx += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    out_vol
}
