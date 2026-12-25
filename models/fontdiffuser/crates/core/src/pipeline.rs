//! High-level `FontDiffuserPipeline<B>` combining `ContentEncoder`, `StyleEncoder`,
//! `FontDiffuserUNet`, cached 12-step `DPM-Solver++`, hot-swappable Rank-32 LoRA, and
//! `UniversalBladeSR512` (`clade:DES-491`).

use std::{path::Path, sync::Arc};

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{SharedVisionOps, VisionBackend};

use crate::{
    config::{FontDiffuserConfig, GenerateConfig},
    dpm_solver::{
        NoiseScheduleVP, deterministic_randn, dpmpp_first_update, dpmpp_second_multistep_update,
        eps_to_x0,
    },
    encoders::{ContentEncoder, ContentFeatures, StyleEncoder},
    error::{FontDiffuserError, Result},
    sr512::UniversalBladeSR512,
    unet::FontDiffuserUNet,
    weights::WeightStore,
};

/// Cached CPU feature-pyramid entry `(data, channels, height, width)`.
pub type CpuFeatureLevel = (Vec<f32>, usize, usize, usize);

/// Cached style bank state computed once per calligraphy master (zero redundant style passes).
#[derive(Debug)]
pub struct CachedStyleBank<B: Backend> {
    /// Mean style hidden states `[1, 9, 1024]` on CPU for fast batch tiling.
    pub s_hid_cpu: Vec<f32>,
    /// Unconditional (white image) style hidden states `[1, 9, 1024]` on CPU.
    pub s_hid_uncond_cpu: Vec<f32>,
    /// Mean style structure features from `ContentEncoder(refs)` on CPU (`pyramid[1..=3]`).
    pub sc_mean_cpu: Vec<CpuFeatureLevel>,
    /// Unconditional style structure features from `ContentEncoder(white)` on CPU.
    pub sc_uncond_cpu: Vec<CpuFeatureLevel>,
    /// Unconditional content features from `ContentEncoder(white)` on CPU.
    pub c_uncond_cpu: Vec<CpuFeatureLevel>,
    /// Mean 128-dim style embedding for `UniversalBladeSR512`.
    pub sr_style_emb: Vec<f32>,
    _marker: std::marker::PhantomData<B>,
}

/// Complete native GPU calligraphy generation pipeline (`Metal` on macOS, `CUDA` on NVIDIA).
#[derive(Debug)]
pub struct FontDiffuserPipeline<B: Backend> {
    dev: Arc<B>,
    ops: SharedVisionOps<B>,
    cfg: FontDiffuserConfig,
    schedule: NoiseScheduleVP,
    base_store: WeightStore,
    content_enc: ContentEncoder<B>,
    style_enc: StyleEncoder<B>,
    unet: FontDiffuserUNet<B>,
    sr512: UniversalBladeSR512<B>,
    style_bank: Option<CachedStyleBank<B>>,
}

impl<B: VisionBackend> FontDiffuserPipeline<B> {
    /// Loads the unified `fontdiffuser_base_fp32.safetensors` bundle and optional initial LoRA.
    ///
    /// # Errors
    ///
    /// Returns an error if the safetensors files are missing or GPU upload fails.
    pub fn load(
        dev: Arc<B>,
        base_safetensors: &Path,
        lora_path: Option<&Path>,
        lora_scale: f32,
        cfg: FontDiffuserConfig,
    ) -> Result<Self> {
        let ops = dev.load_vision_ops()?;
        let base_store = WeightStore::from_safetensors_file(base_safetensors)?;
        let mut active_store = base_store.clone();
        if let Some(lp) = lora_path {
            let n = active_store.merge_lora_file(lp, lora_scale)?;
            tracing::info!(merged_layers = n, lora_scale, "merged FontDiffuser LoRA");
        }
        let content_enc = ContentEncoder::load(dev.as_ref(), &active_store)?;
        let style_enc = StyleEncoder::load(dev.as_ref(), &active_store)?;
        let unet = FontDiffuserUNet::load(dev.as_ref(), &active_store)?;
        let sr512 = UniversalBladeSR512::load(dev.as_ref(), &active_store)?;
        Ok(Self {
            dev,
            ops,
            cfg,
            schedule: NoiseScheduleVP::fontdiffuser_default(),
            base_store,
            content_enc,
            style_enc,
            unet,
            sr512,
            style_bank: None,
        })
    }

    /// Hot-swaps the active master LoRA adapter without reloading the base checkpoint or SR512.
    ///
    /// # Errors
    ///
    /// Returns an error if the LoRA file cannot be loaded or GPU upload fails.
    pub fn load_lora(&mut self, lora_path: Option<&Path>, lora_scale: f32) -> Result<()> {
        let mut active_store = self.base_store.clone();
        if let Some(lp) = lora_path {
            let n = active_store.merge_lora_file(lp, lora_scale)?;
            tracing::info!(
                merged_layers = n,
                lora_scale,
                "hot-swapped FontDiffuser LoRA"
            );
        }
        self.style_enc = StyleEncoder::load(self.dev.as_ref(), &active_store)?;
        self.unet = FontDiffuserUNet::load(self.dev.as_ref(), &active_store)?;
        self.style_bank = None;
        Ok(())
    }

    /// Reference to the underlying GPU backend.
    #[must_use]
    pub fn device(&self) -> &B {
        self.dev.as_ref()
    }

    /// Reference to the shared 2D vision ops library.
    #[must_use]
    pub const fn ops(&self) -> &SharedVisionOps<B> {
        &self.ops
    }

    /// Reference to `ContentEncoder`.
    #[must_use]
    pub const fn content_encoder(&self) -> &ContentEncoder<B> {
        &self.content_enc
    }

    /// Reference to `StyleEncoder`.
    #[must_use]
    pub const fn style_encoder(&self) -> &StyleEncoder<B> {
        &self.style_enc
    }

    /// Reference to `FontDiffuserUNet`.
    #[must_use]
    pub const fn unet(&self) -> &FontDiffuserUNet<B> {
        &self.unet
    }

    /// Reference to `UniversalBladeSR512`.
    #[must_use]
    pub const fn sr512(&self) -> &UniversalBladeSR512<B> {
        &self.sr512
    }

    /// Precomputes and caches style-bank features for a master's reference glyphs
    /// (`refs_u8: [N, 96, 96]` grayscale `u8` in row-major order, typically `N = 24`).
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors or invalid reference count.
    pub fn set_style_bank_u8(&mut self, refs_u8: &[u8], n_refs: usize) -> Result<()> {
        let res = self.cfg.resolution;
        if n_refs == 0 || refs_u8.len() != n_refs * res * res {
            return Err(FontDiffuserError::InvalidArg(format!(
                "expected {n_refs}x{res}x{res} bytes, got {}",
                refs_u8.len()
            )));
        }
        let refs_rgb = u8_gray_to_norm_rgb_nchw(refs_u8, n_refs, res);
        let refs_01: Vec<f32> = refs_u8.iter().map(|&v| f32::from(v) / 255.0).collect();
        self.set_style_bank_f32(&refs_rgb, &refs_01, n_refs)
    }

    /// Precomputes and caches style-bank features directly from normalized `refs_rgb: [N, 3, 96,
    /// 96]` in `[-1, 1]` and `refs_01: [N, 1, 96, 96]` in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or kernel dispatch errors.
    pub fn set_style_bank_f32(
        &mut self,
        refs_rgb: &[f32],
        refs_01: &[f32],
        n_refs: usize,
    ) -> Result<()> {
        let res = self.cfg.resolution;
        let (col_buf, gemm_buf) = self.alloc_unet_scratch(n_refs.max(2))?;

        let refs_buf = WeightStore::upload_slice(self.dev.as_ref(), refs_rgb)?;
        let (sf_buf, sc, sh, sw) = self.style_enc.forward(
            self.dev.as_ref(),
            &self.ops,
            &refs_buf,
            n_refs,
            res,
            &col_buf,
            &gemm_buf,
        )?;
        let sf_host =
            download_gpu_buf(self.dev.as_ref(), &self.ops, &sf_buf, n_refs * sc * sh * sw)?;
        let s_mean = average_batch_nchw(&sf_host, n_refs, sc, sh * sw);
        let s_hid_cpu = permute_single_chw_to_hwc(&s_mean, sc, sh * sw);

        let sc_pyr = self.content_enc.forward(
            self.dev.as_ref(),
            &self.ops,
            &refs_buf,
            n_refs,
            res,
            &col_buf,
            &gemm_buf,
        )?;
        let sc_mean_cpu = average_pyramid_on_cpu(self.dev.as_ref(), &self.ops, &sc_pyr, n_refs)?;

        // Unconditional white (+1.0) reference
        let white_rgb = vec![1.0_f32; 3 * res * res];
        let white_buf = WeightStore::upload_slice(self.dev.as_ref(), &white_rgb)?;
        let (sf_u_buf, _, _, _) = self.style_enc.forward(
            self.dev.as_ref(),
            &self.ops,
            &white_buf,
            1,
            res,
            &col_buf,
            &gemm_buf,
        )?;
        let sf_u_host = download_gpu_buf(self.dev.as_ref(), &self.ops, &sf_u_buf, sc * sh * sw)?;
        let s_hid_uncond_cpu = permute_single_chw_to_hwc(&sf_u_host, sc, sh * sw);

        let sc_u_pyr = self.content_enc.forward(
            self.dev.as_ref(),
            &self.ops,
            &white_buf,
            1,
            res,
            &col_buf,
            &gemm_buf,
        )?;
        let sc_uncond_cpu = average_pyramid_on_cpu(self.dev.as_ref(), &self.ops, &sc_u_pyr, 1)?;
        let c_uncond_cpu = sc_uncond_cpu.clone();

        let sr_style_emb =
            self.sr512
                .encode_style_mean(self.dev.as_ref(), &self.ops, refs_01, n_refs, res)?;

        self.style_bank = Some(CachedStyleBank {
            s_hid_cpu,
            s_hid_uncond_cpu,
            sc_mean_cpu,
            sc_uncond_cpu,
            c_uncond_cpu,
            sr_style_emb,
            _marker: std::marker::PhantomData,
        });
        Ok(())
    }

    /// Runs 12-step cached CFG `DPM-Solver++` on `content_rgb: [B, 3, 96, 96]` (in `[-1, 1]`),
    /// returning raw 96×96 grayscale `u8` images (`[B, 96, 96]`).
    ///
    /// Pass `x_init_override` (`[1, 3, 96, 96]`) to lock an exact external initial noise map (e.g.
    /// for PyTorch parity tests).
    ///
    /// # Errors
    ///
    /// Returns an error if [`Self::set_style_bank_u8`] has not been called or GPU dispatch fails.
    pub fn generate_raw96(
        &self,
        content_rgb: &[f32],
        batch: usize,
        gen_cfg: GenerateConfig,
        x_init_override: Option<&[f32]>,
    ) -> Result<Vec<u8>> {
        let bank = self.style_bank.as_ref().ok_or_else(|| {
            FontDiffuserError::InvalidArg("call set_style_bank_u8/f32 before generate".to_owned())
        })?;
        let res = self.cfg.resolution;
        let bs2 = batch * 2;
        let (col_buf, gemm_buf) = self.alloc_unet_scratch(bs2)?;

        // Precompute content features once outside the 12-step loop
        let c_buf = WeightStore::upload_slice(self.dev.as_ref(), content_rgb)?;
        let c_pyr_cond = self.content_enc.forward(
            self.dev.as_ref(),
            &self.ops,
            &c_buf,
            batch,
            res,
            &col_buf,
            &gemm_buf,
        )?;
        let c_cond_cpu = download_pyramid(self.dev.as_ref(), &self.ops, &c_pyr_cond, batch)?;

        // Concatenate [uncond_batch, cond_batch] tensors ONCE outside the DPM loop
        let style_hid_2 = build_batched_cfg_tensor(&bank.s_hid_uncond_cpu, &bank.s_hid_cpu, batch);
        let style_hid_2_gpu = WeightStore::upload_slice(self.dev.as_ref(), &style_hid_2)?;

        let mut c_pyr_2 = Vec::with_capacity(c_cond_cpu.len());
        let mut sc_pyr_2 = Vec::with_capacity(bank.sc_mean_cpu.len());
        for idx in 0..c_cond_cpu.len() {
            let (ref u_c, ch, h, w) = bank.c_uncond_cpu[idx];
            let (ref cc, _, _, _) = c_cond_cpu[idx];
            let mut cat_c = Vec::with_capacity(bs2 * ch * h * w);
            for _ in 0..batch {
                cat_c.extend_from_slice(u_c);
            }
            cat_c.extend_from_slice(cc);
            c_pyr_2.push((
                WeightStore::upload_slice(self.dev.as_ref(), &cat_c)?,
                ch,
                h,
                w,
            ));

            let (ref u_sc, _, _, _) = bank.sc_uncond_cpu[idx];
            let (ref c_sc, _, _, _) = bank.sc_mean_cpu[idx];
            let cat_sc = build_batched_cfg_tensor(u_sc, c_sc, batch);
            sc_pyr_2.push((
                WeightStore::upload_slice(self.dev.as_ref(), &cat_sc)?,
                ch,
                h,
                w,
            ));
        }

        // Initial noise `[B, 3, 96, 96]`
        let single_len = 3 * res * res;
        let mut x_t = if let Some(ov) = x_init_override {
            let mut v = Vec::with_capacity(batch * single_len);
            for _ in 0..batch {
                v.extend_from_slice(ov);
            }
            v
        } else if gen_cfg.shared_noise {
            let base_noise = deterministic_randn(single_len, gen_cfg.seed);
            let mut v = Vec::with_capacity(batch * single_len);
            for _ in 0..batch {
                v.extend_from_slice(&base_noise);
            }
            v
        } else {
            deterministic_randn(batch * single_len, gen_cfg.seed)
        };

        let ts = self.schedule.time_uniform_steps(gen_cfg.num_steps);
        let mut prev_x0: Option<Vec<f32>> = None;
        let mut prev_t: f64 = ts[0];
        let gs = gen_cfg.guidance_scale;

        for step in 0..gen_cfg.num_steps {
            let s = ts[step];
            let t_next = ts[step + 1];
            let t_disc = self.schedule.continuous_to_discrete_t(s);

            let mut x_2 = Vec::with_capacity(2 * x_t.len());
            x_2.extend_from_slice(&x_t);
            x_2.extend_from_slice(&x_t);
            let x_2_gpu = WeightStore::upload_slice(self.dev.as_ref(), &x_2)?;

            let eps_2_gpu = self.unet.forward(
                self.dev.as_ref(),
                &self.ops,
                &x_2_gpu,
                t_disc,
                &style_hid_2_gpu,
                &c_pyr_2,
                &sc_pyr_2,
                bs2,
                res,
                &col_buf,
                &gemm_buf,
            )?;
            let eps_2 = read_host_f32::<B>(&eps_2_gpu, 2 * x_t.len())?;
            let (eps_u, eps_c) = eps_2.split_at(x_t.len());
            let eps_cfg: Vec<f32> = eps_u
                .iter()
                .zip(eps_c.iter())
                .map(|(&u, &c)| u + gs * (c - u))
                .collect();

            let x0_cur = eps_to_x0(&x_t, &eps_cfg, &self.schedule, s);
            x_t = if let Some(ref x0_prev) = prev_x0 {
                dpmpp_second_multistep_update(
                    &x_t,
                    x0_prev,
                    &x0_cur,
                    &self.schedule,
                    prev_t,
                    s,
                    t_next,
                )
            } else {
                dpmpp_first_update(&x_t, &x0_cur, &self.schedule, s, t_next)
            };
            prev_x0 = Some(x0_cur);
            prev_t = s;
        }

        // Convert `[-1, 1]` 3-channel RGB -> grayscale `[0, 255]` u8
        let mut gray = Vec::with_capacity(batch * res * res);
        let hw = res * res;
        for b in 0..batch {
            let base = b * 3 * hw;
            for p in 0..hw {
                let r = (x_t[base + p].clamp(-1.0, 1.0) + 1.0) * 127.5;
                let g = (x_t[base + hw + p].clamp(-1.0, 1.0) + 1.0) * 127.5;
                let bl = (x_t[base + 2 * hw + p].clamp(-1.0, 1.0) + 1.0) * 127.5;
                let m = ((r + g + bl) / 3.0).round().clamp(0.0, 255.0) as u8;
                gray.push(m);
            }
        }
        Ok(gray)
    }

    /// Runs `UniversalBladeSR512` on raw 96×96 grayscale `u8` glyphs, returning `batch` vectors of
    /// `512 × 512` normalized SDF values in `[-1, 1]`.
    ///
    /// # Errors
    ///
    /// Returns an error if no style bank is cached or GPU dispatch fails.
    pub fn super_resolve_512(&self, raw96_u8: &[u8], batch: usize) -> Result<Vec<Vec<f32>>> {
        let bank = self.style_bank.as_ref().ok_or_else(|| {
            FontDiffuserError::InvalidArg(
                "call set_style_bank_u8/f32 before super_resolve_512".to_owned(),
            )
        })?;
        let res = self.cfg.resolution;
        let hw = res * res;
        let mut out = Vec::with_capacity(batch);
        for b in 0..batch {
            let low01: Vec<f32> = raw96_u8[b * hw..(b + 1) * hw]
                .iter()
                .map(|&v| f32::from(v) / 255.0)
                .collect();
            let sdf = self.sr512.forward_single(
                self.dev.as_ref(),
                &self.ops,
                &low01,
                &bank.sr_style_emb,
            )?;
            out.push(sdf);
        }
        Ok(out)
    }

    /// Allocates reusable `(im2col, gemm)` scratch buffers sized for UNet/encoders at `max_batch`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn alloc_unet_scratch(&self, max_batch: usize) -> Result<(B::Buffer, B::Buffer)> {
        // Worst-case UNet layer: up_blocks.3.resnets.0.conv1 (192->64 at 96x96, 3x3):
        // col = B * 9216 * 192 * 9 = B * 15.9M f32; gemm = B * 9216 * 192 = B * 1.77M f32.
        let col_elems = max_batch * 96 * 96 * 192 * 9;
        let gemm_elems = max_batch * 96 * 96 * 256;
        let col_buf = self.dev.alloc_buffer(col_elems * 4, Placement::Device)?;
        let gemm_buf = self.dev.alloc_buffer(gemm_elems * 4, Placement::Device)?;
        Ok((col_buf, gemm_buf))
    }
}

/// Converts grayscale `[B, H, W]` `u8` (`0..255`) into FontDiffuser normalized RGB `[-1, 1]` NCHW.
#[must_use]
pub fn u8_gray_to_norm_rgb_nchw(gray: &[u8], batch: usize, res: usize) -> Vec<f32> {
    let hw = res * res;
    let mut out = Vec::with_capacity(batch * 3 * hw);
    for b in 0..batch {
        let sl = &gray[b * hw..(b + 1) * hw];
        for _ in 0..3 {
            for &v in sl {
                out.push(f32::from(v) / 127.5 - 1.0);
            }
        }
    }
    out
}

fn read_host_f32<B: Backend>(buf: &B::Buffer, len: usize) -> Result<Vec<f32>> {
    let raw = buf.as_bytes()?;
    Ok(raw[..len * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

fn download_gpu_buf<B: Backend>(
    dev: &B,
    ops: &SharedVisionOps<B>,
    src: &B::Buffer,
    len: usize,
) -> Result<Vec<f32>> {
    let host = dev.alloc_buffer(len * 4, Placement::Host)?;
    let mut cmd = dev.begin_batch()?;
    ops.add_scaled_f32(&mut cmd, src.view(), src.view(), host.view(), len, 1.0, 0.0)?;
    cmd.commit_and_wait()?;
    read_host_f32::<B>(&host, len)
}

fn average_batch_nchw(data: &[f32], batch: usize, c: usize, hw: usize) -> Vec<f32> {
    let single = c * hw;
    let mut mean = vec![0.0_f32; single];
    let inv = 1.0 / (batch as f32);
    for b in 0..batch {
        let sl = &data[b * single..(b + 1) * single];
        for (dst, &v) in mean.iter_mut().zip(sl.iter()) {
            *dst += v * inv;
        }
    }
    mean
}

fn permute_single_chw_to_hwc(chw: &[f32], c: usize, hw: usize) -> Vec<f32> {
    let mut hwc = vec![0.0_f32; c * hw];
    for ch in 0..c {
        for p in 0..hw {
            hwc[p * c + ch] = chw[ch * hw + p];
        }
    }
    hwc
}

fn average_pyramid_on_cpu<B: Backend>(
    dev: &B,
    ops: &SharedVisionOps<B>,
    pyr: &ContentFeatures<B>,
    batch: usize,
) -> Result<Vec<CpuFeatureLevel>> {
    let mut out = Vec::with_capacity(pyr.pyramid.len());
    for (buf, c, h, w) in &pyr.pyramid {
        let host = download_gpu_buf(dev, ops, buf, batch * c * h * w)?;
        let mean = average_batch_nchw(&host, batch, *c, h * w);
        out.push((mean, *c, *h, *w));
    }
    Ok(out)
}

fn download_pyramid<B: Backend>(
    dev: &B,
    ops: &SharedVisionOps<B>,
    pyr: &ContentFeatures<B>,
    batch: usize,
) -> Result<Vec<CpuFeatureLevel>> {
    let mut out = Vec::with_capacity(pyr.pyramid.len());
    for (buf, c, h, w) in &pyr.pyramid {
        let host = download_gpu_buf(dev, ops, buf, batch * c * h * w)?;
        out.push((host, *c, *h, *w));
    }
    Ok(out)
}

fn build_batched_cfg_tensor(uncond_single: &[f32], cond_single: &[f32], batch: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(batch * (uncond_single.len() + cond_single.len()));
    for _ in 0..batch {
        out.extend_from_slice(uncond_single);
    }
    for _ in 0..batch {
        out.extend_from_slice(cond_single);
    }
    out
}
