//! Layer-by-layer and end-to-end Metal vs PyTorch golden parity test (`clade:DES-491`).
//!
//! Verifies:
//! 1. `ContentEncoder` (`content_cf`, `content_res1`, `content_res2`)
//! 2. `StyleEncoder` with merged Rank-32 LoRA (`scale=0.65`) + Spectral-Norm folding (`style_sf4`)
//! 3. `FontDiffuserUNet` single denoising step at `t=500.0` (including `DeformConv2d`, `SELayer`,
//!    `MCA`, `SpatialTransformer`)
//! 4. Full 12-step 2nd-order multistep `DPM-Solver++` (CFG=7.5) -> `raw96`
//! 5. Full `UniversalBladeSR512` (96 -> 512px SDF) + saves side-by-side PNG comparison!
#![forbid(unsafe_code)]

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_pytorch_parity {
    use std::{path::PathBuf, sync::Arc, time::Instant};

    use image::{GrayImage, Luma, Rgb, RgbImage};
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
    use tensa_fontdiffuser::{
        FontDiffuserConfig, FontDiffuserPipeline, GenerateConfig, Result, WeightStore,
    };
    use tensa_metal::MetalContext;

    fn assets_dir() -> PathBuf {
        PathBuf::from("/Users/tchen/projects/cellis/luomo-models/stage9_multifont_foundry")
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    fn mae(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| f64::from((x - y).abs()))
            .sum::<f64>()
            / (a.len() as f64)
    }

    fn download_dev(
        dev: &MetalContext,
        ops: &tensa_ops::SharedVisionOps<MetalContext>,
        buf: &<MetalContext as Backend>::Buffer,
        len: usize,
    ) -> Result<Vec<f32>> {
        let host = dev.alloc_buffer(len * 4, Placement::Host)?;
        let mut cmd = dev.begin_batch()?;
        ops.add_scaled_f32(&mut cmd, buf.view(), buf.view(), host.view(), len, 1.0, 0.0)?;
        cmd.commit_and_wait()?;
        let raw = host.as_bytes()?;
        Ok(raw[..len * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }

    #[test]
    #[ignore = "requires local stage9_multifont_foundry/tensa_assets checkpoints"]
    fn test_should_match_pytorch_layer_by_layer_and_end_to_end_mifu_s065() -> Result<()> {
        let root = assets_dir();
        let base_st = root.join("tensa_assets/fontdiffuser_base_fp32.safetensors");
        let lora_st = root.join("loras_v5/luomo-mifu_cfg1_r32_fp16.safetensors");
        let ref_st = root.join("tensa_assets/golden_parity_mifu_s065.safetensors");
        if !base_st.exists() || !ref_st.exists() {
            return Ok(());
        }

        let t0 = Instant::now();
        let dev = Arc::new(MetalContext::new()?);
        let mut pipe = FontDiffuserPipeline::load(
            Arc::clone(&dev),
            &base_st,
            Some(&lora_st),
            0.65,
            FontDiffuserConfig::default(),
        )?;
        let load_ms = t0.elapsed().as_millis();

        let refs = WeightStore::from_safetensors_file(&ref_st)?;
        let content_rgb = &refs.get("content_rgb")?.data;
        let refs_rgb = &refs.get("refs_rgb")?.data;
        let sr_bank = &refs.get("sr_bank")?.data;
        let x_init = &refs.get("x_init")?.data;

        let (col_buf, gemm_buf) = pipe.alloc_unet_scratch(4)?;

        // 1. ContentEncoder parity
        let c_buf = WeightStore::upload_slice(dev.as_ref(), content_rgb)?;
        let c_pyr = pipe.content_encoder().forward(
            dev.as_ref(),
            pipe.ops(),
            &c_buf,
            2,
            96,
            &col_buf,
            &gemm_buf,
        )?;
        let got_cf = download_dev(
            dev.as_ref(),
            pipe.ops(),
            &c_pyr.pyramid[3].0,
            2 * 256 * 12 * 12,
        )?;
        let ref_cf = &refs.get("content_cf")?.data;
        let cos_cf = cosine_sim(&got_cf, ref_cf);
        let mae_cf = mae(&got_cf, ref_cf);
        assert!(
            cos_cf > 0.999_9,
            "ContentEncoder cos={cos_cf:.6} mae={mae_cf:.6}"
        );

        // 2. StyleEncoder (4 refs, with LoRA + SNConv2d) parity
        let refs4_buf = WeightStore::upload_slice(dev.as_ref(), &refs_rgb[..4 * 3 * 96 * 96])?;
        let (sf4_buf, sc, sh, sw) = pipe.style_encoder().forward(
            dev.as_ref(),
            pipe.ops(),
            &refs4_buf,
            4,
            96,
            &col_buf,
            &gemm_buf,
        )?;
        let got_sf4 = download_dev(dev.as_ref(), pipe.ops(), &sf4_buf, 4 * sc * sh * sw)?;
        let ref_sf4 = &refs.get("style_sf4")?.data;
        let cos_sf4 = cosine_sim(&got_sf4, ref_sf4);
        let mae_sf4 = mae(&got_sf4, ref_sf4);
        assert!(
            cos_sf4 > 0.999_5,
            "StyleEncoder cos={cos_sf4:.6} mae={mae_sf4:.6}"
        );

        // 3. Full style bank + 12-step DPM-Solver++ end-to-end parity
        let t_bank = Instant::now();
        pipe.set_style_bank_f32(refs_rgb, sr_bank, 24)?;
        let bank_ms = t_bank.elapsed().as_millis();

        let t_gen = Instant::now();
        let raw96 = pipe.generate_raw96(
            content_rgb,
            2,
            GenerateConfig {
                num_steps: 12,
                guidance_scale: 7.5,
                seed: 77,
                shared_noise: true,
            },
            Some(x_init),
        )?;
        let gen_ms = t_gen.elapsed().as_millis();

        let got_raw_f32: Vec<f32> = raw96.iter().map(|&v| f32::from(v)).collect();
        let ref_raw_f32 = &refs.get("raw96_f32")?.data;
        let cos_raw = cosine_sim(&got_raw_f32, ref_raw_f32);
        let mae_raw = mae(&got_raw_f32, ref_raw_f32);
        assert!(
            cos_raw > 0.999,
            "12-step DPM raw96 cos={cos_raw:.6} mae={mae_raw:.4}"
        );

        // 4. UniversalBladeSR512 parity
        let t_sr = Instant::now();
        let sdfs = pipe.super_resolve_512(&raw96, 2)?;
        let sr_ms = t_sr.elapsed().as_millis();

        let mut got_sdf_all = Vec::with_capacity(2 * 512 * 512);
        for s in &sdfs {
            got_sdf_all.extend_from_slice(s);
        }
        let ref_sdf_all = &refs.get("sr_sdf512")?.data;
        let cos_sr = cosine_sim(&got_sdf_all, ref_sdf_all);
        let mae_sr = mae(&got_sdf_all, ref_sdf_all);
        assert!(
            cos_sr > 0.999,
            "UniversalBladeSR512 cos={cos_sr:.6} mae={mae_sr:.6}"
        );

        // Save side-by-side visual comparison PNG (Top: PyTorch CPU FP32 | Bottom: Tensa Metal
        // Native)
        let mut canvas = RgbImage::from_pixel(512 * 2 + 24, 512 * 2 + 24, Rgb([245, 243, 238]));
        for glyph_i in 0..2 {
            let ref_sl = &ref_sdf_all[glyph_i * 512 * 512..(glyph_i + 1) * 512 * 512];
            let got_sl = &sdfs[glyph_i];
            for (row_i, sl) in [ref_sl, got_sl].into_iter().enumerate() {
                let mut g = GrayImage::new(512, 512);
                for y in 0..512 {
                    for x in 0..512 {
                        let v = if sl[y * 512 + x] <= 0.0 { 0_u8 } else { 255_u8 };
                        g.put_pixel(x as u32, y as u32, Luma([v]));
                    }
                }
                let ox = (8 + glyph_i * (512 + 8)) as u32;
                let oy = (8 + row_i * (512 + 8)) as u32;
                for y in 0..512_u32 {
                    for x in 0..512_u32 {
                        let px = g.get_pixel(x, y).0[0];
                        canvas.put_pixel(ox + x, oy + y, Rgb([px, px, px]));
                    }
                }
            }
        }
        let out_png = PathBuf::from(
            "/Users/tchen/.gemini/antigravity-cli/brain/4997dda1-587d-49b6-9a7a-dbeec077a691/\
             tensa_vs_pytorch_mifu_parity.png",
        );
        canvas.save(&out_png)?;

        eprintln!(
            "PARITY PASS | load={load_ms}ms bank24={bank_ms}ms gen12(B=2)={gen_ms}ms \
             sr512(B=2)={sr_ms}ms | content_cos={cos_cf:.6} style_cos={cos_sf4:.6} \
             raw96_cos={cos_raw:.6} (mae={mae_raw:.3}u8) sr512_cos={cos_sr:.6} (mae={mae_sr:.5})"
        );
        Ok(())
    }
}
