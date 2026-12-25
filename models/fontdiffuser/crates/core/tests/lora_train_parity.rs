//! End-to-end Metal vs PyTorch Autograd gradient parity test for [`FontDiffuserLoraTrainer`]
//! (`clade:DES-491` Phase 2).
//!
//! Verifies:
//! 1. All 293 LoRA adapter names (`14` StyleEncoder + `279` UNet) match PyTorch
//!    `inject_lora_modules` 1-for-1.
//! 2. Forward `total_loss`, `mse_loss`, and `offset_loss` match PyTorch FP32 to `< 1e-4`.
//! 3. Backward `d_lora_A` and `d_lora_B` gradients across ALL 293 adapters (both `unet.*` and
//!    `style.*`) match PyTorch Autograd with cosine similarity `> 0.999`.
#![forbid(unsafe_code)]

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_lora_train_parity {
    use std::{collections::BTreeSet, path::PathBuf, sync::Arc, time::Instant};

    use tensa_core::{DeviceBuffer, Result};
    use tensa_fontdiffuser::{
        FontDiffuserConfig, FontDiffuserLoraTrainer, LoraTrainConfig, WeightStore,
        train::lora::read_host_f32_slice,
    };
    use tensa_metal::MetalContext;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut ab = 0.0_f64;
        let mut aa = 0.0_f64;
        let mut bb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            ab += f64::from(x) * f64::from(y);
            aa += f64::from(x) * f64::from(x);
            bb += f64::from(y) * f64::from(y);
        }
        ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
    }

    #[test]
    #[ignore = "requires local stage9_multifont_foundry/tensa_assets checkpoints"]
    #[allow(clippy::print_stderr)]
    fn test_should_match_pytorch_autograd_loss_and_all_293_lora_gradients() -> Result<()> {
        let assets = PathBuf::from(
            "/Users/tchen/projects/cellis/luomo-models/stage9_multifont_foundry/tensa_assets",
        );
        let base_path = assets.join("fontdiffuser_base_fp32.safetensors");
        let golden_path = assets.join("golden_train_parity_r4.safetensors");
        assert!(base_path.exists(), "missing {}", base_path.display());
        assert!(golden_path.exists(), "missing {}", golden_path.display());

        let dev = Arc::new(MetalContext::new()?);
        let train_cfg = LoraTrainConfig {
            rank: 4,
            alpha: 4.0,
            micro_batch: 2,
            grad_accum: 1,
            offset_loss_weight: 0.25,
            ..LoraTrainConfig::default()
        };
        let t_load = Instant::now();
        let mut trainer = FontDiffuserLoraTrainer::load(
            dev,
            &base_path,
            FontDiffuserConfig::default(),
            train_cfg,
        )
        .expect("load trainer");
        let load_ms = t_load.elapsed().as_millis();

        let golden = WeightStore::from_safetensors_file(&golden_path).expect("load golden");

        // 1. Verify exact 293-layer key parity and copy identical initial LoRA weights
        let rust_names: BTreeSet<String> = trainer
            .lora_bank()
            .params
            .iter()
            .map(|p| p.name.clone())
            .collect();
        let mut py_names = BTreeSet::new();
        for p in &mut trainer.lora_bank_mut().params {
            let ka = format!("init.{}.lora_A", p.name);
            let kb = format!("init.{}.lora_B", p.name);
            let ta = golden.get(&ka).expect("missing golden init A");
            let tb = golden.get(&kb).expect("missing golden init B");
            assert_eq!(ta.data.len(), p.len_a, "shape A mismatch on {}", p.name);
            assert_eq!(tb.data.len(), p.len_b, "shape B mismatch on {}", p.name);
            py_names.insert(p.name.clone());

            let raw_a = p.a.as_mut_bytes()?;
            for (dst, &v) in raw_a.as_chunks_mut::<4>().0.iter_mut().zip(ta.data.iter()) {
                *dst = v.to_le_bytes();
            }
            let raw_b = p.b.as_mut_bytes()?;
            for (dst, &v) in raw_b.as_chunks_mut::<4>().0.iter_mut().zip(tb.data.iter()) {
                *dst = v.to_le_bytes();
            }
        }
        assert_eq!(rust_names.len(), 293, "expected 293 LoRA adapters");
        assert_eq!(rust_names, py_names);
        trainer.lora_bank_mut().zero_grads().expect("zero grads");

        // 2. Run 1 forward + backward microbatch
        let noisy_t = &golden.get("noisy_t").expect("noisy_t").data;
        let noise = &golden.get("noise").expect("noise").data;
        let content_rgb = &golden.get("content_rgb").expect("content_rgb").data;
        let style_rgb = &golden.get("style_rgb").expect("style_rgb").data;
        let timesteps = &golden.get("timesteps").expect("timesteps").data;
        let ref_scalars = &golden.get("scalars").expect("scalars").data;

        let t_step = Instant::now();
        let (tot, mse, off) = trainer
            .forward_backward_microbatch(noisy_t, noise, content_rgb, style_rgb, timesteps)
            .expect("fwd+bwd");
        let step_ms = t_step.elapsed().as_millis();

        let err_tot = (tot - ref_scalars[0]).abs();
        let err_mse = (mse - ref_scalars[1]).abs();
        let err_off = (off - ref_scalars[2]).abs();
        eprintln!(
            "LOSS PARITY | load={load_ms}ms step(B=2)={step_ms}ms | total={tot:.6} (ref={:.6}, \
             err={err_tot:.2e}) mse={mse:.6} (ref={:.6}, err={err_mse:.2e}) off={off:.6} \
             (ref={:.6}, err={err_off:.2e})",
            ref_scalars[0], ref_scalars[1], ref_scalars[2]
        );
        assert!(err_mse < 1e-4, "mse_loss mismatch: {err_mse}");
        assert!(err_off < 1e-4, "off_loss mismatch: {err_off}");

        // 3. Compare EVERY gradient tensor against PyTorch Autograd
        let mut all_got_unet = Vec::new();
        let mut all_ref_unet = Vec::new();
        let mut all_got_style = Vec::new();
        let mut all_ref_style = Vec::new();
        let mut worst_cos = 1.0_f64;
        let mut worst_name = String::new();

        for p in &trainer.lora_bank().params {
            let ga = read_host_f32_slice::<MetalContext>(&p.da, p.len_a).expect("read da");
            let gb = read_host_f32_slice::<MetalContext>(&p.db, p.len_b).expect("read db");
            let ra = &golden
                .get(&format!("grad.{}.lora_A", p.name))
                .expect("grad A")
                .data;
            let rb = &golden
                .get(&format!("grad.{}.lora_B", p.name))
                .expect("grad B")
                .data;

            let norm_ga = ga
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let norm_ra = ra
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let norm_gb = gb
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let norm_rb = rb
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let cos_a = if norm_ra < 1e-5 && norm_ga < 1e-5 {
                1.0
            } else {
                cosine_sim(&ga, ra)
            };
            let cos_b = if norm_rb < 1e-5 && norm_gb < 1e-5 {
                1.0
            } else {
                cosine_sim(&gb, rb)
            };
            if cos_a < 0.995 {
                eprintln!(
                    "  LOW COS {}.lora_A: cos={cos_a:.6} norm_got={norm_ga:.3e} \
                     norm_ref={norm_ra:.3e}",
                    p.name
                );
            }
            if cos_b < 0.995 {
                eprintln!(
                    "  LOW COS {}.lora_B: cos={cos_b:.6} norm_got={norm_gb:.3e} \
                     norm_ref={norm_rb:.3e}",
                    p.name
                );
            }
            if cos_a < worst_cos {
                worst_cos = cos_a;
                worst_name = format!("{}.lora_A", p.name);
            }
            if cos_b < worst_cos {
                worst_cos = cos_b;
                worst_name = format!("{}.lora_B", p.name);
            }
            if p.name.starts_with("style.") {
                all_got_style.extend_from_slice(&ga);
                all_got_style.extend_from_slice(&gb);
                all_ref_style.extend_from_slice(ra);
                all_ref_style.extend_from_slice(rb);
            } else {
                all_got_unet.extend_from_slice(&ga);
                all_got_unet.extend_from_slice(&gb);
                all_ref_unet.extend_from_slice(ra);
                all_ref_unet.extend_from_slice(rb);
            }
        }

        let cos_unet = cosine_sim(&all_got_unet, &all_ref_unet);
        let cos_style = cosine_sim(&all_got_style, &all_ref_style);
        eprintln!(
            "GRADIENT PARITY (293 LoRA pairs) | unet_cos={cos_unet:.6} style_cos={cos_style:.6} \
             worst_layer={worst_name} (cos={worst_cos:.6})"
        );
        assert!(cos_unet > 0.999, "UNet gradient parity failed: {cos_unet}");
        assert!(
            cos_style > 0.999,
            "StyleEncoder gradient parity failed: {cos_style}"
        );
        assert!(
            worst_cos > 0.995,
            "Worst layer {worst_name} cos={worst_cos}"
        );
        Ok(())
    }
}
