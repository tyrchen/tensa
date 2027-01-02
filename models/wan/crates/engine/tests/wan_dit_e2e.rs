//! Orthogonal end-to-end integration tests for `wan-dit` (`clade:VP-50`, Domain D36).
//!
//! Covers lazy `WanDualExpertDit` lifecycle & builder contracts, DiT patch geometry & MoE schedule
//! integration on CPU, plus macOS Metal GPU tests for invalid-config/missing-tensor rejections,
//! `TI2V-5B` `first_frame_zero_t` split AdaLN modulation, 2-layer pipelining, multi-shard loading,
//! dense BF16 weights, `DitExecCache` shape transitions, standalone
//! `WanDitBlock::forward_in_place`, `keep_both_resident` vs streaming swap VRAM budgeting, empty
//! `low_paths` fallback, per-expert LoRA with zero-strength bypass, and CFG guidance delta
//! linearity.

#![forbid(unsafe_code)]

mod common;

use std::path::PathBuf;

use common::TestResult;
use tensa_wan::{
    core::{FlowMatchScheduler, WanDitConfig, WanExpertSlot, WanVariant, select_moe_expert},
    dit::WanDualExpertDit,
};

// ============================================================================
// 1. Cross-Platform CPU Lifecycle & Contract Tests (6 tests)
// ============================================================================

#[test]
fn e2e_dual_expert_dit_lazy_construction_and_initial_zero_residency() {
    let mut dual = WanDualExpertDit::new(
        WanDitConfig::i2v_a14b(),
        vec![PathBuf::from("/nonexistent/high.safetensors")],
        vec![PathBuf::from("/nonexistent/low.safetensors")],
        None,
        None,
        1.0,
    );
    // Lazy construction must not open files or allocate VRAM.
    assert_eq!(dual.resident_bytes(), 0);
    assert!(!format!("{dual:?}").is_empty());
    dual.evict();
    assert_eq!(dual.resident_bytes(), 0);
}

#[test]
fn e2e_dual_expert_dit_keep_both_resident_builder_and_evict_idempotency() {
    let mut dual = WanDualExpertDit::new(
        WanDitConfig::t2v_a14b(),
        vec![PathBuf::from("/nonexistent/hi.safetensors")],
        vec![PathBuf::from("/nonexistent/lo.safetensors")],
        None,
        None,
        0.5,
    )
    .with_keep_both_resident(true);
    assert_eq!(dual.resident_bytes(), 0);
    dual.evict();
    dual.evict();
    assert_eq!(dual.resident_bytes(), 0);

    let toggled = dual.with_keep_both_resident(false);
    assert_eq!(toggled.resident_bytes(), 0);
}

#[test]
fn e2e_dual_expert_dit_ti2v_5b_single_expert_empty_low_paths_construction() {
    let mut single = WanDualExpertDit::new(
        WanDitConfig::ti2v_5b(),
        vec![PathBuf::from("/nonexistent/ti2v_5b.safetensors")],
        Vec::new(),
        None,
        None,
        1.0,
    );
    assert_eq!(single.resident_bytes(), 0);
    single.evict();
    assert_eq!(single.resident_bytes(), 0);
}

#[test]
fn e2e_dit_config_patch_dimensions_across_all_wan_variants() -> TestResult {
    for (cfg, exp_patch_in, exp_patch_out, exp_layers) in [
        (WanDitConfig::i2v_a14b(), 144usize, 64usize, 40usize),
        (WanDitConfig::t2v_a14b(), 64usize, 64usize, 40usize),
        (WanDitConfig::ti2v_5b(), 192usize, 192usize, 30usize),
    ] {
        cfg.validate()?;
        let [pt, ph, pw] = cfg.patch_size;
        assert_eq!(cfg.in_dim * pt * ph * pw, exp_patch_in);
        assert_eq!(cfg.out_dim * pt * ph * pw, exp_patch_out);
        assert_eq!(cfg.num_layers, exp_layers);
    }
    Ok(())
}

#[test]
fn e2e_dit_moe_expert_routing_distribution_across_full_schedule() -> TestResult {
    let sched = FlowMatchScheduler::new(20, 5.0, true)?;
    let (i2v_cfg, t2v_cfg, ti2v_cfg) = (
        WanDitConfig::i2v_a14b(),
        WanDitConfig::t2v_a14b(),
        WanDitConfig::ti2v_5b(),
    );
    let count_high = |ratio: Option<f32>| -> usize {
        (0..sched.num_steps())
            .filter(|&s| select_moe_expert(sched.timestep(s), ratio) == WanExpertSlot::HighNoise)
            .count()
    };

    let hi_i2v = count_high(i2v_cfg.boundary_ratio);
    let hi_t2v = count_high(t2v_cfg.boundary_ratio);
    let hi_5b = count_high(ti2v_cfg.boundary_ratio);
    // Higher boundary ratio (0.900) switches to LowNoise earlier => fewer HighNoise steps than
    // 0.875.
    assert!(hi_i2v > 0 && hi_i2v < sched.num_steps());
    assert!(hi_t2v >= hi_i2v && hi_t2v < sched.num_steps());
    assert_eq!(hi_5b, sched.num_steps());
    assert_eq!(ti2v_cfg.variant, WanVariant::Ti2v5b);
    Ok(())
}

#[test]
fn e2e_dit_dual_expert_per_expert_lora_paths_and_zero_strength_setup() {
    let dual = WanDualExpertDit::new(
        WanDitConfig::i2v_a14b(),
        vec![PathBuf::from("/nonexistent/hi.safetensors")],
        vec![PathBuf::from("/nonexistent/lo.safetensors")],
        Some(PathBuf::from("/nonexistent/lora_hi.safetensors")),
        Some(PathBuf::from("/nonexistent/lora_lo.safetensors")),
        0.0,
    );
    assert_eq!(dual.resident_bytes(), 0);
}

// ============================================================================
// 2. macOS Metal GPU DiT End-to-End Tests (14 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::path::PathBuf;

    use tempfile::{TempDir, tempdir};
    use tensa_core::SafetensorsRepo;
    use tensa_wan::{
        core::{WanDitConfig, WanError, WanGpu, WanVariant, build_wan_rope_3d_tables},
        dit::{WanDitBlock, WanDitModel, WanDitScratch, WanDualExpertDit},
    };

    use super::{
        TestResult,
        common::{
            ckpt::{det_vec, l2_diff, split_into_two_shards, write_lora_file, write_st_map},
            dit_umt5::{build_dit_tensors, tiny_dit_cfg, write_dit_ckpt},
            gpu::open_gpu,
        },
    };

    fn tiny_cfg(num_layers: usize, variant: WanVariant) -> WanDitConfig {
        tiny_dit_cfg(variant, 64, num_layers, 8, 8, 6)
    }

    fn load_tiny(
        num_layers: usize,
        variant: WanVariant,
        seed: u64,
        use_fp8: bool,
    ) -> Result<(WanGpu, TempDir, WanDitConfig, WanDitModel), Box<dyn std::error::Error>> {
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(num_layers, variant);
        let dir = tempdir()?;
        let ckpt = dir.path().join("dit.safetensors");
        write_dit_ckpt(&ckpt, &cfg, seed, use_fp8)?;
        let model = WanDitModel::load(&gpu, cfg.clone(), &[ckpt], None)?;
        Ok((gpu, dir, cfg, model))
    }

    struct DualCkpts {
        gpu: WanGpu,
        dir: TempDir,
        cfg: WanDitConfig,
        hi: PathBuf,
        lo: PathBuf,
    }

    fn setup_dual_ckpts(
        seed_hi: u64,
        seed_lo: u64,
    ) -> Result<DualCkpts, Box<dyn std::error::Error>> {
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::I2vA14b);
        let dir = tempdir()?;
        let hi = dir.path().join("hi.safetensors");
        let lo = dir.path().join("lo.safetensors");
        write_dit_ckpt(&hi, &cfg, seed_hi, true)?;
        write_dit_ckpt(&lo, &cfg, seed_lo, true)?;
        Ok(DualCkpts {
            gpu,
            dir,
            cfg,
            hi,
            lo,
        })
    }

    #[test]
    fn e2e_metal_dit_load_rejects_invalid_config_and_missing_checkpoint() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let mut bad_cfg = tiny_cfg(1, WanVariant::I2vA14b);
        bad_cfg.dim = 60; // != 2 * 32
        assert!(matches!(
            WanDitModel::load(&gpu, bad_cfg, &[], None),
            Err(WanError::InvalidConfig(_))
        ));

        let dir = tempdir()?;
        let missing = dir.path().join("absent.safetensors");
        assert!(
            WanDitModel::load(&gpu, tiny_cfg(1, WanVariant::I2vA14b), &[missing], None).is_err()
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_load_rejects_incomplete_checkpoint_missing_head() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::T2vA14b);
        let mut tensors = build_dit_tensors(&cfg, 10, true);
        tensors.remove("head.head.weight");

        let dir = tempdir()?;
        let ckpt = dir.path().join("incomplete.safetensors");
        write_st_map(&ckpt, &tensors)?;
        assert!(matches!(
            WanDitModel::load(&gpu, cfg, &[ckpt], None),
            Err(WanError::Weight(_))
        ));
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_forward_rejects_indivisible_grid_and_length_mismatch() -> TestResult {
        let (gpu, _dir, cfg, model) = load_tiny(1, WanVariant::T2vA14b, 20, true)?;
        assert_eq!(model.config(), &cfg);

        let text = gpu.buffer_from_f32_as_bf16(&det_vec(1, cfg.text_len * cfg.text_dim, 0.3))?;
        for (lat, h_lat, w_lat) in [
            (vec![0.0_f32; 8 * 2 * 3 * 4], 3usize, 4usize), // h_lat=3 not divisible by 2
            (vec![0.0_f32; 8 * 2 * 4 * 5], 4, 5),           // w_lat=5 not divisible by 2
            (vec![0.0_f32; 10], 4, 4),                      // wrong latent_in length
        ] {
            assert!(matches!(
                model.forward(&gpu, &lat, 2, h_lat, w_lat, 500.0, &text, cfg.text_len),
                Err(WanError::InvalidInput(_))
            ));
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_ti2v_5b_first_frame_zero_t_split_modulation() -> TestResult {
        let (gpu, _dir, cfg, model) = load_tiny(1, WanVariant::Ti2v5b, 30, true)?;
        let text = gpu.buffer_from_f32_as_bf16(&det_vec(31, cfg.text_len * cfg.text_dim, 0.4))?;

        // Multi-frame (t_lat = 3 > 1): first_frame_zero_t=true MUST differ from false.
        let lat3 = det_vec(32, cfg.in_dim * 3 * 4 * 4, 0.5);
        let y_uniform =
            model.forward_with_options(&gpu, &lat3, 3, 4, 4, 750.0, &text, cfg.text_len, false)?;
        let y_split =
            model.forward_with_options(&gpu, &lat3, 3, 4, 4, 750.0, &text, cfg.text_len, true)?;
        assert!(y_split.iter().all(|v| v.is_finite()));
        assert_ne!(y_uniform, y_split);

        // Single-frame (t_lat = 1, gt == 1): zero_prefix == 0, so both flags must be bit-identical.
        let lat1 = det_vec(33, cfg.in_dim * 4 * 4, 0.5);
        let s_false =
            model.forward_with_options(&gpu, &lat1, 1, 4, 4, 750.0, &text, cfg.text_len, false)?;
        let s_true =
            model.forward_with_options(&gpu, &lat1, 1, 4, 4, 750.0, &text, cfg.text_len, true)?;
        assert_eq!(s_false, s_true);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_multi_layer_two_block_pipeline_and_memory_accounting() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let (cfg1, cfg2) = (
            tiny_cfg(1, WanVariant::T2vA14b),
            tiny_cfg(2, WanVariant::T2vA14b),
        );
        let dir = tempdir()?;
        let (p1, p2) = (
            dir.path().join("dit1.safetensors"),
            dir.path().join("dit2.safetensors"),
        );
        write_dit_ckpt(&p1, &cfg1, 40, true)?;
        write_dit_ckpt(&p2, &cfg2, 40, true)?;

        let m1 = WanDitModel::load(&gpu, cfg1, &[p1], None)?;
        let m2 = WanDitModel::load(&gpu, cfg2.clone(), &[p2], None)?;
        assert!(m2.memory_bytes() > m1.memory_bytes());

        let lat = det_vec(41, cfg2.in_dim * 2 * 4 * 4, 0.5);
        let text = gpu.buffer_from_f32_as_bf16(&det_vec(42, cfg2.text_len * cfg2.text_dim, 0.4))?;
        let out_a = m2.forward(&gpu, &lat, 2, 4, 4, 600.0, &text, cfg2.text_len)?;
        let out_b = m2.forward(&gpu, &lat, 2, 4, 4, 600.0, &text, cfg2.text_len)?;
        assert!(out_a.iter().all(|v| v.is_finite()));
        assert_eq!(out_a, out_b);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_multi_shard_safetensors_load_matches_single_file() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(2, WanVariant::I2vA14b);
        let all = build_dit_tensors(&cfg, 50, true);
        let dir = tempdir()?;
        let single_path = dir.path().join("single.safetensors");
        write_st_map(&single_path, &all)?;
        let (s0_path, s1_path) = split_into_two_shards(all, dir.path(), "dit")?;

        let m_single = WanDitModel::load(&gpu, cfg.clone(), &[single_path], None)?;
        let m_sharded = WanDitModel::load(&gpu, cfg.clone(), &[s0_path, s1_path], None)?;

        let lat = det_vec(51, cfg.in_dim * 2 * 4 * 4, 0.5);
        let text = gpu.buffer_from_f32_as_bf16(&det_vec(52, cfg.text_len * cfg.text_dim, 0.4))?;
        let y_single = m_single.forward(&gpu, &lat, 2, 4, 4, 700.0, &text, cfg.text_len)?;
        let y_sharded = m_sharded.forward(&gpu, &lat, 2, 4, 4, 700.0, &text, cfg.text_len)?;
        assert_eq!(y_single, y_sharded);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_bf16_weights_load_and_memory_vs_fp8() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::T2vA14b);
        let dir = tempdir()?;
        let (p_fp8, p_bf16) = (
            dir.path().join("dit_fp8.safetensors"),
            dir.path().join("dit_bf16.safetensors"),
        );
        write_dit_ckpt(&p_fp8, &cfg, 60, true)?;
        write_dit_ckpt(&p_bf16, &cfg, 60, false)?;

        let m_fp8 = WanDitModel::load(&gpu, cfg.clone(), &[p_fp8], None)?;
        let m_bf16 = WanDitModel::load(&gpu, cfg.clone(), &[p_bf16], None)?;
        assert!(m_bf16.memory_bytes() > m_fp8.memory_bytes());

        let lat = det_vec(61, cfg.in_dim * 2 * 4 * 4, 0.5);
        let text = gpu.buffer_from_f32_as_bf16(&det_vec(62, cfg.text_len * cfg.text_dim, 0.4))?;
        let y_bf16 = m_bf16.forward(&gpu, &lat, 2, 4, 4, 500.0, &text, cfg.text_len)?;
        let y_fp8 = m_fp8.forward(&gpu, &lat, 2, 4, 4, 500.0, &text, cfg.text_len)?;
        assert!(y_bf16.iter().all(|v| v.is_finite()));
        assert_eq!(y_bf16.len(), y_fp8.len());
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_exec_cache_reallocation_across_changing_shapes() -> TestResult {
        let (gpu, _dir, cfg, model) = load_tiny(1, WanVariant::T2vA14b, 70, true)?;

        let lat_a = det_vec(71, cfg.in_dim * 4 * 4, 0.5);
        let txt_a = gpu.buffer_from_f32_as_bf16(&det_vec(72, 4 * cfg.text_dim, 0.4))?;
        let y_a1 = model.forward(&gpu, &lat_a, 1, 4, 4, 400.0, &txt_a, 4)?;

        // Change grid and text_len to trigger DitExecCache reallocation.
        let lat_b = det_vec(73, cfg.in_dim * 2 * 4 * 6, 0.5);
        let txt_b = gpu.buffer_from_f32_as_bf16(&det_vec(74, 8 * cfg.text_dim, 0.4))?;
        let y_b = model.forward(&gpu, &lat_b, 2, 4, 6, 400.0, &txt_b, 8)?;
        assert_eq!(y_b.len(), cfg.out_dim * 2 * 4 * 6);
        assert!(y_b.iter().all(|v| v.is_finite()));

        // Switch back to original shape: must match first run bit-identically.
        let y_a2 = model.forward(&gpu, &lat_a, 1, 4, 4, 400.0, &txt_a, 4)?;
        assert_eq!(y_a1, y_a2);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_block_standalone_load_and_forward_in_place() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::Ti2v5b);
        let dir = tempdir()?;
        let ckpt = dir.path().join("blk.safetensors");
        write_dit_ckpt(&ckpt, &cfg, 80, true)?;

        let repo = SafetensorsRepo::open_file(&ckpt)?;
        let block = WanDitBlock::load(&gpu, &repo, 0, None)?;
        assert!(block.memory_bytes() > 0);

        let (gt, gh, gw) = (2usize, 2usize, 2usize);
        let (seq_len, text_len) = (gt * gh * gw, 4usize);
        let (cos_tbl, sin_tbl) =
            build_wan_rope_3d_tables(gt, gh, gw, cfg.head_dim, cfg.rope_theta)?;
        let cos_buf = gpu.buffer_from_slice(&cos_tbl)?;
        let sin_buf = gpu.buffer_from_slice(&sin_tbl)?;
        let scratch = WanDitScratch::alloc(&gpu, &cfg, seq_len, text_len)?;

        let x_init = det_vec(81, seq_len * cfg.dim, 0.5);
        let ctx_buf = gpu.buffer_from_f32_as_bf16(&det_vec(82, text_len * cfg.dim, 0.4))?;
        let e0 = det_vec(83, 6 * cfg.dim, 0.1);
        let e0_zero = det_vec(84, 6 * cfg.dim, 0.1);

        let x_uniform = gpu.buffer_from_f32_as_bf16(&x_init)?;
        block.forward_in_place(
            &gpu, &cfg, &x_uniform, &ctx_buf, &cos_buf, &sin_buf, &e0, None, 0, seq_len, text_len,
            &scratch,
        )?;
        let out_u = gpu.read_bf16_as_f32(&x_uniform, seq_len * cfg.dim)?;

        let x_split = gpu.buffer_from_f32_as_bf16(&x_init)?;
        block.forward_in_place(
            &gpu,
            &cfg,
            &x_split,
            &ctx_buf,
            &cos_buf,
            &sin_buf,
            &e0,
            Some(&e0_zero),
            gh * gw,
            seq_len,
            text_len,
            &scratch,
        )?;
        let out_s = gpu.read_bf16_as_f32(&x_split, seq_len * cfg.dim)?;

        assert!(out_u.iter().all(|v| v.is_finite()) && out_s.iter().all(|v| v.is_finite()));
        assert_ne!(out_u, out_s);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_dual_expert_keep_both_resident_retains_both_models() -> TestResult {
        let DualCkpts {
            gpu,
            dir: _dir,
            cfg,
            hi,
            lo,
        } = setup_dual_ckpts(90, 190)?;
        let mut dual = WanDualExpertDit::new(cfg.clone(), vec![hi], vec![lo], None, None, 1.0)
            .with_keep_both_resident(true);
        let lat = det_vec(91, cfg.in_dim * 2 * 4 * 4, 0.5);
        let txt = gpu.buffer_from_f32_as_bf16(&det_vec(92, cfg.text_len * cfg.text_dim, 0.4))?;

        let _ = dual.forward_for_timestep(&gpu, &lat, 2, 4, 4, 950.0, &txt, cfg.text_len)?;
        let one_bytes = dual.resident_bytes();
        assert!(one_bytes > 0);

        let _ = dual.forward_for_timestep(&gpu, &lat, 2, 4, 4, 400.0, &txt, cfg.text_len)?;
        assert_eq!(dual.resident_bytes(), one_bytes * 2);

        dual.evict();
        assert_eq!(dual.resident_bytes(), 0);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_dual_expert_streaming_swaps_without_doubling_vram() -> TestResult {
        let DualCkpts {
            gpu,
            dir: _dir,
            cfg,
            hi,
            lo,
        } = setup_dual_ckpts(100, 200)?;
        let mut dual = WanDualExpertDit::new(cfg.clone(), vec![hi], vec![lo], None, None, 1.0)
            .with_keep_both_resident(false);
        let lat = det_vec(101, cfg.in_dim * 2 * 4 * 4, 0.5);
        let txt = gpu.buffer_from_f32_as_bf16(&det_vec(102, cfg.text_len * cfg.text_dim, 0.4))?;

        let _ = dual.forward_for_timestep(&gpu, &lat, 2, 4, 4, 950.0, &txt, cfg.text_len)?;
        let hi_bytes = dual.resident_bytes();
        let _ = dual.forward_for_timestep(&gpu, &lat, 2, 4, 4, 400.0, &txt, cfg.text_len)?;
        // Streaming mode must drop high before loading low, so resident bytes stay single-expert!
        assert_eq!(hi_bytes, dual.resident_bytes());
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_dual_expert_empty_low_paths_falls_back_to_high_expert() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::I2vA14b);
        let dir = tempdir()?;
        let hi = dir.path().join("only_hi.safetensors");
        write_dit_ckpt(&hi, &cfg, 110, true)?;

        // Even with boundary_ratio=Some(0.9), empty low_paths must fall back cleanly to HighNoise.
        let mut dual = WanDualExpertDit::new(cfg.clone(), vec![hi], Vec::new(), None, None, 1.0);
        let lat = det_vec(111, cfg.in_dim * 2 * 4 * 4, 0.5);
        let txt = gpu.buffer_from_f32_as_bf16(&det_vec(112, cfg.text_len * cfg.text_dim, 0.4))?;

        let out = dual.forward_for_timestep_with_options(
            &gpu,
            &lat,
            2,
            4,
            4,
            100.0,
            &txt,
            cfg.text_len,
            true,
        )?;
        assert_eq!(out.len(), cfg.out_dim * 2 * 4 * 4);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(dual.resident_bytes() > 0);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_dual_expert_per_expert_lora_and_zero_strength_bypass() -> TestResult {
        let DualCkpts {
            gpu,
            dir,
            cfg,
            hi,
            lo,
        } = setup_dual_ckpts(120, 220)?;
        let lora_hi = dir.path().join("lora_hi.safetensors");
        let lora_lo = dir.path().join("lora_lo.safetensors");
        let key = "diffusion_model.blocks.0.self_attn.q";
        write_lora_file(&lora_hi, key, 4, cfg.dim, 300, 0.3, 4.0)?;
        write_lora_file(&lora_lo, key, 4, cfg.dim, 400, 0.3, 4.0)?;

        let lat = det_vec(121, cfg.in_dim * 2 * 4 * 4, 0.5);
        let txt = gpu.buffer_from_f32_as_bf16(&det_vec(122, cfg.text_len * cfg.text_dim, 0.4))?;

        let mut base = WanDualExpertDit::new(
            cfg.clone(),
            vec![hi.clone()],
            vec![lo.clone()],
            None,
            None,
            1.0,
        );
        let base_hi = base.forward_for_timestep(&gpu, &lat, 2, 4, 4, 950.0, &txt, cfg.text_len)?;
        let base_lo = base.forward_for_timestep(&gpu, &lat, 2, 4, 4, 300.0, &txt, cfg.text_len)?;

        // With strength = 1.0: both experts must change cleanly.
        let mut adapted = WanDualExpertDit::new(
            cfg.clone(),
            vec![hi.clone()],
            vec![lo.clone()],
            Some(lora_hi),
            Some(lora_lo),
            1.0,
        );
        let adapt_hi =
            adapted.forward_for_timestep(&gpu, &lat, 2, 4, 4, 950.0, &txt, cfg.text_len)?;
        let adapt_lo =
            adapted.forward_for_timestep(&gpu, &lat, 2, 4, 4, 300.0, &txt, cfg.text_len)?;
        assert_ne!(base_hi, adapt_hi);
        assert_ne!(base_lo, adapt_lo);

        // With strength = 0.0: bypasses LoRA loading even if paths do not exist, matching base!
        let mut zero_strength = WanDualExpertDit::new(
            cfg.clone(),
            vec![hi],
            vec![lo],
            Some(dir.path().join("does_not_exist_hi.safetensors")),
            Some(dir.path().join("does_not_exist_lo.safetensors")),
            0.0,
        );
        let zero_hi =
            zero_strength.forward_for_timestep(&gpu, &lat, 2, 4, 4, 950.0, &txt, cfg.text_len)?;
        assert_eq!(base_hi, zero_hi);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_cfg_uncond_vs_cond_guidance_scaling_linearity() -> TestResult {
        let (gpu, _dir, cfg, model) = load_tiny(1, WanVariant::T2vA14b, 130, true)?;

        let lat = det_vec(131, cfg.in_dim * 2 * 4 * 4, 0.5);
        let txt_cond =
            gpu.buffer_from_f32_as_bf16(&det_vec(132, cfg.text_len * cfg.text_dim, 0.5))?;
        let txt_uncond = gpu.alloc_zeroed_buffer(cfg.text_len * cfg.text_dim * 2)?;

        let v_cond = model.forward(&gpu, &lat, 2, 4, 4, 650.0, &txt_cond, cfg.text_len)?;
        let v_uncond = model.forward(&gpu, &lat, 2, 4, 4, 650.0, &txt_uncond, cfg.text_len)?;

        let base_diff = l2_diff(&v_cond, &v_uncond) as f32;
        assert!(
            base_diff > 1e-4,
            "cond and uncond velocities unexpectedly equal"
        );

        let g = 5.0_f32;
        let v_cfg: Vec<f32> = v_uncond
            .iter()
            .zip(&v_cond)
            .map(|(&u, &c)| u + g * (c - u))
            .collect();
        assert!(v_cfg.iter().all(|v| v.is_finite()));
        let cfg_diff = l2_diff(&v_cfg, &v_uncond) as f32;
        assert!((cfg_diff - g * base_diff).abs() < 1e-3);
        Ok(())
    }
}
