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

use std::path::PathBuf;

use tensa_wan::{
    core::{FlowMatchScheduler, WanDitConfig, WanExpertSlot, WanVariant, select_moe_expert},
    dit::WanDualExpertDit,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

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
    let cases = [
        (WanDitConfig::i2v_a14b(), 144usize, 64usize, 40usize),
        (WanDitConfig::t2v_a14b(), 64usize, 64usize, 40usize),
        (WanDitConfig::ti2v_5b(), 192usize, 192usize, 30usize),
    ];
    for (cfg, exp_patch_in, exp_patch_out, exp_layers) in cases {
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

    let i2v_cfg = WanDitConfig::i2v_a14b();
    let t2v_cfg = WanDitConfig::t2v_a14b();
    let ti2v_cfg = WanDitConfig::ti2v_5b();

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
    use std::{collections::BTreeMap, path::Path, sync::Arc};

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::tempdir;
    use tensa_core::{Backend, SafetensorsRepo, quantize_f32_to_f8e4m3_per_tensor};
    use tensa_wan::{
        core::{
            ActiveBackend, WanDitConfig, WanError, WanGpu, WanVariant, build_wan_rope_3d_tables,
        },
        dit::{WanDitBlock, WanDitModel, WanDitScratch, WanDualExpertDit},
    };

    use super::TestResult;

    fn open_gpu() -> Result<WanGpu, Box<dyn std::error::Error>> {
        let backend = Arc::new(ActiveBackend::open()?);
        Ok(WanGpu::from_shared(backend)?)
    }

    fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * scale
            })
            .collect()
    }

    struct OwnedTensor {
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    fn f32_t(shape: Vec<usize>, vals: &[f32]) -> OwnedTensor {
        OwnedTensor {
            dtype: Dtype::F32,
            shape,
            bytes: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn bf16_t(shape: Vec<usize>, vals: &[f32]) -> OwnedTensor {
        OwnedTensor {
            dtype: Dtype::BF16,
            shape,
            bytes: vals
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect(),
        }
    }

    fn add_linear(
        map: &mut BTreeMap<String, OwnedTensor>,
        prefix: &str,
        out_f: usize,
        in_f: usize,
        w_f32: &[f32],
        b_f32: &[f32],
        use_fp8: bool,
    ) {
        if use_fp8 {
            let (q, scale) = quantize_f32_to_f8e4m3_per_tensor(w_f32);
            map.insert(
                format!("{prefix}.weight"),
                OwnedTensor {
                    dtype: Dtype::F8_E4M3,
                    shape: vec![out_f, in_f],
                    bytes: q,
                },
            );
            map.insert(format!("{prefix}.scale_weight"), f32_t(vec![], &[scale]));
        } else {
            map.insert(format!("{prefix}.weight"), bf16_t(vec![out_f, in_f], w_f32));
        }
        map.insert(format!("{prefix}.bias"), bf16_t(vec![out_f], b_f32));
    }

    fn build_dit_tensors(
        cfg: &WanDitConfig,
        seed_offset: u64,
        use_fp8: bool,
    ) -> BTreeMap<String, OwnedTensor> {
        let d = cfg.dim;
        let ffn_d = cfg.ffn_dim;
        let patch_in = cfg.in_dim * cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2];
        let patch_out = cfg.out_dim * cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2];
        let mut t = BTreeMap::new();

        t.insert(
            "patch_embedding.weight".to_owned(),
            bf16_t(
                vec![
                    d,
                    cfg.in_dim,
                    cfg.patch_size[0],
                    cfg.patch_size[1],
                    cfg.patch_size[2],
                ],
                &det_vec(1 + seed_offset, d * patch_in, 0.08),
            ),
        );
        t.insert(
            "patch_embedding.bias".to_owned(),
            bf16_t(vec![d], &det_vec(2 + seed_offset, d, 0.02)),
        );
        add_linear(
            &mut t,
            "time_embedding.0",
            d,
            cfg.freq_dim,
            &det_vec(3 + seed_offset, d * cfg.freq_dim, 0.08),
            &det_vec(4 + seed_offset, d, 0.02),
            use_fp8,
        );
        add_linear(
            &mut t,
            "time_embedding.2",
            d,
            d,
            &det_vec(5 + seed_offset, d * d, 0.08),
            &det_vec(6 + seed_offset, d, 0.02),
            use_fp8,
        );
        add_linear(
            &mut t,
            "time_projection.1",
            6 * d,
            d,
            &det_vec(7 + seed_offset, 6 * d * d, 0.05),
            &det_vec(8 + seed_offset, 6 * d, 0.01),
            use_fp8,
        );
        add_linear(
            &mut t,
            "text_embedding.0",
            d,
            cfg.text_dim,
            &det_vec(9 + seed_offset, d * cfg.text_dim, 0.08),
            &det_vec(10 + seed_offset, d, 0.01),
            use_fp8,
        );
        add_linear(
            &mut t,
            "text_embedding.2",
            d,
            d,
            &det_vec(11 + seed_offset, d * d, 0.08),
            &det_vec(12 + seed_offset, d, 0.01),
            use_fp8,
        );

        for layer in 0..cfg.num_layers {
            let ls = seed_offset + (layer as u64) * 100;
            let p = format!("blocks.{layer}");
            t.insert(
                format!("{p}.modulation"),
                f32_t(vec![1, 6, d], &det_vec(13 + ls, 6 * d, 0.05)),
            );
            for (idx, name) in [
                "self_attn.q",
                "self_attn.k",
                "self_attn.v",
                "self_attn.o",
                "cross_attn.q",
                "cross_attn.k",
                "cross_attn.v",
                "cross_attn.o",
            ]
            .iter()
            .enumerate()
            {
                let s = 20 + ls + (idx as u64) * 2;
                add_linear(
                    &mut t,
                    &format!("{p}.{name}"),
                    d,
                    d,
                    &det_vec(s, d * d, 0.08),
                    &det_vec(s + 1, d, 0.02),
                    use_fp8,
                );
            }
            for (idx, name) in [
                "self_attn.norm_q.weight",
                "self_attn.norm_k.weight",
                "cross_attn.norm_q.weight",
                "cross_attn.norm_k.weight",
                "norm3.weight",
            ]
            .iter()
            .enumerate()
            {
                let ones: Vec<f32> = det_vec(40 + ls + idx as u64, d, 0.1)
                    .into_iter()
                    .map(|v| v + 1.0)
                    .collect();
                t.insert(format!("{p}.{name}"), bf16_t(vec![d], &ones));
            }
            t.insert(
                format!("{p}.norm3.bias"),
                bf16_t(vec![d], &det_vec(46 + ls, d, 0.02)),
            );
            add_linear(
                &mut t,
                &format!("{p}.ffn.0"),
                ffn_d,
                d,
                &det_vec(50 + ls, ffn_d * d, 0.08),
                &det_vec(51 + ls, ffn_d, 0.02),
                use_fp8,
            );
            add_linear(
                &mut t,
                &format!("{p}.ffn.2"),
                d,
                ffn_d,
                &det_vec(52 + ls, d * ffn_d, 0.08),
                &det_vec(53 + ls, d, 0.02),
                use_fp8,
            );
        }

        t.insert(
            "head.modulation".to_owned(),
            f32_t(vec![1, 2, d], &det_vec(900 + seed_offset, 2 * d, 0.05)),
        );
        add_linear(
            &mut t,
            "head.head",
            patch_out,
            d,
            &det_vec(901 + seed_offset, patch_out * d, 0.08),
            &det_vec(902 + seed_offset, patch_out, 0.02),
            use_fp8,
        );
        t
    }

    fn write_st(path: &Path, tensors: &BTreeMap<String, OwnedTensor>) -> TestResult {
        let mut views = Vec::with_capacity(tensors.len());
        for (k, v) in tensors {
            views.push((
                k.as_str(),
                TensorView::new(v.dtype, v.shape.clone(), &v.bytes)?,
            ));
        }
        safetensors::serialize_to_file(views, None, path)?;
        Ok(())
    }

    fn tiny_cfg(num_layers: usize, variant: WanVariant) -> WanDitConfig {
        WanDitConfig {
            variant,
            dim: 64,
            ffn_dim: 128,
            num_heads: 2,
            head_dim: 32,
            num_layers,
            in_dim: 8,
            out_dim: 8,
            freq_dim: 32,
            text_dim: 32,
            text_len: 6,
            patch_size: [1, 2, 2],
            eps: 1e-6,
            rope_theta: 10_000.0,
            boundary_ratio: variant.default_boundary_ratio(),
        }
    }

    #[test]
    fn e2e_metal_dit_load_rejects_invalid_config_and_missing_checkpoint() -> TestResult {
        let gpu = open_gpu()?;
        let mut bad_cfg = tiny_cfg(1, WanVariant::I2vA14b);
        bad_cfg.dim = 60; // != 2 * 32
        let res = WanDitModel::load(&gpu, bad_cfg, &[], None);
        assert!(matches!(res, Err(WanError::InvalidConfig(_))));

        let dir = tempdir()?;
        let missing = dir.path().join("absent.safetensors");
        let res_missing =
            WanDitModel::load(&gpu, tiny_cfg(1, WanVariant::I2vA14b), &[missing], None);
        assert!(res_missing.is_err());
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_load_rejects_incomplete_checkpoint_missing_head() -> TestResult {
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::T2vA14b);
        let mut tensors = build_dit_tensors(&cfg, 10, true);
        tensors.remove("head.head.weight");

        let dir = tempdir()?;
        let ckpt = dir.path().join("incomplete.safetensors");
        write_st(&ckpt, &tensors)?;
        let res = WanDitModel::load(&gpu, cfg, &[ckpt], None);
        assert!(matches!(res, Err(WanError::Weight(_))));
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_forward_rejects_indivisible_grid_and_length_mismatch() -> TestResult {
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::T2vA14b);
        let dir = tempdir()?;
        let ckpt = dir.path().join("dit.safetensors");
        write_st(&ckpt, &build_dit_tensors(&cfg, 20, true))?;
        let model = WanDitModel::load(&gpu, cfg.clone(), &[ckpt], None)?;
        assert_eq!(model.config(), &cfg);

        let text = gpu.buffer_from_f32_as_bf16(&det_vec(1, cfg.text_len * cfg.text_dim, 0.3))?;
        // h_lat=3 not divisible by patch_size[1]=2
        assert!(matches!(
            model.forward(
                &gpu,
                &[0.0; 8 * 2 * 3 * 4],
                2,
                3,
                4,
                500.0,
                &text,
                cfg.text_len
            ),
            Err(WanError::InvalidInput(_))
        ));
        // w_lat=5 not divisible by patch_size[2]=2
        assert!(matches!(
            model.forward(
                &gpu,
                &[0.0; 8 * 2 * 4 * 5],
                2,
                4,
                5,
                500.0,
                &text,
                cfg.text_len
            ),
            Err(WanError::InvalidInput(_))
        ));
        // Wrong latent_in length
        assert!(matches!(
            model.forward(&gpu, &[0.0; 10], 2, 4, 4, 500.0, &text, cfg.text_len),
            Err(WanError::InvalidInput(_))
        ));
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_ti2v_5b_first_frame_zero_t_split_modulation() -> TestResult {
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::Ti2v5b);
        let dir = tempdir()?;
        let ckpt = dir.path().join("ti2v.safetensors");
        write_st(&ckpt, &build_dit_tensors(&cfg, 30, true))?;
        let model = WanDitModel::load(&gpu, cfg.clone(), &[ckpt], None)?;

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
        let gpu = open_gpu()?;
        let cfg1 = tiny_cfg(1, WanVariant::T2vA14b);
        let cfg2 = tiny_cfg(2, WanVariant::T2vA14b);
        let dir = tempdir()?;
        let p1 = dir.path().join("dit1.safetensors");
        let p2 = dir.path().join("dit2.safetensors");
        write_st(&p1, &build_dit_tensors(&cfg1, 40, true))?;
        write_st(&p2, &build_dit_tensors(&cfg2, 40, true))?;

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
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(2, WanVariant::I2vA14b);
        let all = build_dit_tensors(&cfg, 50, true);

        let dir = tempdir()?;
        let single_path = dir.path().join("single.safetensors");
        write_st(&single_path, &all)?;

        // Split deterministically into 2 shards (even vs odd key index).
        let mut shard0 = BTreeMap::new();
        let mut shard1 = BTreeMap::new();
        for (idx, (k, v)) in all.into_iter().enumerate() {
            if idx % 2 == 0 {
                shard0.insert(k, v);
            } else {
                shard1.insert(k, v);
            }
        }
        let s0_path = dir.path().join("shard0.safetensors");
        let s1_path = dir.path().join("shard1.safetensors");
        write_st(&s0_path, &shard0)?;
        write_st(&s1_path, &shard1)?;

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
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::T2vA14b);
        let dir = tempdir()?;
        let p_fp8 = dir.path().join("dit_fp8.safetensors");
        let p_bf16 = dir.path().join("dit_bf16.safetensors");
        write_st(&p_fp8, &build_dit_tensors(&cfg, 60, true))?;
        write_st(&p_bf16, &build_dit_tensors(&cfg, 60, false))?;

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
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::T2vA14b);
        let dir = tempdir()?;
        let ckpt = dir.path().join("dit_cache.safetensors");
        write_st(&ckpt, &build_dit_tensors(&cfg, 70, true))?;
        let model = WanDitModel::load(&gpu, cfg.clone(), &[ckpt], None)?;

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
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::Ti2v5b);
        let dir = tempdir()?;
        let ckpt = dir.path().join("blk.safetensors");
        write_st(&ckpt, &build_dit_tensors(&cfg, 80, true))?;

        let repo = SafetensorsRepo::open_file(&ckpt)?;
        let block = WanDitBlock::load(&gpu, &repo, 0, None)?;
        assert!(block.memory_bytes() > 0);

        let (gt, gh, gw) = (2usize, 2usize, 2usize);
        let seq_len = gt * gh * gw;
        let text_len = 4usize;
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
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::I2vA14b);
        let dir = tempdir()?;
        let hi = dir.path().join("hi.safetensors");
        let lo = dir.path().join("lo.safetensors");
        write_st(&hi, &build_dit_tensors(&cfg, 90, true))?;
        write_st(&lo, &build_dit_tensors(&cfg, 190, true))?;

        let mut dual = WanDualExpertDit::new(cfg.clone(), vec![hi], vec![lo], None, None, 1.0)
            .with_keep_both_resident(true);
        let lat = det_vec(91, cfg.in_dim * 2 * 4 * 4, 0.5);
        let txt = gpu.buffer_from_f32_as_bf16(&det_vec(92, cfg.text_len * cfg.text_dim, 0.4))?;

        let _ = dual.forward_for_timestep(&gpu, &lat, 2, 4, 4, 950.0, &txt, cfg.text_len)?;
        let one_bytes = dual.resident_bytes();
        assert!(one_bytes > 0);

        let _ = dual.forward_for_timestep(&gpu, &lat, 2, 4, 4, 400.0, &txt, cfg.text_len)?;
        let both_bytes = dual.resident_bytes();
        assert_eq!(both_bytes, one_bytes * 2);

        dual.evict();
        assert_eq!(dual.resident_bytes(), 0);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_dual_expert_streaming_swaps_without_doubling_vram() -> TestResult {
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::I2vA14b);
        let dir = tempdir()?;
        let hi = dir.path().join("hi.safetensors");
        let lo = dir.path().join("lo.safetensors");
        write_st(&hi, &build_dit_tensors(&cfg, 100, true))?;
        write_st(&lo, &build_dit_tensors(&cfg, 200, true))?;

        let mut dual = WanDualExpertDit::new(cfg.clone(), vec![hi], vec![lo], None, None, 1.0)
            .with_keep_both_resident(false);
        let lat = det_vec(101, cfg.in_dim * 2 * 4 * 4, 0.5);
        let txt = gpu.buffer_from_f32_as_bf16(&det_vec(102, cfg.text_len * cfg.text_dim, 0.4))?;

        let _ = dual.forward_for_timestep(&gpu, &lat, 2, 4, 4, 950.0, &txt, cfg.text_len)?;
        let hi_bytes = dual.resident_bytes();
        let _ = dual.forward_for_timestep(&gpu, &lat, 2, 4, 4, 400.0, &txt, cfg.text_len)?;
        let lo_bytes = dual.resident_bytes();
        // Streaming mode must drop high before loading low, so resident bytes stay single-expert!
        assert_eq!(hi_bytes, lo_bytes);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_dual_expert_empty_low_paths_falls_back_to_high_expert() -> TestResult {
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::I2vA14b);
        let dir = tempdir()?;
        let hi = dir.path().join("only_hi.safetensors");
        write_st(&hi, &build_dit_tensors(&cfg, 110, true))?;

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
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::I2vA14b);
        let d = cfg.dim;
        let dir = tempdir()?;
        let hi = dir.path().join("hi.safetensors");
        let lo = dir.path().join("lo.safetensors");
        write_st(&hi, &build_dit_tensors(&cfg, 120, true))?;
        write_st(&lo, &build_dit_tensors(&cfg, 220, true))?;

        let make_lora = |path: &Path, seed: u64| -> TestResult {
            let mut lt = BTreeMap::new();
            lt.insert(
                "diffusion_model.blocks.0.self_attn.q.lora_down.weight".to_owned(),
                f32_t(vec![4, d], &det_vec(seed, 4 * d, 0.3)),
            );
            lt.insert(
                "diffusion_model.blocks.0.self_attn.q.lora_up.weight".to_owned(),
                f32_t(vec![d, 4], &det_vec(seed + 1, d * 4, 0.3)),
            );
            lt.insert(
                "diffusion_model.blocks.0.self_attn.q.alpha".to_owned(),
                f32_t(vec![], &[4.0]),
            );
            write_st(path, &lt)
        };
        let lora_hi = dir.path().join("lora_hi.safetensors");
        let lora_lo = dir.path().join("lora_lo.safetensors");
        make_lora(&lora_hi, 300)?;
        make_lora(&lora_lo, 400)?;

        let lat = det_vec(121, cfg.in_dim * 2 * 4 * 4, 0.5);
        let txt = gpu.buffer_from_f32_as_bf16(&det_vec(122, cfg.text_len * cfg.text_dim, 0.4))?;

        // Base without LoRA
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
        let gpu = open_gpu()?;
        let cfg = tiny_cfg(1, WanVariant::T2vA14b);
        let dir = tempdir()?;
        let ckpt = dir.path().join("dit_cfg.safetensors");
        write_st(&ckpt, &build_dit_tensors(&cfg, 130, true))?;
        let model = WanDitModel::load(&gpu, cfg.clone(), &[ckpt], None)?;

        let lat = det_vec(131, cfg.in_dim * 2 * 4 * 4, 0.5);
        let txt_cond =
            gpu.buffer_from_f32_as_bf16(&det_vec(132, cfg.text_len * cfg.text_dim, 0.5))?;
        let txt_uncond = gpu.alloc_zeroed_buffer(cfg.text_len * cfg.text_dim * 2)?;

        let v_cond = model.forward(&gpu, &lat, 2, 4, 4, 650.0, &txt_cond, cfg.text_len)?;
        let v_uncond = model.forward(&gpu, &lat, 2, 4, 4, 650.0, &txt_uncond, cfg.text_len)?;

        let l2_diff: f32 = v_cond
            .iter()
            .zip(&v_uncond)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!(
            l2_diff > 1e-4,
            "cond and uncond velocities unexpectedly equal"
        );

        let g = 5.0_f32;
        let v_cfg: Vec<f32> = v_uncond
            .iter()
            .zip(&v_cond)
            .map(|(&u, &c)| u + g * (c - u))
            .collect();
        assert!(v_cfg.iter().all(|v| v.is_finite()));
        let cfg_diff: f32 = v_cfg
            .iter()
            .zip(&v_uncond)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!((cfg_diff - g * l2_diff).abs() < 1e-3);
        Ok(())
    }
}
