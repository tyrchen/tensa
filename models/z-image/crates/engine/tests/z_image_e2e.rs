//! End-to-end integration tests for `tensa-z-image` (`Tongyi-MAI/Z-Image-Turbo` S3-DiT) across
//! `CpuContext` and Apple Silicon `MetalContext` (`clade:RFC-176`, `clade:DES-604`).
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::disallowed_methods)]

use std::{collections::BTreeMap, path::Path, sync::Arc};

use half::bf16;
use safetensors::{Dtype, serialize, tensor::TensorView};
use tensa_core::{Backend, quantize_f32_to_block_fp8_e4m3};
use tensa_cpu::CpuContext;
use tensa_model_kit::diffusion::FlowMatchConfig;
use tensa_ops::CpuOpsLibrary;
use tensa_z_image::{
    LinearPreviewVaeDecoder, PrecomputedConditioner, ZImageConfig, ZImageGenOptions, ZImageLinear,
    ZImagePipeline, sample_gaussian_latent,
};

fn tiny_z_image_config() -> ZImageConfig {
    let json = r#"{
        "dim": 64,
        "n_layers": 2,
        "n_refiner_layers": 1,
        "n_heads": 2,
        "n_kv_heads": 2,
        "axes_dims": [8, 12, 12],
        "axes_lens": [256, 64, 64],
        "cap_feat_dim": 32,
        "in_channels": 16,
        "all_patch_size": [2],
        "all_f_patch_size": [1],
        "norm_eps": 1e-5,
        "qk_norm": true,
        "rope_theta": 256.0,
        "t_scale": 1000.0,
        "ffn_hidden_dim": 128
    }"#;
    ZImageConfig::from_json_str(json).expect("tiny z-image config")
}

struct TensorEntry {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn deterministic_f32_values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1_u32 << 24) as f32);
        out.push((u - 0.5) * 2.0 * scale);
    }
    out
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    bytes
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn insert_bf16_tensor(
    map: &mut BTreeMap<String, TensorEntry>,
    name: impl Into<String>,
    shape: Vec<usize>,
    vals: &[f32],
) {
    map.insert(
        name.into(),
        TensorEntry {
            dtype: Dtype::BF16,
            shape,
            bytes: f32_to_bf16_bytes(vals),
        },
    );
}

fn insert_linear(
    map: &mut BTreeMap<String, TensorEntry>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    seed: u64,
    with_bias: bool,
    as_block_fp8: bool,
) {
    let scale = (in_dim as f32).sqrt().recip() * 0.25;
    let w = deterministic_f32_values(seed, out_dim * in_dim, scale);
    if as_block_fp8 {
        let block_n = out_dim.min(32);
        let block_k = in_dim.min(32);
        let (q_fp8, scale_inv) = quantize_f32_to_block_fp8_e4m3(
            &w,
            out_dim,
            in_dim,
            u32::try_from(block_n).expect("block_n u32"),
            u32::try_from(block_k).expect("block_k u32"),
        )
        .expect("quantize block fp8");
        let sn = out_dim.div_ceil(block_n);
        let sk = in_dim.div_ceil(block_k);
        map.insert(
            format!("{prefix}.weight"),
            TensorEntry {
                dtype: Dtype::F8_E4M3,
                shape: vec![out_dim, in_dim],
                bytes: q_fp8,
            },
        );
        map.insert(
            format!("{prefix}.weight_scale_inv"),
            TensorEntry {
                dtype: Dtype::F32,
                shape: vec![sn, sk],
                bytes: f32_to_le_bytes(&scale_inv),
            },
        );
    } else {
        insert_bf16_tensor(map, format!("{prefix}.weight"), vec![out_dim, in_dim], &w);
    }

    if with_bias {
        let b = deterministic_f32_values(seed ^ 0x55aa, out_dim, 0.02);
        insert_bf16_tensor(map, format!("{prefix}.bias"), vec![out_dim], &b);
    }
}

fn insert_block(
    map: &mut BTreeMap<String, TensorEntry>,
    prefix: &str,
    cfg: &ZImageConfig,
    seed: u64,
    modulated: bool,
    use_block_fp8_on_q_and_w1: bool,
) {
    let dim = cfg.dim;
    let head_dim = cfg.head_dim();
    let q_dim = cfg.n_heads * head_dim;
    let kv_dim = cfg.n_kv_heads * head_dim;
    let ffn_dim = cfg.ffn_hidden_dim().expect("ffn_dim");
    let adaln_dim = cfg.adaln_embed_dim();

    if modulated {
        insert_linear(
            map,
            &format!("{prefix}.adaLN_modulation.0"),
            dim * 4,
            adaln_dim,
            seed + 1,
            true,
            false,
        );
    }

    let unit_dim = vec![1.0_f32; dim];
    let unit_hd = vec![1.0_f32; head_dim];
    insert_bf16_tensor(
        map,
        format!("{prefix}.attention_norm1.weight"),
        vec![dim],
        &unit_dim,
    );
    insert_bf16_tensor(
        map,
        format!("{prefix}.attention_norm2.weight"),
        vec![dim],
        &unit_dim,
    );
    insert_bf16_tensor(
        map,
        format!("{prefix}.ffn_norm1.weight"),
        vec![dim],
        &unit_dim,
    );
    insert_bf16_tensor(
        map,
        format!("{prefix}.ffn_norm2.weight"),
        vec![dim],
        &unit_dim,
    );

    insert_linear(
        map,
        &format!("{prefix}.attention.to_q"),
        q_dim,
        dim,
        seed + 2,
        false,
        use_block_fp8_on_q_and_w1,
    );
    insert_linear(
        map,
        &format!("{prefix}.attention.to_k"),
        kv_dim,
        dim,
        seed + 3,
        false,
        false,
    );
    insert_linear(
        map,
        &format!("{prefix}.attention.to_v"),
        kv_dim,
        dim,
        seed + 4,
        false,
        false,
    );
    insert_linear(
        map,
        &format!("{prefix}.attention.to_out.0"),
        dim,
        q_dim,
        seed + 5,
        false,
        false,
    );

    if cfg.qk_norm {
        insert_bf16_tensor(
            map,
            format!("{prefix}.attention.norm_q.weight"),
            vec![head_dim],
            &unit_hd,
        );
        insert_bf16_tensor(
            map,
            format!("{prefix}.attention.norm_k.weight"),
            vec![head_dim],
            &unit_hd,
        );
    }

    insert_linear(
        map,
        &format!("{prefix}.feed_forward.w1"),
        ffn_dim,
        dim,
        seed + 6,
        false,
        use_block_fp8_on_q_and_w1,
    );
    insert_linear(
        map,
        &format!("{prefix}.feed_forward.w3"),
        ffn_dim,
        dim,
        seed + 7,
        false,
        false,
    );
    insert_linear(
        map,
        &format!("{prefix}.feed_forward.w2"),
        dim,
        ffn_dim,
        seed + 8,
        false,
        false,
    );
}

fn write_synthetic_checkpoint(dir: &Path, cfg: &ZImageConfig, with_block_fp8: bool) {
    let mut tensors: BTreeMap<String, TensorEntry> = BTreeMap::new();
    let dim = cfg.dim;
    let patch_dim = cfg.patch_dim().expect("patch_dim");
    let freq_dim = cfg.timestep_freq_dim();
    let mid_dim = cfg.timestep_mid_dim();
    let adaln_dim = cfg.adaln_embed_dim();
    let patch_key = format!("{}-{}", cfg.patch_size(), cfg.f_patch_size());

    insert_linear(
        &mut tensors,
        "t_embedder.mlp.0",
        mid_dim,
        freq_dim,
        100,
        true,
        false,
    );
    insert_linear(
        &mut tensors,
        "t_embedder.mlp.2",
        adaln_dim,
        mid_dim,
        101,
        true,
        false,
    );

    insert_bf16_tensor(
        &mut tensors,
        "cap_embedder.0.weight",
        vec![cfg.cap_feat_dim],
        &vec![1.0_f32; cfg.cap_feat_dim],
    );
    insert_linear(
        &mut tensors,
        "cap_embedder.1",
        dim,
        cfg.cap_feat_dim,
        200,
        true,
        false,
    );
    insert_linear(
        &mut tensors,
        &format!("all_x_embedder.{patch_key}"),
        dim,
        patch_dim,
        300,
        true,
        false,
    );

    for i in 0..cfg.n_refiner_layers {
        insert_block(
            &mut tensors,
            &format!("noise_refiner.{i}"),
            cfg,
            1000 + (i as u64) * 32,
            true,
            false,
        );
        insert_block(
            &mut tensors,
            &format!("context_refiner.{i}"),
            cfg,
            2000 + (i as u64) * 32,
            false,
            false,
        );
    }
    for i in 0..cfg.n_layers {
        insert_block(
            &mut tensors,
            &format!("layers.{i}"),
            cfg,
            3000 + (i as u64) * 32,
            true,
            with_block_fp8 && i == 0,
        );
    }

    insert_linear(
        &mut tensors,
        &format!("all_final_layer.{patch_key}.adaLN_modulation.1"),
        dim,
        adaln_dim,
        9000,
        true,
        false,
    );
    insert_linear(
        &mut tensors,
        &format!("all_final_layer.{patch_key}.linear"),
        patch_dim,
        dim,
        9001,
        true,
        false,
    );

    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, v)| {
            let tv = TensorView::new(v.dtype, v.shape.clone(), &v.bytes).expect("tensor view");
            (k.as_str(), tv)
        })
        .collect();
    let payload = serialize(views, None).expect("serialize safetensors");
    std::fs::write(dir.join("model.safetensors"), payload).expect("write model.safetensors");
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(cfg).expect("serialize config"),
    )
    .expect("write config.json");
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn run_pipeline_suite<B: Backend>(
    dev: Arc<B>,
    lib: &B::Library,
    ckpt_dir: &Path,
) -> (Vec<f32>, Vec<f32>) {
    let cfg = ZImageConfig::from_file(&ckpt_dir.join("config.json")).expect("load config.json");
    let conditioner = Arc::new(
        PrecomputedConditioner::deterministic(Arc::clone(&dev), 4, cfg.cap_feat_dim)
            .expect("conditioner"),
    );
    let mut pipeline =
        ZImagePipeline::load_with_backend(Arc::clone(&dev), lib, ckpt_dir, cfg, conditioner)
            .expect("load ZImagePipeline")
            .with_vae_decoder(Arc::new(LinearPreviewVaeDecoder));

    // 1. 4-step distilled Turbo T2I + RGB decode
    let opts = ZImageGenOptions::new(32, 32, 4, 2026);
    let out1 = pipeline
        .generate("misty mountain ink painting at dawn", None, &opts)
        .expect("generate 1");
    assert_eq!(out1.latent_channels, 16);
    assert_eq!(out1.latent_height, 4);
    assert_eq!(out1.latent_width, 4);
    assert_eq!(out1.latent.len(), 16 * 4 * 4);
    assert_eq!(out1.steps_executed, 4);
    assert!(out1.latent.iter().all(|v| v.is_finite()));

    let rgb = out1.rgb.as_ref().expect("decoded preview RGB");
    assert_eq!(rgb.width, 32);
    assert_eq!(rgb.height, 32);
    assert_eq!(rgb.pixels_rgb.len(), 32 * 32 * 3);

    // 2. Deterministic seed reproducibility
    let out2 = pipeline
        .generate("misty mountain ink painting at dawn", None, &opts)
        .expect("generate 2");
    assert_eq!(out1.latent, out2.latent);

    let out_diff_seed = pipeline
        .generate(
            "misty mountain ink painting at dawn",
            None,
            &ZImageGenOptions::new(32, 32, 4, 9999),
        )
        .expect("generate diff seed");
    assert!(max_abs_diff(&out1.latent, &out_diff_seed.latent) > 1e-2);

    // 3. Two-pass CFG + Phi-rescale
    let cfg_opts = ZImageGenOptions::new(32, 32, 4, 2026).with_guidance(2.5, 0.5);
    let out_cfg = pipeline
        .generate(
            "misty mountain ink painting at dawn",
            Some("blurry artifacts"),
            &cfg_opts,
        )
        .expect("generate cfg");
    assert!(out_cfg.latent.iter().all(|v| v.is_finite()));
    assert!(max_abs_diff(&out1.latent, &out_cfg.latent) > 1e-5);

    // 4. I2I / SDEdit with strength = 0.5 -> executes 2 of 4 steps
    let clean_latent = sample_gaussian_latent(16 * 4 * 4, 777);
    let i2i_opts = ZImageGenOptions::new(32, 32, 4, 2026).with_strength(0.5);
    let out_i2i = pipeline
        .generate_with_init_latent(
            "misty mountain ink painting at dawn",
            None,
            Some(&clean_latent),
            &i2i_opts,
        )
        .expect("generate i2i");
    assert_eq!(out_i2i.steps_executed, 2);
    assert!(out_i2i.latent.iter().all(|v| v.is_finite()));
    assert!(max_abs_diff(&out1.latent, &out_i2i.latent) > 1e-2);

    (out1.latent, out_cfg.latent)
}

#[test]
fn z_image_e2e_cpu_denoising_reproducibility_cfg_and_i2i() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = tiny_z_image_config();
    write_synthetic_checkpoint(dir.path(), &cfg, false);

    let dev = Arc::new(CpuContext::new());
    let cpu_lib = CpuOpsLibrary::load();
    let (latent_turbo, latent_cfg) = run_pipeline_suite(dev, cpu_lib.library(), dir.path());
    assert_eq!(latent_turbo.len(), 256);
    assert_eq!(latent_cfg.len(), 256);
}

#[test]
fn z_image_e2e_cpu_block_fp8_and_dynamic_shift() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = tiny_z_image_config();
    write_synthetic_checkpoint(dir.path(), &cfg, true);

    let dev = Arc::new(CpuContext::new());
    let cpu_lib = CpuOpsLibrary::load();
    let conditioner = Arc::new(
        PrecomputedConditioner::deterministic(Arc::clone(&dev), 4, cfg.cap_feat_dim)
            .expect("conditioner"),
    );
    let mut pipeline = ZImagePipeline::load_with_backend(
        Arc::clone(&dev),
        cpu_lib.library(),
        dir.path(),
        cfg,
        conditioner,
    )
    .expect("load block-fp8 pipeline")
    .with_scheduler_config(FlowMatchConfig::flux_default())
    .expect("dynamic shift scheduler");

    assert!(matches!(
        pipeline.transformer().weights().layers[0].to_q.linear,
        ZImageLinear::BlockFp8(_)
    ));
    assert!(matches!(
        pipeline.transformer().weights().layers[0].ffn_w1.linear,
        ZImageLinear::BlockFp8(_)
    ));

    let out = pipeline
        .generate(
            "golden dragon ink wash",
            None,
            &ZImageGenOptions::new(32, 32, 4, 42),
        )
        .expect("block-fp8 generate");
    assert_eq!(out.steps_executed, 4);
    assert!(out.latent.iter().all(|v| v.is_finite()));
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[test]
fn z_image_e2e_metal_matches_cpu_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = tiny_z_image_config();
    write_synthetic_checkpoint(dir.path(), &cfg, false);

    let cpu_dev = Arc::new(CpuContext::new());
    let cpu_lib = CpuOpsLibrary::load();
    let (cpu_turbo, cpu_cfg) = run_pipeline_suite(cpu_dev, cpu_lib.library(), dir.path());

    let metal_dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext::new"));
    let metal_lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&metal_dev))
        .expect("SharedOpsLibrary::load");
    let (metal_turbo, metal_cfg) = run_pipeline_suite(metal_dev, metal_lib.library(), dir.path());

    let diff_turbo = max_abs_diff(&cpu_turbo, &metal_turbo);
    let diff_cfg = max_abs_diff(&cpu_cfg, &metal_cfg);
    assert!(
        diff_turbo < 5e-2,
        "4-step Turbo S3-DiT CPU vs Metal drift too large: max_abs_diff={diff_turbo}"
    );
    assert!(
        diff_cfg < 1e-1,
        "4-step CFG S3-DiT CPU vs Metal drift too large: max_abs_diff={diff_cfg}"
    );
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[test]
fn z_image_e2e_metal_block_fp8_matches_cpu() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = tiny_z_image_config();
    write_synthetic_checkpoint(dir.path(), &cfg, true);

    let opts = ZImageGenOptions::new(32, 32, 4, 42);

    let cpu_dev = Arc::new(CpuContext::new());
    let cpu_lib = CpuOpsLibrary::load();
    let cpu_cond = Arc::new(
        PrecomputedConditioner::deterministic(Arc::clone(&cpu_dev), 4, cfg.cap_feat_dim)
            .expect("cpu cond"),
    );
    let mut cpu_pipe = ZImagePipeline::load_with_backend(
        cpu_dev,
        cpu_lib.library(),
        dir.path(),
        cfg.clone(),
        cpu_cond,
    )
    .expect("cpu block-fp8 pipe");
    let cpu_out = cpu_pipe
        .generate("golden dragon ink wash", None, &opts)
        .expect("cpu gen");

    let metal_dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext::new"));
    let metal_cond = Arc::new(
        PrecomputedConditioner::deterministic(Arc::clone(&metal_dev), 4, cfg.cap_feat_dim)
            .expect("metal cond"),
    );
    let mut metal_pipe =
        ZImagePipeline::load_with_metal_context(metal_dev, dir.path(), cfg, metal_cond)
            .expect("metal block-fp8 pipe");
    let metal_out = metal_pipe
        .generate("golden dragon ink wash", None, &opts)
        .expect("metal gen");

    let diff = max_abs_diff(&cpu_out.latent, &metal_out.latent);
    assert!(
        diff < 5e-2,
        "4-step Block-FP8 S3-DiT CPU vs Metal drift too large: max_abs_diff={diff}"
    );
}
