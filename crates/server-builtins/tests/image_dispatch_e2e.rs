//! Orthogonal HTTP/dispatch & native checkpoint E2E tests for `POST /v1/images/generations`
//! covering both `FLUX.1-schnell` (+ runtime LoRA) and `Tongyi-MAI/Z-Image-Turbo` (6B S3-DiT).
#![cfg(feature = "image")]
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::disallowed_methods)]

mod common;

use std::sync::{Arc, Mutex};

use axum::{Router, http::StatusCode};
use base64::Engine as _;
use common::{TestDriver, send_json};
use serde_json::{Value, json};
use tensa_flux_schnell::ImageGenConfig;
use tensa_runtime::{
    ArtifactStore, JobManager, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    ModelManager, Result as RuntimeResult, RuntimeConfig,
};
use tensa_server::TensaServerState;
use tensa_server_builtins::{
    build_platform_router,
    image::{
        DEFAULT_Z_IMAGE_MODEL_ID, FluxEngine, FluxGenerated, LoadedFlux, LoadedZImage,
        Z_IMAGE_DEFAULT_STEPS, Z_IMAGE_TURBO_HF_REPO, ZImageEngine, ZImageGenRequest,
        ZImageGenerated, is_z_image_dir, is_z_image_model_id, rgb_to_png_bytes,
    },
};
use tensa_z_image::ZImageRgb;

fn solid_png(width: usize, height: usize, rgb: [u8; 3]) -> Vec<u8> {
    let mut pixels_rgb = Vec::with_capacity(width * height * 3);
    for _ in 0..(width * height) {
        pixels_rgb.extend_from_slice(&rgb);
    }
    rgb_to_png_bytes(&ZImageRgb {
        width,
        height,
        pixels_rgb,
    })
    .expect("encode solid png")
}

#[derive(Debug, Clone)]
struct RecordedFluxCall {
    prompt: String,
    width: usize,
    height: usize,
    steps: usize,
    seed: u64,
    lora_count: usize,
}

#[derive(Debug, Default)]
struct MockFluxEngine {
    calls: Arc<Mutex<Vec<RecordedFluxCall>>>,
}

impl FluxEngine for MockFluxEngine {
    fn generate_png(&self, prompt: &str, cfg: &ImageGenConfig) -> Result<FluxGenerated, String> {
        self.calls.lock().unwrap().push(RecordedFluxCall {
            prompt: prompt.to_owned(),
            width: cfg.width,
            height: cfg.height,
            steps: cfg.steps,
            seed: cfg.seed,
            lora_count: cfg.loras.len(),
        });
        Ok(FluxGenerated {
            png_bytes: solid_png(cfg.width.min(64), cfg.height.min(64), [220, 80, 50]),
            active_loras: cfg.loras.len(),
        })
    }
}

#[derive(Debug, Clone)]
struct RecordedZImageCall {
    prompt: String,
    negative_prompt: Option<String>,
    width: usize,
    height: usize,
    steps: usize,
    guidance_scale: f32,
    cfg_rescale: f32,
    seed: u64,
}

#[derive(Debug, Default)]
struct MockZImageEngine {
    calls: Arc<Mutex<Vec<RecordedZImageCall>>>,
}

impl ZImageEngine for MockZImageEngine {
    fn generate_png(&self, req: &ZImageGenRequest) -> Result<ZImageGenerated, String> {
        self.calls.lock().unwrap().push(RecordedZImageCall {
            prompt: req.prompt.clone(),
            negative_prompt: req.negative_prompt.clone(),
            width: req.options.width,
            height: req.options.height,
            steps: req.options.steps,
            guidance_scale: req.options.guidance_scale,
            cfg_rescale: req.options.cfg_rescale,
            seed: req.options.seed,
        });
        Ok(ZImageGenerated {
            png_bytes: solid_png(
                req.options.width.min(64),
                req.options.height.min(64),
                [45, 130, 210],
            ),
            width: req.options.width,
            height: req.options.height,
            steps_executed: req.options.steps,
            seed: req.options.seed,
        })
    }
}

#[derive(Debug)]
struct StaticFluxLoader(Arc<MockFluxEngine>);

impl ModelLoader for StaticFluxLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let engine: Arc<dyn FluxEngine> = Arc::clone(&self.0) as Arc<dyn FluxEngine>;
        Ok(Box::new(LoadedFlux::from_engine(
            desc.id.clone(),
            desc.estimated_bytes,
            engine,
        )))
    }
}

#[derive(Debug)]
struct StaticZImageLoader(Arc<MockZImageEngine>);

impl ModelLoader for StaticZImageLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let engine: Arc<dyn ZImageEngine> = Arc::clone(&self.0) as Arc<dyn ZImageEngine>;
        Ok(Box::new(LoadedZImage::from_engine(
            desc.id.clone(),
            desc.estimated_bytes,
            engine,
        )))
    }
}

fn build_harness(
    register_models: bool,
) -> (
    tempfile::TempDir,
    Router,
    Arc<MockFluxEngine>,
    Arc<MockZImageEngine>,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
    let flux_engine = Arc::new(MockFluxEngine::default());
    let z_engine = Arc::new(MockZImageEngine::default());

    if register_models {
        models.register_model(
            ModelDescriptor {
                id: "flux-schnell".to_owned(),
                family: "flux-schnell".to_owned(),
                capabilities: vec![ModelCapability::Image],
                estimated_bytes: 1024 * 1024,
                source_path: None,
                default_keep_alive_s: Some(300),
            },
            Arc::new(StaticFluxLoader(Arc::clone(&flux_engine))),
        );
        models.register_model(
            ModelDescriptor {
                id: DEFAULT_Z_IMAGE_MODEL_ID.to_owned(),
                family: "z-image-turbo".to_owned(),
                capabilities: vec![ModelCapability::Image],
                estimated_bytes: 1024 * 1024,
                source_path: None,
                default_keep_alive_s: Some(300),
            },
            Arc::new(StaticZImageLoader(Arc::clone(&z_engine))),
        );
    }

    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
    let state = TensaServerState::new(models, jobs, artifacts, "0.20.3-test");
    let router = build_platform_router(state);
    (dir, router, flux_engine, z_engine)
}

#[tokio::test]
async fn dispatches_flux_and_z_image_independently_with_schema_compliance() {
    let (_dir, router, flux_engine, z_engine) = build_harness(true);

    // 1. FLUX.1-schnell dispatch with runtime LoRA and default 4 steps.
    let (status, body) = send_json(
        &router,
        "POST",
        "/v1/images/generations",
        Some(json!({
            "model": "flux-schnell",
            "prompt": "editorial ceramic vase on warm travertine stone",
            "size": "512x512",
            "seed": 77,
            "loras": [{ "path": "/tmp/warm-film.safetensors", "scale": 0.75 }]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "flux body={body}");
    assert_eq!(body["model"], "flux-schnell");
    assert_eq!(body["engine"], "flux-schnell");
    assert!(body["created"].as_u64().unwrap_or(0) > 0);
    assert_eq!(body["activeLoras"], json!(1));
    let data = body["data"].as_array().expect("data array");
    assert_eq!(data.len(), 1);
    assert_eq!(data[0]["seed"], 77);
    let png = base64::engine::general_purpose::STANDARD
        .decode(data[0]["b64_json"].as_str().expect("b64_json"))
        .expect("decode base64");
    let decoded = image::load_from_memory(&png).expect("valid png").to_rgb8();
    assert_eq!(decoded.get_pixel(0, 0).0, [220, 80, 50]);

    let flux_calls = flux_engine.calls.lock().unwrap().clone();
    assert_eq!(flux_calls.len(), 1);
    assert_eq!(
        flux_calls[0].prompt,
        "editorial ceramic vase on warm travertine stone"
    );
    assert_eq!(flux_calls[0].width, 512);
    assert_eq!(flux_calls[0].height, 512);
    assert_eq!(flux_calls[0].seed, 77);
    assert_eq!(flux_calls[0].steps, 4);
    assert_eq!(flux_calls[0].lora_count, 1);

    // 2. Z-Image-Turbo dispatch with default 8 steps, negative prompt, CFG, and batch n=3.
    let (status, body) = send_json(
        &router,
        "POST",
        "/v1/images/generations",
        Some(json!({
            "model": DEFAULT_Z_IMAGE_MODEL_ID,
            "prompt": "misty mountain pavilion in ink wash style",
            "negative_prompt": "blurry, watermark",
            "size": "1024x576",
            "n": 3,
            "guidance_scale": 3.5,
            "cfg_rescale": 0.5,
            "seed": 100
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "z-image body={body}");
    assert_eq!(body["model"], DEFAULT_Z_IMAGE_MODEL_ID);
    assert_eq!(body["engine"], "z-image-turbo");
    assert_eq!(body["activeLoras"], json!(0));
    let z_data = body["data"].as_array().expect("z-image data");
    assert_eq!(z_data.len(), 3);
    for (idx, item) in z_data.iter().enumerate() {
        assert_eq!(item["seed"], 100 + idx as u64);
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(item["b64_json"].as_str().expect("b64_json"))
            .expect("decode base64");
        let img = image::load_from_memory(&bytes)
            .expect("valid png")
            .to_rgb8();
        assert_eq!(img.get_pixel(0, 0).0, [45, 130, 210]);
    }

    let z_calls = z_engine.calls.lock().unwrap().clone();
    assert_eq!(z_calls.len(), 3);
    assert_eq!(
        z_calls[0].prompt,
        "misty mountain pavilion in ink wash style"
    );
    assert_eq!(z_calls[0].steps, Z_IMAGE_DEFAULT_STEPS);
    assert_eq!(
        z_calls[0].negative_prompt.as_deref(),
        Some("blurry, watermark")
    );
    assert!((z_calls[0].guidance_scale - 3.5).abs() < 1e-6);
    assert!((z_calls[0].cfg_rescale - 0.5).abs() < 1e-6);
    assert_eq!(z_calls[0].width, 1024);
    assert_eq!(z_calls[0].height, 576);
    assert_eq!(z_calls[2].seed, 102);

    // 3. Engine-specific validation: steps=60 succeeds on Z-Image (max 100), fails on FLUX (max
    //    50).
    let (s_z, _) = send_json(
        &router,
        "POST",
        "/v1/images/generations",
        Some(json!({
            "model": DEFAULT_Z_IMAGE_MODEL_ID,
            "prompt": "sunlit courtyard",
            "size": "512x512",
            "steps": 60
        })),
    )
    .await;
    assert_eq!(s_z, StatusCode::OK);

    let (s_flux, b_flux) = send_json(
        &router,
        "POST",
        "/v1/images/generations",
        Some(json!({
            "model": "flux-schnell",
            "prompt": "sunlit courtyard",
            "size": "512x512",
            "steps": 60
        })),
    )
    .await;
    assert_eq!(s_flux, StatusCode::BAD_REQUEST);
    assert_eq!(b_flux["code"], "invalid_config");

    // 4. LoRA passed to Z-Image is rejected cleanly with 400 invalid_config.
    let (s_lora, b_lora) = send_json(
        &router,
        "POST",
        "/v1/images/generations",
        Some(json!({
            "model": DEFAULT_Z_IMAGE_MODEL_ID,
            "prompt": "sunlit courtyard",
            "size": "512x512",
            "loras": [{ "path": "/tmp/a.safetensors", "scale": 1.0 }]
        })),
    )
    .await;
    assert_eq!(s_lora, StatusCode::BAD_REQUEST);
    assert_eq!(b_lora["code"], "invalid_config");
}

#[tokio::test]
async fn async_job_lifecycle_stores_z_image_png_artifact() {
    let (_dir, router, _, _) = build_harness(true);

    let (status, accepted) = send_json(
        &router,
        "POST",
        "/v1/images/generations",
        Some(json!({
            "model": DEFAULT_Z_IMAGE_MODEL_ID,
            "prompt": "autumn cedar forest at dawn",
            "size": "512x512",
            "response_format": "job"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "accepted={accepted}");
    let job_id = accepted["id"].as_str().expect("job id").to_owned();

    let mut artifact_id = None;
    for _ in 0..40 {
        let (st, job) = send_json(&router, "GET", &format!("/v1/jobs/{job_id}"), None).await;
        assert_eq!(st, StatusCode::OK);
        if job["state"] == "completed" {
            artifact_id = job["artifactId"].as_str().map(ToOwned::to_owned);
            break;
        }
        assert_ne!(job["state"], "failed", "job failed: {job}");
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let artifact_id = artifact_id.expect("job must complete with artifactId");

    let (meta_st, meta) = send_json(
        &router,
        "GET",
        &format!("/v1/artifacts/{artifact_id}/meta"),
        None,
    )
    .await;
    assert_eq!(meta_st, StatusCode::OK);
    assert_eq!(meta["modelId"], DEFAULT_Z_IMAGE_MODEL_ID);
    assert_eq!(meta["metadata"]["engine"], "z-image-turbo");
}

#[tokio::test]
async fn rejects_invalid_inputs_and_missing_models() {
    let (_dir, router, _, _) = build_harness(false);

    let cases: &[(Value, &str)] = &[
        (json!({ "prompt": "   " }), "invalid_prompt"),
        (json!({ "prompt": "x".repeat(8193) }), "invalid_prompt"),
        (
            json!({ "prompt": "ok", "negative_prompt": "n".repeat(8193) }),
            "invalid_prompt",
        ),
        (json!({ "prompt": "ok", "size": "bad" }), "invalid_size"),
        (
            json!({ "prompt": "ok", "size": "500x512" }),
            "invalid_config",
        ),
        (json!({ "prompt": "ok", "n": 0 }), "invalid_config"),
        (json!({ "prompt": "ok", "n": 5 }), "invalid_config"),
        (json!({ "prompt": "ok", "steps": 0 }), "invalid_config"),
        (json!({ "prompt": "ok", "steps": 101 }), "invalid_config"),
        (
            json!({ "prompt": "ok", "guidance_scale": -1.0 }),
            "invalid_config",
        ),
        (
            json!({ "prompt": "ok", "guidance_scale": 50.0 }),
            "invalid_config",
        ),
        (
            json!({ "prompt": "ok", "cfg_rescale": 1.5 }),
            "invalid_config",
        ),
        (
            json!({ "prompt": "ok", "response_format": "url" }),
            "invalid_config",
        ),
        (
            json!({ "prompt": "ok", "model": "bad\nmodel" }),
            "invalid_config",
        ),
    ];

    for (payload, expected_code) in cases {
        let (status, body) = send_json(
            &router,
            "POST",
            "/v1/images/generations",
            Some(payload.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "payload={payload}");
        assert_eq!(
            body["code"], *expected_code,
            "payload={payload} body={body}"
        );
    }

    let (status, body) = send_json(
        &router,
        "POST",
        "/v1/images/generations",
        Some(json!({ "prompt": "minimalist studio lamp", "size": "512x512" })),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["code"], "image_model_unavailable");
}

#[test]
fn z_image_detection_and_png_encoding_invariants() {
    assert!(is_z_image_model_id(Z_IMAGE_TURBO_HF_REPO));
    assert!(is_z_image_model_id(DEFAULT_Z_IMAGE_MODEL_ID));
    assert!(is_z_image_model_id("custom_Z_Image_fp8"));
    assert!(!is_z_image_model_id("flux-schnell"));

    let dir = tempfile::tempdir().expect("tempdir");
    let diffusers_dir = dir.path().join("z-diffusers");
    std::fs::create_dir_all(diffusers_dir.join("transformer")).unwrap();
    std::fs::write(
        diffusers_dir.join("transformer/config.json"),
        r#"{"dim":3840,"cap_feat_dim":2560,"all_patch_size":[2]}"#,
    )
    .unwrap();
    assert!(is_z_image_dir(&diffusers_dir));

    let flux_dir = dir.path().join("flux-dir");
    std::fs::create_dir_all(&flux_dir).unwrap();
    std::fs::write(flux_dir.join("flux1-schnell.safetensors"), b"flux").unwrap();
    assert!(!is_z_image_dir(&flux_dir));

    let bad_rgb = ZImageRgb {
        width: 4,
        height: 4,
        pixels_rgb: vec![0; 10],
    };
    assert!(rgb_to_png_bytes(&bad_rgb).is_err());
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod native_z_image_metal {
    use std::{collections::BTreeMap, path::Path};

    use half::bf16;
    use safetensors::{Dtype, serialize, tensor::TensorView};
    use tensa_server_builtins::image::{FluxLoader, ZImageLoader};
    use tensa_z_image::ZImageConfig;

    use super::*;

    struct TensorEntry {
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn insert_bf16(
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
                bytes: bf16_bytes(vals),
            },
        );
    }

    fn insert_lin(
        map: &mut BTreeMap<String, TensorEntry>,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        with_bias: bool,
    ) {
        let w = vec![0.01_f32; out_dim * in_dim];
        insert_bf16(map, format!("{prefix}.weight"), vec![out_dim, in_dim], &w);
        if with_bias {
            insert_bf16(
                map,
                format!("{prefix}.bias"),
                vec![out_dim],
                &vec![0.0; out_dim],
            );
        }
    }

    fn insert_block(
        map: &mut BTreeMap<String, TensorEntry>,
        prefix: &str,
        cfg: &ZImageConfig,
        modulated: bool,
    ) {
        let dim = cfg.dim;
        let hd = cfg.head_dim();
        let q_dim = cfg.n_heads * hd;
        let kv_dim = cfg.n_kv_heads * hd;
        let ffn_dim = cfg.ffn_hidden_dim().unwrap();
        let adaln = cfg.adaln_embed_dim();

        if modulated {
            insert_lin(
                map,
                &format!("{prefix}.adaLN_modulation.0"),
                dim * 4,
                adaln,
                true,
            );
        }
        let ones = vec![1.0_f32; dim];
        let ones_hd = vec![1.0_f32; hd];
        insert_bf16(
            map,
            format!("{prefix}.attention_norm1.weight"),
            vec![dim],
            &ones,
        );
        insert_bf16(
            map,
            format!("{prefix}.attention_norm2.weight"),
            vec![dim],
            &ones,
        );
        insert_bf16(map, format!("{prefix}.ffn_norm1.weight"), vec![dim], &ones);
        insert_bf16(map, format!("{prefix}.ffn_norm2.weight"), vec![dim], &ones);
        insert_lin(map, &format!("{prefix}.attention.to_q"), q_dim, dim, false);
        insert_lin(map, &format!("{prefix}.attention.to_k"), kv_dim, dim, false);
        insert_lin(map, &format!("{prefix}.attention.to_v"), kv_dim, dim, false);
        insert_lin(
            map,
            &format!("{prefix}.attention.to_out.0"),
            dim,
            q_dim,
            false,
        );
        insert_bf16(
            map,
            format!("{prefix}.attention.norm_q.weight"),
            vec![hd],
            &ones_hd,
        );
        insert_bf16(
            map,
            format!("{prefix}.attention.norm_k.weight"),
            vec![hd],
            &ones_hd,
        );
        insert_lin(
            map,
            &format!("{prefix}.feed_forward.w1"),
            ffn_dim,
            dim,
            false,
        );
        insert_lin(
            map,
            &format!("{prefix}.feed_forward.w3"),
            ffn_dim,
            dim,
            false,
        );
        insert_lin(
            map,
            &format!("{prefix}.feed_forward.w2"),
            dim,
            ffn_dim,
            false,
        );
    }

    fn write_tiny_z_image_checkpoint(root: &Path) {
        let cfg_json = r#"{
            "dim": 64,
            "n_layers": 1,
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
        let cfg = ZImageConfig::from_json_str(cfg_json).unwrap();
        let tf_dir = root.join("transformer");
        std::fs::create_dir_all(&tf_dir).unwrap();
        std::fs::write(tf_dir.join("config.json"), cfg_json).unwrap();

        let mut map = BTreeMap::new();
        insert_lin(
            &mut map,
            "t_embedder.mlp.0",
            cfg.timestep_mid_dim(),
            cfg.timestep_freq_dim(),
            true,
        );
        insert_lin(
            &mut map,
            "t_embedder.mlp.2",
            cfg.adaln_embed_dim(),
            cfg.timestep_mid_dim(),
            true,
        );
        insert_bf16(
            &mut map,
            "cap_embedder.0.weight",
            vec![cfg.cap_feat_dim],
            &vec![1.0_f32; cfg.cap_feat_dim],
        );
        insert_lin(&mut map, "cap_embedder.1", cfg.dim, cfg.cap_feat_dim, true);
        insert_lin(
            &mut map,
            "all_x_embedder.2-1",
            cfg.dim,
            cfg.patch_dim().unwrap(),
            true,
        );
        insert_block(&mut map, "noise_refiner.0", &cfg, true);
        insert_block(&mut map, "context_refiner.0", &cfg, false);
        insert_block(&mut map, "layers.0", &cfg, true);
        insert_lin(
            &mut map,
            "all_final_layer.2-1.adaLN_modulation.1",
            cfg.dim,
            cfg.adaln_embed_dim(),
            true,
        );
        insert_lin(
            &mut map,
            "all_final_layer.2-1.linear",
            cfg.patch_dim().unwrap(),
            cfg.dim,
            true,
        );

        let views: Vec<(String, TensorView<'_>)> = map
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    TensorView::new(v.dtype, v.shape.clone(), &v.bytes).unwrap(),
                )
            })
            .collect();
        let bytes = serialize(views, None).unwrap();
        std::fs::write(tf_dir.join("model.safetensors"), bytes).unwrap();
    }

    #[tokio::test]
    async fn native_z_image_loader_and_flux_loader_auto_dispatch_produce_valid_png() {
        let Ok(Some(backend_wrapper)) = common::open_backend_or_skip() else {
            return;
        };
        let backend = backend_wrapper.device();

        let ckpt_dir = tempfile::tempdir().expect("ckpt dir");
        write_tiny_z_image_checkpoint(ckpt_dir.path());
        assert!(is_z_image_dir(ckpt_dir.path()));

        let runtime_dir = tempfile::tempdir().expect("runtime dir");
        let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());

        // Register once via ZImageLoader and once via FluxLoader (auto-detecting Z-Image dir).
        models.register_model(
            ModelDescriptor {
                id: Z_IMAGE_TURBO_HF_REPO.to_owned(),
                family: "z-image-turbo".to_owned(),
                capabilities: vec![ModelCapability::Image],
                estimated_bytes: 1024 * 1024,
                source_path: Some(ckpt_dir.path().to_path_buf()),
                default_keep_alive_s: Some(60),
            },
            Arc::new(ZImageLoader::new(
                Arc::clone(&backend),
                ckpt_dir.path().to_path_buf(),
            )),
        );
        models.register_model(
            ModelDescriptor {
                id: "z-image-auto".to_owned(),
                family: "image".to_owned(),
                capabilities: vec![ModelCapability::Image],
                estimated_bytes: 1024 * 1024,
                source_path: Some(ckpt_dir.path().to_path_buf()),
                default_keep_alive_s: Some(60),
            },
            Arc::new(FluxLoader::new(backend, ckpt_dir.path().to_path_buf())),
        );

        let state = TensaServerState::new(
            models,
            JobManager::new(),
            ArtifactStore::open(runtime_dir.path()).expect("artifacts"),
            "0.20.3-test",
        );
        let router = build_platform_router(state);

        for model_id in [Z_IMAGE_TURBO_HF_REPO, "z-image-auto"] {
            let (status, body) = send_json(
                &router,
                "POST",
                "/v1/images/generations",
                Some(json!({
                    "model": model_id,
                    "prompt": "bamboo courtyard in morning fog",
                    "size": "64x64",
                    "steps": 2,
                    "seed": 19
                })),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "model={model_id} body={body}");
            assert_eq!(body["engine"], "z-image-turbo");
            let b64 = body["data"][0]["b64_json"].as_str().expect("b64_json");
            let png = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .expect("decode b64");
            let decoded = image::load_from_memory(&png).expect("valid png").to_rgb8();
            assert_eq!(decoded.dimensions(), (64, 64));
        }
    }

    fn add_f32_entry(
        map: &mut BTreeMap<String, TensorEntry>,
        seed: &mut u64,
        name: String,
        shape: Vec<usize>,
        scale: f32,
        bias_one: bool,
    ) {
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(n * 4);
        for _ in 0..n {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32);
            let v = (u * 2.0 - 1.0) * scale + if bias_one { 1.0 } else { 0.0 };
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        map.insert(
            name,
            TensorEntry {
                dtype: Dtype::F32,
                shape,
                bytes,
            },
        );
    }

    fn add_vae_resnet(
        map: &mut BTreeMap<String, TensorEntry>,
        seed: &mut u64,
        p: &str,
        ic: usize,
        oc: usize,
    ) {
        add_f32_entry(map, seed, format!("{p}.norm1.weight"), vec![ic], 0.05, true);
        add_f32_entry(map, seed, format!("{p}.norm1.bias"), vec![ic], 0.02, false);
        add_f32_entry(
            map,
            seed,
            format!("{p}.conv1.weight"),
            vec![oc, ic, 3, 3],
            0.08,
            false,
        );
        add_f32_entry(map, seed, format!("{p}.conv1.bias"), vec![oc], 0.02, false);
        add_f32_entry(map, seed, format!("{p}.norm2.weight"), vec![oc], 0.05, true);
        add_f32_entry(map, seed, format!("{p}.norm2.bias"), vec![oc], 0.02, false);
        add_f32_entry(
            map,
            seed,
            format!("{p}.conv2.weight"),
            vec![oc, oc, 3, 3],
            0.08,
            false,
        );
        add_f32_entry(map, seed, format!("{p}.conv2.bias"), vec![oc], 0.02, false);
        if ic != oc {
            add_f32_entry(
                map,
                seed,
                format!("{p}.conv_shortcut.weight"),
                vec![oc, ic, 1, 1],
                0.1,
                false,
            );
            add_f32_entry(
                map,
                seed,
                format!("{p}.conv_shortcut.bias"),
                vec![oc],
                0.02,
                false,
            );
        }
    }

    fn write_tiny_autoencoder_kl_vae(vae_dir: &Path) {
        let cfg_json = r#"{
            "_class_name": "AutoencoderKL",
            "block_out_channels": [8, 8, 16, 16],
            "latent_channels": 16,
            "layers_per_block": 2,
            "norm_num_groups": 4,
            "out_channels": 3,
            "scaling_factor": 0.3611,
            "shift_factor": 0.1159,
            "mid_block_add_attention": true,
            "use_post_quant_conv": false
        }"#;
        std::fs::create_dir_all(vae_dir).unwrap();
        std::fs::write(vae_dir.join("config.json"), cfg_json).unwrap();

        let mut seed = 0xD1FF_0042_u64;
        let mut map: BTreeMap<String, TensorEntry> = BTreeMap::new();
        add_f32_entry(
            &mut map,
            &mut seed,
            "decoder.conv_in.weight".into(),
            vec![16, 16, 3, 3],
            0.1,
            false,
        );
        add_f32_entry(
            &mut map,
            &mut seed,
            "decoder.conv_in.bias".into(),
            vec![16],
            0.02,
            false,
        );
        add_vae_resnet(&mut map, &mut seed, "decoder.mid_block.resnets.0", 16, 16);
        let ap = "decoder.mid_block.attentions.0";
        add_f32_entry(
            &mut map,
            &mut seed,
            format!("{ap}.group_norm.weight"),
            vec![16],
            0.05,
            true,
        );
        add_f32_entry(
            &mut map,
            &mut seed,
            format!("{ap}.group_norm.bias"),
            vec![16],
            0.02,
            false,
        );
        for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
            add_f32_entry(
                &mut map,
                &mut seed,
                format!("{ap}.{proj}.weight"),
                vec![16, 16],
                0.08,
                false,
            );
            add_f32_entry(
                &mut map,
                &mut seed,
                format!("{ap}.{proj}.bias"),
                vec![16],
                0.02,
                false,
            );
        }
        add_vae_resnet(&mut map, &mut seed, "decoder.mid_block.resnets.1", 16, 16);

        let blocks = [16usize, 16, 8, 8];
        let mut prev = 16usize;
        for (i, &oc) in blocks.iter().enumerate() {
            for r in 0..=2 {
                add_vae_resnet(
                    &mut map,
                    &mut seed,
                    &format!("decoder.up_blocks.{i}.resnets.{r}"),
                    prev,
                    oc,
                );
                prev = oc;
            }
            if i + 1 < blocks.len() {
                let up = format!("decoder.up_blocks.{i}.upsamplers.0.conv");
                add_f32_entry(
                    &mut map,
                    &mut seed,
                    format!("{up}.weight"),
                    vec![oc, oc, 3, 3],
                    0.08,
                    false,
                );
                add_f32_entry(
                    &mut map,
                    &mut seed,
                    format!("{up}.bias"),
                    vec![oc],
                    0.02,
                    false,
                );
            }
        }
        add_f32_entry(
            &mut map,
            &mut seed,
            "decoder.conv_norm_out.weight".into(),
            vec![8],
            0.05,
            true,
        );
        add_f32_entry(
            &mut map,
            &mut seed,
            "decoder.conv_norm_out.bias".into(),
            vec![8],
            0.02,
            false,
        );
        add_f32_entry(
            &mut map,
            &mut seed,
            "decoder.conv_out.weight".into(),
            vec![3, 8, 3, 3],
            0.25,
            false,
        );
        add_f32_entry(
            &mut map,
            &mut seed,
            "decoder.conv_out.bias".into(),
            vec![3],
            0.05,
            false,
        );

        let views: Vec<(String, TensorView<'_>)> = map
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    TensorView::new(v.dtype, v.shape.clone(), &v.bytes).unwrap(),
                )
            })
            .collect();
        let bytes = serialize(views, None).unwrap();
        std::fs::write(vae_dir.join("diffusion_pytorch_model.safetensors"), bytes).unwrap();
    }

    #[tokio::test]
    async fn native_z_image_loader_selects_autoencoder_kl_and_produces_non_degenerate_png() {
        let Ok(Some(backend_wrapper)) = common::open_backend_or_skip() else {
            return;
        };
        let backend = backend_wrapper.device();

        let ckpt_dir = tempfile::tempdir().expect("ckpt dir");
        write_tiny_z_image_checkpoint(ckpt_dir.path());
        write_tiny_autoencoder_kl_vae(&ckpt_dir.path().join("vae"));

        // Direct loader inspection confirms `AutoencoderKlDecoder` was selected.
        let loaded = LoadedZImage::load_on(
            Arc::clone(&backend),
            "z-image-vae-direct".to_owned(),
            ckpt_dir.path().to_path_buf(),
            1024 * 1024,
        )
        .expect("load Z-Image with real AutoencoderKL");
        let meta = loaded.runtime_metadata();
        assert_eq!(
            meta.get("vae").map(String::as_str),
            Some("autoencoder_kl"),
            "expected AutoencoderKL VAE to be active, got {meta:?}"
        );
        drop(loaded);

        // Full HTTP E2E via ZImageLoader + ModelManager + POST /v1/images/generations.
        let runtime_dir = tempfile::tempdir().expect("runtime dir");
        let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
        models.register_model(
            ModelDescriptor {
                id: "z-image-with-vae".to_owned(),
                family: "z-image-turbo".to_owned(),
                capabilities: vec![ModelCapability::Image],
                estimated_bytes: 1024 * 1024,
                source_path: Some(ckpt_dir.path().to_path_buf()),
                default_keep_alive_s: Some(60),
            },
            Arc::new(ZImageLoader::new(backend, ckpt_dir.path().to_path_buf())),
        );
        let state = TensaServerState::new(
            models,
            JobManager::new(),
            ArtifactStore::open(runtime_dir.path()).expect("artifacts"),
            "0.20.3-test",
        );
        let router = build_platform_router(state);

        let (status, body) = send_json(
            &router,
            "POST",
            "/v1/images/generations",
            Some(json!({
                "model": "z-image-with-vae",
                "prompt": "alpine lake reflection at golden hour",
                "size": "64x64",
                "steps": 2,
                "seed": 42
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "body={body}");
        assert_eq!(body["engine"], "z-image-turbo");
        let b64 = body["data"][0]["b64_json"].as_str().expect("b64_json");
        let png = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("decode b64");
        let img = image::load_from_memory(&png).expect("valid png").to_rgb8();
        assert_eq!(img.dimensions(), (64, 64));

        // Verify non-degenerate RGB output (multiple distinct pixel values, not all zero/flat).
        let raw = img.as_raw();
        let min_px = raw.iter().copied().min().unwrap_or(0);
        let max_px = raw.iter().copied().max().unwrap_or(0);
        assert!(
            max_px > min_px,
            "AutoencoderKL PNG must be non-degenerate (min={min_px}, max={max_px})"
        );
    }
}
