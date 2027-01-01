#![allow(clippy::disallowed_methods)]

use std::{
    fs,
    sync::{Arc, Mutex},
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::State,
    http::StatusCode,
    routing::{get, post, put},
};
use secrecy::SecretString;

use super::*;

#[test]
fn test_should_parse_and_validate_hf_dataset_specs() {
    assert_eq!(HfDatasetSpec::parse("./local.jsonl").unwrap(), None);

    let s1 = HfDatasetSpec::parse("hf:tatsu-lab/alpaca")
        .unwrap()
        .unwrap();
    assert_eq!(s1.repo_id, "tatsu-lab/alpaca");
    assert_eq!(s1.subset, None);
    assert_eq!(s1.split, "train");
    assert!(!s1.explicit_split);

    let s2 = HfDatasetSpec::parse("hf:HuggingFaceH4/ultrafeedback_binarized:train_prefs")
        .unwrap()
        .unwrap();
    assert_eq!(s2.repo_id, "HuggingFaceH4/ultrafeedback_binarized");
    assert_eq!(s2.subset, None);
    assert_eq!(s2.split, "train_prefs");
    assert!(s2.explicit_split);

    let s3 = HfDatasetSpec::parse("hf:openai/gsm8k:main:test")
        .unwrap()
        .unwrap();
    assert_eq!(s3.repo_id, "openai/gsm8k");
    assert_eq!(s3.subset.as_deref(), Some("main"));
    assert_eq!(s3.split, "test");

    // Reject traversal and invalid URIs
    assert!(HfDatasetSpec::parse("hf:../evil/repo").is_err());
    assert!(HfDatasetSpec::parse("hf:org/repo:../split").is_err());
    assert!(HfDatasetSpec::parse("hf:no_slash").is_err());
    assert!(HfDatasetSpec::parse("hf:a/b:c:d:e").is_err());
}

#[tokio::test]
async fn test_should_pull_hf_dataset_parquet_and_reuse_offline_cache() {
    let payload = b"PAR1fake-parquet-bytes-for-download-testPAR1".to_vec();
    let payload_clone = payload.clone();

    let app = Router::new()
        .route(
            "/api/datasets/demo/tiny/parquet",
            get(|| async {
                Json(serde_json::json!({
                    "default": {
                        "train": ["/shards/0000.parquet"]
                    }
                }))
            }),
        )
        .route(
            "/shards/0000.parquet",
            get(move || {
                let data = payload_clone.clone();
                async move { data }
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let cache_dir = tempfile::tempdir().unwrap();
    let spec = HfDatasetSpec::parse("hf:demo/tiny").unwrap().unwrap();
    let opts = HfDatasetPullOptions {
        endpoint: format!("http://{addr}"),
        token: None,
        cache_root: cache_dir.path().to_path_buf(),
        offline: false,
        max_shards: 8,
    };

    let (dir1, from_cache1) = resolve_or_download_hf_dataset(&spec, &opts).await.unwrap();
    assert!(!from_cache1);
    assert_eq!(fs::read(dir1.join("shard-00000.parquet")).unwrap(), payload);

    // Second call in offline mode must hit local cache with zero network traffic.
    let mut offline_opts = opts.clone();
    offline_opts.offline = true;
    let (dir2, from_cache2) = resolve_or_download_hf_dataset(&spec, &offline_opts)
        .await
        .unwrap();
    assert!(from_cache2);
    assert_eq!(dir1, dir2);

    server.abort();
}

#[derive(Default)]
struct MockHubState {
    created: bool,
    lfs_uploaded_bytes: usize,
    commit_ndjson: String,
}

#[tokio::test]
async fn test_should_push_regular_and_lfs_files_to_hf_hub() {
    let state = Arc::new(Mutex::new(MockHubState::default()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let base_for_lfs = base_url.clone();

    let app = Router::new()
        .route(
            "/api/repos/create",
            post(|State(st): State<Arc<Mutex<MockHubState>>>| async move {
                st.lock().unwrap().created = true;
                (StatusCode::OK, Json(serde_json::json!({ "url": "ok" })))
            }),
        )
        .route(
            "/api/models/alice/demo-lora/preupload/main",
            post(|Json(body): Json<serde_json::Value>| async move {
                let files = body["files"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|f| {
                        let path = f["path"].as_str().unwrap();
                        let mode = if path.ends_with(".safetensors") {
                            "lfs"
                        } else {
                            "regular"
                        };
                        serde_json::json!({
                            "path": path,
                            "uploadMode": mode,
                            "shouldIgnore": false,
                        })
                    })
                    .collect::<Vec<_>>();
                Json(serde_json::json!({ "files": files }))
            }),
        )
        .route(
            "/alice/demo-lora.git/info/lfs/objects/batch",
            post(move |Json(body): Json<serde_json::Value>| {
                let b = base_for_lfs.clone();
                async move {
                    let objs = body["objects"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|o| {
                            let oid = o["oid"].as_str().unwrap();
                            serde_json::json!({
                                "oid": oid,
                                "size": o["size"],
                                "actions": {
                                    "upload": {
                                        "href": format!("{b}/s3/upload/{oid}"),
                                        "header": { "X-Test": "1" }
                                    }
                                }
                            })
                        })
                        .collect::<Vec<_>>();
                    Json(serde_json::json!({ "objects": objs }))
                }
            }),
        )
        .route(
            "/s3/upload/{oid}",
            put(
                |State(st): State<Arc<Mutex<MockHubState>>>, body: Bytes| async move {
                    st.lock().unwrap().lfs_uploaded_bytes += body.len();
                    StatusCode::OK
                },
            ),
        )
        .route(
            "/api/models/alice/demo-lora/commit/main",
            post(
                |State(st): State<Arc<Mutex<MockHubState>>>, body: String| async move {
                    st.lock().unwrap().commit_ndjson = body;
                    Json(serde_json::json!({
                        "commitUrl": "http://mock/alice/demo-lora/commit/abc123"
                    }))
                },
            ),
        )
        .with_state(Arc::clone(&state));

    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let src = tempfile::tempdir().unwrap();
    fs::write(
        src.path().join("adapter_config.json"),
        r#"{"r":16,"lora_alpha":32}"#,
    )
    .unwrap();
    let weights = vec![42_u8; 2048];
    fs::write(src.path().join("adapter_model.safetensors"), &weights).unwrap();
    // Hidden file must be skipped automatically.
    fs::write(src.path().join(".DS_Store"), b"ignore").unwrap();

    let report = push_to_hf_hub(&PushHubOptions {
        source_path: src.path().to_path_buf(),
        repo_id: "alice/demo-lora".to_owned(),
        is_dataset: false,
        private: true,
        commit_message: "Upload trained LoRA".to_owned(),
        endpoint: base_url,
        token: SecretString::from("hf_test_token".to_owned()),
    })
    .await
    .unwrap();

    assert_eq!(report.regular_files, 1);
    assert_eq!(report.lfs_files, 1);
    assert_eq!(
        report.commit_url.as_deref(),
        Some("http://mock/alice/demo-lora/commit/abc123")
    );

    let guard = state.lock().unwrap();
    assert!(guard.created);
    assert_eq!(guard.lfs_uploaded_bytes, 2048);
    assert!(guard.commit_ndjson.contains("\"key\":\"file\""));
    assert!(guard.commit_ndjson.contains("\"key\":\"lfsFile\""));
    assert!(!guard.commit_ndjson.contains(".DS_Store"));

    server.abort();
}

#[tokio::test]
async fn test_should_auto_download_model_snapshot_and_hit_offline_cache() {
    let app = Router::new()
        .route(
            "/api/models/demo/mini-lm/revision/main",
            get(|| async {
                Json(serde_json::json!({
                    "sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "siblings": [
                        { "rfilename": "config.json" },
                        { "rfilename": "tokenizer.json" },
                        { "rfilename": "model.safetensors" },
                        { "rfilename": "README.md" }
                    ]
                }))
            }),
        )
        .route(
            "/demo/mini-lm/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/{file}",
            get(
                |axum::extract::Path(file): axum::extract::Path<String>| async move {
                    format!("bytes-for-{file}")
                },
            ),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let hub_root = tempfile::tempdir().unwrap();
    let opts = HfDatasetPullOptions {
        endpoint: format!("http://{addr}"),
        token: None,
        cache_root: hub_root.path().to_path_buf(),
        offline: false,
        max_shards: 8,
    };

    let snap1 = download_hf_model_snapshot("demo/mini-lm", hub_root.path(), &opts)
        .await
        .unwrap();
    assert!(snap1.join("config.json").is_file());
    assert!(snap1.join("tokenizer.json").is_file());
    assert!(snap1.join("model.safetensors").is_file());
    assert!(!snap1.join("README.md").exists());

    let mut offline_opts = opts.clone();
    offline_opts.offline = true;
    let snap2 = download_hf_model_snapshot("demo/mini-lm", hub_root.path(), &offline_opts)
        .await
        .unwrap();
    assert_eq!(snap1, snap2);

    server.abort();
}

#[tokio::test]
async fn test_should_reject_traversal_sibling_and_accept_double_dot_filename_and_subdir() {
    use axum::{Router, routing::get};

    let sha = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let app = Router::new()
        .route("/demo/evil-lm/revision/main", get(|| async { "unused" }))
        .route(
            "/api/models/demo/evil-lm/revision/main",
            get(move || async move {
                axum::Json(serde_json::json!({
                    "sha": sha,
                    "siblings": [
                        { "rfilename": "config.json" },
                        { "rfilename": "../escape.safetensors" }
                    ]
                }))
            }),
        )
        .route(
            "/api/models/demo/valid-lm/revision/main",
            get(move || async move {
                axum::Json(serde_json::json!({
                    "sha": sha,
                    "siblings": [
                        { "rfilename": "config.json" },
                        { "rfilename": "tokenizer.json" },
                        { "rfilename": "a..b.safetensors" },
                        { "rfilename": "alignment_tokenizer/tokenizer.json" }
                    ]
                }))
            }),
        )
        .route(
            "/demo/valid-lm/resolve/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/{*file}",
            get(
                |axum::extract::Path(file): axum::extract::Path<String>| async move {
                    format!("bytes-for-{file}")
                },
            ),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let hub_root = tempfile::tempdir().unwrap();
    let opts = HfDatasetPullOptions {
        endpoint: format!("http://{addr}"),
        token: None,
        cache_root: hub_root.path().to_path_buf(),
        offline: false,
        max_shards: 8,
    };

    let err = download_hf_model_snapshot("demo/evil-lm", hub_root.path(), &opts)
        .await
        .expect_err("traversal sibling must fail entire download");
    assert!(
        err.to_string().contains("repository file list"),
        "unexpected error: {err}"
    );

    let ok_dir = download_hf_model_snapshot("demo/valid-lm", hub_root.path(), &opts)
        .await
        .expect("valid a..b.safetensors must succeed");
    assert!(ok_dir.join("a..b.safetensors").is_file());

    server.abort();
}

#[test]
fn test_should_report_configured_client_version() {
    set_client_version("2026.12.0");
    assert_eq!(client_version(), "2026.12.0");
}
