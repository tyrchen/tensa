#![forbid(unsafe_code)]

use axum::{Router, routing::get};
use serde_json::json;
use tensa_core::RepoPath;
use tensa_hub::{
    DownloadFilter, is_complete_model_snapshot, part_path_for, validate_endpoint, validate_repo_id,
    validate_revision, validate_snapshot_sha,
};
use tokio::net::TcpListener;

use super::{
    HubOptions, INDEXTTS_REQUIRED_FILES, find_preset, format_bytes, resolve_or_download_model,
};

#[test]
fn test_should_validate_hf_inputs_strictly() {
    assert!(validate_repo_id("mlx-community/Qwen4-35B-A3B-oQ4e-mtp").is_ok());
    assert!(validate_repo_id("../etc/passwd").is_err());
    assert!(validate_repo_id("no-slash").is_err());
    assert!(validate_repo_id("a/b/c").is_err());

    assert!(validate_revision("main").is_ok());
    assert!(validate_revision("refs/pr/42").is_ok());
    assert!(validate_revision("1818a053e7a73515b84be7661dd628c4db7e375f").is_ok());
    assert!(validate_revision(".").is_err());
    assert!(validate_revision("a/./b").is_err());
    assert!(validate_revision("a//b").is_err());
    assert!(validate_revision("../evil").is_err());
    assert!(validate_revision("").is_err());

    assert!(validate_snapshot_sha("1818a053e7a73515b84be7661dd628c4db7e375f").is_ok());
    assert!(validate_snapshot_sha(".").is_err());
    assert!(validate_snapshot_sha("a/b").is_err());
    assert!(validate_snapshot_sha("../escape").is_err());

    assert!(RepoPath::parse("model-00001-of-00007.safetensors").is_ok());
    assert!(RepoPath::parse("alignment_tokenizer/tokenizer.json").is_ok());
    assert!(RepoPath::parse("../escape.bin").is_err());
    assert!(RepoPath::parse("/etc/passwd").is_err());
    assert!(RepoPath::parse("a\\b").is_err());

    assert!(validate_endpoint("https://huggingface.co").is_ok());
    assert!(validate_endpoint("https://hf-mirror.com").is_ok());
    assert!(validate_endpoint("http://127.0.0.1:9999").is_ok());
    assert!(validate_endpoint("https://user:pass@huggingface.co").is_err());
    assert!(validate_endpoint("https://huggingface.co/?q=1").is_err());
    assert!(validate_endpoint("http://evil.example.com").is_err());
    assert!(validate_endpoint("file:///etc/passwd").is_err());

    // Extensionless `foo` must not collide with `foo.tmp`.
    assert_ne!(
        part_path_for(std::path::Path::new("/tmp/foo")),
        part_path_for(std::path::Path::new("/tmp/foo.tmp"))
    );

    assert_eq!(
        find_preset("oQ4e-mtp").map(|p| p.repo_id),
        Some("mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
    );
    assert_eq!(
        find_preset("4bit").map(|p| p.repo_id),
        Some("mlx-community/Qwen4-35B-A3B-4bit-text")
    );
    let indextts = find_preset("indextts").and_then(|p| p.required_files);
    assert_eq!(indextts, Some(INDEXTTS_REQUIRED_FILES));
    assert!(INDEXTTS_REQUIRED_FILES.contains(&"spk_proj.npz"));
    assert!(INDEXTTS_REQUIRED_FILES.contains(&"multilingual_zh_ja_yue_char_del.tiktoken"));
    assert!(INDEXTTS_REQUIRED_FILES.contains(&"raw/semantic_model.safetensors"));
    assert!(format_bytes(30 * 1024 * 1024 * 1024).contains("GiB"));
}

#[tokio::test]
async fn test_should_auto_download_model_and_companion_tokenizer_then_hit_offline_cache() {
    let sha_model = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let sha_tok = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    let mock_hub = Router::new()
        .route(
            "/api/models/org/test-mtp/revision/main",
            get(move || async move {
                axum::Json(json!({
                    "sha": sha_model,
                    "siblings": [
                        { "rfilename": "config.json" },
                        { "rfilename": "model.safetensors.index.json" },
                        { "rfilename": "model-00001-of-00001.safetensors" },
                        { "rfilename": "README.md" }
                    ]
                }))
            }),
        )
        .route(
            "/org/test-mtp/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/config.json",
            get(|| async { r#"{"model_type":"qwen4_moe"}"# }),
        )
        .route(
            "/org/test-mtp/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/model.safetensors.\
             index.json",
            get(|| async { r#"{"weight_map":{"embed":"model-00001-of-00001.safetensors"}}"# }),
        )
        .route(
            "/org/test-mtp/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/model-00001-of-00001.\
             safetensors",
            get(|| async { "FAKE_SAFETENSORS_BYTES" }),
        )
        .route(
            "/api/models/mlx-community/Qwen4-35B-A3B-4bit-text/revision/main",
            get(move || async move {
                axum::Json(json!({
                    "sha": sha_tok,
                    "siblings": [
                        { "rfilename": "tokenizer.json" },
                        { "rfilename": "chat_template.jinja" },
                        { "rfilename": "model-00001-of-00004.safetensors" }
                    ]
                }))
            }),
        )
        .route(
            "/mlx-community/Qwen4-35B-A3B-4bit-text/resolve/\
             bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/tokenizer.json",
            get(|| async { r#"{"version":"1.0"}"# }),
        )
        .route(
            "/mlx-community/Qwen4-35B-A3B-4bit-text/resolve/\
             bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/chat_template.jinja",
            get(|| async { "{{ messages }}" }),
        );

    let Ok(listener) = TcpListener::bind("127.0.0.1:0").await else {
        return;
    };
    let Ok(addr) = listener.local_addr() else {
        return;
    };
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_hub).await;
    });

    let temp_cache = std::env::temp_dir().join(format!(
        "qwen4_hub_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));

    let mut opts = HubOptions::from_env(Some(format!("http://{addr}")), false);
    opts.token = None;
    opts.cache_dir = Some(temp_cache.clone());
    opts.show_progress = false;

    // 1. Cold auto-download: fetches model + companion tokenizer (skipping companion weights)
    let first = resolve_or_download_model("org/test-mtp", None, None, &opts).await;
    assert!(first.is_ok(), "cold download failed: {first:?}");
    if let Ok(res) = first {
        assert!(!res.from_cache);
        assert!(res.model_dir.join("config.json").is_file());
        assert!(
            res.model_dir
                .join("model-00001-of-00001.safetensors")
                .is_file()
        );
        assert!(!res.model_dir.join("README.md").exists());
        assert!(res.tokenizer_path.as_ref().is_some_and(|p| p.is_file()));
        assert!(res.chat_template_path.as_ref().is_some_and(|p| p.is_file()));
        // Companion weights must NOT be downloaded when only tokenizer is needed!
        if let Some(tok_dir) = res
            .tokenizer_path
            .as_deref()
            .and_then(std::path::Path::parent)
        {
            assert!(!tok_dir.join("model-00001-of-00004.safetensors").exists());
        }
    }

    // 2. Second resolution in strict --offline mode must hit local cache immediately!
    let mut offline_opts = opts;
    offline_opts.offline = true;
    let second = resolve_or_download_model("org/test-mtp", None, None, &offline_opts).await;
    assert!(second.is_ok(), "offline cache hit failed: {second:?}");
    if let Ok(res2) = second {
        assert!(res2.from_cache);
    }

    server_task.abort();
    let _ = tokio::fs::remove_dir_all(&temp_cache).await;
}

#[tokio::test]
async fn test_should_incrementally_update_snapshot_reusing_unchanged_blobs() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    let sha_v1 = "1111111111111111111111111111111111111111";
    let sha_v2 = "2222222222222222222222222222222222222222";
    let sha_tok = "3333333333333333333333333333333333333333";

    let cfg_body = r#"{"model_type":"qwen4_moe"}"#;
    let idx_body = r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#;

    let blob_cfg = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let blob_idx = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let blob_s1 = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    let blob_s2_v1 = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
    let blob_s2_v2 = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";

    let rev_phase = Arc::new(AtomicUsize::new(1));
    let s1_hits = Arc::new(AtomicUsize::new(0));
    let s2_hits = Arc::new(AtomicUsize::new(0));

    let phase_meta = Arc::clone(&rev_phase);
    let s1_v1 = Arc::clone(&s1_hits);
    let s1_v2 = Arc::clone(&s1_hits);
    let s2_v1 = Arc::clone(&s2_hits);
    let s2_v2 = Arc::clone(&s2_hits);

    let mock_hub = Router::new()
        .route(
            "/api/models/org/test-mtp/revision/main",
            get(move || {
                let phase = phase_meta.load(Ordering::SeqCst);
                async move {
                    let (sha, s2_blob) = if phase == 1 {
                        (sha_v1, blob_s2_v1)
                    } else {
                        (sha_v2, blob_s2_v2)
                    };
                    axum::Json(json!({
                        "sha": sha,
                        "siblings": [
                            { "rfilename": "config.json", "blobId": blob_cfg, "size": cfg_body.len() },
                            { "rfilename": "model.safetensors.index.json", "blobId": blob_idx, "size": idx_body.len() },
                            {
                                "rfilename": "model-00001-of-00002.safetensors",
                                "lfs": { "sha256": blob_s1, "size": 12 }
                            },
                            {
                                "rfilename": "model-00002-of-00002.safetensors",
                                "lfs": { "sha256": s2_blob, "size": 12 }
                            }
                        ]
                    }))
                }
            }),
        )
        .route(
            "/org/test-mtp/resolve/1111111111111111111111111111111111111111/config.json",
            get(move || async move { cfg_body }),
        )
        .route(
            "/org/test-mtp/resolve/1111111111111111111111111111111111111111/model.safetensors.\
             index.json",
            get(move || async move { idx_body }),
        )
        .route(
            "/org/test-mtp/resolve/1111111111111111111111111111111111111111/\
             model-00001-of-00002.safetensors",
            get(move || {
                s1_v1.fetch_add(1, Ordering::SeqCst);
                async { "SHARD1_BYTES" }
            }),
        )
        .route(
            "/org/test-mtp/resolve/1111111111111111111111111111111111111111/\
             model-00002-of-00002.safetensors",
            get(move || {
                s2_v1.fetch_add(1, Ordering::SeqCst);
                async { "SHARD2_OLD_1" }
            }),
        )
        .route(
            "/org/test-mtp/resolve/2222222222222222222222222222222222222222/\
             model-00001-of-00002.safetensors",
            get(move || {
                s1_v2.fetch_add(1, Ordering::SeqCst);
                async { "SHARD1_BYTES" }
            }),
        )
        .route(
            "/org/test-mtp/resolve/2222222222222222222222222222222222222222/\
             model-00002-of-00002.safetensors",
            get(move || {
                s2_v2.fetch_add(1, Ordering::SeqCst);
                async { "SHARD2_NEW_2" }
            }),
        )
        .route(
            "/api/models/mlx-community/Qwen4-35B-A3B-4bit-text/revision/main",
            get(move || async move {
                axum::Json(json!({
                    "sha": sha_tok,
                    "siblings": [
                        { "rfilename": "tokenizer.json", "blobId": "ffffffffffffffffffffffffffffffffffffffff", "size": 17 }
                    ]
                }))
            }),
        )
        .route(
            "/mlx-community/Qwen4-35B-A3B-4bit-text/resolve/\
             3333333333333333333333333333333333333333/tokenizer.json",
            get(|| async { r#"{"version":"1.0"}"# }),
        );

    let Ok(listener) = TcpListener::bind("127.0.0.1:0").await else {
        return;
    };
    let Ok(addr) = listener.local_addr() else {
        return;
    };
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_hub).await;
    });

    let temp_cache = std::env::temp_dir().join(format!(
        "qwen4_hub_update_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));

    let mut opts = HubOptions::from_env(Some(format!("http://{addr}")), false);
    opts.token = None;
    opts.cache_dir = Some(temp_cache.clone());
    opts.show_progress = false;

    // 1. Initial pull downloads v1 shards into content-addressed `blobs/`.
    let first = resolve_or_download_model("org/test-mtp", None, None, &opts).await;
    assert!(first.is_ok(), "v1 pull failed: {first:?}");
    assert_eq!(s1_hits.load(Ordering::SeqCst), 1);
    assert_eq!(s2_hits.load(Ordering::SeqCst), 1);

    // 2. Upstream updates to v2 where only shard 2 changed.
    rev_phase.store(2, Ordering::SeqCst);
    opts.check_updates = true;
    let second = resolve_or_download_model("org/test-mtp", None, None, &opts).await;
    assert!(second.is_ok(), "v2 incremental update failed: {second:?}");
    if let Ok(res2) = second {
        assert!(!res2.from_cache);
        assert!(res2.model_dir.ends_with(sha_v2));
        assert_eq!(
            tokio::fs::read_to_string(res2.model_dir.join("model-00001-of-00002.safetensors"))
                .await
                .ok()
                .as_deref(),
            Some("SHARD1_BYTES")
        );
        assert_eq!(
            tokio::fs::read_to_string(res2.model_dir.join("model-00002-of-00002.safetensors"))
                .await
                .ok()
                .as_deref(),
            Some("SHARD2_NEW_2")
        );
    }
    // Shard 1 MUST have been reused from `blobs/` without a second HTTP download!
    assert_eq!(s1_hits.load(Ordering::SeqCst), 1);
    assert_eq!(s2_hits.load(Ordering::SeqCst), 2);

    // 3. Re-running `--update` when already on v2 must be a zero-download no-op.
    let third = resolve_or_download_model("org/test-mtp", None, None, &opts).await;
    assert!(third.is_ok(), "no-op update check failed: {third:?}");
    if let Ok(res3) = third {
        assert!(res3.from_cache);
    }
    assert_eq!(s1_hits.load(Ordering::SeqCst), 1);
    assert_eq!(s2_hits.load(Ordering::SeqCst), 2);

    server_task.abort();
    let _ = tokio::fs::remove_dir_all(&temp_cache).await;
}

#[tokio::test]
async fn test_should_include_decision_config_and_require_it_for_strands_decider_snapshots() {
    assert!(DownloadFilter::FullModel.matches(&RepoPath::parse("decision_config.json").unwrap()));

    let dir =
        std::env::temp_dir().join(format!("tensa_hub_decider_complete_{}", std::process::id()));
    let _ = tokio::fs::remove_dir_all(&dir).await;
    assert!(tokio::fs::create_dir_all(&dir).await.is_ok());
    assert!(
        tokio::fs::write(dir.join("config.json"), b"{}")
            .await
            .is_ok()
    );
    assert!(
        tokio::fs::write(dir.join("model.safetensors"), b"weights")
            .await
            .is_ok()
    );
    assert!(
        tokio::fs::write(dir.join("readout.safetensors"), b"readout")
            .await
            .is_ok()
    );

    assert!(
        !is_complete_model_snapshot(&dir),
        "snapshot with readout.safetensors but missing decision_config.json must be incomplete"
    );

    assert!(
        tokio::fs::write(dir.join("decision_config.json"), b"{}")
            .await
            .is_ok()
    );
    assert!(
        is_complete_model_snapshot(&dir),
        "snapshot with decision_config.json should be complete"
    );

    let _ = tokio::fs::remove_dir_all(&dir).await;
}

#[tokio::test]
async fn test_should_reject_traversal_sibling_and_allow_nested_subdirectory() {
    let sha = "4444444444444444444444444444444444444444";
    let mock_hub = Router::new()
        .route(
            "/api/models/org/evil-list/revision/main",
            get(move || async move {
                axum::Json(json!({
                    "sha": sha,
                    "siblings": [
                        { "rfilename": "config.json" },
                        { "rfilename": "../escape.safetensors" }
                    ]
                }))
            }),
        )
        .route(
            "/api/models/org/nested-ok/revision/main",
            get(move || async move {
                axum::Json(json!({
                    "sha": sha,
                    "siblings": [
                        { "rfilename": "config.json" },
                        { "rfilename": "tokenizer.json" },
                        { "rfilename": "alignment_tokenizer/tokenizer.json" },
                        { "rfilename": "model.safetensors" }
                    ]
                }))
            }),
        )
        .route(
            "/org/nested-ok/resolve/4444444444444444444444444444444444444444/config.json",
            get(|| async { "{}" }),
        )
        .route(
            "/org/nested-ok/resolve/4444444444444444444444444444444444444444/tokenizer.json",
            get(|| async { "{}" }),
        )
        .route(
            "/org/nested-ok/resolve/4444444444444444444444444444444444444444/alignment_tokenizer/\
             tokenizer.json",
            get(|| async { "{}" }),
        )
        .route(
            "/org/nested-ok/resolve/4444444444444444444444444444444444444444/model.safetensors",
            get(|| async { "ST" }),
        );

    let Ok(listener) = TcpListener::bind("127.0.0.1:0").await else {
        return;
    };
    let Ok(addr) = listener.local_addr() else {
        return;
    };
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_hub).await;
    });

    let tmp = tempfile::tempdir().unwrap();
    let mut opts = HubOptions::from_env(Some(format!("http://{addr}")), false);
    opts.token = None;
    opts.cache_dir = Some(tmp.path().to_path_buf());
    opts.show_progress = false;

    let bad = resolve_or_download_model("org/evil-list", None, None, &opts).await;
    assert!(bad.is_err(), "traversal sibling must fail the entire pull");

    let ok = resolve_or_download_model("org/nested-ok", None, None, &opts).await;
    assert!(
        ok.is_ok(),
        "nested subdirectory sibling must succeed: {ok:?}"
    );
    if let Ok(res) = ok {
        assert!(
            res.model_dir
                .join("alignment_tokenizer/tokenizer.json")
                .is_file()
        );
    }

    server_task.abort();
}
