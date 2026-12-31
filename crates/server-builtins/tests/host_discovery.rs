//! Offline cache fixtures. No device or network is needed for discovery.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use anyhow::Result;
use tensa_server::host::{Family, ModelDiscovery, TensaHost};
use tokio::fs;

async fn snapshot(root: &Path, repo: &str, rev: &str, kind: &str) -> Result<PathBuf> {
    let dir = root.join(format!("models--{repo}/snapshots/{rev}"));
    fs::create_dir_all(&dir).await?;
    fs::write(
        dir.join("config.json"),
        format!(r#"{{"model_type":"{kind}"}}"#),
    )
    .await?;
    fs::write(dir.join("tokenizer.json"), "{}").await?;
    fs::write(dir.join("model.safetensors"), b"weights").await?;
    Ok(dir)
}

#[test]
fn test_should_leave_missing_and_empty_caches_untouched() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let missing = temp.path().join("missing");
    assert!(
        tensa_server_builtins::hf_cache(temp.path())
            .discover()?
            .is_empty()
    );
    assert!(
        tensa_server_builtins::hf_cache(&missing)
            .discover()?
            .is_empty()
    );
    assert!(!missing.exists());
    Ok(())
}

#[tokio::test]
async fn test_should_filter_compiled_families_and_preserve_distinct_repos() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    snapshot(root, "one--custom", "abc", "gemma4_text").await?;
    snapshot(root, "two--custom", "abc", "gemma4").await?;
    snapshot(root, "three--Qwen4-4bit", "def", "qwen4_moe").await?;
    snapshot(root, "four--unknown", "rev", "unknown").await?;
    let cache = tensa_server_builtins::hf_cache(root);
    let gemma = cache.clone().families([Family::Gemma4]).discover()?;
    let qwen = cache.clone().families([Family::Qwen4]).discover()?;
    assert_eq!(gemma.len(), 2 * usize::from(cfg!(feature = "gemma4")));
    assert_eq!(qwen.len(), usize::from(cfg!(feature = "qwen4")));
    assert!(cache.clone().families([]).discover()?.is_empty());
    let all = cache.discover()?;
    assert_eq!(all.len(), gemma.len() + qwen.len());
    for spec in &all {
        spec.validate()?;
    }
    #[cfg(feature = "gemma4")]
    assert_eq!(
        gemma.iter().filter_map(|s| s.id()).collect::<Vec<_>>(),
        ["one--custom", "two--custom"]
    );
    let _builder = TensaHost::builder().register_all(all);
    Ok(())
}

#[cfg(feature = "gemma4")]
#[tokio::test]
async fn test_should_prefer_main_and_fall_back_only_to_complete_snapshots() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let repo = "google--gemma-4-E2B-it";
    let fallback = snapshot(root, repo, "aaa", "gemma4").await?;
    let main = snapshot(root, repo, "zzz", "gemma4").await?;
    let refs = root.join(format!("models--{repo}/refs"));
    fs::create_dir_all(&refs).await?;
    fs::write(refs.join("main"), "zzz\n").await?;
    let cache = tensa_server_builtins::hf_cache(root);
    let selected = || -> Result<_> {
        let found = cache.discover()?;
        assert_eq!(found.len(), 1);
        Ok(found[0].path().map(Path::to_owned))
    };
    assert_eq!(selected()?, Some(main.clone()));
    fs::remove_file(main.join("model.safetensors")).await?;
    fs::write(
        main.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"a.safetensors","b":"b.safetensors"}}"#,
    )
    .await?;
    fs::write(main.join("a.safetensors"), b"a").await?;
    assert_eq!(selected()?, Some(fallback.clone()));
    fs::write(main.join("b.safetensors"), []).await?;
    assert_eq!(selected()?, Some(fallback.clone()));
    fs::write(main.join("b.safetensors"), b"b").await?;
    assert_eq!(selected()?, Some(main.clone()));
    fs::remove_file(fallback.join("tokenizer.json")).await?;
    fs::write(main.join("../other.safetensors"), b"outside").await?;
    for index in [
        "{",
        r#"{"weight_map":{}}"#,
        r#"{"weight_map":{"a":"../other.safetensors"}}"#,
        r#"{"weight_map":{"a":42}}"#,
    ] {
        fs::write(main.join("model.safetensors.index.json"), index).await?;
        assert!(cache.discover()?.is_empty());
    }
    Ok(())
}

#[cfg(all(unix, feature = "gemma4"))]
#[tokio::test]
async fn test_should_follow_hub_blob_links_and_skip_dangling_weights() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let dir = snapshot(root, "org--gemma4", "rev", "gemma4").await?;
    let blobs = root.join("models--org--gemma4/blobs");
    fs::create_dir(&blobs).await?;
    let weights = dir.join("model.safetensors");
    fs::rename(&weights, blobs.join("abcd")).await?;
    fs::symlink("../../blobs/abcd", &weights).await?;
    let cache = tensa_server_builtins::hf_cache(root);
    assert_eq!(cache.discover()?.len(), 1);
    fs::remove_file(blobs.join("abcd")).await?;
    assert!(cache.discover()?.is_empty());
    Ok(())
}

#[cfg(feature = "image")]
#[tokio::test]
async fn test_should_check_nonstandard_weights_without_a_transformer_config() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp
        .path()
        .join("models--black-forest-labs--FLUX.1-schnell/snapshots/local");
    fs::create_dir_all(&dir).await?;
    let cache = tensa_server_builtins::hf_cache(temp.path()).families([Family::FluxSchnell]);
    fs::write(dir.join("flux1-schnell.safetensors"), b"flux").await?;
    fs::write(dir.join("ae.safetensors"), []).await?;
    assert!(cache.discover()?.is_empty());
    fs::write(dir.join("ae.safetensors"), b"ae").await?;
    let found = cache.discover()?;
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].path(), Some(dir.as_path()));
    Ok(())
}

#[cfg(all(unix, feature = "video"))]
#[tokio::test]
async fn test_should_skip_cyclic_wan_layouts() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path().join("models--org--Wan_2.2/snapshots/local");
    fs::create_dir_all(&dir).await?;
    for file in [
        "wan2.2_ti2v_5b.safetensors",
        "wan2.2_vae.safetensors",
        "umt5.safetensors",
        "tokenizer.json",
    ] {
        fs::write(dir.join(file), b"fixture").await?;
    }
    let cache = tensa_server_builtins::hf_cache(temp.path()).families([Family::Wan]);
    assert_eq!(cache.discover()?.len(), 1);
    fs::symlink(".", dir.join("loop")).await?;
    assert!(cache.discover()?.is_empty());
    Ok(())
}

#[cfg(feature = "music")]
#[tokio::test]
async fn test_should_require_full_ace_music_inventory_during_discovery() -> Result<()> {
    async fn write_ace_music(dir: &Path) -> Result<()> {
        for rel in [
            "config.json",
            "decoder/config.json",
            "decoder/weights.safetensors",
            "dit/config.json",
            "dit/tokenizer/tokenizer.json",
            "dit/weights.safetensors",
            "lm/loop/config.json",
            "lm/loop/weights.safetensors",
            "lm/model.safetensors",
            "lm/tokenizer.json",
        ] {
            let path = dir.join(rel);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).await?;
            }
            fs::write(path, b"fixture").await?;
        }
        Ok(())
    }

    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let repo = "ACE-Music--ACE-Music-V1-Flash";
    let fallback = root.join(format!("models--{repo}/snapshots/aaa"));
    let main = root.join(format!("models--{repo}/snapshots/zzz"));
    write_ace_music(&fallback).await?;
    write_ace_music(&main).await?;
    let refs = root.join(format!("models--{repo}/refs"));
    fs::create_dir_all(&refs).await?;
    fs::write(refs.join("main"), "zzz\n").await?;

    let cache = tensa_server_builtins::hf_cache(root).families([Family::AceMusic]);
    // Complete main revision is selected.
    let found = cache.discover()?;
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].path(), Some(main.as_path()));

    // Missing any required config or tokenizer skips the partial main snapshot and falls back.
    for required in [
        "lm/loop/config.json",
        "dit/config.json",
        "decoder/config.json",
        "lm/tokenizer.json",
        "dit/tokenizer/tokenizer.json",
    ] {
        let missing = main.join(required);
        fs::remove_file(&missing).await?;
        let found = cache.discover()?;
        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0].path(),
            Some(fallback.as_path()),
            "partial snapshot missing {required} should not shadow fallback"
        );
        // Explicit AceMusic::validate rejects the same incomplete directory.
        let spec: tensa_server::host::ModelSpec =
            tensa_server_builtins::AceMusic::new("music", &main).into();
        assert!(spec.validate().is_err());
        fs::write(&missing, b"fixture").await?;
    }
    Ok(())
}

#[cfg(feature = "music")]
#[tokio::test]
async fn test_should_discover_and_validate_groova_music_inventory() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let dir = root.join("models--inclusionAI--GroovaMusic/snapshots/main");
    for rel in tensa_server_builtins::GROOVA_MUSIC_REQUIRED_FILES {
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).await?;
        }
        if *rel == "config.json" {
            fs::write(path, br#"{"model_type":"groovamusic"}"#).await?;
        } else {
            fs::write(path, b"fixture").await?;
        }
    }

    let cache = tensa_server_builtins::hf_cache(root).families([Family::GroovaMusic]);
    let found = cache.discover()?;
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].path(), Some(dir.as_path()));

    // Removing MSVAE weights invalidates discovery and explicit GroovaMusic::validate.
    let msvae = dir.join("msvae/model.safetensors");
    fs::remove_file(&msvae).await?;
    assert!(cache.discover()?.is_empty());
    let spec: tensa_server::host::ModelSpec =
        tensa_server_builtins::GroovaMusic::new("groova", &dir).into();
    assert!(spec.validate().is_err());
    Ok(())
}
