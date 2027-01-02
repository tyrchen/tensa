//! Header-only GGUF shard inspection helpers for offline checkpoint detection
//! (`clade:RFC-176`, `clade:DES-603`, `clade:DES-604`).
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use tensa_core::{CheckpointRoot, FileName, GgufRepo};
use tensa_server::host::is_populated_file;

fn is_companion_gguf(filename: &str) -> bool {
    let low = filename.to_ascii_lowercase();
    low.ends_with(".gguf")
        && (low.starts_with("mmproj") || low.starts_with("dflash") || low.starts_with("mtp"))
}

/// Splits `Foo-00001-of-00002.gguf` into `Some(("Foo", 1, 2))`.
fn split_gguf_shard_stem(filename: &str) -> Option<(&str, u32, u32)> {
    let stem = filename
        .strip_suffix(".gguf")
        .or_else(|| filename.strip_suffix(".GGUF"))?;
    let (before_of, total_str) = stem.rsplit_once("-of-")?;
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, idx_str) = before_of.rsplit_once('-')?;
    if idx_str.len() != 5 || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: u32 = idx_str.parse().ok()?;
    let total: u32 = total_str.parse().ok()?;
    if idx == 0 || total == 0 || idx > total {
        return None;
    }
    Some((prefix, idx, total))
}

#[allow(clippy::disallowed_methods)]
fn collect_main_gguf_shards(dir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(root) = CheckpointRoot::open(dir) else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(root.root()) else {
        return Vec::new();
    };
    let mut names: Vec<FileName> = Vec::new();
    for entry in entries.flatten() {
        let os_name = entry.file_name();
        let Some(name_str) = os_name.to_str() else {
            continue;
        };
        if !name_str.to_ascii_lowercase().ends_with(".gguf") || is_companion_gguf(name_str) {
            continue;
        }
        if let Ok(fname) = FileName::parse(name_str) {
            names.push(fname);
        }
    }
    names.sort();
    let mut shards = Vec::with_capacity(names.len());
    for fname in names {
        if let Ok(Some(resolved)) = root.resolve_optional_file(&fname)
            && is_populated_file(&resolved)
        {
            shards.push((fname.as_str().to_owned(), resolved));
        }
    }
    shards
}

/// Inspects the first main `.gguf` shard's header without reading any tensor payloads and checks
/// whether `general.architecture` satisfies `matches_arch` (and all shards exist when
/// `require_all_shards` is `true`).
pub(crate) fn is_gguf_arch_dir(
    dir: &Path,
    require_all_shards: bool,
    matches_arch: impl Fn(&str) -> bool,
) -> bool {
    let shards = collect_main_gguf_shards(dir);
    let Some((first_name, first_path)) = shards.first() else {
        return false;
    };
    if require_all_shards && let Some((prefix, _, total)) = split_gguf_shard_stem(first_name) {
        let present = shards
            .iter()
            .filter(|(name, _)| {
                split_gguf_shard_stem(name)
                    .is_some_and(|(pfx, idx, tot)| pfx == prefix && tot == total && idx <= total)
            })
            .count();
        if present != total as usize {
            return false;
        }
    }
    GgufRepo::open_file(first_path)
        .ok()
        .and_then(|repo| repo.architecture().map(&matches_arch))
        .unwrap_or(false)
}

/// Lightweight header-only Qwen4 GGUF detector (`general.architecture == "qwen4exp" | "qwen4"`).
pub(crate) fn is_qwen4_gguf_dir(dir: &Path, require_all_shards: bool) -> bool {
    is_gguf_arch_dir(dir, require_all_shards, |arch| {
        matches!(arch, "qwen4exp" | "qwen4")
    })
}

/// Lightweight header-only MLA-LM (DeepSeek-V2 / V3 / Moonlight) GGUF detector
/// (`general.architecture == "deepseek2" | "deepseek_v2" | "deepseek_v3"`).
pub(crate) fn is_mla_lm_gguf_dir(dir: &Path, require_all_shards: bool) -> bool {
    is_gguf_arch_dir(dir, require_all_shards, |arch| {
        matches!(arch, "deepseek2" | "deepseek_v2" | "deepseek_v3")
    })
}

/// Lightweight header-only declarative Blueprint LM GGUF detector covering standard decoder
/// architectures supported by [`tensa_model_kit::DecoderBlueprint`] (excluding specialized
/// flagship families such as `qwen4`/`qwen4exp`, `gemma4`, and `deepseek2`).
pub(crate) fn is_blueprint_gguf_dir(dir: &Path, require_all_shards: bool) -> bool {
    is_gguf_arch_dir(dir, require_all_shards, |arch| {
        matches!(
            arch.trim().to_ascii_lowercase().as_str(),
            "llama"
                | "mistral"
                | "qwen2"
                | "qwen3"
                | "qwen3moe"
                | "qwen2moe"
                | "mixtral"
                | "glm4"
                | "chatglm"
                | "gemma2"
                | "gemma3"
        )
    })
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]
mod tests {
    use tensa_server::host::Family;

    use super::*;
    use crate::detectors::{detect_family, family_complete};

    fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_minimal_gguf(arch: &str) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&0_u64.to_le_bytes());
        out.extend_from_slice(&1_u64.to_le_bytes());
        push_gguf_str(&mut out, "general.architecture");
        out.extend_from_slice(&8_u32.to_le_bytes());
        push_gguf_str(&mut out, arch);
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out
    }

    #[test]
    fn test_should_detect_qwen4exp_and_qwen4_gguf_dirs_without_config_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("custom-model.gguf"),
            build_minimal_gguf("qwen4exp"),
        )
        .expect("write qwen4exp gguf");

        assert_eq!(
            detect_family("org--custom-gguf", dir.path()),
            Some(Family::Qwen4)
        );
        assert!(family_complete(Family::Qwen4, dir.path()));

        let multi = tempfile::tempdir().expect("multi tempdir");
        std::fs::write(
            multi.path().join("mmproj-bf16.gguf"),
            build_minimal_gguf("clip"),
        )
        .expect("write mmproj");
        std::fs::write(
            multi.path().join("qwen4-ud-00001-of-00002.gguf"),
            build_minimal_gguf("qwen4"),
        )
        .expect("write shard 1");
        assert_eq!(
            detect_family("unsloth--Qwen4-35B-A3B-GGUF", multi.path()),
            Some(Family::Qwen4)
        );
        assert!(!family_complete(Family::Qwen4, multi.path()));

        std::fs::write(
            multi.path().join("qwen4-ud-00002-of-00002.gguf"),
            build_minimal_gguf("qwen4"),
        )
        .expect("write shard 2");
        assert!(family_complete(Family::Qwen4, multi.path()));
    }

    #[test]
    fn test_should_reject_unrelated_gguf_arch_and_companion_only_dirs() {
        let llama_dir = tempfile::tempdir().expect("llama tempdir");
        std::fs::write(
            llama_dir.path().join("model.gguf"),
            build_minimal_gguf("llama"),
        )
        .expect("write llama gguf");
        assert_eq!(
            detect_family("unsloth--Qwen4-fake-GGUF", llama_dir.path()),
            None
        );
        assert!(!family_complete(Family::Qwen4, llama_dir.path()));

        let comp_dir = tempfile::tempdir().expect("comp tempdir");
        std::fs::write(
            comp_dir.path().join("mmproj-bf16.gguf"),
            build_minimal_gguf("qwen4exp"),
        )
        .expect("write mmproj");
        std::fs::write(
            comp_dir.path().join("dflash-q8.gguf"),
            build_minimal_gguf("qwen4exp"),
        )
        .expect("write dflash");
        assert_eq!(detect_family("org--comp-only", comp_dir.path()), None);
        assert!(!family_complete(Family::Qwen4, comp_dir.path()));

        let corrupt_dir = tempfile::tempdir().expect("corrupt tempdir");
        std::fs::write(corrupt_dir.path().join("broken.gguf"), b"NOTGGUF12345")
            .expect("write corrupt");
        assert_eq!(detect_family("org--broken", corrupt_dir.path()), None);
        assert!(!family_complete(Family::Qwen4, corrupt_dir.path()));
    }

    #[test]
    fn test_should_detect_mla_lm_gguf_dir() {
        let dir = tempfile::tempdir().expect("mla gguf");
        std::fs::write(
            dir.path().join("deepseek-v2-lite.gguf"),
            build_minimal_gguf("deepseek2"),
        )
        .expect("write deepseek2 gguf");
        assert!(is_mla_lm_gguf_dir(dir.path(), true));
        assert!(!is_qwen4_gguf_dir(dir.path(), true));
    }
}
