//! Reusable on-disk F5-TTS voice profile library storing reference 24 kHz WAV prompts,
//! transcripts, and optional LoRA adapter weights (`lora.safetensors`) with full lifecycle
//! closure (strict validation at boundary + atomic write + zero-orphan deletion).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        OnceLock, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

fn voice_store_lock() -> &'static RwLock<()> {
    static LOCK: OnceLock<RwLock<()>> = OnceLock::new();
    LOCK.get_or_init(|| RwLock::new(()))
}

fn next_staging_id() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use tensa_audio_train::{AudioTrainError, Result};

use crate::audio::{TARGET_SR, decode_wav_bytes_24k_normalized, encode_wav_pcm16_24k_bytes};

/// Maximum voice name length in bytes.
pub const MAX_VOICE_NAME_BYTES: usize = 64;
/// Maximum reference transcript length in bytes.
pub const MAX_REF_TEXT_BYTES: usize = 4096;
/// Maximum reference WAV upload size (20 MiB).
pub const MAX_REF_WAV_BYTES: usize = 20 * 1024 * 1024;
/// Maximum LoRA safetensors upload size (128 MiB; standard `r=16` adapter is ~19 MiB).
pub const MAX_LORA_BYTES: usize = 128 * 1024 * 1024;
/// Maximum supported LoRA rank for saved voice adapters (guards against adversarial rank OOM).
pub const MAX_LORA_RANK: usize = 128;

/// Strongly typed validated F5-TTS voice profile name (`[A-Za-z0-9_-]{1,64}`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct F5VoiceName(String);

impl F5VoiceName {
    /// Parses and validates a voice profile identifier, rejecting path-traversal characters.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] if empty, longer than 64 bytes, or containing
    /// characters outside `[A-Za-z0-9_-]`.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_VOICE_NAME_BYTES {
            return Err(AudioTrainError::InvalidArg(format!(
                "F5-TTS voice name must be 1..={MAX_VOICE_NAME_BYTES} ASCII bytes, got len {}",
                trimmed.len()
            )));
        }
        if !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(AudioTrainError::InvalidArg(format!(
                "F5-TTS voice name may only contain [A-Za-z0-9_-], got {trimmed:?}"
            )));
        }
        Ok(Self(trimmed.to_owned()))
    }

    /// Returns the validated voice identifier string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Persisted metadata for one saved F5-TTS voice profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct F5VoiceMeta {
    /// Validated profile name (directory name under the voice store root).
    pub name: String,
    /// Optional human-readable description.
    #[serde(default)]
    pub description: Option<String>,
    /// Verbatim transcript of `ref.wav`.
    pub ref_text: String,
    /// Whether this profile carries a `lora.safetensors` adapter.
    pub has_lora: bool,
    /// LoRA rank when `has_lora == true` (typically `16`).
    pub lora_rank: usize,
    /// LoRA alpha when `has_lora == true` (typically `32.0`).
    pub lora_alpha: f32,
    /// Duration of the normalized 24 kHz reference recording in seconds.
    pub ref_duration_secs: f32,
    /// Size of `lora.safetensors` in bytes (`0` when zero-shot only).
    pub lora_size_bytes: u64,
    /// Creation/update Unix timestamp in seconds.
    pub created_at_unix: u64,
    /// Optional recommended ODE steps (e.g. `6` for a few-step distilled LoRA adapter).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_steps: Option<usize>,
    /// Optional recommended CFG strength (e.g. `0.0` for a CFG-baked distilled LoRA adapter).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_cfg: Option<f32>,
}

/// Input payload for creating or updating an F5-TTS voice profile.
#[derive(Debug, Clone)]
pub struct SaveF5VoiceInput {
    /// Validated voice name.
    pub name: F5VoiceName,
    /// Optional description.
    pub description: Option<String>,
    /// Exact transcript matching `ref_wav_bytes`.
    pub ref_text: String,
    /// Raw WAV audio bytes (decoded, resampled to 24 kHz, and normalized).
    pub ref_wav_bytes: Vec<u8>,
    /// Optional raw `.safetensors` LoRA weights stored inside the voice profile.
    pub lora_bytes: Option<Vec<u8>>,
    /// LoRA rank (`>= 1` when `lora_bytes` is `Some`).
    pub lora_rank: usize,
    /// LoRA alpha (`> 0.0` when `lora_bytes` is `Some`).
    pub lora_alpha: f32,
    /// Optional recommended ODE steps (`1..=64`) stored in `meta.json`.
    pub default_steps: Option<usize>,
    /// Optional recommended CFG strength (`0.0..=6.0`) stored in `meta.json`.
    pub default_cfg: Option<f32>,
}

/// Resolved voice assets ready for F5-TTS synthesis.
#[derive(Debug, Clone)]
pub struct LoadedF5Voice {
    /// Persisted voice metadata.
    pub meta: F5VoiceMeta,
    /// Path to canonical 24 kHz `ref.wav`.
    pub ref_wav_path: PathBuf,
    /// Optional path to `lora.safetensors` inside the voice profile directory.
    pub lora_path: Option<PathBuf>,
}

/// Self-contained in-memory snapshot of one voice profile (`meta` + `ref.wav` + optional
/// `lora.safetensors`), captured atomically under a shared store read lock so concurrent updates
/// or deletes can never tear an in-flight synthesis request.
#[derive(Debug, Clone)]
pub struct F5VoiceSnapshot {
    /// Persisted voice metadata.
    pub meta: F5VoiceMeta,
    /// Canonical 24 kHz reference WAV bytes.
    pub ref_wav_bytes: Vec<u8>,
    /// Optional raw LoRA safetensors bytes matching `meta.lora_rank` / `meta.lora_alpha`.
    pub lora_bytes: Option<Vec<u8>>,
}

/// On-disk F5-TTS voice library (`<root>/<voice_name>/{meta.json,ref.wav,[lora.safetensors]}`).
#[derive(Debug, Clone)]
pub struct F5VoiceStore {
    root: PathBuf,
}

impl F5VoiceStore {
    /// Default voice library directory (`~/.cache/tensa/f5-tts/voices`).
    #[must_use]
    pub fn default_dir() -> PathBuf {
        dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("tensa")
            .join("f5-tts")
            .join("voices")
    }

    /// Opens (creating if needed) the voice library rooted at `root`.
    ///
    /// # Errors
    /// Propagates filesystem creation or canonicalization errors.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let dir = root.into();
        fs::create_dir_all(&dir)?;
        let canon = fs::canonicalize(&dir)?;
        Ok(Self { root: canon })
    }

    /// Root directory of this voice library.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn voice_dir(&self, name: &F5VoiceName) -> Result<PathBuf> {
        let target = self.root.join(name.as_str());
        if target.parent() != Some(self.root.as_path()) {
            return Err(AudioTrainError::InvalidArg(format!(
                "voice path escapes store root: {}",
                target.display()
            )));
        }
        Ok(target)
    }

    /// Lists all valid saved F5-TTS voice profiles sorted alphabetically by name.
    ///
    /// # Errors
    /// Propagates directory read errors.
    pub fn list(&self) -> Result<Vec<F5VoiceMeta>> {
        let _guard = voice_store_lock()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            let is_hidden = entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.starts_with('.'));
            if !path.is_dir() || is_hidden {
                continue;
            }
            let meta_path = path.join("meta.json");
            if let Ok(raw) = fs::read_to_string(&meta_path)
                && let Ok(meta) = serde_json::from_str::<F5VoiceMeta>(&raw)
            {
                out.push(meta);
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    /// Loads metadata + file paths for one saved voice profile.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] if the voice does not exist or is incomplete.
    pub fn load_for_synthesis(&self, name: &F5VoiceName) -> Result<LoadedF5Voice> {
        let _guard = voice_store_lock()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.load_for_synthesis_unlocked(name)
    }

    fn load_for_synthesis_unlocked(&self, name: &F5VoiceName) -> Result<LoadedF5Voice> {
        let dir = self.voice_dir(name)?;
        let meta_path = dir.join("meta.json");
        let ref_wav_path = dir.join("ref.wav");
        if !meta_path.is_file() || !ref_wav_path.is_file() {
            return Err(AudioTrainError::InvalidArg(format!(
                "F5-TTS voice {:?} not found",
                name.as_str()
            )));
        }
        let raw = fs::read_to_string(&meta_path)?;
        let meta: F5VoiceMeta = serde_json::from_str(&raw)
            .map_err(|e| AudioTrainError::InvalidArg(format!("corrupt voice metadata: {e}")))?;
        let lora_candidate = dir.join("lora.safetensors");
        let lora_path = if meta.has_lora {
            if meta.lora_rank == 0 || meta.lora_rank > MAX_LORA_RANK {
                return Err(AudioTrainError::InvalidArg(format!(
                    "F5-TTS voice {:?} has unsupported lora_rank={} (expected 1..={MAX_LORA_RANK})",
                    name.as_str(),
                    meta.lora_rank
                )));
            }
            if !lora_candidate.is_file() {
                return Err(AudioTrainError::InvalidArg(format!(
                    "F5-TTS voice {:?} is missing lora.safetensors",
                    name.as_str()
                )));
            }
            Some(lora_candidate)
        } else {
            None
        };
        Ok(LoadedF5Voice {
            meta,
            ref_wav_path,
            lora_path,
        })
    }

    /// Atomically reads metadata, `ref.wav`, and optional `lora.safetensors` under a single
    /// shared read lock so concurrent profile overwrites or deletions cannot tear an in-flight
    /// synthesis request.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] if the voice does not exist or is incomplete.
    pub fn load_snapshot(&self, name: &F5VoiceName) -> Result<F5VoiceSnapshot> {
        let _guard = voice_store_lock()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let loaded = self.load_for_synthesis_unlocked(name)?;
        let ref_wav_bytes = fs::read(&loaded.ref_wav_path)?;
        let lora_bytes = match loaded.lora_path {
            Some(ref lp) => Some(fs::read(lp)?),
            None => None,
        };
        Ok(F5VoiceSnapshot {
            meta: loaded.meta,
            ref_wav_bytes,
            lora_bytes,
        })
    }

    /// Reads the saved 24 kHz `ref.wav` bytes for audio preview.
    ///
    /// # Errors
    /// Returns an error if the voice does not exist or cannot be read.
    pub fn read_ref_wav(&self, name: &F5VoiceName) -> Result<Vec<u8>> {
        let _guard = voice_store_lock()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let loaded = self.load_for_synthesis_unlocked(name)?;
        Ok(fs::read(loaded.ref_wav_path)?)
    }

    /// Saves or overwrites an F5-TTS voice profile, validating WAV & optional LoRA safetensors
    /// before touching disk and cleaning any stale `lora.safetensors` when replacing with a
    /// zero-shot profile.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] on validation failure or propagates I/O errors.
    pub fn save(&self, input: SaveF5VoiceInput) -> Result<F5VoiceMeta> {
        let ref_text = input.ref_text.trim().to_owned();
        if ref_text.is_empty() || ref_text.len() > MAX_REF_TEXT_BYTES {
            return Err(AudioTrainError::InvalidArg(format!(
                "ref_text must be 1..={MAX_REF_TEXT_BYTES} bytes"
            )));
        }
        if input.ref_wav_bytes.is_empty() || input.ref_wav_bytes.len() > MAX_REF_WAV_BYTES {
            return Err(AudioTrainError::InvalidArg(format!(
                "reference WAV must be 1..={MAX_REF_WAV_BYTES} bytes"
            )));
        }
        let (samples_24k, _) = decode_wav_bytes_24k_normalized(&input.ref_wav_bytes)?;
        let ref_duration_secs = samples_24k.len() as f32 / TARGET_SR as f32;
        let canonical_wav = encode_wav_pcm16_24k_bytes(&samples_24k)?;

        let (has_lora, lora_rank, lora_alpha, lora_size_bytes) = if let Some(ref lora_bytes) =
            input.lora_bytes
        {
            if lora_bytes.is_empty() || lora_bytes.len() > MAX_LORA_BYTES {
                return Err(AudioTrainError::InvalidArg(format!(
                    "LoRA safetensors must be 1..={MAX_LORA_BYTES} bytes"
                )));
            }
            if input.lora_rank == 0
                || input.lora_rank > MAX_LORA_RANK
                || !input.lora_alpha.is_finite()
                || input.lora_alpha <= 0.0
            {
                return Err(AudioTrainError::InvalidArg(format!(
                    "invalid LoRA config: rank={} (expected 1..={MAX_LORA_RANK}), alpha={}",
                    input.lora_rank, input.lora_alpha
                )));
            }
            let st = SafeTensors::deserialize(lora_bytes).map_err(|e| {
                AudioTrainError::InvalidArg(format!("invalid LoRA safetensors payload: {e}"))
            })?;
            let mut lora_a_count = 0usize;
            for tensor_name in st.names() {
                let view = st.tensor(tensor_name).map_err(|e| {
                    AudioTrainError::InvalidArg(format!("corrupt tensor {tensor_name}: {e}"))
                })?;
                let sh = view.shape();
                if tensor_name.ends_with(".lora_a") {
                    lora_a_count += 1;
                    if sh.len() != 2 || sh[0] != input.lora_rank {
                        return Err(AudioTrainError::InvalidArg(format!(
                            "LoRA tensor {tensor_name} shape {sh:?} does not match lora_rank={}",
                            input.lora_rank
                        )));
                    }
                } else if tensor_name.ends_with(".lora_b")
                    && (sh.len() != 2 || sh[1] != input.lora_rank)
                {
                    return Err(AudioTrainError::InvalidArg(format!(
                        "LoRA tensor {tensor_name} shape {sh:?} does not match lora_rank={}",
                        input.lora_rank
                    )));
                }
            }
            if lora_a_count == 0 {
                return Err(AudioTrainError::InvalidArg(
                    "safetensors file does not contain F5-TTS LoRA tensors (*.lora_a)".into(),
                ));
            }
            (
                true,
                input.lora_rank,
                input.lora_alpha,
                lora_bytes.len() as u64,
            )
        } else {
            (false, 0, 0.0, 0)
        };

        if let Some(s) = input.default_steps
            && !(1..=64).contains(&s)
        {
            return Err(AudioTrainError::InvalidArg(format!(
                "default_steps must be in 1..=64, got {s}"
            )));
        }
        if let Some(c) = input.default_cfg
            && (!c.is_finite() || !(0.0..=6.0).contains(&c))
        {
            return Err(AudioTrainError::InvalidArg(format!(
                "default_cfg must be finite and in 0.0..=6.0, got {c}"
            )));
        }
        let dir = self.voice_dir(&input.name)?;
        let created_at_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let description = input
            .description
            .map(|s| s.trim().chars().take(256).collect::<String>())
            .filter(|s| !s.is_empty());
        let meta = F5VoiceMeta {
            name: input.name.as_str().to_owned(),
            description,
            ref_text,
            has_lora,
            lora_rank,
            lora_alpha,
            ref_duration_secs,
            lora_size_bytes,
            created_at_unix,
            default_steps: input.default_steps,
            default_cfg: input.default_cfg,
        };
        let meta_bytes = serde_json::to_vec_pretty(&meta)
            .map_err(|e| AudioTrainError::InvalidArg(format!("serialize voice meta: {e}")))?;

        // Serialize directory publication and stage all assets in a unique sibling directory
        // before swapping into place so concurrent saves never mix ref.wav and meta.json.
        let _guard = voice_store_lock()
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let stage_id = next_staging_id();
        let pid = std::process::id();
        let stage_dir = self
            .root
            .join(format!(".staging-{}-{pid}-{stage_id}", input.name.as_str()));
        fs::create_dir_all(&stage_dir)?;
        let stage_res = (|| -> Result<()> {
            fs::write(stage_dir.join("ref.wav"), &canonical_wav)?;
            if let Some(ref lora_bytes) = input.lora_bytes {
                fs::write(stage_dir.join("lora.safetensors"), lora_bytes)?;
            }
            fs::write(stage_dir.join("meta.json"), &meta_bytes)?;
            Ok(())
        })();
        if let Err(err) = stage_res {
            let _ = fs::remove_dir_all(&stage_dir);
            return Err(err);
        }

        let backup_dir = self
            .root
            .join(format!(".backup-{}-{pid}-{stage_id}", input.name.as_str()));
        let had_existing = dir.exists();
        if had_existing {
            fs::rename(&dir, &backup_dir)?;
        }
        if let Err(err) = fs::rename(&stage_dir, &dir) {
            if had_existing {
                let _ = fs::rename(&backup_dir, &dir);
            }
            let _ = fs::remove_dir_all(&stage_dir);
            return Err(err.into());
        }
        if had_existing {
            let _ = fs::remove_dir_all(&backup_dir);
        }
        Ok(meta)
    }

    /// Atomically deletes a saved F5-TTS voice profile and all its assets (`ref.wav`,
    /// `lora.safetensors`, `meta.json`), leaving zero orphans.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] if the voice does not exist or propagates I/O
    /// errors.
    pub fn delete(&self, name: &F5VoiceName) -> Result<()> {
        let _guard = voice_store_lock()
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = self.voice_dir(name)?;
        if !dir.exists() {
            return Err(AudioTrainError::InvalidArg(format!(
                "F5-TTS voice {:?} not found",
                name.as_str()
            )));
        }
        let canon = fs::canonicalize(&dir)?;
        if !canon.starts_with(&self.root) || canon == self.root {
            return Err(AudioTrainError::InvalidArg(
                "refusing to delete path outside voice store root".into(),
            ));
        }
        fs::remove_dir_all(&canon)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_wav_bytes() -> Result<Vec<u8>> {
        let samples: Vec<f32> = (0..4800).map(|i| ((i as f32) * 0.04).sin() * 0.2).collect();
        encode_wav_pcm16_24k_bytes(&samples)
    }

    fn minimal_lora_bytes() -> Result<Vec<u8>> {
        let zeros = vec![0u8; 16 * 4 * 4];
        let tv =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![16, 4], &zeros)?;
        Ok(safetensors::serialize(
            [("blocks.0.attn.to_q.lora_a", tv)],
            None,
        )?)
    }

    #[test]
    fn test_voice_store_rejects_excessive_or_mismatched_lora_rank() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store = F5VoiceStore::open(tmp.path())?;
        let name = F5VoiceName::parse("bad_rank")?;
        assert!(
            store
                .save(SaveF5VoiceInput {
                    name: name.clone(),
                    description: None,
                    ref_text: "Hello.".into(),
                    ref_wav_bytes: sample_wav_bytes()?,
                    lora_bytes: Some(minimal_lora_bytes()?),
                    lora_rank: 1_000_000,
                    lora_alpha: 32.0,
                    default_steps: None,
                    default_cfg: None,
                })
                .is_err()
        );
        assert!(
            store
                .save(SaveF5VoiceInput {
                    name,
                    description: None,
                    ref_text: "Hello.".into(),
                    ref_wav_bytes: sample_wav_bytes()?,
                    lora_bytes: Some(minimal_lora_bytes()?),
                    lora_rank: 8,
                    lora_alpha: 16.0,
                    default_steps: None,
                    default_cfg: None,
                })
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_voice_name_rejects_traversal_and_special_chars() {
        assert!(F5VoiceName::parse("speaker_01-zh").is_ok());
        for bad in [
            "",
            "../escape",
            "a/b",
            "a.b",
            "a\\b",
            "bad name",
            &"x".repeat(65),
        ] {
            assert!(F5VoiceName::parse(bad).is_err(), "must reject {bad:?}");
        }
    }

    #[test]
    fn test_voice_store_full_lifecycle_zero_orphans() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store = F5VoiceStore::open(tmp.path())?;
        assert!(store.list()?.is_empty());

        let name = F5VoiceName::parse("demo_voice")?;
        let meta = store.save(SaveF5VoiceInput {
            name: name.clone(),
            description: Some("Demo LoRA voice".into()),
            ref_text: "Hello world.".into(),
            ref_wav_bytes: sample_wav_bytes()?,
            lora_bytes: Some(minimal_lora_bytes()?),
            lora_rank: 16,
            lora_alpha: 32.0,
            default_steps: Some(6),
            default_cfg: Some(0.0),
        })?;
        assert!(meta.has_lora);
        assert_eq!(meta.lora_rank, 16);
        assert_eq!(meta.default_steps, Some(6));
        assert_eq!(meta.default_cfg, Some(0.0));
        assert_eq!(store.list()?.len(), 1);

        let loaded = store.load_for_synthesis(&name)?;
        assert!(loaded.ref_wav_path.is_file());
        assert!(loaded.lora_path.as_ref().is_some_and(|p| p.is_file()));

        // Replacing with zero-shot removes stale lora.safetensors (no orphans).
        let updated = store.save(SaveF5VoiceInput {
            name: name.clone(),
            description: None,
            ref_text: "Updated ref.".into(),
            ref_wav_bytes: sample_wav_bytes()?,
            lora_bytes: None,
            lora_rank: 0,
            lora_alpha: 0.0,
            default_steps: None,
            default_cfg: None,
        })?;
        assert!(!updated.has_lora);
        assert!(!tmp.path().join("demo_voice/lora.safetensors").exists());

        store.delete(&name)?;
        assert!(store.list()?.is_empty());
        assert!(!tmp.path().join("demo_voice").exists());
        Ok(())
    }
}
