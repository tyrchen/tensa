//! Pre-encoded voice prompt cache (`.cv3_voice`) with bounded memory LRU and atomic disk
//! persistence (`clade:DES-526` §6.2 Dimension 5: symmetric writes & rollback, zero ghost state).
#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, VecDeque},
    fs,
    io::Write as _,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use tensa_ops::CAMP_EMB_DIM;

use crate::error::{CosyVoice3Error, Result};

/// Current binary/JSON snapshot schema version for `.cv3_voice` files.
pub const VOICE_PROFILE_SCHEMA_VERSION: u32 = 1;

/// Pre-encoded conditioning bundle extracted once from a reference audio clip.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VoiceProfile {
    /// Snapshot schema version.
    pub schema_version: u32,
    /// Validated voice identifier (`^[a-zA-Z0-9_-]{1,64}$`).
    pub voice_id: String,
    /// Model checkpoint fingerprint preventing stale cross-checkpoint cache reuse.
    pub model_fingerprint: String,
    /// SHA-256 hex digest of source reference audio bytes.
    pub audio_sha256: String,
    /// Optional transcript corresponding to the reference clip (used in `ZeroShot` mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_text: Option<String>,
    /// L2-normalized 192-dim `CAMPPlus` speaker embedding.
    pub speaker_embedding: Vec<f32>,
    /// 25 Hz discrete FSQ prompt speech tokens (`0..6561`).
    pub prompt_speech_tokens: Vec<u32>,
    /// 50 Hz 80-bin Matcha prompt mel features `[prompt_mel_frames, 80]`.
    pub prompt_mel: Vec<f32>,
    /// Number of prompt mel frames (`prompt_mel.len() == prompt_mel_frames * 80`).
    pub prompt_mel_frames: usize,
}

impl VoiceProfile {
    /// Validates internal invariants before caching or consuming a profile.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] if any field violates shape or safety constraints.
    pub fn validate(&self) -> Result<()> {
        validate_voice_id(&self.voice_id)?;
        if self.schema_version != VOICE_PROFILE_SCHEMA_VERSION {
            return Err(CosyVoice3Error::validation(
                "voice_profile.schema_version",
                format!(
                    "expected {VOICE_PROFILE_SCHEMA_VERSION}, got {}",
                    self.schema_version
                ),
            ));
        }
        if self.speaker_embedding.len() != CAMP_EMB_DIM
            || self.speaker_embedding.iter().any(|v| !v.is_finite())
        {
            return Err(CosyVoice3Error::validation(
                "voice_profile.speaker_embedding",
                format!("expected {CAMP_EMB_DIM} finite floats"),
            ));
        }
        if self.prompt_mel_frames > 1_500 {
            return Err(CosyVoice3Error::validation(
                "voice_profile.prompt_mel_frames",
                "prompt_mel_frames exceeds 30 s maximum (1500 frames)",
            ));
        }
        if self.prompt_mel.len() != self.prompt_mel_frames.saturating_mul(80)
            || self.prompt_mel.iter().any(|v| !v.is_finite())
        {
            return Err(CosyVoice3Error::validation(
                "voice_profile.prompt_mel",
                "prompt_mel length mismatch or non-finite values",
            ));
        }
        if self.prompt_speech_tokens.len() > 750 {
            return Err(CosyVoice3Error::validation(
                "voice_profile.prompt_speech_tokens",
                "prompt_speech_tokens exceeds 30 s maximum (750 tokens)",
            ));
        }
        if self.prompt_speech_tokens.iter().any(|&id| id >= 6_561) {
            return Err(CosyVoice3Error::validation(
                "voice_profile.prompt_speech_tokens",
                "speech token ID out of 0..6561 range",
            ));
        }
        Ok(())
    }
}

/// Validates a voice identifier slug against the strict allowlist `^[a-zA-Z0-9_-]{1,64}$`.
///
/// # Errors
///
/// Returns [`CosyVoice3Error::Validation`] if empty, > 64 bytes, or containing disallowed chars.
pub fn validate_voice_id(voice_id: &str) -> Result<()> {
    if voice_id.is_empty()
        || voice_id.len() > 64
        || !voice_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(CosyVoice3Error::validation(
            "voice_id",
            format!("invalid voice_id {voice_id:?}; expected ^[a-zA-Z0-9_-]{{1,64}}$"),
        ));
    }
    Ok(())
}

/// Computes SHA-256 hex digest of raw audio bytes.
#[must_use]
pub fn audio_sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Bounded in-memory LRU cache paired with optional atomic `.cv3_voice` disk persistence.
#[derive(Debug)]
pub struct VoiceProfileCache {
    capacity: usize,
    model_fingerprint: String,
    disk_dir: Option<PathBuf>,
    entries: HashMap<String, VoiceProfile>,
    lru: VecDeque<String>,
}

impl VoiceProfileCache {
    /// Creates a new cache bounded to `capacity` in-memory profiles.
    #[must_use]
    pub fn new(
        capacity: usize,
        model_fingerprint: impl Into<String>,
        disk_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            capacity: capacity.max(1),
            model_fingerprint: model_fingerprint.into(),
            disk_dir,
            entries: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    /// Returns the number of profiles currently resident in memory.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no profiles are resident in memory.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up a voice profile by `voice_id`, checking memory first and then `.cv3_voice` on disk.
    /// Profiles with mismatched `model_fingerprint` are ignored cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] if `voice_id` fails allowlist checks, or
    /// [`CosyVoice3Error::VoiceCache`] if a persisted file is corrupt.
    #[allow(clippy::disallowed_methods)]
    pub fn get(&mut self, voice_id: &str) -> Result<Option<VoiceProfile>> {
        validate_voice_id(voice_id)?;
        if let Some(profile) = self.entries.get(voice_id).cloned() {
            let disk_still_present = self.profile_path(voice_id).is_none_or(|p| p.is_file());
            if profile.model_fingerprint == self.model_fingerprint && disk_still_present {
                self.touch(voice_id);
                return Ok(Some(profile));
            }
            self.remove_memory(voice_id);
        }

        if let Some(path) = self.profile_path(voice_id)
            && path.is_file()
        {
            const MAX_PROFILE_FILE_BYTES: u64 = 4 * 1024 * 1024;
            if let Some(root) = &self.disk_dir
                && let (Ok(canon_root), Ok(canon_file)) = (root.canonicalize(), path.canonicalize())
                && !canon_file.starts_with(&canon_root)
            {
                return Err(CosyVoice3Error::validation(
                    "voice_id",
                    "voice profile path escapes configured cache directory",
                ));
            }
            let meta = fs::metadata(&path).map_err(|e| CosyVoice3Error::io(&path, e))?;
            if meta.len() > MAX_PROFILE_FILE_BYTES {
                return Err(CosyVoice3Error::VoiceCache(format!(
                    "{} exceeds 4 MiB profile cap ({} bytes)",
                    path.display(),
                    meta.len()
                )));
            }
            let raw = fs::read(&path).map_err(|e| CosyVoice3Error::io(&path, e))?;
            let profile: VoiceProfile = serde_json::from_slice(&raw).map_err(|e| {
                CosyVoice3Error::VoiceCache(format!("corrupt {}: {e}", path.display()))
            })?;
            profile.validate()?;
            if profile.model_fingerprint != self.model_fingerprint {
                return Ok(None);
            }
            self.insert_memory(profile.clone());
            return Ok(Some(profile));
        }

        Ok(None)
    }

    /// Atomically persists (if `disk_dir` is set) and inserts `profile` into the in-memory LRU.
    ///
    /// If disk persistence fails, memory is NOT mutated (symmetric rollback guarantee).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on validation or atomic file write failure.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn put(&mut self, profile: VoiceProfile) -> Result<()> {
        profile.validate()?;
        if profile.model_fingerprint != self.model_fingerprint {
            return Err(CosyVoice3Error::VoiceCache(format!(
                "profile fingerprint {} does not match engine fingerprint {}",
                profile.model_fingerprint, self.model_fingerprint
            )));
        }
        if let Some(dir) = &self.disk_dir {
            fs::create_dir_all(dir).map_err(|e| CosyVoice3Error::io(dir, e))?;
            let target = dir.join(format!("{}.cv3_voice", profile.voice_id));
            let tmp = dir.join(format!(".{}.cv3_voice.tmp", profile.voice_id));
            let payload = serde_json::to_vec(&profile)
                .map_err(|e| CosyVoice3Error::VoiceCache(format!("serialize failed: {e}")))?;
            let write_res = (|| -> std::io::Result<()> {
                let mut f = fs::File::create(&tmp)?;
                f.write_all(&payload)?;
                f.sync_all()?;
                fs::rename(&tmp, &target)?;
                Ok(())
            })();
            if let Err(err) = write_res {
                let _ = fs::remove_file(&tmp);
                return Err(CosyVoice3Error::io(&target, err));
            }
        }
        self.insert_memory(profile);
        Ok(())
    }

    /// Symmetrically deletes a voice profile from both memory and disk, leaving zero ghost files.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] on invalid `voice_id` or [`CosyVoice3Error::Io`] on
    /// filesystem removal error.
    #[allow(clippy::disallowed_methods)]
    pub fn delete(&mut self, voice_id: &str) -> Result<bool> {
        validate_voice_id(voice_id)?;
        let had_mem = self.remove_memory(voice_id);
        let mut had_disk = false;
        if let Some(path) = self.profile_path(voice_id)
            && path.exists()
        {
            fs::remove_file(&path).map_err(|e| CosyVoice3Error::io(&path, e))?;
            had_disk = true;
        }
        Ok(had_mem || had_disk)
    }

    /// Lists all valid persisted and in-memory voice IDs.
    #[must_use]
    #[allow(clippy::disallowed_methods)]
    pub fn list_voice_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.entries.keys().cloned().collect();
        if let Some(dir) = &self.disk_dir
            && let Ok(rd) = fs::read_dir(dir)
        {
            for entry in rd.flatten() {
                if let Some(name) = entry.file_name().to_str()
                    && let Some(stem) = name.strip_suffix(".cv3_voice")
                    && !stem.starts_with('.')
                    && !ids.iter().any(|x| x == stem)
                {
                    ids.push(stem.to_owned());
                }
            }
        }
        ids.sort();
        ids
    }

    /// Clears all in-memory entries (e.g. on model unload/re-init).
    pub fn clear_memory(&mut self) {
        self.entries.clear();
        self.lru.clear();
    }

    fn profile_path(&self, voice_id: &str) -> Option<PathBuf> {
        self.disk_dir
            .as_ref()
            .map(|d| d.join(format!("{voice_id}.cv3_voice")))
    }

    fn touch(&mut self, voice_id: &str) {
        self.lru.retain(|k| k != voice_id);
        self.lru.push_back(voice_id.to_owned());
    }

    fn remove_memory(&mut self, voice_id: &str) -> bool {
        self.lru.retain(|k| k != voice_id);
        self.entries.remove(voice_id).is_some()
    }

    fn insert_memory(&mut self, profile: VoiceProfile) {
        let id = profile.voice_id.clone();
        if !self.entries.contains_key(&id)
            && self.entries.len() >= self.capacity
            && let Some(oldest) = self.lru.pop_front()
        {
            self.entries.remove(&oldest);
        }
        self.entries.insert(id.clone(), profile);
        self.touch(&id);
    }

    /// Returns the disk cache directory if configured.
    #[must_use]
    pub fn disk_dir(&self) -> Option<&Path> {
        self.disk_dir.as_deref()
    }
}
