//! Persistent local voice library shared between CLI (`voxcpm voice`) and WebUI.
//!
//! Each saved voice lives in `<voices_dir>/<slug>/` containing:
//! - `profile.json`: metadata, optional `instruct`, optional `promptText`, and `trimSilenceVad`
//! - `ref.wav`: optional reference cloning audio (48/16 kHz PCM WAV)
//! - `prompt.wav`: optional continuation ("Ultimate Cloning") prompt audio

use std::{
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::core::{
    audio::{encode_wav_pcm16_bytes, read_wav_mono, read_wav_mono_bytes},
    error::{Result, VoxCpmError},
    model::{MAX_INSTRUCT_BYTES, VoicePrompt},
};

/// Maximum description length in bytes.
pub const MAX_DESCRIPTION_BYTES: usize = 512;

/// Maximum continuation prompt transcript length in bytes.
pub const MAX_PROMPT_TEXT_BYTES: usize = 4_096;

/// Validated voice profile slug matching `^[a-zA-Z0-9_-]{1,64}$`.
///
/// Prevents path traversal by construction (`..`, `/`, `\`, NUL bytes are impossible).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct VoiceName(String);

impl VoiceName {
    /// Validate and construct a new [`VoiceName`].
    pub fn parse(raw: &str) -> Result<Self> {
        let s = raw.trim();
        if s.is_empty() || s.len() > 64 {
            return Err(VoxCpmError::InvalidInput(
                "voice name must be 1..=64 ASCII characters ([a-zA-Z0-9_-])".into(),
            ));
        }
        if !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(VoxCpmError::InvalidInput(format!(
                "invalid voice name '{s}': only ASCII letters, digits, '-' and '_' are allowed"
            )));
        }
        Ok(Self(s.to_string()))
    }

    /// Borrow the validated slug string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for VoiceName {
    type Error = VoxCpmError;

    fn try_from(value: String) -> Result<Self> {
        Self::parse(&value)
    }
}

impl From<VoiceName> for String {
    fn from(name: VoiceName) -> Self {
        name.0
    }
}

impl FromStr for VoiceName {
    type Err = VoxCpmError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

impl fmt::Display for VoiceName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Which audio slot of a saved voice profile is being accessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceAudioKind {
    /// Controllable timbre reference clip (`ref.wav`).
    Reference,
    /// Continuation ("Ultimate Cloning") clip (`prompt.wav`).
    Prompt,
}

impl VoiceAudioKind {
    /// On-disk filename inside a voice profile directory.
    #[must_use]
    pub fn filename(self) -> &'static str {
        match self {
            Self::Reference => "ref.wav",
            Self::Prompt => "prompt.wav",
        }
    }
}

/// Metadata persisted in `<voices_dir>/<name>/profile.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceProfileMeta {
    /// Validated voice slug name.
    pub name: VoiceName,
    /// Optional human-readable notes or speaker description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional default natural-language voice design / style instruction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instruct: Option<String>,
    /// Optional verbatim transcript for `prompt.wav` (Ultimate Cloning).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_text: Option<String>,
    /// Whether to apply energy-based VAD silence trimming on reference/prompt audio.
    #[serde(default = "default_true")]
    pub trim_silence_vad: bool,
    /// Whether `ref.wav` is stored for this voice.
    #[serde(default)]
    pub has_ref_audio: bool,
    /// Duration of `ref.wav` in seconds (if present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_duration_secs: Option<f64>,
    /// Whether `prompt.wav` is stored for this voice.
    #[serde(default)]
    pub has_prompt_audio: bool,
    /// Duration of `prompt.wav` in seconds (if present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_duration_secs: Option<f64>,
    /// Unix timestamp (seconds) when the profile was created or updated.
    #[serde(default)]
    pub updated_at_secs: u64,
}

fn default_true() -> bool {
    true
}

/// Input payload for creating or updating a saved voice profile.
#[derive(Debug, Clone)]
pub struct SaveVoiceInput {
    /// Validated voice profile slug.
    pub name: VoiceName,
    /// Optional description.
    pub description: Option<String>,
    /// Optional default voice design instruction.
    pub instruct: Option<String>,
    /// Optional raw WAV bytes for reference cloning (`ref.wav`).
    pub ref_wav_bytes: Option<Vec<u8>>,
    /// Optional raw WAV bytes for continuation cloning (`prompt.wav`).
    pub prompt_wav_bytes: Option<Vec<u8>>,
    /// Optional verbatim transcript for `prompt.wav`.
    pub prompt_text: Option<String>,
    /// Whether VAD silence trimming is enabled when synthesizing with this voice.
    pub trim_silence_vad: bool,
}

/// Filesystem-backed store for reusable VoxCPM2 voice profiles.
#[derive(Debug, Clone)]
pub struct VoiceStore {
    root: PathBuf,
}

impl VoiceStore {
    /// Resolve the default voice library directory (`~/.voxcpm/voices`, or `./.voxcpm/voices`).
    #[must_use]
    pub fn default_dir() -> PathBuf {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".voxcpm")
            .join("voices")
    }

    /// Open (creating if necessary) a [`VoiceStore`] rooted at `root`.
    #[allow(clippy::disallowed_methods)]
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        std::fs::create_dir_all(&root).map_err(|e| VoxCpmError::io_path(&root, e))?;
        let canonical = std::fs::canonicalize(&root).map_err(|e| VoxCpmError::io_path(&root, e))?;
        Ok(Self { root: canonical })
    }

    /// Root directory of this voice store.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// List all saved voice profiles sorted alphabetically by name.
    #[allow(clippy::disallowed_methods)]
    pub fn list(&self) -> Result<Vec<VoiceProfileMeta>> {
        let entries =
            std::fs::read_dir(&self.root).map_err(|e| VoxCpmError::io_path(&self.root, e))?;
        let mut profiles = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| VoxCpmError::io_path(&self.root, e))?;
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let meta_path = path.join("profile.json");
            if !meta_path.is_file() {
                continue;
            }
            let raw = match std::fs::read_to_string(&meta_path) {
                Ok(r) => r,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(VoxCpmError::io_path(&meta_path, e)),
            };
            if let Ok(meta) = serde_json::from_str::<VoiceProfileMeta>(&raw) {
                profiles.push(meta);
            }
        }
        profiles.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(profiles)
    }

    /// Fetch metadata for a single saved voice profile.
    #[allow(clippy::disallowed_methods)]
    pub fn get(&self, name: &VoiceName) -> Result<VoiceProfileMeta> {
        let dir = self.profile_dir_existing(name)?;
        let meta_path = dir.join("profile.json");
        let raw =
            std::fs::read_to_string(&meta_path).map_err(|e| VoxCpmError::io_path(&meta_path, e))?;
        serde_json::from_str(&raw).map_err(|e| {
            VoxCpmError::Config(format!("invalid voice profile '{}': {e}", name.as_str()))
        })
    }

    /// Create or overwrite a saved voice profile after validating all audio and text inputs.
    #[allow(clippy::disallowed_methods)]
    pub fn save(&self, input: SaveVoiceInput) -> Result<VoiceProfileMeta> {
        if let Some(desc) = &input.description
            && desc.len() > MAX_DESCRIPTION_BYTES
        {
            return Err(VoxCpmError::InvalidInput(format!(
                "description exceeds {MAX_DESCRIPTION_BYTES} bytes"
            )));
        }
        if let Some(inst) = &input.instruct
            && inst.len() > MAX_INSTRUCT_BYTES
        {
            return Err(VoxCpmError::InvalidInput(format!(
                "instruct exceeds {MAX_INSTRUCT_BYTES} bytes"
            )));
        }
        if let Some(pt) = &input.prompt_text
            && pt.len() > MAX_PROMPT_TEXT_BYTES
        {
            return Err(VoxCpmError::InvalidInput(format!(
                "prompt_text exceeds {MAX_PROMPT_TEXT_BYTES} bytes"
            )));
        }

        let has_instruct = input
            .instruct
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        if input.ref_wav_bytes.is_none() && input.prompt_wav_bytes.is_none() && !has_instruct {
            return Err(VoxCpmError::InvalidInput(
                "voice profile must provide at least one of: ref_audio, prompt_audio, or instruct"
                    .into(),
            ));
        }
        if input.prompt_wav_bytes.is_some()
            && input
                .prompt_text
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
        {
            return Err(VoxCpmError::InvalidInput(
                "prompt_text is required when saving prompt_audio".into(),
            ));
        }

        // Decode & normalize incoming WAVs to clean 16-bit mono PCM WAV before writing.
        let ref_normalized = match &input.ref_wav_bytes {
            Some(bytes) => {
                let (samples, sr) = read_wav_mono_bytes(bytes)?;
                let dur = (samples.len() as f64) / f64::from(sr);
                let clean = encode_wav_pcm16_bytes(&samples, sr)?;
                Some((clean, dur))
            }
            None => None,
        };
        let prompt_normalized = match &input.prompt_wav_bytes {
            Some(bytes) => {
                let (samples, sr) = read_wav_mono_bytes(bytes)?;
                let dur = (samples.len() as f64) / f64::from(sr);
                let clean = encode_wav_pcm16_bytes(&samples, sr)?;
                Some((clean, dur))
            }
            None => None,
        };

        let dir = self.root.join(input.name.as_str());
        std::fs::create_dir_all(&dir).map_err(|e| VoxCpmError::io_path(&dir, e))?;
        let canonical = std::fs::canonicalize(&dir).map_err(|e| VoxCpmError::io_path(&dir, e))?;
        if !canonical.starts_with(&self.root) {
            return Err(VoxCpmError::InvalidInput(
                "voice path escapes store root".into(),
            ));
        }

        let ref_path = canonical.join(VoiceAudioKind::Reference.filename());
        if let Some((bytes, _)) = &ref_normalized {
            std::fs::write(&ref_path, bytes).map_err(|e| VoxCpmError::io_path(&ref_path, e))?;
        } else if ref_path.exists() {
            let _ = std::fs::remove_file(&ref_path);
        }

        let prompt_path = canonical.join(VoiceAudioKind::Prompt.filename());
        if let Some((bytes, _)) = &prompt_normalized {
            std::fs::write(&prompt_path, bytes)
                .map_err(|e| VoxCpmError::io_path(&prompt_path, e))?;
        } else if prompt_path.exists() {
            let _ = std::fs::remove_file(&prompt_path);
        }

        let updated_at_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let meta = VoiceProfileMeta {
            name: input.name,
            description: input.description.filter(|s| !s.trim().is_empty()),
            instruct: input.instruct.filter(|s| !s.trim().is_empty()),
            prompt_text: input.prompt_text.filter(|s| !s.trim().is_empty()),
            trim_silence_vad: input.trim_silence_vad,
            has_ref_audio: ref_normalized.is_some(),
            ref_duration_secs: ref_normalized.map(|(_, d)| d),
            has_prompt_audio: prompt_normalized.is_some(),
            prompt_duration_secs: prompt_normalized.map(|(_, d)| d),
            updated_at_secs,
        };

        let meta_path = canonical.join("profile.json");
        let serialized = serde_json::to_string_pretty(&meta)
            .map_err(|e| VoxCpmError::Config(format!("failed to serialize voice profile: {e}")))?;
        std::fs::write(&meta_path, serialized).map_err(|e| VoxCpmError::io_path(&meta_path, e))?;

        Ok(meta)
    }

    /// Delete a saved voice profile and its audio files.
    #[allow(clippy::disallowed_methods)]
    pub fn delete(&self, name: &VoiceName) -> Result<()> {
        let dir = self.profile_dir_existing(name)?;
        std::fs::remove_dir_all(&dir).map_err(|e| VoxCpmError::io_path(&dir, e))?;
        Ok(())
    }

    /// Read raw WAV bytes for a saved voice's reference or prompt audio slot.
    #[allow(clippy::disallowed_methods)]
    pub fn read_audio_bytes(&self, name: &VoiceName, kind: VoiceAudioKind) -> Result<Vec<u8>> {
        let dir = self.profile_dir_existing(name)?;
        let path = dir.join(kind.filename());
        if !path.is_file() {
            return Err(VoxCpmError::InvalidInput(format!(
                "voice '{}' has no {}",
                name.as_str(),
                kind.filename()
            )));
        }
        std::fs::read(&path).map_err(|e| VoxCpmError::io_path(&path, e))
    }

    /// Load a saved voice profile into a ready-to-use `(Option<VoicePrompt>, Option<String>
    /// instruct)`.
    pub fn load_for_synthesis(
        &self,
        name: &VoiceName,
    ) -> Result<(Option<VoicePrompt>, Option<String>)> {
        let meta = self.get(name)?;
        let dir = self.profile_dir_existing(name)?;

        let ref_audio = if meta.has_ref_audio {
            Some(read_wav_mono(
                dir.join(VoiceAudioKind::Reference.filename()),
            )?)
        } else {
            None
        };
        let prompt_audio = if meta.has_prompt_audio {
            Some(read_wav_mono(dir.join(VoiceAudioKind::Prompt.filename()))?)
        } else {
            None
        };

        let vp = if ref_audio.is_some() || prompt_audio.is_some() {
            Some(VoicePrompt {
                ref_audio,
                prompt_audio,
                prompt_text: meta.prompt_text,
                trim_silence_vad: meta.trim_silence_vad,
            })
        } else {
            None
        };

        Ok((vp, meta.instruct))
    }

    #[allow(clippy::disallowed_methods)]
    fn profile_dir_existing(&self, name: &VoiceName) -> Result<PathBuf> {
        let candidate = self.root.join(name.as_str());
        if !candidate.is_dir() {
            return Err(VoxCpmError::InvalidInput(format!(
                "voice profile '{}' not found",
                name.as_str()
            )));
        }
        let canonical =
            std::fs::canonicalize(&candidate).map_err(|e| VoxCpmError::io_path(&candidate, e))?;
        if !canonical.starts_with(&self.root) {
            return Err(VoxCpmError::InvalidInput(
                "voice path escapes store root".into(),
            ));
        }
        Ok(canonical)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_reject_path_traversal_voice_names() {
        assert!(VoiceName::parse("studio-host_1").is_ok());
        assert!(VoiceName::parse("../etc").is_err());
        assert!(VoiceName::parse("a/b").is_err());
        assert!(VoiceName::parse("").is_err());
        assert!(VoiceName::parse("has space").is_err());
        assert!(VoiceName::parse(&"a".repeat(65)).is_err());
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_should_roundtrip_voice_profile_in_store() {
        let tmp = std::env::temp_dir().join(format!("voxcpm-test-voices-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let store = VoiceStore::open(&tmp).expect("open store");

        let wav = encode_wav_pcm16_bytes(&vec![0.1_f32; 1600], 16_000).expect("wav");
        let name = VoiceName::parse("demo_voice").expect("name");
        let saved = store
            .save(SaveVoiceInput {
                name: name.clone(),
                description: Some("Demo speaker".into()),
                instruct: Some("calm voice".into()),
                ref_wav_bytes: Some(wav),
                prompt_wav_bytes: None,
                prompt_text: None,
                trim_silence_vad: true,
            })
            .expect("save profile");

        assert!(saved.has_ref_audio);
        assert!(!saved.has_prompt_audio);
        assert_eq!(store.list().expect("list").len(), 1);

        let (vp, inst) = store.load_for_synthesis(&name).expect("load");
        assert!(vp.is_some());
        assert_eq!(inst.as_deref(), Some("calm voice"));

        store.delete(&name).expect("delete");
        assert!(store.list().expect("list").is_empty());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
