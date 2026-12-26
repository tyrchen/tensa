//! Persistent local song library (`~/.acemusic/library`) shared between the `acemusic` CLI and
//! Studio `WebUI` (`clade:DES-438`).
// Library persistence runs synchronously during CLI commands or inside
// `tokio::task::spawn_blocking`.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::core::{
    error::{CoreError, CoreResult},
    types::ExecutionMode,
};

/// Maximum UTF-8 byte length for a saved song title.
const MAX_TITLE_BYTES: usize = 160;
/// Maximum JSON metadata file size read from disk (1 MiB).
const MAX_META_BYTES: u64 = 1024 * 1024;

/// Metadata persisted beside `audio.wav` for each saved song in the local library.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SavedSongMeta {
    /// Safe slug/ID (`[a-zA-Z0-9_-]{1,64}`).
    pub id: String,
    /// Human-readable display title.
    pub title: String,
    /// Musical caption used to generate the song.
    pub caption: String,
    /// Lyrics text (`"[Instrumental]"` for instrumentals).
    pub lyrics: String,
    /// Planned or pinned tempo in BPM.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bpm: Option<u16>,
    /// Planned key/scale string (e.g. `"C major"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyscale: Option<String>,
    /// Planned time signature (e.g. `"4"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timesignature: Option<String>,
    /// Planned vocal language code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Generated ABC score if enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abc: Option<String>,
    /// Optional preset ID used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Scheduling mode used.
    #[serde(default)]
    pub mode: ExecutionMode,
    /// Deterministic RNG seed used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Final audio duration in seconds.
    pub duration_secs: f32,
    /// Mastered 24-bit WAV payload size in bytes.
    pub wav_bytes: usize,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix: u64,
}

/// Input parameters for saving a generated song into [`SongLibrary`].
#[derive(Debug, Clone)]
pub struct SaveSongInput {
    /// Optional explicit ID (generated from title + timestamp if omitted).
    pub id: Option<String>,
    /// Human-readable title.
    pub title: String,
    /// Caption used.
    pub caption: String,
    /// Lyrics used.
    pub lyrics: String,
    /// Tempo in BPM.
    pub bpm: Option<u16>,
    /// Key/scale.
    pub keyscale: Option<String>,
    /// Time signature.
    pub timesignature: Option<String>,
    /// Language code.
    pub language: Option<String>,
    /// Optional ABC notation.
    pub abc: Option<String>,
    /// Optional preset ID.
    pub preset: Option<String>,
    /// Scheduling mode.
    pub mode: ExecutionMode,
    /// Seed used.
    pub seed: Option<u64>,
    /// Audio duration in seconds.
    pub duration_secs: f32,
}

/// Resolves the `acemusic` home directory (`$ACEMUSIC_HOME` or `~/.acemusic`).
#[must_use]
pub fn acemusic_home() -> PathBuf {
    if let Some(custom) = std::env::var_os("ACEMUSIC_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(custom);
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".acemusic")
}

/// Validates a song library ID against strict charset allowlist `^[a-zA-Z0-9_-]{1,64}$`.
///
/// # Errors
/// Returns [`CoreError::Validation`] if empty, oversized, or containing disallowed characters.
pub fn validate_song_id(id: &str) -> CoreResult<()> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(CoreError::Validation(
            "song id must match [a-zA-Z0-9_-]{1,64}".to_owned(),
        ));
    }
    Ok(())
}

/// Converts an arbitrary title string into a clean ASCII slug prefix (`<= 32` chars).
#[must_use]
fn slugify_title(title: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= 32 {
            break;
        }
    }
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "track".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Filesystem-backed local music library (`~/.acemusic/library`).
#[derive(Debug, Clone)]
pub struct SongLibrary {
    root: PathBuf,
}

impl SongLibrary {
    /// Default song library directory (`~/.acemusic/library`).
    #[must_use]
    pub fn default_dir() -> PathBuf {
        acemusic_home().join("library")
    }

    /// Opens (creating if needed) a [`SongLibrary`] rooted at `dir`.
    ///
    /// # Errors
    /// Returns [`CoreError::Io`] if directory creation or canonicalization fails.
    pub fn open(dir: &Path) -> CoreResult<Self> {
        fs::create_dir_all(dir).map_err(|source| CoreError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let root = fs::canonicalize(dir).map_err(|source| CoreError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        Ok(Self { root })
    }

    /// Canonical root directory of this library.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn song_dir(&self, id: &str) -> CoreResult<PathBuf> {
        validate_song_id(id)?;
        Ok(self.root.join(id))
    }

    /// Saves a mastered WAV and its metadata atomically into the library.
    ///
    /// # Errors
    /// Returns [`CoreError`] on invalid ID/title or filesystem I/O failure.
    pub fn save(&self, input: SaveSongInput, wav_bytes: &[u8]) -> CoreResult<SavedSongMeta> {
        let title = input.title.trim();
        if title.is_empty() || title.len() > MAX_TITLE_BYTES || title.as_bytes().contains(&0) {
            return Err(CoreError::Validation(format!(
                "song title must be 1..={MAX_TITLE_BYTES} UTF-8 bytes without NUL"
            )));
        }
        let created_at_unix = now_unix_secs();
        let id = if let Some(explicit) = input.id {
            validate_song_id(&explicit)?;
            explicit
        } else {
            let base = slugify_title(title);
            let mut candidate = format!("{base}-{created_at_unix}");
            let mut suffix = 1u32;
            while self.root.join(&candidate).exists() && suffix < 1000 {
                candidate = format!("{base}-{created_at_unix}-{suffix}");
                suffix += 1;
            }
            candidate
        };

        let dir = self.song_dir(&id)?;
        fs::create_dir_all(&dir).map_err(|source| CoreError::Io {
            path: dir.clone(),
            source,
        })?;

        let meta = SavedSongMeta {
            id,
            title: title.to_owned(),
            caption: input.caption,
            lyrics: input.lyrics,
            bpm: input.bpm,
            keyscale: input.keyscale,
            timesignature: input.timesignature,
            language: input.language,
            abc: input.abc,
            preset: input.preset,
            mode: input.mode,
            seed: input.seed,
            duration_secs: input.duration_secs,
            wav_bytes: wav_bytes.len(),
            created_at_unix,
        };

        let wav_tmp = dir.join("audio.wav.tmp");
        let wav_path = dir.join("audio.wav");
        fs::write(&wav_tmp, wav_bytes).map_err(|source| CoreError::Io {
            path: wav_tmp.clone(),
            source,
        })?;
        fs::rename(&wav_tmp, &wav_path).map_err(|source| CoreError::Io {
            path: wav_path,
            source,
        })?;

        let meta_json = serde_json::to_vec_pretty(&meta)
            .map_err(|e| CoreError::Validation(format!("serialize meta failed: {e}")))?;
        let meta_tmp = dir.join("meta.json.tmp");
        let meta_path = dir.join("meta.json");
        fs::write(&meta_tmp, meta_json).map_err(|source| CoreError::Io {
            path: meta_tmp.clone(),
            source,
        })?;
        fs::rename(&meta_tmp, &meta_path).map_err(|source| CoreError::Io {
            path: meta_path,
            source,
        })?;

        Ok(meta)
    }

    /// Lists all saved songs ordered newest first.
    ///
    /// # Errors
    /// Returns [`CoreError::Io`] if directory traversal fails.
    pub fn list(&self) -> CoreResult<Vec<SavedSongMeta>> {
        let mut items = Vec::new();
        let entries = fs::read_dir(&self.root).map_err(|source| CoreError::Io {
            path: self.root.clone(),
            source,
        })?;
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if validate_song_id(name).is_err() {
                continue;
            }
            if let Ok(meta) = self.get_meta(name) {
                items.push(meta);
            }
        }
        items.sort_by(|a, b| {
            b.created_at_unix
                .cmp(&a.created_at_unix)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(items)
    }

    /// Reads metadata for one saved song by `id`.
    ///
    /// # Errors
    /// Returns [`CoreError`] if ID is invalid, missing, or JSON is corrupt.
    pub fn get_meta(&self, id: &str) -> CoreResult<SavedSongMeta> {
        let dir = self.song_dir(id)?;
        let meta_path = dir.join("meta.json");
        let stat = fs::metadata(&meta_path).map_err(|source| CoreError::Io {
            path: meta_path.clone(),
            source,
        })?;
        if stat.len() > MAX_META_BYTES {
            return Err(CoreError::Validation(format!(
                "meta.json exceeds {MAX_META_BYTES} bytes"
            )));
        }
        let bytes = fs::read(&meta_path).map_err(|source| CoreError::Io {
            path: meta_path.clone(),
            source,
        })?;
        serde_json::from_slice(&bytes)
            .map_err(|e| CoreError::Validation(format!("corrupt meta.json for '{id}': {e}")))
    }

    /// Reads the mastered 24-bit WAV payload for one saved song by `id`.
    ///
    /// # Errors
    /// Returns [`CoreError`] if ID is invalid or `audio.wav` cannot be read.
    pub fn read_wav(&self, id: &str) -> CoreResult<Vec<u8>> {
        let dir = self.song_dir(id)?;
        let wav_path = dir.join("audio.wav");
        fs::read(&wav_path).map_err(|source| CoreError::Io {
            path: wav_path,
            source,
        })
    }

    /// Deletes a saved song directory by `id`. Returns `true` if it existed.
    ///
    /// # Errors
    /// Returns [`CoreError`] if `id` is invalid or removal fails.
    pub fn delete(&self, id: &str) -> CoreResult<bool> {
        let dir = self.song_dir(id)?;
        if !dir.exists() {
            return Ok(false);
        }
        fs::remove_dir_all(&dir).map_err(|source| CoreError::Io { path: dir, source })?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn test_should_save_list_read_and_delete_songs_in_library() -> CoreResult<()> {
        let tmp = tempdir().map_err(|source| CoreError::Io {
            path: PathBuf::from("tempdir"),
            source,
        })?;
        let lib = SongLibrary::open(tmp.path())?;
        let wav = b"RIFF\x24\x00\x00\x00WAVEfmt ";

        let meta = lib.save(
            SaveSongInput {
                id: Some("motif-intro-01".to_owned()),
                title: "Motif Intro Theme".to_owned(),
                caption: "Warm synth pulse".to_owned(),
                lyrics: "[Instrumental]".to_owned(),
                bpm: Some(110),
                keyscale: Some("C major".to_owned()),
                timesignature: Some("4".to_owned()),
                language: Some("zxx".to_owned()),
                abc: None,
                preset: Some("motif-tech".to_owned()),
                mode: ExecutionMode::Streamed,
                seed: Some(42),
                duration_secs: 30.0,
            },
            wav,
        )?;
        assert_eq!(meta.id, "motif-intro-01");
        assert_eq!(lib.list()?.len(), 1);
        assert_eq!(lib.read_wav("motif-intro-01")?, wav);
        assert!(lib.delete("motif-intro-01")?);
        assert!(lib.list()?.is_empty());
        Ok(())
    }

    #[test]
    fn test_should_reject_invalid_song_ids() {
        assert!(validate_song_id("../escape").is_err());
        assert!(validate_song_id("a/b").is_err());
        assert!(validate_song_id("").is_err());
        assert!(validate_song_id("valid-song_01").is_ok());
    }
}
