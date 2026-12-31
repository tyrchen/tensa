//! Thinker-to-Talker vocabulary router, prosody punctuation normalizer, and streaming
//! trailing-space carry (`clade:RFC-175`, `clade:DES-598`, `clade:PLAN-147`).
//!
//! Bridges `inclusionAI/LLaDA3.0-Live/thinker` (`157,248` vocab) to `talker` (`151,936` text
//! vocab) via `router/mapping.json` and `router/stream_config.json`.
#![forbid(unsafe_code)]

use std::{collections::HashMap, path::Path};

use serde::{Deserialize, Serialize};

use crate::{
    config::read_bounded_json,
    error::{Llada3Error, Result},
};

/// Maximum router token mapping entries accepted at load boundary.
pub const MAX_ROUTER_MAPPING_ENTRIES: usize = 512_000;

/// Streaming router configuration loaded from `router/stream_config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RouterStreamConfig {
    /// Insert one TTS pad token after this many spoken tokens inside a chunk (`4`).
    #[serde(default = "default_pad_after")]
    pub pad_after: usize,
    /// Hold trailing ASCII spaces across streaming chunks until the next word arrives (`true`).
    #[serde(default = "default_true")]
    pub carry_trailing_space: bool,
    /// Replace `#3` -> `，` and `#4` -> `。` prosody pause markers (`true`).
    #[serde(default = "default_true")]
    pub normalize_prosody: bool,
}

fn default_pad_after() -> usize {
    4
}
fn default_true() -> bool {
    true
}

impl Default for RouterStreamConfig {
    fn default() -> Self {
        Self {
            pad_after: default_pad_after(),
            carry_trailing_space: true,
            normalize_prosody: true,
        }
    }
}

/// Raw JSON formats accepted from `router/mapping.json`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawMappingFile {
    /// Dense table indexed by Thinker token ID (`-1` or `null` = unmapped).
    Array(Vec<Option<i64>>),
    /// Sparse map of `"thinker_id": talker_id` (optionally wrapped in `token_map`).
    Wrapped { token_map: HashMap<String, i64> },
    /// Direct map of `"thinker_id": talker_id`.
    Direct(HashMap<String, i64>),
}

/// Stateful Thinker-to-Talker token and streaming text router.
#[derive(Debug, Clone)]
pub struct ThinkerToTalkerRouter {
    stream_cfg: RouterStreamConfig,
    /// Direct `thinker_id -> talker_text_id` lookup table.
    token_map: HashMap<u32, u32>,
    /// Deferred trailing whitespace held for the next streaming chunk.
    pending_spaces: String,
    /// Spoken token count emitted in the current utterance chunk (for `pad_after` insertion).
    chunk_tokens_emitted: usize,
}

impl ThinkerToTalkerRouter {
    /// Loads `router/mapping.json` and optional `router/stream_config.json` from `dir`.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on malformed or oversized mapping files.
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let stream_cfg_path = dir.join("stream_config.json");
        let stream_cfg = if stream_cfg_path.exists() {
            read_bounded_json(&stream_cfg_path, "router/stream_config.json")?
        } else {
            RouterStreamConfig::default()
        };

        let mapping_path = dir.join("mapping.json");
        let token_map = if mapping_path.exists() {
            let raw: RawMappingFile = read_bounded_json(&mapping_path, "router/mapping.json")?;
            parse_mapping(raw)?
        } else {
            HashMap::new()
        };

        Ok(Self {
            stream_cfg,
            token_map,
            pending_spaces: String::new(),
            chunk_tokens_emitted: 0,
        })
    }

    /// Creates a deterministic synthetic identity/modulo router for unit and E2E tests.
    #[must_use]
    pub fn synthetic(thinker_vocab: usize, talker_vocab: usize) -> Self {
        let mut token_map = HashMap::with_capacity(thinker_vocab.min(4096));
        let limit = thinker_vocab.min(4096);
        let tv = talker_vocab.max(1);
        for id in 0..limit {
            token_map.insert(id as u32, (id % tv) as u32);
        }
        Self {
            stream_cfg: RouterStreamConfig::default(),
            token_map,
            pending_spaces: String::new(),
            chunk_tokens_emitted: 0,
        }
    }

    /// Returns the active streaming router configuration.
    #[must_use]
    pub const fn stream_config(&self) -> &RouterStreamConfig {
        &self.stream_cfg
    }

    /// Returns the number of explicit Thinker-to-Talker token mappings loaded.
    #[must_use]
    pub fn mapping_len(&self) -> usize {
        self.token_map.len()
    }

    /// Maps a single Thinker token ID to the corresponding Talker text token ID.
    #[must_use]
    pub fn map_token_id(&self, thinker_id: u32) -> Option<u32> {
        self.token_map.get(&thinker_id).copied()
    }

    /// Maps a batch of Thinker token IDs, inserting `tts_pad_token_id` after `pad_after`
    /// emitted tokens when configured.
    #[must_use]
    pub fn map_token_ids_with_pad(
        &mut self,
        thinker_ids: &[u32],
        tts_pad_token_id: u32,
    ) -> Vec<u32> {
        let mut out = Vec::with_capacity(thinker_ids.len() + 1);
        for &tid in thinker_ids {
            if let Some(mapped) = self.map_token_id(tid) {
                out.push(mapped);
                self.chunk_tokens_emitted = self.chunk_tokens_emitted.saturating_add(1);
                if self.stream_cfg.pad_after > 0
                    && self.chunk_tokens_emitted == self.stream_cfg.pad_after
                {
                    out.push(tts_pad_token_id);
                }
            }
        }
        out
    }

    /// Normalizes `#3` / `#4` prosody markers into Chinese punctuation (`，` / `。`) matching
    /// upstream `LLaDA3LiveTalkerForConditionalGeneration._tokenize_chunk_embeds`.
    #[must_use]
    pub fn normalize_prosody(text: &str) -> String {
        text.replace("#3", "，").replace("#4", "。")
    }

    /// Feeds a streaming text delta from the Thinker, normalizing prosody markers and carrying
    /// trailing ASCII spaces across chunk boundaries so English word spacing never drops or
    /// fragments subword tokenization.
    #[must_use]
    pub fn push_text_delta(&mut self, delta: &str) -> String {
        let mut combined = String::with_capacity(self.pending_spaces.len() + delta.len());
        combined.push_str(&self.pending_spaces);
        self.pending_spaces.clear();
        if self.stream_cfg.normalize_prosody {
            combined.push_str(&Self::normalize_prosody(delta));
        } else {
            combined.push_str(delta);
        }

        if !self.stream_cfg.carry_trailing_space {
            return combined;
        }

        let trimmed_len = combined.trim_end_matches(' ').len();
        if trimmed_len < combined.len() {
            self.pending_spaces.push_str(&combined[trimmed_len..]);
            combined.truncate(trimmed_len);
        }
        combined
    }

    /// Flushes any deferred trailing whitespace at utterance end and resets chunk counters.
    #[must_use]
    pub fn flush(&mut self) -> String {
        self.chunk_tokens_emitted = 0;
        std::mem::take(&mut self.pending_spaces)
    }

    /// Resets all streaming carry and chunk pad counters (e.g., on barge-in `<listen>`).
    pub fn reset(&mut self) {
        self.pending_spaces.clear();
        self.chunk_tokens_emitted = 0;
    }
}

fn parse_mapping(raw: RawMappingFile) -> Result<HashMap<u32, u32>> {
    let mut map = HashMap::new();
    match raw {
        RawMappingFile::Array(arr) => {
            if arr.len() > MAX_ROUTER_MAPPING_ENTRIES {
                return Err(Llada3Error::invalid_arg(
                    "router/mapping.json",
                    format!(
                        "mapping array length {} exceeds limit {MAX_ROUTER_MAPPING_ENTRIES}",
                        arr.len()
                    ),
                ));
            }
            for (idx, val) in arr.into_iter().enumerate() {
                if let Some(dst) = val
                    && dst >= 0
                    && let (Ok(k), Ok(v)) = (u32::try_from(idx), u32::try_from(dst))
                {
                    map.insert(k, v);
                }
            }
        }
        RawMappingFile::Wrapped { token_map } | RawMappingFile::Direct(token_map) => {
            if token_map.len() > MAX_ROUTER_MAPPING_ENTRIES {
                return Err(Llada3Error::invalid_arg(
                    "router/mapping.json",
                    format!(
                        "mapping table size {} exceeds limit {MAX_ROUTER_MAPPING_ENTRIES}",
                        token_map.len()
                    ),
                ));
            }
            for (k_str, dst) in token_map {
                let src: u32 = k_str.parse().map_err(|_| {
                    Llada3Error::invalid_arg(
                        "router/mapping.json",
                        format!("invalid integer thinker token key `{k_str}`"),
                    )
                })?;
                if dst >= 0
                    && let Ok(v) = u32::try_from(dst)
                {
                    map.insert(src, v);
                }
            }
        }
    }
    Ok(map)
}
