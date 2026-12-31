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
    /// Upstream stream config format tag (e.g. `"live_to_qwen_chunk_router_v2"`).
    #[serde(default)]
    pub format: Option<String>,
    /// Number of Thinker tokens per input chunk (`5`).
    #[serde(default = "default_chunk_size")]
    pub input_chunk_size: usize,
    /// Number of output tokens per chunk (`5`).
    #[serde(default = "default_chunk_size")]
    pub output_chunk_size: usize,
    /// Streaming mode (`"immediate"`).
    #[serde(default)]
    pub default_mode: Option<String>,
    /// Lookahead live tokens (`0`).
    #[serde(default)]
    pub default_lookahead_live_tokens: usize,
    /// Upstream streaming normalization policy string (e.g. `"none; preserve incoming Live
    /// bytes"`).
    #[serde(default)]
    pub streaming_normalization: Option<String>,
    /// Optional stream config revision tag.
    #[serde(default)]
    pub revision: Option<String>,
    /// Insert one TTS pad token after this many spoken Talker tokens inside a chunk (`4`).
    #[serde(default = "default_pad_after")]
    pub pad_after: usize,
    /// Hold trailing ASCII spaces across streaming chunks until the next word arrives (`true`).
    #[serde(default = "default_true")]
    pub carry_trailing_space: bool,
    /// Replace `#3` -> `，` and `#4` -> `。` prosody pause markers (`true`).
    #[serde(default = "default_true")]
    pub normalize_prosody: bool,
}

fn default_chunk_size() -> usize {
    5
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
            format: None,
            input_chunk_size: default_chunk_size(),
            output_chunk_size: default_chunk_size(),
            default_mode: None,
            default_lookahead_live_tokens: 0,
            streaming_normalization: None,
            revision: None,
            pad_after: default_pad_after(),
            carry_trailing_space: true,
            normalize_prosody: true,
        }
    }
}

/// Optional ChatML / Talker protocol token sequences embedded in `router/mapping.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RouterProtocolIds {
    /// Assistant role prefix (`<|im_start|>assistant\n` = `[151644, 77091, 198]`).
    #[serde(default)]
    pub assistant_prefix: Vec<u32>,
    /// Assistant role suffix.
    #[serde(default)]
    pub assistant_suffix: Vec<u32>,
    /// User role prefix (`<|im_start|>user\n` = `[151644, 872, 198]`).
    #[serde(default)]
    pub user_prefix: Vec<u32>,
    /// User role suffix (`<|im_end|>\n` = `[151645, 198]`).
    #[serde(default)]
    pub user_suffix: Vec<u32>,
}

/// Raw JSON formats accepted from `router/mapping.json`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawMappingFile {
    /// Upstream `live_to_original_qwen_ids_v1` 1-to-many expansion table.
    LiveToQwen {
        qwen_ids_by_live_id: Vec<Vec<u32>>,
        #[serde(default)]
        protocol: RouterProtocolIds,
    },
    /// Dense 1-to-1 table indexed by Thinker token ID (`-1` or `null` = unmapped).
    Array(Vec<Option<i64>>),
    /// Sparse 1-to-1 map of `"thinker_id": talker_id` (optionally wrapped in `token_map`).
    Wrapped { token_map: HashMap<String, i64> },
    /// Direct 1-to-1 map of `"thinker_id": talker_id`.
    Direct(HashMap<String, i64>),
}

/// Stateful Thinker-to-Talker token and streaming text router.
#[derive(Debug, Clone)]
pub struct ThinkerToTalkerRouter {
    stream_cfg: RouterStreamConfig,
    /// Protocol prefixes/suffixes loaded from `router/mapping.json` when present.
    protocol: RouterProtocolIds,
    /// Dense 1-to-many `thinker_id -> Vec<talker_text_id>` table (fast O(1) lookup).
    dense_map: Vec<Vec<u32>>,
    /// Sparse fallback `thinker_id -> Vec<talker_text_id>` for sparse JSON tables.
    sparse_map: HashMap<u32, Vec<u32>>,
    /// Total non-empty Thinker IDs with valid mappings.
    mapped_entries: usize,
    /// Deferred trailing whitespace held for the next streaming chunk.
    pending_spaces: String,
    /// Spoken Talker token count emitted in the current utterance chunk (for `pad_after`
    /// insertion).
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
        let (dense_map, sparse_map, protocol, mapped_entries) = if mapping_path.exists() {
            let raw: RawMappingFile = read_bounded_json(&mapping_path, "router/mapping.json")?;
            parse_mapping(raw)?
        } else {
            (
                Vec::new(),
                HashMap::new(),
                RouterProtocolIds::default(),
                0usize,
            )
        };

        Ok(Self {
            stream_cfg,
            protocol,
            dense_map,
            sparse_map,
            mapped_entries,
            pending_spaces: String::new(),
            chunk_tokens_emitted: 0,
        })
    }

    /// Creates a deterministic synthetic identity/modulo router for unit and E2E tests.
    #[must_use]
    pub fn synthetic(thinker_vocab: usize, talker_vocab: usize) -> Self {
        let limit = thinker_vocab.min(4096);
        let tv = talker_vocab.max(1);
        let mut dense_map = Vec::with_capacity(limit);
        for id in 0..limit {
            dense_map.push(vec![(id % tv) as u32]);
        }
        Self {
            stream_cfg: RouterStreamConfig::default(),
            protocol: RouterProtocolIds {
                assistant_prefix: vec![151_644, 77_091, 198],
                ..RouterProtocolIds::default()
            },
            dense_map,
            sparse_map: HashMap::new(),
            mapped_entries: limit,
            pending_spaces: String::new(),
            chunk_tokens_emitted: 0,
        }
    }

    /// Returns the active streaming router configuration.
    #[must_use]
    pub const fn stream_config(&self) -> &RouterStreamConfig {
        &self.stream_cfg
    }

    /// Returns optional Talker protocol token sequences loaded from `router/mapping.json`.
    #[must_use]
    pub const fn protocol(&self) -> &RouterProtocolIds {
        &self.protocol
    }

    /// Returns the number of explicit Thinker-to-Talker token mappings loaded.
    #[must_use]
    pub const fn mapping_len(&self) -> usize {
        self.mapped_entries
    }

    /// Maps a single Thinker token ID to its full sequence of Talker text token IDs (1-to-many).
    #[must_use]
    pub fn map_token_ids(&self, thinker_id: u32) -> &[u32] {
        let idx = thinker_id as usize;
        if let Some(v) = self.dense_map.get(idx) {
            return v.as_slice();
        }
        self.sparse_map.get(&thinker_id).map_or(&[], Vec::as_slice)
    }

    /// Maps a single Thinker token ID to the first corresponding Talker text token ID.
    #[must_use]
    pub fn map_token_id(&self, thinker_id: u32) -> Option<u32> {
        self.map_token_ids(thinker_id).first().copied()
    }

    /// Maps a batch of Thinker token IDs (expanding 1-to-many mappings), inserting
    /// `tts_pad_token_id` after `pad_after` emitted **Talker** tokens when configured.
    #[must_use]
    pub fn map_token_ids_with_pad(
        &mut self,
        thinker_ids: &[u32],
        tts_pad_token_id: u32,
    ) -> Vec<u32> {
        let mut out = Vec::with_capacity(thinker_ids.len() * 2 + 1);
        for &tid in thinker_ids {
            let mapped = self
                .dense_map
                .get(tid as usize)
                .map(Vec::as_slice)
                .or_else(|| self.sparse_map.get(&tid).map(Vec::as_slice))
                .unwrap_or(&[]);
            for &dst in mapped {
                out.push(dst);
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

type ParsedMapping = (
    Vec<Vec<u32>>,
    HashMap<u32, Vec<u32>>,
    RouterProtocolIds,
    usize,
);

fn parse_mapping(raw: RawMappingFile) -> Result<ParsedMapping> {
    match raw {
        RawMappingFile::LiveToQwen {
            qwen_ids_by_live_id,
            protocol,
        } => {
            if qwen_ids_by_live_id.len() > MAX_ROUTER_MAPPING_ENTRIES {
                return Err(Llada3Error::invalid_arg(
                    "router/mapping.json",
                    format!(
                        "qwen_ids_by_live_id length {} exceeds limit {MAX_ROUTER_MAPPING_ENTRIES}",
                        qwen_ids_by_live_id.len()
                    ),
                ));
            }
            let mapped = qwen_ids_by_live_id.iter().filter(|v| !v.is_empty()).count();
            Ok((qwen_ids_by_live_id, HashMap::new(), protocol, mapped))
        }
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
            let mut dense = Vec::with_capacity(arr.len());
            let mut mapped = 0usize;
            for val in arr {
                if let Some(dst) = val
                    && dst >= 0
                    && let Ok(v) = u32::try_from(dst)
                {
                    dense.push(vec![v]);
                    mapped += 1;
                } else {
                    dense.push(Vec::new());
                }
            }
            Ok((dense, HashMap::new(), RouterProtocolIds::default(), mapped))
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
            let mut sparse = HashMap::with_capacity(token_map.len());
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
                    sparse.insert(src, vec![v]);
                }
            }
            let mapped = sparse.len();
            Ok((Vec::new(), sparse, RouterProtocolIds::default(), mapped))
        }
    }
}
