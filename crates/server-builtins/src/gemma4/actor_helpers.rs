//! Shared helpers for [`super::actor::Gemma4BatchActor`]: per-slot PRNG, incremental UTF-8
//! detokenizer, and prefix-cache fingerprint / boundary selection.
#![forbid(unsafe_code)]

use std::time::{SystemTime, UNIX_EPOCH};

use tensa_gemma4::{Error as Gemma4Error, Gemma4ChatModel, Gemma4ModelConfig};

use crate::prefix_cache::{DEFAULT_MIN_PREFIX_TOKENS, PrefixHash};

/// Lightweight SplitMix64 PRNG for per-slot stochastic sampling `draw in [0, 1)`.
pub(super) struct SlotRng(u64);

impl SlotRng {
    pub(super) fn new(seed: Option<u64>, slot_id: u64) -> Self {
        let base = seed.unwrap_or_else(|| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0x9E37_79B9_7F4A_7C15, |d| d.as_nanos() as u64);
            nanos ^ slot_id.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        });
        Self(base.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    pub(super) fn seed_u64(&self) -> u64 {
        self.0
    }

    pub(super) fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0_f32 / ((1u32 << 24) as f32))
    }
}

/// Owned O(1)-amortized incremental UTF-8 token decoder avoiding `U+FFFD` split corruption.
pub(super) struct OwnedIncrementalDecoder {
    anchor: Option<u32>,
    anchor_text: String,
    pending: Vec<u32>,
}

impl OwnedIncrementalDecoder {
    pub(super) fn new() -> Self {
        Self {
            anchor: None,
            anchor_text: String::new(),
            pending: Vec::new(),
        }
    }

    pub(super) fn push(
        &mut self,
        model: &Gemma4ChatModel<tensa::DefaultBackend>,
        tok: u32,
    ) -> Result<String, Gemma4Error> {
        self.pending.push(tok);
        let mut win = Vec::with_capacity(self.pending.len() + 1);
        if let Some(a) = self.anchor {
            win.push(a);
        }
        win.extend_from_slice(&self.pending);
        let full = model
            .tokenizer()
            .decode(&win, false)
            .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?;
        if full.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }
        let delta = if let Some(d) = full.strip_prefix(self.anchor_text.as_str()) {
            d.to_owned()
        } else {
            model
                .tokenizer()
                .decode(&self.pending, false)
                .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?
        };
        let last = self.pending.last().copied();
        self.pending.clear();
        if let Some(t) = last {
            let single = model
                .tokenizer()
                .decode(&[t], false)
                .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?;
            if !single.contains('\u{FFFD}') {
                self.anchor = Some(t);
                self.anchor_text = single;
            } else {
                self.anchor = None;
                self.anchor_text.clear();
            }
        }
        Ok(delta)
    }

    pub(super) fn flush(
        &mut self,
        model: &Gemma4ChatModel<tensa::DefaultBackend>,
    ) -> Result<String, Gemma4Error> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }
        let mut win = Vec::with_capacity(self.pending.len() + 1);
        if let Some(a) = self.anchor {
            win.push(a);
        }
        win.extend_from_slice(&self.pending);
        let full = model
            .tokenizer()
            .decode(&win, false)
            .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?;
        let delta = if let Some(d) = full.strip_prefix(self.anchor_text.as_str()) {
            d.to_owned()
        } else {
            model
                .tokenizer()
                .decode(&self.pending, false)
                .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?
        };
        self.pending.clear();
        Ok(delta)
    }
}

/// Builds a deterministic root [`PrefixHash`] isolating cached Gemma 4 KV snapshots by text
/// geometry so different checkpoints never share prefix keys.
pub(super) fn gemma4_prefix_root_seed(cfg: &Gemma4ModelConfig) -> PrefixHash {
    let tc = &cfg.text;
    let fp = format!(
        "gemma4:v={}:h={}:l={}:kv={}:hd={}:ghd={}:sw={}",
        tc.vocab_size,
        tc.hidden_size,
        tc.num_hidden_layers,
        tc.num_key_value_heads,
        tc.head_dim,
        tc.global_head_dim,
        tc.effective_sliding_window(),
    );
    PrefixHash::root_seed(fp.as_bytes(), "gemma4")
}

/// Picks the best reusable prefix length to snapshot after prefill:
/// - Prefers the latest Gemma turn boundary (`<turn|>` / `<end_of_turn>`) when at least
///   [`DEFAULT_MIN_PREFIX_TOKENS`] tokens long and strictly shorter than `prompt_ids.len()`.
/// - Falls back to `prompt_ids.len() - 1` when no turn boundary qualifies and the prompt is at
///   least `DEFAULT_MIN_PREFIX_TOKENS + 1` tokens long.
pub(super) fn pick_gemma4_snapshot_prefix_len(
    prompt_ids: &[u32],
    turn_end_id: Option<u32>,
) -> Option<usize> {
    if prompt_ids.len() <= DEFAULT_MIN_PREFIX_TOKENS {
        return None;
    }
    if let Some(end_id) = turn_end_id
        && let Some(pos) = prompt_ids[..prompt_ids.len() - 1]
            .iter()
            .rposition(|&t| t == end_id)
    {
        let boundary_len = pos + 1;
        if boundary_len >= DEFAULT_MIN_PREFIX_TOKENS && boundary_len < prompt_ids.len() {
            return Some(boundary_len);
        }
    }
    Some(prompt_ids.len() - 1)
}
