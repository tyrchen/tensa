//! Bounded LRU hybrid-state handle pool backing `/v1/state/*` and OpenAI Responses
//! `previous_response_id` zero-copy continuation.
#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, VecDeque},
    time::Instant,
};

use tensa_qwen4::core::StateId;

use super::{EngineCache, EngineModel, StateSummary};

pub(super) struct StateEntry {
    pub(super) cache: EngineCache,
    pub(super) tokens: usize,
    pub(super) token_ids: Vec<u32>,
    created_at: Instant,
}

pub(super) struct StatePool {
    max_entries: usize,
    max_tokens: usize,
    entries: HashMap<StateId, StateEntry>,
    lru: VecDeque<StateId>,
    total_tokens: usize,
}

impl StatePool {
    pub(super) fn new(max_entries: usize, max_tokens: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_tokens: max_tokens.max(131_072),
            entries: HashMap::new(),
            lru: VecDeque::new(),
            total_tokens: 0,
        }
    }

    pub(super) fn insert(&mut self, id: StateId, cache: EngineCache, tokens: usize) {
        self.insert_with_tokens(id, cache, tokens, Vec::new());
    }

    pub(super) fn insert_with_tokens(
        &mut self,
        id: StateId,
        cache: EngineCache,
        tokens: usize,
        token_ids: Vec<u32>,
    ) {
        self.lru.retain(|k| k != &id);
        if let Some(prev) = self.entries.remove(&id) {
            self.total_tokens = self.total_tokens.saturating_sub(prev.tokens);
        }
        while self.entries.len() >= self.max_entries
            || (self.total_tokens.saturating_add(tokens) > self.max_tokens
                && !self.entries.is_empty())
        {
            if let Some(oldest) = self.lru.pop_front() {
                if let Some(removed) = self.entries.remove(&oldest) {
                    self.total_tokens = self.total_tokens.saturating_sub(removed.tokens);
                }
            } else {
                break;
            }
        }
        self.total_tokens = self.total_tokens.saturating_add(tokens);
        self.entries.insert(
            id.clone(),
            StateEntry {
                cache,
                tokens,
                token_ids,
                created_at: Instant::now(),
            },
        );
        self.lru.push_back(id);
    }

    pub(super) fn get_mut(&mut self, id: &StateId) -> Option<&mut StateEntry> {
        self.entries.get_mut(id)
    }

    pub(super) fn fork_one(
        &mut self,
        model: &EngineModel,
        id: &StateId,
    ) -> std::result::Result<Option<(EngineCache, usize)>, String> {
        let Some(entry) = self.entries.get(id) else {
            return Ok(None);
        };
        let forked = model.clone_cache(&entry.cache).map_err(|e| e.to_string())?;
        let tokens = entry.tokens;
        self.lru.retain(|k| k != id);
        self.lru.push_back(id.clone());
        Ok(Some((forked, tokens)))
    }

    pub(super) fn remove(&mut self, id: &StateId) -> bool {
        self.lru.retain(|k| k != id);
        if let Some(removed) = self.entries.remove(id) {
            self.total_tokens = self.total_tokens.saturating_sub(removed.tokens);
            true
        } else {
            false
        }
    }

    pub(super) fn list(&self) -> Vec<StateSummary> {
        self.entries
            .iter()
            .map(|(id, e)| StateSummary {
                state_id: id.clone(),
                tokens: e.tokens,
                age_secs: e.created_at.elapsed().as_secs(),
            })
            .collect()
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
}
