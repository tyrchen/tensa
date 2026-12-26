//! Host-managed multi-checkpoint chat routing catalog (`clade:RFC-157`, `clade:DES-522`).

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use crate::{
    TensaServerState,
    host::{ChatBackend, ChatBackendRegistration, HostError},
};

/// Axum extractor carrying the frozen multi-checkpoint [`ChatCatalog`] when constructed via
/// [`crate::host::TensaHost`].
pub type Catalog = Option<axum::Extension<Arc<ChatCatalog>>>;

/// Frozen multi-checkpoint routing and alias lookup table shared across unified chat and media
/// handlers.
#[derive(Debug, Default)]
pub struct ChatCatalog {
    /// Registered chat backends keyed by canonical checkpoint ID.
    pub entries: BTreeMap<String, Arc<dyn ChatBackend>>,
    /// Explicit and family-contributed aliases mapping `alias -> canonical_id`.
    pub aliases: BTreeMap<String, String>,
    /// Default canonical checkpoint ID when a request omits `"model"`.
    pub default: Option<String>,
    runtime_ids: BTreeSet<String>,
    primaries: BTreeSet<String>,
}

impl ChatCatalog {
    /// Registers a [`ChatBackend`] together with any explicit caller aliases.
    pub fn record_backend(&mut self, reg: ChatBackendRegistration, aliases: &[String]) {
        for alias in aliases {
            self.aliases.insert(alias.clone(), reg.canonical_id.clone());
        }
        if reg.is_primary {
            self.primaries.insert(reg.canonical_id.clone());
        }
        self.entries.insert(reg.canonical_id, reg.backend);
    }

    /// Registers caller aliases for a non-chat checkpoint so discovery and media endpoints agree.
    pub fn record_aliases(&mut self, id: &str, aliases: &[String]) {
        for alias in aliases {
            self.aliases.insert(alias.clone(), id.to_owned());
        }
    }

    /// Finalizes the catalog against runtime slot IDs and expands family-defined aliases.
    ///
    /// # Errors
    /// Returns [`HostError::AliasConflict`] or [`HostError::DuplicateModelId`] on collisions.
    pub fn finish(&mut self, state: &TensaServerState) -> Result<(), HostError> {
        self.runtime_ids = state
            .models
            .list_models()
            .into_iter()
            .map(|m| m.descriptor.id)
            .collect();
        for id in &self.runtime_ids {
            if self.aliases.contains_key(id) {
                return Err(HostError::AliasConflict(id.clone()));
            }
        }
        let mut extra = Vec::new();
        for (id, backend) in &self.entries {
            let is_primary = self.primaries.contains(id);
            for (alias, strict) in backend.extra_aliases(id, is_primary) {
                extra.push((id.clone(), alias, strict));
            }
        }
        for (id, alias, strict) in extra {
            if alias == id || self.aliases.get(&alias) == Some(&id) {
                continue;
            }
            if strict {
                if self.entries.contains_key(&alias)
                    || self.runtime_ids.contains(&alias)
                    || self.aliases.insert(alias.clone(), id).is_some()
                {
                    return Err(HostError::AliasConflict(alias));
                }
            } else if !self.entries.contains_key(&alias) && !self.runtime_ids.contains(&alias) {
                self.aliases.entry(alias).or_insert(id);
            }
        }
        Ok(())
    }

    /// Resolves `name` to its canonical checkpoint ID if it is a registered alias.
    #[must_use]
    pub fn canonical<'a>(&'a self, name: &'a str) -> &'a str {
        self.aliases.get(name).map_or(name, String::as_str)
    }

    /// Resolves a requested model identifier to `(canonical_id, backend)`.
    ///
    /// Exact canonical IDs and explicit aliases always take precedence over family pattern
    /// matchers.
    #[must_use]
    pub fn lookup<'a>(&'a self, name: &str) -> Option<(&'a str, &'a Arc<dyn ChatBackend>)> {
        let exact = |key: &str| {
            self.entries
                .get_key_value(self.canonical(key))
                .map(|(id, backend)| (id.as_str(), backend))
        };
        if self.entries.contains_key(name)
            || self.aliases.contains_key(name)
            || self.runtime_ids.contains(name)
        {
            return exact(name);
        }
        for (id, backend) in &self.entries {
            if backend.matches_pattern(id, name) {
                return Some((id.as_str(), backend));
            }
        }
        // Fallback: primary checkpoint pattern/alias matching (e.g. Qwen virtual aliases).
        for id in &self.primaries {
            if let Some(backend) = self.entries.get(id)
                && backend.matches_legacy_model(name)
            {
                return Some((id.as_str(), backend));
            }
        }
        None
    }
}

/// Resolves an optional caller-supplied model name through the host catalog to its canonical ID.
#[must_use]
pub fn requested_id<'a>(catalog: &'a Catalog, requested: Option<&'a str>) -> Option<&'a str> {
    requested.map(|id| catalog.as_ref().map_or(id, |c| c.canonical(id.trim())))
}
