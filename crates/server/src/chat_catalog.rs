//! Host-only checkpoint bindings. The low-level router and daemon retain their
//! original family selection and validation order without this extension.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use crate::{
    TensaServerState,
    host::{ChatBackend, ChatBackendRegistration, HostError, RouteGroup},
};

pub(crate) type Catalog = Option<axum::Extension<Arc<ChatCatalog>>>;

#[derive(Debug, Clone)]
pub(crate) enum ChatEntry {
    #[cfg(feature = "qwen4")]
    Qwen4(Arc<crate::qwen4::AppState>),
    #[cfg(feature = "gemma4")]
    Gemma4(Arc<crate::gemma4::Gemma4AppState>),
    #[cfg(feature = "train")]
    CausalLm(Arc<crate::causal_lm::CausalLmService>),
    Custom(Arc<dyn ChatBackend>),
}

impl ChatEntry {
    pub fn eligible(&self, allow_causal: bool) -> bool {
        #[cfg(feature = "train")]
        if matches!(self, Self::CausalLm(_)) {
            return allow_causal;
        }
        #[allow(irrefutable_let_patterns)]
        if let Self::Custom(backend) = self {
            let endpoints = backend.supported_endpoints();
            return if allow_causal {
                endpoints.chat_completions
            } else {
                endpoints.supports_extended()
            };
        }
        let _ = allow_causal;
        true
    }
}

#[derive(Debug, Default)]
pub(crate) struct ChatCatalog {
    pub entries: BTreeMap<String, ChatEntry>,
    // Includes non-chat aliases so discovery and capability handlers agree.
    pub aliases: BTreeMap<String, String>,
    pub default: Option<String>,
    runtime_ids: BTreeSet<String>,
    custom_primaries: BTreeSet<String>,
    #[cfg(feature = "qwen4")]
    primary_qwen: Option<String>,
    #[cfg(feature = "train")]
    primary_lm: Option<String>,
}

impl ChatCatalog {
    pub fn record_custom(&mut self, reg: ChatBackendRegistration, aliases: &[String]) {
        for alias in aliases {
            self.aliases.insert(alias.clone(), reg.canonical_id.clone());
        }
        if reg.is_primary {
            self.custom_primaries.insert(reg.canonical_id.clone());
        }
        self.entries
            .insert(reg.canonical_id, ChatEntry::Custom(reg.backend));
    }

    pub fn record_aliases(&mut self, id: &str, aliases: &[String]) {
        for alias in aliases {
            self.aliases.insert(alias.clone(), id.to_owned());
        }
    }
    pub fn record(
        &mut self,
        id: &str,
        group: Option<RouteGroup>,
        aliases: &[String],
        state: &mut TensaServerState,
        primary_qwen: Option<&str>,
        primary_lm: Option<&str>,
    ) -> Result<(), HostError> {
        for alias in aliases {
            self.aliases.insert(alias.clone(), id.to_owned());
        }
        let _ = (group, &state, primary_qwen, primary_lm);
        #[cfg(feature = "qwen4")]
        if group == Some(RouteGroup::Qwen4)
            && let Some(mut qwen) = state.chat.take()
        {
            use secrecy::ExposeSecret;
            if let Some(ChatEntry::Qwen4(primary)) = self
                .primary_qwen
                .as_ref()
                .and_then(|key| self.entries.get(key))
            {
                let a = primary.config.load();
                let b = qwen.config.load();
                if a.api_key.is_some() != b.api_key.is_some()
                    || !a.verify_api_key(b.api_key.as_ref().map(|key| key.expose_secret()))
                    || a.rate_limit_rpm != b.rate_limit_rpm
                    || a.rate_limit_burst != b.rate_limit_burst
                {
                    return Err(HostError::InvalidConfiguration(
                        "all Qwen checkpoints must share API key and rate limit settings".into(),
                    ));
                }
                qwen.rate_limiter = primary.rate_limiter.clone();
            }
            if self.primary_qwen.is_none() || primary_qwen == Some(id) {
                self.primary_qwen = Some(id.into());
            }
            // The next registration reuses this conversation store.
            state.chat = Some(qwen.clone());
            self.entries
                .insert(id.into(), ChatEntry::Qwen4(Arc::new(qwen)));
        }
        #[cfg(feature = "gemma4")]
        if group == Some(RouteGroup::Gemma4)
            && let Some(gemma) = &state.gemma_chat
        {
            self.entries
                .insert(id.into(), ChatEntry::Gemma4(Arc::new(gemma.clone())));
        }
        #[cfg(feature = "train")]
        if group == Some(RouteGroup::CausalLm)
            && let Some(lm) = state.causal_lm.take()
        {
            if primary_lm == Some(id) || self.primary_lm.is_none() {
                self.primary_lm = Some(id.into());
            }
            self.entries
                .insert(id.into(), ChatEntry::CausalLm(Arc::new(lm)));
        }
        // Register extra family aliases contributed by custom ChatBackends.
        let mut custom_extra = Vec::new();
        for (id, entry) in &self.entries {
            #[allow(irrefutable_let_patterns)]
            if let ChatEntry::Custom(backend) = entry {
                let is_primary = self.custom_primaries.contains(id);
                for (alias, strict) in backend.extra_aliases(id, is_primary) {
                    custom_extra.push((id.clone(), alias, strict));
                }
            }
        }
        for (id, alias, strict) in custom_extra {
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

    pub fn finish(&mut self, state: &mut TensaServerState) -> Result<(), HostError> {
        #[cfg(feature = "train")]
        if let Some(ChatEntry::CausalLm(primary)) =
            self.primary_lm.as_ref().and_then(|id| self.entries.get(id))
        {
            state.causal_lm = Some(primary.as_ref().clone());
        }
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
            #[cfg(feature = "train")]
            if matches!(self.entries.get(id), Some(ChatEntry::CausalLm(_))) {
                return Err(HostError::DuplicateModelId(id.clone()));
            }
        }
        #[cfg(feature = "qwen4")]
        {
            let defaults = qwen4_rs_core::ServerConfig::default().aliases;
            // Literal bindings (including custom YAML aliases) take precedence
            // over the primary checkpoint's automatic compatibility names.
            for (id, entry) in &self.entries {
                let qwen = match entry {
                    ChatEntry::Qwen4(qwen) => qwen,
                    #[cfg(any(feature = "gemma4", feature = "train"))]
                    _ => continue,
                };
                let cfg = qwen.config.load();
                let mut names: Vec<_> = cfg.aliases.keys().collect();
                names.sort_unstable();
                for name in names {
                    if name == id
                        || self.aliases.get(name) == Some(id)
                        || defaults.get(name) == cfg.aliases.get(name)
                    {
                        continue;
                    }
                    if self.entries.contains_key(name)
                        || self.runtime_ids.contains(name)
                        || self.aliases.insert(name.clone(), id.clone()).is_some()
                    {
                        return Err(HostError::AliasConflict(name.clone()));
                    }
                }
            }
            if let Some(id) = &self.primary_qwen
                && let Some(ChatEntry::Qwen4(primary)) = self.entries.get(id)
            {
                state.chat = Some(primary.as_ref().clone());
                for name in primary.config.load().aliases.keys() {
                    if !self.entries.contains_key(name) && !self.runtime_ids.contains(name) {
                        self.aliases
                            .entry(name.clone())
                            .or_insert_with(|| id.clone());
                    }
                }
            }
        }
        // Register extra family aliases contributed by custom ChatBackends.
        let mut custom_extra = Vec::new();
        for (id, entry) in &self.entries {
            #[allow(irrefutable_let_patterns)]
            if let ChatEntry::Custom(backend) = entry {
                let is_primary = self.custom_primaries.contains(id);
                for (alias, strict) in backend.extra_aliases(id, is_primary) {
                    custom_extra.push((id.clone(), alias, strict));
                }
            }
        }
        for (id, alias, strict) in custom_extra {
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

    pub fn canonical<'a>(&'a self, name: &'a str) -> &'a str {
        self.aliases.get(name).map_or(name, String::as_str)
    }

    #[cfg(feature = "train")]
    pub fn causal_lm_services(&self) -> Vec<crate::causal_lm::CausalLmService> {
        self.entries
            .values()
            .filter_map(|entry| match entry {
                ChatEntry::CausalLm(lm) => Some(lm.as_ref().clone()),
                #[cfg(any(feature = "qwen4", feature = "gemma4"))]
                _ => None,
            })
            .collect()
    }

    // Exact names win even if another checkpoint recognizes a broader pattern.
    pub fn lookup<'a>(&'a self, name: &str) -> Option<(&'a str, &'a ChatEntry)> {
        let exact = |key: &str| {
            self.entries
                .get_key_value(self.canonical(key))
                .map(|(id, entry)| (id.as_str(), entry))
        };
        if self.entries.contains_key(name)
            || self.aliases.contains_key(name)
            || self.runtime_ids.contains(name)
        {
            return exact(name);
        }
        #[cfg(feature = "train")]
        if let Some((base, _)) = name.rsplit_once(':')
            && let Some(found @ (_, ChatEntry::CausalLm(_))) = exact(base)
        {
            return Some(found);
        }
        #[cfg(feature = "qwen4")]
        {
            if name.ends_with(']')
                && let Some((base, _)) = name.split_once('[')
                && let Some(found @ (_, ChatEntry::Qwen4(_))) = exact(base)
            {
                return Some(found);
            }
            if let Some(primary) = self.primary_qwen.as_deref()
                && let Some(found @ (_, ChatEntry::Qwen4(qwen))) = exact(primary)
                && qwen.config.load().resolve_alias(name).is_some()
            {
                return Some(found);
            }
        }
        for (id, entry) in &self.entries {
            #[allow(irrefutable_let_patterns)]
            if let ChatEntry::Custom(backend) = entry
                && backend.matches_pattern(id, name)
            {
                return Some((id.as_str(), entry));
            }
        }
        None
    }
}

#[cfg(any(
    feature = "asr",
    feature = "tts",
    feature = "video",
    feature = "music",
    feature = "image",
    feature = "svg",
    feature = "embed",
    feature = "decide"
))]
pub(crate) fn requested_id<'a>(
    catalog: &'a Catalog,
    requested: Option<&'a str>,
) -> Option<&'a str> {
    requested.map(|id| catalog.as_ref().map_or(id, |c| c.canonical(id.trim())))
}
