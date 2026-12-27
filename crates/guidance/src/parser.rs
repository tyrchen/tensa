//! Tokenizer-bound llguidance templates. The cache never contains session state.

use std::{
    collections::VecDeque,
    fmt,
    sync::{Arc, Mutex},
};

use jsonschema::{PatternOptions, Retrieve, Uri, Validator};
use llguidance::{
    Matcher, ParserFactory,
    api::{GrammarWithLexer, TopLevelGrammar},
    toktrie::TokEnv,
};
use serde_json::{Value, json};
#[cfg(feature = "hf")]
use toktrie_hf_tokenizers::ByteTokenizer;

use crate::{
    CompiledGrammar, GuidanceError as Error, GuidanceFactory, MAX_GRAMMAR_TEXT_BYTES,
    MAX_SCHEMA_BYTES, Mask, ResponseFormat, TokenConstraint,
};

/// Supplies a byte-exact tokenizer and the complete termination policy.
pub trait TokenizerBridge {
    /// Returns the token environment used to build parser masks.
    /// # Errors
    /// Rejects incompatible tokenizers.
    fn token_env(&self) -> Result<TokEnv, Error>;
    /// Canonical EOS followed by any aliases.
    fn eos_ids(&self) -> &[u32];
    /// Stable digest of tokenizer configuration and vocabulary.
    fn fingerprint(&self) -> [u8; 32];
}

/// Hugging Face tokenizer bound to original token IDs.
#[cfg(feature = "hf")]
pub struct HfTokenizer {
    env: TokEnv,
    fingerprint: [u8; 32],
}

#[cfg(feature = "hf")]
impl fmt::Debug for HfTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HfTokenizer")
            .field("vocab", &self.env.tok_trie().vocab_size())
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "hf")]
impl HfTokenizer {
    /// Loads tokenizer JSON with explicit EOS aliases, or inferred EOS for an empty slice.
    /// # Errors
    /// Rejects invalid tokenizer data, EOS IDs and mismatched head widths.
    pub fn new(bytes: &[u8], eos: &[u32], vocab: Option<usize>) -> Result<Self, Error> {
        let env = std::panic::catch_unwind(|| {
            let mut bt = ByteTokenizer::from_json_bytes(bytes)
                .map_err(|e| Error::Tokenizer(e.to_string()))?;
            // Forced JSON bytes must never turn literal delimiter text into
            // added control IDs. TokTrie still handles explicit special markers.
            bt.hf_tokenizer.set_encode_special_tokens(true);
            let size = bt.tokrx_info().vocab_size;
            if vocab.is_some_and(|n| n != size as usize) || eos.iter().any(|id| *id >= size) {
                return Err(Error::Tokenizer(format!(
                    "head {vocab:?} or EOS outside vocabulary {size}"
                )));
            }
            if !eos.is_empty() {
                bt.set_eos_tokens(eos);
            }
            bt.into_tok_env(None)
                .map_err(|e| Error::Tokenizer(e.to_string()))
        })
        .map_err(|_| Error::Tokenizer("invalid token mapping".into()))??;
        if let Some(width) = vocab
            && (0..u32::try_from(width).map_err(|_| Error::Tokenizer("head exceeds u32".into()))?)
                .any(|id| env.tok_trie().token(id).is_empty())
        {
            return Err(Error::Tokenizer("tokenizer has unmapped head rows".into()));
        }
        Ok(Self {
            env,
            fingerprint: *blake3::hash(bytes).as_bytes(),
        })
    }
}

#[cfg(feature = "hf")]
impl TokenizerBridge for HfTokenizer {
    fn token_env(&self) -> Result<TokEnv, Error> {
        Ok(self.env.clone())
    }
    fn eos_ids(&self) -> &[u32] {
        self.env.tok_trie().eos_tokens()
    }
    fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }
}

struct Offline;
impl Retrieve for Offline {
    fn retrieve(&self, _: &Uri<String>) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        Err("external schema retrieval disabled".into())
    }
}

const CACHE_ENTRIES: usize = 16;
const MAX_REGEX_SIZE_BYTES: usize = 1 << 20;
const MAX_REGEX_DFA_SIZE_BYTES: usize = 1 << 20;
type Cache = VecDeque<(String, Arc<Template>)>;

/// A cache namespace is one immutable (tokenizer fingerprint, EOS policy) pair.
/// Clones share the same bounded FIFO; compilation runs outside the cache lock.
#[derive(Clone)]
pub struct LlgFactory {
    parser: Arc<ParserFactory>,
    fingerprint: [u8; 32],
    eos: Arc<[u32]>,
    vocab: usize,
    cache: Arc<Mutex<Cache>>,
}

impl fmt::Debug for LlgFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlgFactory")
            .field("fingerprint", &self.fingerprint)
            .field("eos", &self.eos)
            .finish_non_exhaustive()
    }
}

impl LlgFactory {
    /// Binds this cache to one tokenizer and EOS policy.
    /// # Errors
    /// Rejects inconsistent termination policies or parser initialization failures.
    pub fn new(bridge: &dyn TokenizerBridge) -> Result<Self, Error> {
        let env = bridge.token_env()?;
        let trie = env.tok_trie();
        let eos = bridge.eos_ids();
        if eos.is_empty()
            || trie.eos_tokens() != eos
            || eos.iter().any(|id| *id as usize >= trie.vocab_size())
        {
            return Err(Error::Tokenizer("invalid EOS policy".into()));
        }
        let mut parser =
            ParserFactory::new_simple(&env).map_err(|e| Error::Tokenizer(e.to_string()))?;
        // Keep grammar and lexer work bounded even for adversarial schemas.
        parser.limits_mut().max_lexer_states = 16_384;
        parser.limits_mut().max_grammar_size = 65_536;
        parser.limits_mut().verbose_errors = false;
        Ok(Self {
            parser: Arc::new(parser),
            fingerprint: bridge.fingerprint(),
            eos: eos.into(),
            vocab: trie.vocab_size(),
            cache: Arc::default(),
        })
    }

    fn matcher(&self, grammar: TopLevelGrammar) -> Result<GuidanceMatcher, Error> {
        let parser = self
            .parser
            .create_parser(grammar)
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        GuidanceMatcher::new(Matcher::new(Ok(parser)), self.vocab, self.eos.clone())
    }

    /// Starts a concrete matcher with speculative rollback support.
    /// # Errors
    /// Rejects invalid grammars and unconstrained text.
    pub fn start_matcher(&self, format: &ResponseFormat) -> Result<GuidanceMatcher, Error> {
        self.template(format)?
            .matcher
            .clone()
            .ok_or_else(|| Error::Unsupported("text needs no matcher".into()))
    }

    /// Compiles a regular expression.
    /// # Errors
    /// Rejects oversized or invalid patterns.
    pub fn regex(&self, pattern: &str) -> Result<GuidanceMatcher, Error> {
        if pattern.len() > MAX_GRAMMAR_TEXT_BYTES {
            return Err(Error::Limit("regex pattern exceeds 64 KiB".into()));
        }
        self.matcher(TopLevelGrammar {
            grammars: vec![GrammarWithLexer::from_regex(pattern)],
            max_tokens: None,
        })
    }

    /// Compiles a Lark grammar.
    /// # Errors
    /// Rejects oversized or invalid grammars.
    pub fn lark(&self, grammar: &str) -> Result<GuidanceMatcher, Error> {
        if grammar.len() > MAX_GRAMMAR_TEXT_BYTES {
            return Err(Error::Limit("lark grammar exceeds 64 KiB".into()));
        }
        self.matcher(TopLevelGrammar::from_lark(grammar.to_owned()))
    }

    fn template(&self, format: &ResponseFormat) -> Result<Arc<Template>, Error> {
        format.validate_bounds()?;
        let mut schema = match format {
            ResponseFormat::Text => {
                return Ok(Arc::new(Template {
                    matcher: None,
                    validator: None,
                }));
            }
            ResponseFormat::JsonObject => json!({"type":"object"}),
            ResponseFormat::JsonSchema { schema, .. } => schema.clone(),
        };
        canonicalize(&mut schema, false);
        let key = schema.to_string();
        if key.len() > MAX_SCHEMA_BYTES {
            return Err(Error::Limit("schema exceeds 64 KiB".into()));
        }
        {
            let cache = self
                .cache
                .lock()
                .map_err(|_| Error::Execution("grammar cache poisoned".into()))?;
            if let Some((_, hit)) = cache.iter().find(|(k, _)| *k == key) {
                return Ok(hit.clone());
            }
        }
        // Compile outside the cache lock so cold compilation never stalls hot lookups.
        // Use the linear-time `regex` engine to prevent ReDoS on untrusted schema patterns.
        let validator = jsonschema::options()
            .with_retriever(Offline)
            .with_pattern_options(
                PatternOptions::regex()
                    .size_limit(MAX_REGEX_SIZE_BYTES)
                    .dfa_size_limit(MAX_REGEX_DFA_SIZE_BYTES),
            )
            .build(&schema)
            .map_err(|e| Error::InvalidSchema(e.to_string()))?;
        let matcher = self.matcher(TopLevelGrammar::from_json_schema(schema))?;
        let template = Arc::new(Template {
            matcher: Some(matcher),
            validator: Some(validator),
        });
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| Error::Execution("grammar cache poisoned".into()))?;
        if let Some((_, hit)) = cache.iter().find(|(k, _)| *k == key) {
            return Ok(hit.clone());
        }
        if cache.len() >= CACHE_ENTRIES {
            cache.pop_front();
        }
        cache.push_back((key, template.clone()));
        Ok(template)
    }
}

// llguidance emits object properties in declaration order. Treat that order as
// a compiler option while canonicalizing unordered schema keywords.
fn canonicalize(value: &mut Value, ordered: bool) {
    match value {
        Value::Object(map) => {
            if !ordered {
                map.sort_keys();
            }
            for (key, child) in map {
                canonicalize(child, key == "properties");
            }
        }
        Value::Array(items) => {
            for item in items {
                canonicalize(item, false);
            }
        }
        _ => {}
    }
}

impl GuidanceFactory for LlgFactory {
    fn compile(&self, format: &ResponseFormat) -> Result<Arc<dyn CompiledGrammar>, Error> {
        Ok(self.template(format)?)
    }
}

struct Template {
    matcher: Option<GuidanceMatcher>,
    validator: Option<Validator>,
}

impl CompiledGrammar for Template {
    fn start(&self) -> Result<Box<dyn TokenConstraint>, Error> {
        match &self.matcher {
            Some(m) => Ok(Box::new(m.clone())),
            None => Ok(Box::new(Free)),
        }
    }
    fn validate(&self, content: &str) -> Result<(), Error> {
        if let Some(v) = &self.validator {
            let value =
                serde_json::from_str(content).map_err(|e| Error::Validation(e.to_string()))?;
            v.validate(&value)
                .map_err(|e| Error::Validation(e.to_string()))?;
        }
        Ok(())
    }
}

struct Free;
impl TokenConstraint for Free {
    fn next_mask(&mut self) -> Result<Mask<'_>, Error> {
        Ok(Mask::Free)
    }
    fn commit(&mut self, _: u32) -> Result<(), Error> {
        Ok(())
    }
    fn accepting(&self) -> Result<bool, Error> {
        Ok(true)
    }
}

/// One sequence's parser, with optional speculative decoding hooks.
///
/// Cloning deep-copies the underlying `llguidance` lexer caches so independent sequences
/// derived from a cached template never share mutable DFA state, error flags, or locks.
pub struct GuidanceMatcher {
    inner: Matcher,
    words: Vec<u32>,
    vocab: usize,
    eos: Arc<[u32]>,
    accepting: bool,
}

impl Clone for GuidanceMatcher {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.deep_clone(),
            words: self.words.clone(),
            vocab: self.vocab,
            eos: Arc::clone(&self.eos),
            accepting: self.accepting,
        }
    }
}

impl fmt::Debug for GuidanceMatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuidanceMatcher")
            .field("vocab", &self.vocab)
            .field("accepting", &self.accepting)
            .finish_non_exhaustive()
    }
}

impl GuidanceMatcher {
    fn new(mut inner: Matcher, vocab: usize, eos: Arc<[u32]>) -> Result<Self, Error> {
        let accepting = inner
            .is_accepting()
            .map_err(|e| Error::Execution(e.to_string()))?;
        Ok(Self {
            inner,
            words: Vec::new(),
            vocab,
            eos,
            accepting,
        })
    }
    /// Whether the parser has stopped.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.inner.is_stopped()
    }
    /// Returns forced tokens without consuming them.
    pub fn compute_ff_tokens(&mut self) -> Vec<u32> {
        self.inner.compute_ff_tokens()
    }
    /// Undoes speculative commits.
    /// # Errors
    /// Fails when the parser cannot rewind that far.
    pub fn rollback(&mut self, n: usize) -> Result<(), Error> {
        if n != 0 {
            self.inner
                .rollback(n)
                .map_err(|e| Error::Execution(e.to_string()))?;
            self.refresh()?;
        }
        Ok(())
    }
    fn refresh(&mut self) -> Result<(), Error> {
        self.words.clear();
        self.accepting = self
            .inner
            .is_accepting()
            .map_err(|e| Error::Execution(e.to_string()))?;
        Ok(())
    }
}

impl TokenConstraint for GuidanceMatcher {
    fn next_mask(&mut self) -> Result<Mask<'_>, Error> {
        if self.is_stopped() {
            return if self.accepting()? {
                Ok(Mask::Stop)
            } else {
                Err(Error::Incomplete)
            };
        }
        if self.words.is_empty() {
            let mask = self
                .inner
                .compute_mask()
                .map_err(|e| Error::Execution(e.to_string()))?;
            self.accepting = self
                .inner
                .is_accepting()
                .map_err(|e| Error::Execution(e.to_string()))?;
            if self.is_stopped() {
                return if self.accepting()? {
                    Ok(Mask::Stop)
                } else {
                    Err(Error::Incomplete)
                };
            }
            self.words.extend_from_slice(mask.as_slice());
            self.words.resize(self.vocab.div_ceil(32), 0);
            let rem = self.vocab % 32;
            if rem != 0
                && let Some(last) = self.words.last_mut()
            {
                *last &= (1u32 << rem) - 1;
            }
            for &id in self.eos.iter() {
                if let Some(word) = self.words.get_mut(id as usize / 32) {
                    let bit = 1 << (id % 32);
                    if self.accepting {
                        *word |= bit;
                    } else {
                        *word &= !bit;
                    }
                }
            }
        }
        if self.words.iter().all(|w| *w == 0) {
            return Err(Error::EmptyMask);
        }
        Ok(Mask::Allow(&self.words))
    }
    fn commit(&mut self, id: u32) -> Result<(), Error> {
        if id as usize >= self.vocab
            || self.is_stopped()
            || (!self.words.is_empty() && !Mask::Allow(&self.words).allows(id))
            || (self.eos.contains(&id) && !self.accepting)
        {
            return Err(Error::IllegalCommit(id));
        }
        self.inner
            .consume_token(id)
            .map_err(|_| Error::IllegalCommit(id))?;
        self.refresh()
    }
    fn accepting(&self) -> Result<bool, Error> {
        if let Some(e) = self.inner.get_error() {
            return Err(Error::Execution(e));
        }
        let reason = self.inner.stop_reason();
        if !reason.is_ok() {
            return Err(Error::Execution(reason.to_string()));
        }
        Ok(self.accepting)
    }
}

#[cfg(all(test, feature = "hf"))]
mod tests {
    use super::*;
    use crate::{GrammarDriver, MaskAction, OwnedGrammarDriver};

    fn factory() -> Result<LlgFactory, Error> {
        let mut vocab = serde_json::Map::new();
        let mut extra = 256;
        for b in 0u8..=255 {
            let code = match b {
                b'!'..=b'~' | 161..=172 | 174..=255 => u32::from(b),
                _ => {
                    extra += 1;
                    extra - 1
                }
            };
            let ch = char::from_u32(code).ok_or_else(|| Error::Tokenizer("bad fixture".into()))?;
            vocab.insert(ch.to_string(), json!(b));
        }
        vocab.insert("<eos>".into(), json!(256));
        vocab.insert("<turn>".into(), json!(257));
        let bytes = json!({
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},
            "model":{"type":"BPE","vocab":vocab,"merges":[]}
        })
        .to_string();
        assert!(HfTokenizer::new(bytes.as_bytes(), &[258], None).is_err());
        LlgFactory::new(&HfTokenizer::new(bytes.as_bytes(), &[256, 257], Some(258))?)
    }

    #[test]
    fn test_should_restore_delayed_activation_on_speculative_rollback() -> Result<(), String> {
        let f = factory().map_err(|e| e.to_string())?;
        let matcher = f.regex("ab").map_err(|e| e.to_string())?;
        let mut driver = OwnedGrammarDriver::new(matcher, Some(7));
        assert!(matches!(driver.next_mask()?, MaskAction::Unconstrained));
        driver.commit_token(7)?;
        driver.commit_token(97)?;
        assert!(driver.rollback(3).is_err());
        driver.rollback(2)?;
        assert!(matches!(driver.next_mask()?, MaskAction::Unconstrained));
        driver.commit_token(7)?;
        assert!(
            matches!(driver.next_mask()?,MaskAction::Bitmask(words) if Mask::Allow(&words).allows(97))
        );
        Ok(())
    }

    fn schema(value: Value) -> ResponseFormat {
        ResponseFormat::JsonSchema {
            name: "fixture".into(),
            schema: value,
            description: None,
            strict: true,
        }
    }

    #[test]
    fn test_should_isolate_sequences_and_validate_complete_output() -> Result<(), Error> {
        let factory = factory()?;
        let g = factory.compile(&ResponseFormat::JsonObject)?;
        let mut driver = g.start()?;
        let mut independent = g.start()?;
        let first = driver.next_mask()?;
        assert!(first.allows(123));
        assert!(!first.allows(91) && !first.allows(256) && !first.allows(257));
        assert!(matches!(driver.commit(91), Err(Error::IllegalCommit(91))));
        driver.commit(123)?;
        assert!(!driver.accepting()?);
        assert!(driver.next_mask()?.allows(125));
        driver.commit(125)?;
        assert!(driver.accepting()?);
        let end = driver.next_mask()?;
        assert!(end == Mask::Stop || (end.allows(256) && end.allows(257)));
        assert!(independent.next_mask()?.allows(123));
        assert!(!independent.accepting()?);
        g.validate("{}")?;
        assert!(g.validate("[]").is_err() && g.validate("{} trailing").is_err());
        let text = factory.compile(&ResponseFormat::Text)?;
        assert_eq!(text.start()?.next_mask()?, Mask::Free);
        Ok(())
    }

    #[test]
    fn test_should_bound_cache_and_reject_invalid_or_remote_schemas() -> Result<(), Error> {
        let f = factory()?;
        let first = f.compile(&schema(json!({"type":"integer","minimum":2})))?;
        let hit = f
            .clone()
            .compile(&schema(json!({"minimum":2,"type":"integer"})))?;
        assert!(Arc::ptr_eq(&first, &hit));
        first.validate("3")?;
        assert!(first.validate("1").is_err());
        for invalid in [
            json!({"type":"bad"}),
            json!({"$ref":"file:///tmp/schema.json"}),
            json!({"$ref":"https://example.invalid/schema"}),
        ] {
            assert!(matches!(
                f.compile(&schema(invalid)),
                Err(Error::InvalidSchema(_))
            ));
        }
        assert!(matches!(
            f.compile(&schema(json!({"title":"a".repeat(MAX_SCHEMA_BYTES)}))),
            Err(Error::Limit(_))
        ));
        for i in 0..CACHE_ENTRIES {
            f.compile(&schema(json!({"const":i})))?;
        }
        assert!(!Arc::ptr_eq(
            &first,
            &f.compile(&schema(json!({"type":"integer","minimum":2})))?
        ));
        Ok(())
    }

    #[test]
    fn test_should_preserve_property_declaration_order_in_canonical_cache_key() -> Result<(), Error>
    {
        let f = factory()?;
        let ab: ResponseFormat = serde_json::from_str(
            r#"{
                "type":"json_schema",
                "json_schema":{
                    "name":"ordered_ab",
                    "strict":null,
                    "schema":{
                        "type":"object",
                        "required":["a","b"],
                        "additionalProperties":false,
                        "properties":{"a":{"const":1},"b":{"const":2}}
                    }
                }
            }"#,
        )
        .map_err(|e| Error::InvalidSchema(e.to_string()))?;
        let ba: ResponseFormat = serde_json::from_str(
            r#"{
                "type":"json_schema",
                "json_schema":{
                    "name":"ordered_ba",
                    "schema":{
                        "additionalProperties":false,
                        "properties":{"b":{"const":2},"a":{"const":1}},
                        "required":["a","b"],
                        "type":"object"
                    }
                }
            }"#,
        )
        .map_err(|e| Error::InvalidSchema(e.to_string()))?;
        let g_ab = f.compile(&ab)?;
        let g_ba = f.compile(&ba)?;
        assert!(
            !Arc::ptr_eq(&g_ab, &g_ba),
            "distinct property declaration orders must not share a compiled template"
        );
        // Verify each template forces its declared first property key after `{"`.
        for (grammar, expected_key) in [(&g_ab, b'a'), (&g_ba, b'b')] {
            let mut seq = grammar.start()?;
            for b in *b"{\"" {
                assert!(seq.next_mask()?.allows(u32::from(b)));
                seq.commit(u32::from(b))?;
            }
            let key_mask = seq.next_mask()?;
            assert!(key_mask.allows(u32::from(expected_key)));
            let other = if expected_key == b'a' { b'b' } else { b'a' };
            assert!(!key_mask.allows(u32::from(other)));
        }
        Ok(())
    }

    #[test]
    fn test_should_isolate_cached_template_from_per_sequence_lexer_failure() -> Result<(), Error> {
        let f = factory()?;
        let grammar = f.compile(&ResponseFormat::JsonObject)?;
        let mut failing = f.start_matcher(&ResponseFormat::JsonObject)?;
        let mut sibling = grammar.start()?;
        // Corrupt the first sequence's lexer state; deep_clone guarantees the cached
        // template and sibling sequences own independent SharedState/Mutex instances.
        assert!(failing.inner.test_trigger_lexer_error().is_err());
        assert!(failing.next_mask().is_err());

        assert!(sibling.next_mask()?.allows(u32::from(b'{')));
        sibling.commit(u32::from(b'{'))?;
        sibling.commit(u32::from(b'}'))?;
        assert!(sibling.accepting()?);

        // Fresh sequence from the same cached template must also remain healthy.
        let cached = f.compile(&ResponseFormat::JsonObject)?;
        assert!(Arc::ptr_eq(&grammar, &cached));
        let mut fresh = cached.start()?;
        assert!(fresh.next_mask()?.allows(u32::from(b'{')));
        fresh.commit(u32::from(b'{'))?;
        fresh.commit(u32::from(b'}'))?;
        assert!(fresh.accepting()?);
        Ok(())
    }

    #[test]
    fn test_should_enforce_metadata_bounds_grammar_limits_and_linear_regex() -> Result<(), Error> {
        let f = factory()?;
        let long_name = ResponseFormat::JsonSchema {
            name: "n".repeat(crate::MAX_SCHEMA_NAME_BYTES + 1),
            description: None,
            schema: json!({"type":"object"}),
            strict: true,
        };
        assert!(matches!(long_name.validate_bounds(), Err(Error::Limit(_))));
        assert!(matches!(f.compile(&long_name), Err(Error::Limit(_))));

        let ctrl_name = ResponseFormat::JsonSchema {
            name: "bad\nname".into(),
            description: None,
            schema: json!({"type":"object"}),
            strict: true,
        };
        assert!(matches!(
            ctrl_name.validate_bounds(),
            Err(Error::InvalidSchema(_))
        ));

        let long_desc = ResponseFormat::JsonSchema {
            name: "ok".into(),
            description: Some("d".repeat(crate::MAX_SCHEMA_DESCRIPTION_BYTES + 1)),
            schema: json!({"type":"object"}),
            strict: true,
        };
        assert!(matches!(long_desc.validate_bounds(), Err(Error::Limit(_))));
        assert!(matches!(f.compile(&long_desc), Err(Error::Limit(_))));

        let nul_desc = ResponseFormat::JsonSchema {
            name: "ok".into(),
            description: Some("hello\0world".into()),
            schema: json!({"type":"object"}),
            strict: true,
        };
        assert!(matches!(
            nul_desc.validate_bounds(),
            Err(Error::InvalidSchema(_))
        ));

        assert!(matches!(
            f.regex(&"a".repeat(MAX_GRAMMAR_TEXT_BYTES + 1)),
            Err(Error::Limit(_))
        ));
        assert!(matches!(
            f.lark(&"a".repeat(MAX_GRAMMAR_TEXT_BYTES + 1)),
            Err(Error::Limit(_))
        ));

        // Linear-time `regex` engine rejects lookaround patterns and evaluates classic
        // catastrophic-backtracking patterns in O(N) without hanging.
        let lookaround = schema(json!({"type":"string","pattern":"^(?=a)a$"}));
        assert!(matches!(
            f.compile(&lookaround),
            Err(Error::InvalidSchema(_))
        ));

        let redos = f.compile(&schema(json!({"type":"string","pattern":"^(a+)+$"})))?;
        let evil = format!("\"{}!\"", "a".repeat(48));
        let t0 = std::time::Instant::now();
        assert!(matches!(redos.validate(&evil), Err(Error::Validation(_))));
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(1),
            "linear regex validation must never backtrack exponentially"
        );
        Ok(())
    }
}
