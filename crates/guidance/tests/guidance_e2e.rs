//! End-to-end integration tests for `tensa-guidance`:
//! - Concurrent compilation & independent execution across threads
//! - Full constrained decoding simulation over nested objects, arrays, enums, and property order
//! - `OwnedGrammarDriver` delayed activation, jump-forward tokens, and multi-step speculative
//!   rollback
//! - Resource bounds & ReDoS immunity
#![forbid(unsafe_code)]
#![cfg(feature = "hf")]

use std::{sync::Arc, thread};

use serde_json::{Value, json};
use tensa_guidance::{
    GrammarDriver, GuidanceError, GuidanceFactory, HfTokenizer, LlgFactory, MAX_SCHEMA_BYTES,
    MAX_SCHEMA_DEPTH, MAX_SCHEMA_DESCRIPTION_BYTES, MAX_SCHEMA_NAME_BYTES, Mask, MaskAction,
    OwnedGrammarDriver, ResponseFormat, TokenConstraint,
};

fn build_byte_factory() -> Result<LlgFactory, GuidanceError> {
    let mut vocab = serde_json::Map::new();
    let mut extra = 256u32;
    for b in 0u8..=255 {
        let code = match b {
            b'!'..=b'~' | 161..=172 | 174..=255 => u32::from(b),
            _ => {
                extra += 1;
                extra - 1
            }
        };
        let ch =
            char::from_u32(code).ok_or_else(|| GuidanceError::Tokenizer("bad fixture".into()))?;
        vocab.insert(ch.to_string(), json!(b));
    }
    vocab.insert("<eos>".into(), json!(256));
    vocab.insert("<end_of_turn>".into(), json!(257));
    let bytes = json!({
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        }
    })
    .to_string();
    let tok = HfTokenizer::new(bytes.as_bytes(), &[256, 257], Some(258))?;
    LlgFactory::new(&tok)
}

fn feed_bytes_checked(seq: &mut dyn TokenConstraint, text: &str) -> Result<(), GuidanceError> {
    for &b in text.as_bytes() {
        let mask = seq.next_mask()?;
        assert!(
            mask.allows(u32::from(b)),
            "expected byte {:?} to be allowed in {:?}",
            b as char,
            text
        );
        seq.commit(u32::from(b))?;
    }
    Ok(())
}

#[test]
fn test_e2e_concurrent_compile_and_isolated_sequence_execution() -> Result<(), GuidanceError> {
    let factory = Arc::new(build_byte_factory()?);
    let shared_schema: ResponseFormat = serde_json::from_str(
        r#"{
            "type": "json_schema",
            "json_schema": {
                "name": "concurrent_item",
                "description": "Shared across worker threads",
                "strict": true,
                "schema": {
                    "type": "object",
                    "required": ["status", "count", "tags"],
                    "additionalProperties": false,
                    "properties": {
                        "status": { "enum": ["ok", "retry"] },
                        "count": { "type": "integer", "minimum": 0, "maximum": 99 },
                        "tags": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 3,
                            "items": { "type": "string", "pattern": "^[a-z]+$" }
                        }
                    }
                }
            }
        }"#,
    )
    .map_err(|e| GuidanceError::InvalidSchema(e.to_string()))?;

    let mut handles = Vec::new();
    for worker in 0..8usize {
        let factory = Arc::clone(&factory);
        let shared = shared_schema.clone();
        handles.push(thread::spawn(move || -> Result<(), GuidanceError> {
            let grammar = factory.compile(&shared)?;
            let mut seq = grammar.start()?;
            let status = if worker % 2 == 0 { "ok" } else { "retry" };
            let payload = format!(r#"{{"status":"{status}","count":{worker},"tags":["alpha"]}}"#);
            feed_bytes_checked(seq.as_mut(), &payload)?;
            assert!(seq.accepting()?);
            let end_mask = seq.next_mask()?;
            assert!(end_mask == Mask::Stop || (end_mask.allows(256) && end_mask.allows(257)));
            grammar.validate(&payload)?;

            // Also compile a worker-unique schema to exercise concurrent cache eviction & insertion.
            let unique = ResponseFormat::JsonSchema {
                name: format!("worker_{worker}"),
                description: None,
                strict: false,
                schema: json!({"type": "object", "required": ["id"], "additionalProperties": false, "properties": {"id": {"const": worker}}}),
            };
            let g_unique = factory.compile(&unique)?;
            let mut s_unique = g_unique.start()?;
            let unique_payload = format!(r#"{{"id":{worker}}}"#);
            feed_bytes_checked(s_unique.as_mut(), &unique_payload)?;
            assert!(s_unique.accepting()?);
            g_unique.validate(&unique_payload)?;
            assert!(g_unique.validate(r#"{"id":999}"#).is_err());
            Ok(())
        }));
    }

    for h in handles {
        h.join()
            .map_err(|_| GuidanceError::Execution("worker thread panicked".into()))??;
    }
    Ok(())
}

#[test]
fn test_e2e_owned_driver_jump_forward_and_multi_branch_rollback() -> Result<(), String> {
    let factory = build_byte_factory().map_err(|e| e.to_string())?;
    let format = ResponseFormat::JsonSchema {
        name: "branching".into(),
        description: None,
        strict: true,
        schema: json!({
            "type": "object",
            "required": ["mode"],
            "additionalProperties": false,
            "properties": {
                "mode": { "enum": ["fast", "full"] }
            }
        }),
    };
    let matcher = factory.start_matcher(&format).map_err(|e| e.to_string())?;
    let think_end = 250u32;
    let mut driver = OwnedGrammarDriver::new(matcher, Some(think_end));
    assert!(driver.supports_speculative());

    // Unconstrained inside <think>...</think>
    assert!(matches!(driver.next_mask()?, MaskAction::Unconstrained));
    assert!(driver.compute_ff_tokens().is_empty());
    driver.commit_token(u32::from(b'x'))?;
    driver.commit_token(think_end)?;

    // Active immediately after think_end: consume deterministic prefix ff tokens, then
    // advance to `{"mode":"f` before branching between `ast"}` and `ull"}`.
    let ff = driver.compute_ff_tokens();
    assert!(
        !ff.is_empty(),
        "expected deterministic JSON prefix ff tokens"
    );
    let mut prefix_bytes = Vec::new();
    for &tok in &ff {
        driver.commit_token(tok)?;
        prefix_bytes.push(u8::try_from(tok).map_err(|e| e.to_string())?);
    }
    let common_prefix = br#"{"mode":"f"#;
    assert!(
        common_prefix.starts_with(&prefix_bytes),
        "unexpected ff prefix: {:?}",
        String::from_utf8_lossy(&prefix_bytes)
    );
    for &b in &common_prefix[prefix_bytes.len()..] {
        driver.commit_token(u32::from(b))?;
    }

    // Speculatively commit `ast"}` then roll back and switch to `ull"}`
    for &b in b"ast\"}" {
        driver.commit_token(u32::from(b))?;
    }
    driver.rollback(5)?;
    for &b in b"ull\"}" {
        let mask = driver.next_mask()?;
        assert!(
            matches!(mask, MaskAction::Bitmask(ref w) if Mask::Allow(w).allows(u32::from(b))),
            "expected '{}' allowed after rollback",
            b as char
        );
        driver.commit_token(u32::from(b))?;
    }
    let final_mask = driver.next_mask()?;
    assert!(
        matches!(final_mask, MaskAction::Stop)
            || matches!(final_mask, MaskAction::Bitmask(ref w) if Mask::Allow(w).allows(256))
    );

    // Roll back all the way before think_end and confirm deactivation restores cleanly.
    let total_since_start = 2 + common_prefix.len() + 5;
    assert!(driver.rollback(total_since_start + 1).is_err());
    driver.rollback(total_since_start)?;
    assert!(matches!(driver.next_mask()?, MaskAction::Unconstrained));
    Ok(())
}

#[test]
fn test_e2e_bounds_reject_deep_and_shallow_oversized_schemas_before_compilation() {
    // Deeply nested schema (> MAX_SCHEMA_DEPTH)
    let mut deep: Value = json!({"type": "string"});
    for _ in 0..=(MAX_SCHEMA_DEPTH + 2) {
        deep = json!({"items": deep});
    }
    let fmt_deep = ResponseFormat::JsonSchema {
        name: "deep".into(),
        description: None,
        strict: true,
        schema: deep,
    };
    assert!(matches!(
        fmt_deep.validate_bounds(),
        Err(GuidanceError::Limit(_))
    ));

    // Shallow oversized array schema (> MAX_SCHEMA_BYTES)
    let huge_enum: Vec<Value> = (0..(MAX_SCHEMA_BYTES / 4))
        .map(|i| json!(format!("v{i:04}")))
        .collect();
    let fmt_wide = ResponseFormat::JsonSchema {
        name: "wide".into(),
        description: None,
        strict: true,
        schema: json!({"enum": huge_enum}),
    };
    assert!(matches!(
        fmt_wide.validate_bounds(),
        Err(GuidanceError::Limit(_))
    ));

    // Exact boundary values for name and description pass
    let boundary = ResponseFormat::JsonSchema {
        name: "a".repeat(MAX_SCHEMA_NAME_BYTES),
        description: Some("b".repeat(MAX_SCHEMA_DESCRIPTION_BYTES)),
        strict: false,
        schema: json!({"type": "object"}),
    };
    assert!(boundary.validate_bounds().is_ok());
}
