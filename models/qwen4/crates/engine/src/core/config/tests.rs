use std::net::SocketAddr;

use secrecy::SecretString;

use super::ServerConfig;

#[test]
fn test_should_redact_api_key_in_debug_and_verify_constant_time() {
    let cfg = ServerConfig {
        api_key: Some(SecretString::from("sk-super-secret-token".to_owned())),
        ..Default::default()
    };

    let rendered = format!("{cfg:?}");
    assert!(!rendered.contains("sk-super-secret-token"));
    assert!(rendered.contains("[REDACTED]"));

    assert!(cfg.verify_api_key(Some("sk-super-secret-token")));
    assert!(!cfg.verify_api_key(Some("sk-super-secret-tokeN")));
    assert!(!cfg.verify_api_key(None));
}

#[test]
fn test_should_reject_unauthenticated_non_loopback_bind() {
    let mut cfg = ServerConfig {
        model_dir: "/tmp/model".into(),
        listen_addr: SocketAddr::from(([0, 0, 0, 0], 8080)),
        ..Default::default()
    };
    assert!(cfg.validate().is_err());

    cfg.api_key = Some(SecretString::from("secret-123".to_owned()));
    assert!(cfg.validate().is_ok());
}

#[test]
fn test_should_apply_runtime_profiles_and_allow_field_overrides() {
    use super::{DenseBits, LmHeadBits, PleBits, RuntimeProfile, VocabFilter};

    let mut cfg = ServerConfig::default();
    cfg.apply_profile(RuntimeProfile::Balanced);
    assert_eq!(cfg.dense_bits, DenseBits::Bits6);
    assert_eq!(cfg.vocab_filter, VocabFilter::ZhEn);
    assert_eq!(cfg.lm_head_bits, LmHeadBits::Native);
    assert_eq!(cfg.ple_bits, PleBits::Native);
    assert!(!cfg.ple_resident);

    cfg.apply_profile(RuntimeProfile::Fast);
    assert_eq!(cfg.dense_bits, DenseBits::Bits4);
    assert_eq!(cfg.vocab_filter, VocabFilter::ZhEn);
    assert_eq!(cfg.lm_head_bits, LmHeadBits::Bits4);
    assert_eq!(cfg.ple_bits, PleBits::Native);
    assert!(!cfg.ple_resident);

    cfg.apply_profile(RuntimeProfile::Compact);
    assert_eq!(cfg.dense_bits, DenseBits::Bits4);
    assert_eq!(cfg.vocab_filter, VocabFilter::ZhEn);
    assert_eq!(cfg.lm_head_bits, LmHeadBits::Bits4);
    assert_eq!(cfg.ple_bits, PleBits::Bits3);
    assert!(!cfg.ple_resident);

    // Explicit individual override after profile application
    cfg.vocab_filter = VocabFilter::All;
    assert_eq!(cfg.vocab_filter, VocabFilter::All);
    assert_eq!(cfg.ple_bits, PleBits::Bits3);

    assert_eq!(
        "compact".parse::<RuntimeProfile>().ok(),
        Some(RuntimeProfile::Compact)
    );
    assert_eq!(
        "36gb".parse::<RuntimeProfile>().ok(),
        Some(RuntimeProfile::Compact)
    );
    assert!("unknown-profile".parse::<RuntimeProfile>().is_err());

    // Claude Code `[1m]` suffix & stock `claude-*` alias routing
    assert!(cfg.resolve_alias("qwen4-35b-a3b[1m]").is_some());
    assert!(cfg.resolve_alias("qwen4-instant[1m]").is_some());
    assert_eq!(
        cfg.resolve_alias("claude-haiku-4-5")
            .map(|a| a.reasoning_effort),
        cfg.resolve_alias("qwen4-instant")
            .map(|a| a.reasoning_effort)
    );
    assert_eq!(
        cfg.resolve_alias("claude-opus-5-5[1m]")
            .map(|a| a.reasoning_effort),
        cfg.resolve_alias("qwen4-35b-a3b")
            .map(|a| a.reasoning_effort)
    );
    assert!(cfg.resolve_alias("nonexistent-model").is_none());
}

#[test]
fn test_should_default_and_parse_paged_kv_policy_and_1m_context() {
    use super::{DEFAULT_PAGED_KV_THRESHOLD, PagedKvPolicy};

    let cfg = ServerConfig {
        model_dir: "/tmp/model".into(),
        ..Default::default()
    };
    assert_eq!(cfg.qwen4_paged_kv, PagedKvPolicy::Auto);
    assert_eq!(cfg.qwen4_paged_kv_threshold, DEFAULT_PAGED_KV_THRESHOLD);
    assert_eq!(cfg.qwen4_paged_kv_threshold, 32_768);
    assert_eq!(cfg.max_context_tokens, 1_048_576);
    assert!(cfg.validate().is_ok());

    // Exceeding 1M context is rejected.
    let mut too_big = cfg.clone();
    too_big.max_context_tokens = 1_048_577;
    assert!(too_big.validate().is_err());

    // String parsing via FromStr
    assert_eq!(
        "auto".parse::<PagedKvPolicy>().ok(),
        Some(PagedKvPolicy::Auto)
    );
    assert_eq!(
        "AUTO".parse::<PagedKvPolicy>().ok(),
        Some(PagedKvPolicy::Auto)
    );
    assert_eq!("on".parse::<PagedKvPolicy>().ok(), Some(PagedKvPolicy::On));
    assert_eq!(
        "true".parse::<PagedKvPolicy>().ok(),
        Some(PagedKvPolicy::On)
    );
    assert_eq!("1".parse::<PagedKvPolicy>().ok(), Some(PagedKvPolicy::On));
    assert_eq!(
        "off".parse::<PagedKvPolicy>().ok(),
        Some(PagedKvPolicy::Off)
    );
    assert_eq!(
        "false".parse::<PagedKvPolicy>().ok(),
        Some(PagedKvPolicy::Off)
    );
    assert_eq!("0".parse::<PagedKvPolicy>().ok(), Some(PagedKvPolicy::Off));
    assert!("invalid".parse::<PagedKvPolicy>().is_err());

    // Serde JSON/YAML deserialization supports both strings and legacy booleans.
    assert_eq!(
        serde_json::from_str::<PagedKvPolicy>("\"auto\"").ok(),
        Some(PagedKvPolicy::Auto)
    );
    assert_eq!(
        serde_json::from_str::<PagedKvPolicy>("\"on\"").ok(),
        Some(PagedKvPolicy::On)
    );
    assert_eq!(
        serde_json::from_str::<PagedKvPolicy>("\"off\"").ok(),
        Some(PagedKvPolicy::Off)
    );
    assert_eq!(
        serde_json::from_str::<PagedKvPolicy>("true").ok(),
        Some(PagedKvPolicy::On)
    );
    assert_eq!(
        serde_json::from_str::<PagedKvPolicy>("false").ok(),
        Some(PagedKvPolicy::Off)
    );
    assert!(serde_json::from_str::<PagedKvPolicy>("\"bogus\"").is_err());
}
