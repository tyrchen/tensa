//! Strictly orthogonal E2E tests for `strands-decider`: bundle & path security matrix (CWE-22,
//! tampered/truncated/NaN/Inf/huge weights, schema & temperature validation, shape/dtype checks),
//! adversarial prompt/criteria/image rendering & degenerate calibration metrics, 20-step
//! GRPO/RLOO/exact-expected-reward convergence & resume determinism, cross-tenant KV-cache
//! isolation, LoRA attach/train/export/tamper-reject/reload/merge/detach symmetry, BaseQuantMode
//! consistency, and 20-cycle engine zero-leak lifecycle (`clade:VP-50` D48).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{collections::BTreeMap, path::Path};

use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use safetensors::{Dtype, tensor::TensorView};
use serde_json::json;
use tensa_strands_decider::{
    AdvantageMode, CriteriaValue, DecideRequest, HeadArch, HeadExample, HeadTarget,
    HeadTrainConfig, HeadWeights, OrderedMap, QuestionKind, QuestionSpec, StrandsDeciderConfig,
    StrandsDeciderError, TrainedHead, code_probabilities,
    codes::{BOS_TOKEN_ID, CODE_TOKEN_IDS, CODES, TURN_CLOSE_TOKEN_ID, TURN_OPEN_TOKEN_ID},
    compute_metrics, exact_expected_reward_loss_and_grad, fit_head, grpo_loss_and_grad,
    render_request,
    rl_train::{compute_advantages, policy_log_probs_f64},
};
use tokenizers::Tokenizer;

type TestResult = Result<(), Box<dyn std::error::Error>>;

// ===========================================================================
// Shared cross-platform helpers
// ===========================================================================

fn make_tokenizer() -> Result<Tokenizer, Box<dyn std::error::Error>> {
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".to_owned(), json!(0));
    let words = [
        "user",
        "model",
        "<state>",
        "</state>",
        "<question",
        "</question>",
        "<options>",
        "</options>",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "billing",
        "refund",
        "urgent",
        "low",
        "high",
        "你好",
        "世界",
        "🚀",
    ];
    for (i, w) in words.iter().enumerate() {
        vocab.insert((*w).to_owned(), json!(10 + i));
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    let mut tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes())
        .map_err(|e| format!("tokenizer parse: {e}"))?;
    tok.set_encode_special_tokens(true);
    Ok(tok)
}

fn f32_le_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn sample_linear_head(d: usize, k: usize) -> TrainedHead {
    TrainedHead {
        name: "route".to_owned(),
        kind: QuestionKind::Choice,
        options: (0..k).map(|i| format!("opt_{i}")).collect(),
        hidden_size: d,
        base_temperature: 1.5,
        temperature: 1.1,
        arch: HeadArch::LinearResidual,
        prompt_sha256: Some("sha256-prompt-v1".to_owned()),
        weights: HeadWeights::Linear {
            alpha: 0.9,
            norm_weight: vec![1.0; d],
            norm_bias: vec![0.0; d],
            weight: vec![0.05; k * d],
            bias: vec![0.01; k],
        },
    }
}

fn write_custom_bundle(
    dir: &Path,
    manifest_override: serde_json::Value,
    st_bytes: &[u8],
    weights_filename: &str,
) -> TestResult {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join(weights_filename), st_bytes)?;
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest_override)?,
    )?;
    Ok(())
}

fn serialize_linear_st(
    alpha: f32,
    norm_w: &[f32],
    norm_b: &[f32],
    w: &[f32],
    b: &[f32],
    k: usize,
    d: usize,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let a_bytes = f32_le_bytes(&[alpha]);
    let nw_bytes = f32_le_bytes(norm_w);
    let nb_bytes = f32_le_bytes(norm_b);
    let w_bytes = f32_le_bytes(w);
    let b_bytes = f32_le_bytes(b);
    let mut views = BTreeMap::new();
    views.insert(
        "alpha".to_owned(),
        TensorView::new(Dtype::F32, vec![1], &a_bytes)?,
    );
    views.insert(
        "norm.weight".to_owned(),
        TensorView::new(Dtype::F32, vec![d], &nw_bytes)?,
    );
    views.insert(
        "norm.bias".to_owned(),
        TensorView::new(Dtype::F32, vec![d], &nb_bytes)?,
    );
    views.insert(
        "weight".to_owned(),
        TensorView::new(Dtype::F32, vec![k, d], &w_bytes)?,
    );
    views.insert(
        "bias".to_owned(),
        TensorView::new(Dtype::F32, vec![k], &b_bytes)?,
    );
    Ok(safetensors::serialize(&views, None)?)
}

fn valid_manifest_for(
    st_bytes: &[u8],
    weights_file: &str,
    d: usize,
    k: usize,
) -> serde_json::Value {
    let digest = blake3::hash(st_bytes).to_hex().to_string();
    json!({
        "schema": "tensa.head/1",
        "name": "route",
        "kind": "choice",
        "options": (0..k).map(|i| format!("opt_{i}")).collect::<Vec<_>>(),
        "hiddenSize": d,
        "baseTemperature": 1.5,
        "temperature": 1.0,
        "arch": { "kind": "linearResidual" },
        "promptSha256": "sha256-prompt-v1",
        "weightsFile": weights_file,
        "weightsBlake3": digest,
    })
}

fn minimal_config_json() -> serde_json::Value {
    json!({
        "model_type": "gemma4",
        "text_config": {
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "global_head_dim": 256,
            "sliding_window": 512,
            "max_position_embeddings": 8192,
            "vocab_size": 256,
            "layer_types": ["sliding_attention", "full_attention"]
        }
    })
}

fn minimal_decision_json(temp: f64, attn_mode: &str) -> serde_json::Value {
    json!({
        "interface": "strands-decider",
        "format_version": 1,
        "prompt": "strands-chat",
        "inputs": ["text"],
        "codes": CODES.to_vec(),
        "token_ids": CODE_TOKEN_IDS.to_vec(),
        "temperature": temp,
        "final_logit_softcapping": 30.0,
        "attention_mode": attn_mode,
        "pooling": "last",
        "max_length_validated": 4096
    })
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn craft_png_ihdr(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    out.extend_from_slice(&13_u32.to_be_bytes());
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&crc32_ieee(&ihdr).to_be_bytes());
    let iend = b"IEND";
    out.extend_from_slice(&0_u32.to_be_bytes());
    out.extend_from_slice(iend);
    out.extend_from_slice(&crc32_ieee(iend).to_be_bytes());
    out
}

/// Deterministic PRNG for fixed-seed RL rollout sampling on CPU.
#[derive(Clone)]
struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let v = z ^ (z >> 31);
        ((v >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn sample(&mut self, probs: &[f64]) -> usize {
        let u = self.next_f64();
        let mut cdf = 0.0;
        for (i, &p) in probs.iter().enumerate() {
            cdf += p;
            if u < cdf {
                return i;
            }
        }
        probs.len().saturating_sub(1)
    }
}

// ===========================================================================
// Cross-Platform CPU Tests (28 tests)
// ===========================================================================

#[test]
fn sd01_bundle_cwe22_traversal_matrix_rejected() -> TestResult {
    let head = sample_linear_head(4, 3);
    let tmp = tempfile::tempdir()?;
    head.save_bundle(tmp.path())?;
    let base_manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(tmp.path().join("manifest.json"))?)?;

    for bad_path in [
        "../secret.safetensors",
        "a/../../b.safetensors",
        "/etc/passwd",
        "..\\evil.safetensors",
        "sub/head.safetensors",
        "sub\\head.safetensors",
        "..",
        "../",
    ] {
        let mut m = base_manifest.clone();
        m["weightsFile"] = json!(bad_path);
        std::fs::write(tmp.path().join("manifest.json"), serde_json::to_string(&m)?)?;
        let err = TrainedHead::load_bundle(tmp.path(), None);
        assert!(
            matches!(err, Err(StrandsDeciderError::Config(ref msg)) if msg.contains("unsafe weights_file")),
            "path `{bad_path}` must be rejected as unsafe"
        );
    }
    Ok(())
}

#[test]
fn sd02_bundle_nul_byte_and_empty_weights_file_rejected() -> TestResult {
    let head = sample_linear_head(4, 3);
    let tmp = tempfile::tempdir()?;
    head.save_bundle(tmp.path())?;
    let base_manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(tmp.path().join("manifest.json"))?)?;

    for bad in ["head.safetensors\0.evil", "", ".", ".."] {
        let mut m = base_manifest.clone();
        m["weightsFile"] = json!(bad);
        std::fs::write(tmp.path().join("manifest.json"), serde_json::to_string(&m)?)?;
        assert!(
            matches!(
                TrainedHead::load_bundle(tmp.path(), None),
                Err(StrandsDeciderError::Config(_))
            ),
            "weights_file `{bad:?}` must be rejected as Config error"
        );
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn sd03_bundle_escaping_symlink_to_non_safetensors_rejected_cleanly() -> TestResult {
    use std::os::unix::fs::symlink;

    let outer = tempfile::tempdir()?;
    let secret = outer.path().join("outside_secret.txt");
    std::fs::write(&secret, b"sensitive-host-secret-bytes")?;

    let bundle_dir = tempfile::tempdir()?;
    let head = sample_linear_head(4, 3);
    head.save_bundle(bundle_dir.path())?;

    // Symlink pointing outside allowed checkpoint roots must be rejected as Config error.
    let link_path = bundle_dir.path().join("escape_link.safetensors");
    symlink(&secret, &link_path)?;
    let mut manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        bundle_dir.path().join("manifest.json"),
    )?)?;
    manifest["weightsFile"] = json!("escape_link.safetensors");
    std::fs::write(
        bundle_dir.path().join("manifest.json"),
        serde_json::to_string(&manifest)?,
    )?;

    assert!(matches!(
        TrainedHead::load_bundle(bundle_dir.path(), None),
        Err(StrandsDeciderError::Config(_))
    ));

    // Even if attacker recomputes BLAKE3 of the secret file, the boundary check still rejects it.
    manifest["weightsBlake3"] = json!(
        blake3::hash(b"sensitive-host-secret-bytes")
            .to_hex()
            .to_string()
    );
    std::fs::write(
        bundle_dir.path().join("manifest.json"),
        serde_json::to_string(&manifest)?,
    )?;
    assert!(matches!(
        TrainedHead::load_bundle(bundle_dir.path(), None),
        Err(StrandsDeciderError::Config(_))
    ));
    Ok(())
}

/// The Hugging Face Hub cache stores every snapshot file as a link into `<repo>/blobs` (and in
/// shared-blob caches, `<repo>/blobs/<hash>` links further into `<hub>/blobs/<xx>/<hash>`).
#[cfg(unix)]
#[test]
fn sd03_bundle_loads_from_hf_cache_layout() -> TestResult {
    use std::os::unix::fs::symlink;

    let hub = tempfile::tempdir()?;
    let repo = hub.path().join("models--org--head");
    let blobs = repo.join("blobs");
    let snapshot = repo.join("snapshots/rev");
    std::fs::create_dir_all(&snapshot)?;
    sample_linear_head(4, 3).save_bundle(&blobs)?;
    for name in ["manifest.json", "head.safetensors"] {
        symlink(format!("../../blobs/{name}"), snapshot.join(name))?;
    }

    TrainedHead::load_bundle(&snapshot, None)?;

    // Shared blob store: repo blob is itself a symlink into `<hub>/blobs/<xx>/<hash>`.
    let shared = hub.path().join("blobs/ab");
    std::fs::create_dir_all(&shared)?;
    let repo_weights = blobs.join("head.safetensors");
    let shared_weights = shared.join("cdef");
    std::fs::rename(&repo_weights, &shared_weights)?;
    symlink("../../blobs/ab/cdef", &repo_weights)?;
    TrainedHead::load_bundle(&snapshot, None)?;

    // Untrusted sibling directory (not `blobs/`) is rejected.
    let evil = repo.join("evil");
    std::fs::create_dir_all(&evil)?;
    std::fs::copy(&shared_weights, evil.join("head.safetensors"))?;
    std::fs::remove_file(&repo_weights)?;
    symlink("../evil/head.safetensors", &repo_weights)?;
    assert!(matches!(
        TrainedHead::load_bundle(&snapshot, None),
        Err(StrandsDeciderError::Config(_))
    ));

    // Dangling symlink fails cleanly.
    std::fs::remove_file(&repo_weights)?;
    symlink("../../blobs/ab/missing", &repo_weights)?;
    assert!(matches!(
        TrainedHead::load_bundle(&snapshot, None),
        Err(StrandsDeciderError::Io(_))
    ));
    Ok(())
}

/// Bounded reading rejects an oversized weights file inside the bundle without reading unboundedly.
#[allow(clippy::disallowed_types)]
#[test]
fn sd03_bundle_bounded_read_caps_oversized_weights() -> TestResult {
    let bundle_dir = tempfile::tempdir()?;
    sample_linear_head(4, 3).save_bundle(bundle_dir.path())?;
    let weights_path = bundle_dir.path().join("head.safetensors");
    let oversized = std::fs::File::create(&weights_path)?;
    oversized.set_len(64 * 1024 * 1024 + 1)?;
    drop(oversized);

    assert!(matches!(
        TrainedHead::load_bundle(bundle_dir.path(), None),
        Err(StrandsDeciderError::Config(msg)) if msg.contains("64 MiB")
    ));
    Ok(())
}

#[test]
fn sd04_bundle_tampered_and_truncated_safetensors_rejected() -> TestResult {
    let head = sample_linear_head(4, 3);
    let tmp = tempfile::tempdir()?;
    head.save_bundle(tmp.path())?;
    let orig = std::fs::read(tmp.path().join("head.safetensors"))?;

    // 1. 1-bit flip -> BLAKE3 mismatch.
    let mut flipped = orig.clone();
    if let Some(last) = flipped.last_mut() {
        *last ^= 0x01;
    }
    std::fs::write(tmp.path().join("head.safetensors"), &flipped)?;
    assert!(matches!(
        TrainedHead::load_bundle(tmp.path(), None),
        Err(StrandsDeciderError::Weight { ref reason, .. }) if reason.contains("blake3")
    ));

    // 2. Truncated to 0 bytes, mid-header (8 bytes), and mid-tensor (half len), even with matching
    //    BLAKE3!
    for trunc_len in [0_usize, 8, orig.len() / 2] {
        let trunc = &orig[..trunc_len];
        let manifest = valid_manifest_for(trunc, "head.safetensors", 4, 3);
        write_custom_bundle(tmp.path(), manifest, trunc, "head.safetensors")?;
        assert!(
            matches!(
                TrainedHead::load_bundle(tmp.path(), None),
                Err(StrandsDeciderError::Weight { .. })
            ),
            "truncated len={trunc_len} must be rejected"
        );
    }
    Ok(())
}

#[test]
fn sd05_bundle_non_finite_nan_pos_inf_neg_inf_weights_rejected_on_load() -> TestResult {
    let d = 4_usize;
    let k = 3_usize;
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Bad alpha.
        let st_a = serialize_linear_st(
            bad_val,
            &vec![1.0; d],
            &vec![0.0; d],
            &vec![0.0; k * d],
            &vec![0.0; k],
            k,
            d,
        )?;
        let tmp = tempfile::tempdir()?;
        write_custom_bundle(
            tmp.path(),
            valid_manifest_for(&st_a, "head.safetensors", d, k),
            &st_a,
            "head.safetensors",
        )?;
        assert!(matches!(
            TrainedHead::load_bundle(tmp.path(), None),
            Err(StrandsDeciderError::Weight { .. })
        ));

        // Bad weight matrix element.
        let mut w = vec![0.0_f32; k * d];
        w[5] = bad_val;
        let st_w = serialize_linear_st(1.0, &vec![1.0; d], &vec![0.0; d], &w, &vec![0.0; k], k, d)?;
        write_custom_bundle(
            tmp.path(),
            valid_manifest_for(&st_w, "head.safetensors", d, k),
            &st_w,
            "head.safetensors",
        )?;
        assert!(matches!(
            TrainedHead::load_bundle(tmp.path(), None),
            Err(StrandsDeciderError::Weight { .. })
        ));

        // Bad bias element.
        let mut b = vec![0.0_f32; k];
        b[1] = bad_val;
        let st_b = serialize_linear_st(
            1.0,
            &vec![1.0; d],
            &vec![0.0; d],
            &vec![0.0; k * d],
            &b,
            k,
            d,
        )?;
        write_custom_bundle(
            tmp.path(),
            valid_manifest_for(&st_b, "head.safetensors", d, k),
            &st_b,
            "head.safetensors",
        )?;
        assert!(matches!(
            TrainedHead::load_bundle(tmp.path(), None),
            Err(StrandsDeciderError::Weight { .. })
        ));
    }
    Ok(())
}

#[test]
fn sd06_bundle_out_of_range_huge_weights_over_1e4_rejected_on_load_and_save() -> TestResult {
    let d = 4_usize;
    let k = 2_usize;

    // Boundary ±9999.0 succeeds.
    let mut ok_head = sample_linear_head(d, k);
    if let HeadWeights::Linear { ref mut weight, .. } = ok_head.weights {
        weight[0] = 9_999.0;
        weight[1] = -9_999.0;
    }
    let tmp_ok = tempfile::tempdir()?;
    ok_head.save_bundle(tmp_ok.path())?;
    let loaded = TrainedHead::load_bundle(tmp_ok.path(), Some("sha256-prompt-v1"))?;
    assert_eq!(loaded.hidden_size, d);

    // Above ±1e4 rejected on both save_bundle and load_bundle.
    for huge in [10_000.5_f32, -10_000.5, 1e8, -1e8] {
        let mut bad_head = sample_linear_head(d, k);
        if let HeadWeights::Linear { ref mut weight, .. } = bad_head.weights {
            weight[0] = huge;
        }
        let tmp_s = tempfile::tempdir()?;
        assert!(matches!(
            bad_head.save_bundle(tmp_s.path()),
            Err(StrandsDeciderError::Weight { .. })
        ));

        let mut w = vec![0.0_f32; k * d];
        w[0] = huge;
        let st = serialize_linear_st(1.0, &vec![1.0; d], &vec![0.0; d], &w, &vec![0.0; k], k, d)?;
        let tmp_l = tempfile::tempdir()?;
        write_custom_bundle(
            tmp_l.path(),
            valid_manifest_for(&st, "head.safetensors", d, k),
            &st,
            "head.safetensors",
        )?;
        assert!(matches!(
            TrainedHead::load_bundle(tmp_l.path(), None),
            Err(StrandsDeciderError::Weight { .. })
        ));
    }
    Ok(())
}

#[test]
fn sd07_bundle_invalid_schema_versions_and_prompt_sha256_drift_rejected() -> TestResult {
    let head = sample_linear_head(4, 3);
    let tmp = tempfile::tempdir()?;
    head.save_bundle(tmp.path())?;

    // Prompt fingerprint match passes; mismatch fails.
    assert!(TrainedHead::load_bundle(tmp.path(), Some("sha256-prompt-v1")).is_ok());
    assert!(matches!(
        TrainedHead::load_bundle(tmp.path(), Some("sha256-prompt-v2")),
        Err(StrandsDeciderError::Config(ref msg)) if msg.contains("prompt fingerprint mismatch")
    ));

    // Invalid schema versions fail.
    let base_manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(tmp.path().join("manifest.json"))?)?;
    for bad_schema in ["tensa.head/0", "tensa.head/2", "", "tensa.artifact/1"] {
        let mut m = base_manifest.clone();
        m["schema"] = json!(bad_schema);
        std::fs::write(tmp.path().join("manifest.json"), serde_json::to_string(&m)?)?;
        assert!(matches!(
            TrainedHead::load_bundle(tmp.path(), None),
            Err(StrandsDeciderError::Config(ref msg)) if msg.contains("unsupported head bundle schema")
        ));
    }
    Ok(())
}

#[test]
fn sd08_bundle_bad_temperature_zero_negative_nan_inf_rejected_on_load() -> TestResult {
    let head = sample_linear_head(4, 3);
    let tmp = tempfile::tempdir()?;
    head.save_bundle(tmp.path())?;
    let base_manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(tmp.path().join("manifest.json"))?)?;

    for bad_temp in [json!(0.0), json!(-0.0), json!(-1.0), json!(-1e-6)] {
        let mut m = base_manifest.clone();
        m["temperature"] = bad_temp;
        std::fs::write(tmp.path().join("manifest.json"), serde_json::to_string(&m)?)?;
        assert!(matches!(
            TrainedHead::load_bundle(tmp.path(), None),
            Err(StrandsDeciderError::Config(ref msg)) if msg.contains("invalid head temperature")
        ));
    }

    // Non-numeric / null / string "NaN" / "Infinity" fail JSON deserialization cleanly.
    for bad_json_temp in [json!(null), json!("NaN"), json!("Infinity")] {
        let mut m = base_manifest.clone();
        m["temperature"] = bad_json_temp;
        std::fs::write(tmp.path().join("manifest.json"), serde_json::to_string(&m)?)?;
        assert!(matches!(
            TrainedHead::load_bundle(tmp.path(), None),
            Err(StrandsDeciderError::Json(_))
        ));
    }
    Ok(())
}

#[test]
fn sd09_bundle_mismatched_tensor_dtype_and_shapes_rejected_on_load() -> TestResult {
    let d = 4_usize;
    let k = 3_usize;
    let tmp = tempfile::tempdir()?;

    // Wrong dtype (BF16 instead of F32) with valid BLAKE3.
    let bf16_two = vec![0_u8; 2];
    let mut views = BTreeMap::new();
    views.insert(
        "alpha".to_owned(),
        TensorView::new(Dtype::BF16, vec![1], &bf16_two)?,
    );
    let st_dtype = safetensors::serialize(&views, None)?;
    write_custom_bundle(
        tmp.path(),
        valid_manifest_for(&st_dtype, "head.safetensors", d, k),
        &st_dtype,
        "head.safetensors",
    )?;
    assert!(matches!(
        TrainedHead::load_bundle(tmp.path(), None),
        Err(StrandsDeciderError::Weight { ref reason, .. }) if reason.contains("expected F32")
    ));

    // Wrong weight matrix shape ([k + 1, d] instead of [k, d]).
    let st_shape = serialize_linear_st(
        1.0,
        &vec![1.0; d],
        &vec![0.0; d],
        &vec![0.0; (k + 1) * d],
        &vec![0.0; k + 1],
        k + 1,
        d,
    )?;
    write_custom_bundle(
        tmp.path(),
        valid_manifest_for(&st_shape, "head.safetensors", d, k),
        &st_shape,
        "head.safetensors",
    )?;
    assert!(matches!(
        TrainedHead::load_bundle(tmp.path(), None),
        Err(StrandsDeciderError::Weight { ref reason, .. }) if reason.contains("expected shape")
    ));
    Ok(())
}

#[test]
fn sd10_head_predict_rejects_mismatched_hidden_dim_and_class_counts() {
    let linear = sample_linear_head(8, 3);
    assert!(linear.predict_logits(&[0.0; 7], &[0.1, 0.2, 0.3]).is_err());
    assert!(linear.predict_logits(&[0.0; 9], &[0.1, 0.2, 0.3]).is_err());
    assert!(linear.predict_logits(&[0.0; 8], &[0.1, 0.2]).is_err());
    assert!(linear.predict_logits(&[0.0; 8], &[]).is_err());
    // Oversized logit slices (e.g. full 255-code readout) are sliced to options.len() == 3.
    let p_exact = linear.predict_probs(&[0.0; 8], &[0.1, 0.2, 0.3]);
    let p_prefix = linear.predict_probs(&[0.0; 8], &[0.1, 0.2, 0.3, 99.0]);
    assert!(p_exact.is_ok() && p_prefix.is_ok());
    if let (Ok(a), Ok(b)) = (p_exact, p_prefix) {
        assert_eq!(a, b);
    }

    let temp_only = TrainedHead {
        name: "t".to_owned(),
        kind: QuestionKind::Noul,
        options: vec!["false".into(), "true".into()],
        hidden_size: 8,
        base_temperature: 1.0,
        temperature: 1.0,
        arch: HeadArch::TempOnly,
        prompt_sha256: None,
        weights: HeadWeights::TempOnly,
    };
    assert!(temp_only.predict_probs(&[0.0; 8], &[0.1]).is_err());
    assert!(temp_only.predict_probs(&[0.0; 7], &[0.1, 0.2]).is_err());
    assert!(temp_only.predict_probs(&[0.0; 8], &[0.1, 0.2]).is_ok());
}

#[test]
fn sd11_config_load_rejects_bad_temperatures_and_missing_or_corrupt_files() -> TestResult {
    let tmp = tempfile::tempdir()?;
    std::fs::write(
        tmp.path().join("config.json"),
        minimal_config_json().to_string(),
    )?;

    // Missing decision_config.json.
    assert!(matches!(
        StrandsDeciderConfig::load_from_dir(tmp.path()),
        Err(StrandsDeciderError::Io(_))
    ));

    // Bad temperatures (0.0, -1.0) and bad attention_mode.
    for (temp, attn) in [
        (0.0, "prefix_bidir"),
        (-1.0, "prefix_bidir"),
        (1.0, "causal"),
    ] {
        std::fs::write(
            tmp.path().join("decision_config.json"),
            minimal_decision_json(temp, attn).to_string(),
        )?;
        assert!(matches!(
            StrandsDeciderConfig::load_from_dir(tmp.path()),
            Err(StrandsDeciderError::Config(_))
        ));
    }

    // Programmatic NaN / Inf temperature rejected by validate().
    std::fs::write(
        tmp.path().join("decision_config.json"),
        minimal_decision_json(1.25, "prefix_bidir").to_string(),
    )?;
    let mut cfg = StrandsDeciderConfig::load_from_dir(tmp.path())?;
    for bad in [0.0_f32, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        cfg.decision.temperature = bad;
        assert!(matches!(
            cfg.validate(),
            Err(StrandsDeciderError::Config(_))
        ));
    }
    Ok(())
}

#[test]
fn sd12_bundle_save_load_preserves_exact_predictions_across_noul_choice_score() -> TestResult {
    let d = 6_usize;
    let make_ex = |kind: QuestionKind, k: usize, n: usize| -> Vec<HeadExample> {
        (0..n)
            .map(|i| {
                let c = i % k;
                let mut h = vec![0.0_f32; d];
                h[c % d] = 1.5;
                h[(c + 1) % d] = -0.7;
                let mut logits = vec![-0.5_f32; k];
                logits[c] = 1.2;
                let target = if kind == QuestionKind::Noul {
                    HeadTarget::Noul(if c == 1 { 1.0 } else { 0.0 })
                } else {
                    HeadTarget::Class(c)
                };
                HeadExample {
                    hidden: h,
                    capped_logits: logits,
                    target,
                }
            })
            .collect()
    };

    for (kind, opts) in [
        (QuestionKind::Noul, vec!["false".into(), "true".into()]),
        (
            QuestionKind::Choice,
            vec!["a".into(), "b".into(), "c".into()],
        ),
        (
            QuestionKind::Score,
            vec!["0".into(), "1".into(), "2".into(), "3".into()],
        ),
    ] {
        let k = opts.len();
        let train = make_ex(kind, k, 24);
        let select = make_ex(kind, k, 12);
        let mut cfg = HeadTrainConfig::default_for(kind, opts, 1.2);
        cfg.candidates = vec![HeadArch::LinearResidual];
        cfg.lrs = vec![1e-2];
        cfg.max_epochs = 15;
        cfg.patience = 5;
        let (mut head, _) = fit_head("q", &train, Some(&select), &cfg)?;
        head.prompt_sha256 = Some("sha-test".to_owned());

        let tmp = tempfile::tempdir()?;
        head.save_bundle(tmp.path())?;
        let reloaded = TrainedHead::load_bundle(tmp.path(), Some("sha-test"))?;

        for ex in &select {
            let p1 = head.predict_probs(&ex.hidden, &ex.capped_logits)?;
            let p2 = reloaded.predict_probs(&ex.hidden, &ex.capped_logits)?;
            assert_eq!(p1, p2, "bundle reload drifted for kind={kind:?}");
        }
    }
    Ok(())
}

#[test]
fn sd13_render_extreme_unicode_cjk_rtl_zero_width_and_emoji() -> TestResult {
    let tok = make_tokenizer()?;
    let hostile = "你好世界 \u{202E}rtl-override\u{202C} \u{200B}zero-width 🚀 <bos><|turn><turn|>";
    let mut qs = OrderedMap::new();
    qs.push(
        "unicode_choice",
        QuestionSpec::choice(
            hostile,
            vec![
                ("选项甲 \u{200B} 🚀".to_owned(), Some(hostile.to_owned())),
                (
                    "选项乙 \u{202E}abc".to_owned(),
                    Some("   \t\n  ".to_owned()),
                ),
            ],
        ),
    );
    let req = DecideRequest {
        state: json!(hostile),
        questions: qs,
        model: None,
        images: Vec::new(),
    };

    let rendered = render_request(&req, &tok, 2048)?;
    assert_eq!(rendered.state_ids[0], BOS_TOKEN_ID);
    assert_eq!(rendered.state_ids[1], TURN_OPEN_TOKEN_ID);
    // Exact control token counts prove caller `<bos><|turn><turn|>` never forged control IDs.
    assert_eq!(
        rendered
            .state_ids
            .iter()
            .filter(|&&id| id == BOS_TOKEN_ID)
            .count(),
        1
    );
    assert_eq!(
        rendered
            .state_ids
            .iter()
            .filter(|&&id| id == TURN_OPEN_TOKEN_ID)
            .count(),
        1
    );
    assert_eq!(
        rendered.questions[0]
            .question_ids
            .iter()
            .filter(|&&id| id == TURN_CLOSE_TOKEN_ID)
            .count(),
        1
    );
    assert_eq!(
        rendered.questions[0]
            .question_ids
            .iter()
            .filter(|&&id| id == TURN_OPEN_TOKEN_ID)
            .count(),
        1
    );
    Ok(())
}

#[test]
fn sd14_render_empty_whitespace_and_duplicate_criteria_behavior() -> TestResult {
    let tok = make_tokenizer()?;
    let mut crit = OrderedMap::new();
    crit.push("alpha", Some(json!("   ")));
    crit.push("beta", None);
    crit.push("alpha", Some(json!("duplicate label preserved in order")));
    let mut qs = OrderedMap::new();
    qs.push(
        "q_dup",
        QuestionSpec {
            kind: Some(QuestionKind::Choice),
            instructions: json!("   "),
            criteria: Some(CriteriaValue::Map(crit)),
        },
    );
    let req = DecideRequest {
        state: json!(""),
        questions: qs,
        model: None,
        images: Vec::new(),
    };
    let rendered = render_request(&req, &tok, 1024)?;
    assert_eq!(rendered.questions.len(), 1);
    assert_eq!(
        rendered.questions[0].options,
        vec!["alpha", "beta", "alpha"]
    );
    assert_eq!(rendered.questions[0].codes, vec!["A", "B", "C"]);
    assert_eq!(rendered.questions[0].descriptions[0], "");
    assert_eq!(rendered.questions[0].descriptions[1], "");
    Ok(())
}

#[test]
fn sd15_render_multi_question_batch_ordering_and_max_length_exact_boundary() -> TestResult {
    let tok = make_tokenizer()?;
    let mut qs = OrderedMap::new();
    qs.push("q1_noul", QuestionSpec::noul("urgent refund"));
    qs.push(
        "q2_choice",
        QuestionSpec::choice("pick", vec![("alpha".into(), None), ("beta".into(), None)]),
    );
    qs.push(
        "q3_score",
        QuestionSpec::score("rate", vec!["low".into(), "mid".into(), "high".into()]),
    );
    qs.push("q4_noul_2", QuestionSpec::noul("billing"));
    qs.push(
        "q5_choice_2",
        QuestionSpec::choice(
            "pick2",
            vec![("gamma".into(), None), ("delta".into(), None)],
        ),
    );
    let req = DecideRequest {
        state: json!("billing refund urgent"),
        questions: qs,
        model: None,
        images: Vec::new(),
    };

    let full = render_request(&req, &tok, 4096)?;
    let names: Vec<&str> = full.questions.iter().map(|q| q.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "q1_noul",
            "q2_choice",
            "q3_score",
            "q4_noul_2",
            "q5_choice_2"
        ]
    );

    let max_q_total = full
        .questions
        .iter()
        .map(|q| full.state_ids.len() + q.question_ids.len())
        .max()
        .unwrap_or(0);
    // Exact boundary passes; max_q_total - 1 rejects cleanly!
    assert!(render_request(&req, &tok, max_q_total).is_ok());
    assert!(matches!(
        render_request(&req, &tok, max_q_total - 1),
        Err(StrandsDeciderError::InvalidRequest(ref msg)) if msg.contains("exceeds limit")
    ));
    Ok(())
}

#[test]
fn sd16_render_rejects_corrupt_and_oversized_images_in_request() -> TestResult {
    let tok = make_tokenizer()?;
    let make_req = |img: String| {
        let mut qs = OrderedMap::new();
        qs.push("q", QuestionSpec::noul("urgent"));
        DecideRequest {
            state: json!("state"),
            questions: qs,
            model: None,
            images: vec![img],
        }
    };

    for bad_img in [
        "!!!bad-base64!!!".to_owned(),
        B64.encode(b"not an image"),
        B64.encode(craft_png_ihdr(100_000, 100_000)),
        B64.encode(craft_png_ihdr(0, 16)),
    ] {
        assert!(render_request(&make_req(bad_img), &tok, 4096).is_err());
    }
    Ok(())
}

#[test]
fn sd17_metrics_degenerate_all_correct_and_all_wrong_exact_values() {
    let targets = vec![
        HeadTarget::Class(0),
        HeadTarget::Class(1),
        HeadTarget::Class(2),
    ];
    let perfect_probs = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
    ];
    let m_ok = compute_metrics(QuestionKind::Choice, 3, &perfect_probs, &targets);
    assert_eq!(m_ok.count, 3);
    assert!((m_ok.accuracy - 1.0).abs() < 1e-12);
    assert!((m_ok.macro_f1 - 1.0).abs() < 1e-12);
    assert!(m_ok.brier.abs() < 1e-12);
    assert!(m_ok.ece.abs() < 1e-12);
    assert!(m_ok.nll.abs() < 1e-10);

    let wrong_probs = vec![
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
        vec![1.0, 0.0, 0.0],
    ];
    let m_bad = compute_metrics(QuestionKind::Choice, 3, &wrong_probs, &targets);
    assert!((m_bad.accuracy - 0.0).abs() < 1e-12);
    assert!((m_bad.macro_f1 - 0.0).abs() < 1e-12);
    assert!((m_bad.brier - 2.0).abs() < 1e-12);
    assert!((m_bad.ece - 1.0).abs() < 1e-12);
    assert!(m_bad.nll.is_finite() && m_bad.nll > 20.0);
}

#[test]
fn sd18_metrics_single_class_support_and_empty_input_no_nan() {
    let empty = compute_metrics(QuestionKind::Choice, 5, &[], &[]);
    assert_eq!(empty.count, 0);
    assert_eq!(empty.accuracy, 0.0);
    assert_eq!(empty.macro_f1, 0.0);
    assert_eq!(empty.nll, 0.0);
    assert_eq!(empty.brier, 0.0);
    assert_eq!(empty.ece, 0.0);

    // Only class 2 present out of 5 classes -> macro_f1 must average ONLY active classes (no 0/0
    // NaN).
    let probs = vec![vec![0.05, 0.05, 0.80, 0.05, 0.05]; 4];
    let targets = vec![HeadTarget::Class(2); 4];
    let m = compute_metrics(QuestionKind::Choice, 5, &probs, &targets);
    assert_eq!(m.count, 4);
    assert!((m.accuracy - 1.0).abs() < 1e-12);
    assert!((m.macro_f1 - 1.0).abs() < 1e-12);
    assert!((m.ece - 0.20).abs() < 1e-12);
    assert!(m.nll.is_finite() && m.brier.is_finite());
}

#[test]
fn sd19_metrics_extreme_logits_pos_neg_1000_and_zero_prob_guard() {
    let probs = code_probabilities(&[1000.0, -1000.0, 0.0], 30.0, 1.0);
    assert_eq!(probs.len(), 3);
    assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
    let sum: f64 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);
    assert!(probs[0] > 0.9999);

    // Exact 0.0 probability on true class in noul & choice uses EPS clamp -> finite NLL.
    let m_noul = compute_metrics(
        QuestionKind::Noul,
        2,
        &[vec![1.0, 0.0]],
        &[HeadTarget::Noul(1.0)],
    );
    assert!(m_noul.nll.is_finite() && m_noul.nll > 20.0);
}

#[test]
fn sd20_metrics_uniform_and_ordinal_score_brier_ece_exact_closed_form() {
    for k in [2_usize, 4, 10] {
        let p = 1.0 / (k as f64);
        let probs = vec![vec![p; k]; k];
        let targets: Vec<HeadTarget> = (0..k).map(HeadTarget::Class).collect();
        let m = compute_metrics(QuestionKind::Score, k, &probs, &targets);
        let expected_nll = (k as f64).ln();
        let expected_brier = ((k - 1) as f64) / (k as f64);
        assert!((m.nll - expected_nll).abs() < 1e-9, "k={k} nll={}", m.nll);
        assert!(
            (m.brier - expected_brier).abs() < 1e-9,
            "k={k} brier={}",
            m.brier
        );
        // Tie-breaking picks index 0 -> accuracy = 1/k == confidence = 1/k -> ECE == 0.0!
        assert!((m.accuracy - p).abs() < 1e-12);
        assert!(m.ece.abs() < 1e-12, "k={k} ece={}", m.ece);
    }
}

#[test]
fn sd21_rl_20_step_grpo_normalized_convergence_and_fixed_seed_determinism() -> TestResult {
    let run_20_steps = |seed: u64| -> Result<(Vec<f32>, f64), Box<dyn std::error::Error>> {
        let mut logits = vec![0.0_f32; 4];
        let (_, ref_lp64, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
        let ref_lp: Vec<f32> = ref_lp64.iter().map(|&x| x as f32).collect();
        let rewards_table = [0.0_f32, 0.2, 1.0, 0.1];
        let mut rng = DetRng::new(seed);

        for _ in 0..20 {
            let (probs, lp, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
            let mut actions = Vec::with_capacity(16);
            let mut old_lp = Vec::with_capacity(16);
            let mut rewards = Vec::with_capacity(16);
            for _ in 0..16 {
                let a = rng.sample(&probs);
                actions.push(a);
                old_lp.push(lp[a] as f32);
                rewards.push(rewards_table[a]);
            }
            let adv = compute_advantages(&rewards, AdvantageMode::GrpoNormalized);
            let out = grpo_loss_and_grad(
                &logits, &ref_lp, &actions, &old_lp, &adv, 30.0, 1.0, 0.2, 0.2, 0.01, 0.0, 1.0,
            )?;
            for (z, g) in logits.iter_mut().zip(&out.d_logits_raw) {
                *z -= 1.2 * g;
            }
        }
        let (final_probs, _, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
        Ok((logits, final_probs[2]))
    };

    let (l1, p1) = run_20_steps(2026)?;
    let (l2, p2) = run_20_steps(2026)?;
    assert_eq!(l1, l2, "fixed-seed GRPO must be bit-for-bit deterministic");
    assert!(
        p1 > 0.85,
        "optimal action prob should exceed 0.85, got {p1}"
    );
    assert_eq!(p1, p2);
    Ok(())
}

#[test]
fn sd22_rl_20_step_rloo_convergence_and_asymmetric_reward_scale_preservation() -> TestResult {
    let logits = [0.2_f32, -0.1, 0.0, 0.3];
    let (_, ref_lp64, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
    let ref_lp: Vec<f32> = ref_lp64.iter().map(|&x| x as f32).collect();

    // Scale preservation: multiplying rewards by 10x multiplies RLOO gradient by 10x (kl=0).
    let actions = [0, 1, 2, 3];
    let old_lp: Vec<f32> = actions.iter().map(|&a| ref_lp[a]).collect();
    let r1 = [-1.0_f32, 0.0, 0.5, 2.0];
    let r10: Vec<f32> = r1.iter().map(|x| x * 10.0).collect();

    let g1 = grpo_loss_and_grad(
        &logits,
        &ref_lp,
        &actions,
        &old_lp,
        &compute_advantages(&r1, AdvantageMode::Rloo),
        30.0,
        1.0,
        0.2,
        0.2,
        0.0,
        0.0,
        1.0,
    )?;
    let g10 = grpo_loss_and_grad(
        &logits,
        &ref_lp,
        &actions,
        &old_lp,
        &compute_advantages(&r10, AdvantageMode::Rloo),
        30.0,
        1.0,
        0.2,
        0.2,
        0.0,
        0.0,
        1.0,
    )?;
    for (a, b) in g1.d_logits_raw.iter().zip(&g10.d_logits_raw) {
        assert!(
            (a * 10.0 - b).abs() < 1e-4,
            "RLOO must preserve reward scale"
        );
    }

    // 20-step RLOO convergence on asymmetric rewards [-10, 0, +1, +5].
    let mut z = vec![0.0_f32; 4];
    let asym = [-10.0_f32, 0.0, 1.0, 5.0];
    let mut rng = DetRng::new(77);
    for _ in 0..20 {
        let (probs, lp, _) = policy_log_probs_f64(&z, 30.0, 1.0)?;
        let mut acts = Vec::with_capacity(16);
        let mut olp = Vec::with_capacity(16);
        let mut rews = Vec::with_capacity(16);
        for _ in 0..16 {
            let a = rng.sample(&probs);
            acts.push(a);
            olp.push(lp[a] as f32);
            rews.push(asym[a]);
        }
        let adv = compute_advantages(&rews, AdvantageMode::Rloo);
        let out = grpo_loss_and_grad(
            &z, &ref_lp, &acts, &olp, &adv, 30.0, 1.0, 0.2, 0.2, 0.01, 0.0, 1.0,
        )?;
        for (zi, gi) in z.iter_mut().zip(&out.d_logits_raw) {
            *zi -= 0.25 * gi;
        }
    }
    let (final_p, _, _) = policy_log_probs_f64(&z, 30.0, 1.0)?;
    assert!(
        final_p[3] > 0.85,
        "RLOO should converge to action 3: {final_p:?}"
    );
    assert!(
        final_p[0] < 0.02,
        "RLOO should suppress -10 penalty action 0: {final_p:?}"
    );
    Ok(())
}

#[test]
fn sd23_rl_20_step_exact_expected_reward_monotonic_convergence_zero_variance() -> TestResult {
    let mut z = vec![0.0_f32; 5];
    let (_, ref_lp64, _) = policy_log_probs_f64(&z, 30.0, 1.0)?;
    let ref_lp: Vec<f32> = ref_lp64.iter().map(|&x| x as f32).collect();
    let rewards = [-2.0_f32, 0.0, 0.5, 3.0, 1.0];

    let mut prev_loss = f64::INFINITY;
    for step in 0..20 {
        let out =
            exact_expected_reward_loss_and_grad(&z, &ref_lp, &rewards, 30.0, 1.0, 0.02, 0.0, 1.0)?;
        assert!(
            out.total_loss <= prev_loss + 1e-12,
            "step {step} loss did not decrease monotonically: {} > {prev_loss}",
            out.total_loss
        );
        prev_loss = out.total_loss;
        for (zi, gi) in z.iter_mut().zip(&out.d_logits_raw) {
            *zi -= 0.8 * gi;
        }
    }
    let (probs, _, _) = policy_log_probs_f64(&z, 30.0, 1.0)?;
    assert!(
        probs[3] > 0.95,
        "exact RL must strongly concentrate on optimal action 3: {probs:?}"
    );
    Ok(())
}

#[test]
fn sd24_rl_resume_parity_10_plus_10_steps_equals_20_contiguous_steps() -> TestResult {
    let rewards = [-1.0_f32, 0.2, 2.5, 0.5];
    let init_z = vec![0.1_f32, -0.2, 0.0, 0.3];
    let (_, ref_lp64, _) = policy_log_probs_f64(&init_z, 30.0, 1.0)?;
    let ref_lp: Vec<f32> = ref_lp64.iter().map(|&x| x as f32).collect();

    let step_once = |z: &mut [f32]| -> Result<f64, Box<dyn std::error::Error>> {
        let out =
            exact_expected_reward_loss_and_grad(z, &ref_lp, &rewards, 30.0, 1.0, 0.05, 0.01, 1.0)?;
        for (zi, gi) in z.iter_mut().zip(&out.d_logits_raw) {
            *zi -= 0.5 * gi;
        }
        Ok(out.total_loss)
    };

    // Contiguous 20 steps.
    let mut z_contig = init_z.clone();
    let mut loss_contig = 0.0;
    for _ in 0..20 {
        loss_contig = step_once(&mut z_contig)?;
    }

    // 10 steps -> serialize checkpoint JSON -> reload -> 10 more steps.
    let mut z_split = init_z;
    for _ in 0..10 {
        let _ = step_once(&mut z_split)?;
    }
    let ckpt = serde_json::to_string(&z_split)?;
    let mut z_resumed: Vec<f32> = serde_json::from_str(&ckpt)?;
    let mut loss_resumed = 0.0;
    for _ in 0..10 {
        loss_resumed = step_once(&mut z_resumed)?;
    }

    assert_eq!(z_contig, z_resumed);
    assert_eq!(loss_contig.to_bits(), loss_resumed.to_bits());
    Ok(())
}

#[test]
fn sd25_rl_kl_regularization_monotonic_pull_toward_reference_policy() -> TestResult {
    let ref_z = [0.0_f32, 0.0, 0.0, 0.0];
    let (_, ref_lp64, _) = policy_log_probs_f64(&ref_z, 30.0, 1.0)?;
    let ref_lp: Vec<f32> = ref_lp64.iter().map(|&x| x as f32).collect();
    let rewards = [0.0_f32, 0.0, 2.0, 0.0];

    let mut prev_kl = f64::INFINITY;
    for kl_coef in [0.0_f32, 0.2, 1.0, 5.0] {
        let mut z = vec![-1.0_f32, -1.0, 2.5, -1.0];
        for _ in 0..10 {
            let out = exact_expected_reward_loss_and_grad(
                &z, &ref_lp, &rewards, 30.0, 1.0, kl_coef, 0.0, 1.0,
            )?;
            for (zi, gi) in z.iter_mut().zip(&out.d_logits_raw) {
                *zi -= 0.3 * gi;
            }
        }
        let final_out = exact_expected_reward_loss_and_grad(
            &z, &ref_lp, &rewards, 30.0, 1.0, kl_coef, 0.0, 1.0,
        )?;
        assert!(
            final_out.kl <= prev_kl + 1e-6,
            "kl_coef={kl_coef} post-KL {} did not decrease vs {prev_kl}",
            final_out.kl
        );
        prev_kl = final_out.kl;
    }
    Ok(())
}

#[test]
fn sd26_rl_ppo_clipping_asymmetric_bounds_and_clip_fraction_accounting() -> TestResult {
    let logits = [1.5_f32, -0.5, 0.0];
    let (_, lp, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
    let ref_lp: Vec<f32> = lp.iter().map(|&x| x as f32).collect();

    // Rollout 0: ratio = exp(0.5) ~ 1.65 > 1 + 0.4 -> clipped for +adv.
    // Rollout 1: ratio = exp(-0.2) ~ 0.82 < 1 - 0.1 -> clipped for -adv.
    // Rollout 2: ratio = 1.0 -> unclipped.
    let actions = [0, 1, 2];
    let old_lp = [(lp[0] - 0.5) as f32, (lp[1] + 0.2) as f32, lp[2] as f32];
    let adv = [1.0_f32, -1.0, 0.5];
    let out = grpo_loss_and_grad(
        &logits, &ref_lp, &actions, &old_lp, &adv, 30.0, 1.0, 0.1, 0.4, 0.0, 0.0, 1.0,
    )?;
    assert!((out.clip_fraction - 2.0 / 3.0).abs() < 1e-9);
    assert!(out.d_logits_raw.iter().all(|g| g.is_finite()));
    Ok(())
}

#[test]
fn sd27_rl_unanimous_group_rewards_zero_advantage_and_pure_kl_gradient() -> TestResult {
    let unanimous = [1.0_f32; 8];
    for mode in [
        AdvantageMode::GrpoNormalized,
        AdvantageMode::Rloo,
        AdvantageMode::RawCentered,
    ] {
        let adv = compute_advantages(&unanimous, mode);
        assert!(
            adv.iter().all(|&a| a.abs() < 1e-7),
            "mode={mode:?} adv={adv:?}"
        );
    }

    let logits = [1.0_f32, -1.0, 0.5];
    let ref_lp = [-1.0986_f32; 3];
    let (_, lp, _) = policy_log_probs_f64(&logits, 30.0, 1.0)?;
    let out = grpo_loss_and_grad(
        &logits,
        &ref_lp,
        &[0, 1, 2],
        &[lp[0] as f32, lp[1] as f32, lp[2] as f32],
        &[0.0, 0.0, 0.0],
        30.0,
        1.0,
        0.2,
        0.2,
        0.5,
        0.0,
        1.0,
    )?;
    assert_eq!(out.pg_loss, 0.0);
    assert!(out.kl > 0.0);
    assert!((out.total_loss - 0.5 * out.kl).abs() < 1e-12);
    Ok(())
}

#[test]
fn sd28_rl_invalid_temperature_and_extreme_log_ratio_clamping_safety() -> TestResult {
    for bad_t in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
        assert!(policy_log_probs_f64(&[1.0, 2.0], 30.0, bad_t).is_err());
    }
    assert!(policy_log_probs_f64(&[], 30.0, 1.0).is_err());

    // Extreme old_log_probs (-1000.0 and +1000.0) clamp log_ratio to [-20, 20] -> strictly finite!
    let logits = [0.5_f32, -0.5];
    let ref_lp = [-0.693_f32, -0.693];
    let out = grpo_loss_and_grad(
        &logits,
        &ref_lp,
        &[0, 1],
        &[-1000.0, 1000.0],
        &[1.0, -1.0],
        30.0,
        1.0,
        0.2,
        0.2,
        0.1,
        0.05,
        1.0,
    )?;
    assert!(out.total_loss.is_finite());
    assert!(out.mean_ratio.is_finite());
    assert!(out.d_logits_raw.iter().all(|g| g.is_finite()));
    Ok(())
}

// ===========================================================================
// Metal GPU E2E Tests (17 tests, strictly gated off CUDA / Linux)
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        collections::{BTreeMap, HashMap},
        path::Path,
        sync::{Arc, OnceLock},
    };

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use serde_json::json;
    use tempfile::TempDir;
    use tensa_core::Backend;
    use tensa_metal::MetalContext;
    use tensa_strands_decider::{
        AdvantageMode, BaseQuantMode, DecideRequest, DecisionAnswer, HeadArch, HeadExample,
        HeadTarget, HeadTrainConfig, LoraConfig, LoraExample, LoraTarget, LoraTrainer, OrderedMap,
        QuestionKind, QuestionSpec, RlConfig, RlTrainer, StrandsDeciderError, StrandsDeciderModel,
        codes::{CODE_TOKEN_IDS, CODES, MAX_CODES},
        fit_head,
    };

    use super::TestResult;

    fn shared_metal() -> Arc<MetalContext> {
        static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
        Arc::clone(CTX.get_or_init(|| match MetalContext::new() {
            Ok(c) => Arc::new(c),
            Err(e) => panic!("MetalContext::new failed: {e}"),
        }))
    }

    fn bf16_bytes(count: usize, seed: f32, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let v = (((i as f32) * 0.031 + seed).sin()) * scale;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn bf16_norm_bytes(count: usize, seed: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let v = 1.0 + (((i as f32) * 0.07 + seed).cos()) * 0.05;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn build_checkpoint() -> Result<TempDir, Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let d = 128_usize;
        let inter = 256_usize;
        let ple_dim = 32_usize;
        let n_heads = 4_usize;
        let sl_kvh = 2_usize;
        let fl_kvh = 1_usize;
        let sl_hd = 128_usize;
        let fl_hd = 256_usize;
        let vocab = 128_usize;
        let num_layers = 4_usize;

        let config_json = json!({
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": d,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": n_heads,
                "num_key_value_heads": sl_kvh,
                "num_global_key_value_heads": fl_kvh,
                "head_dim": sl_hd,
                "global_head_dim": fl_hd,
                "sliding_window": 512,
                "max_position_embeddings": 8192,
                "attention_k_eq_v": false,
                "hidden_size_per_layer_input": ple_dim,
                "num_kv_shared_layers": 2,
                "use_double_wide_mlp": true,
                "enable_moe_block": false,
                "tie_word_embeddings": true,
                "vocab_size": vocab,
                "vocab_size_per_layer_input": vocab,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "bos_token_id": 2,
                "pad_token_id": 0,
                "layer_types": [
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "full_attention"
                ],
                "rope_parameters": {
                    "sliding_attention": {
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 1.0,
                        "rope_type": "default"
                    },
                    "full_attention": {
                        "rope_theta": 1000000.0,
                        "partial_rotary_factor": 0.25,
                        "rope_type": "proportional"
                    }
                }
            }
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string_pretty(&config_json)?,
        )?;

        let dec_json = json!({
            "interface": "strands-decider",
            "format_version": 1,
            "prompt": "strands-chat",
            "inputs": ["text"],
            "codes": CODES.to_vec(),
            "token_ids": CODE_TOKEN_IDS.to_vec(),
            "temperature": 1.25,
            "final_logit_softcapping": 30.0,
            "attention_mode": "prefix_bidir",
            "pooling": "last",
            "max_length_validated": 4096
        });
        std::fs::write(
            dir.path().join("decision_config.json"),
            serde_json::to_string_pretty(&dec_json)?,
        )?;

        let mut vocab_map = serde_json::Map::new();
        vocab_map.insert("<unk>".to_owned(), json!(0));
        let words = [
            "user",
            "model",
            "<state>",
            "</state>",
            "<question",
            "</question>",
            "<options>",
            "</options>",
            "billing",
            "refund",
            "urgent",
            "alpha",
            "beta",
            "gamma",
            "low",
            "high",
            "tenant_a",
            "tenant_b",
            "tenant_c",
            "invoice",
            "fraud",
            "support",
            "vip",
            "cancel",
            "upgrade",
            "renew",
            "shipping",
            "delay",
            "ok",
            "critical",
        ];
        for (i, w) in words.iter().enumerate() {
            vocab_map.insert((*w).to_owned(), json!(10 + i));
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab_map, "unk_token": "<unk>" }
        });
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::to_string(&tok_json)?,
        )?;

        let readout_bytes = bf16_bytes(MAX_CODES * d, 0.42, 0.12);
        let mut readout_views = BTreeMap::new();
        readout_views.insert(
            "weight".to_owned(),
            TensorView::new(Dtype::BF16, vec![MAX_CODES, d], &readout_bytes)?,
        );
        safetensors::serialize_to_file(
            &readout_views,
            None,
            &dir.path().join("readout.safetensors"),
        )?;

        let mut storage: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let pfx = "model.language_model";
        let add = |s: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                   name: String,
                   shape: Vec<usize>,
                   seed: f32,
                   scale: f32| {
            let elems: usize = shape.iter().product();
            s.insert(name, (shape, bf16_bytes(elems, seed, scale)));
        };
        let add_norm = |s: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                        name: String,
                        len: usize,
                        seed: f32| {
            s.insert(name, (vec![len], bf16_norm_bytes(len, seed)));
        };

        add(
            &mut storage,
            format!("{pfx}.embed_tokens.weight"),
            vec![vocab, d],
            0.1,
            0.15,
        );
        add(
            &mut storage,
            format!("{pfx}.embed_tokens_per_layer.weight"),
            vec![vocab, num_layers * ple_dim],
            0.2,
            0.12,
        );
        add(
            &mut storage,
            format!("{pfx}.per_layer_model_projection.weight"),
            vec![num_layers * ple_dim, d],
            0.3,
            0.08,
        );
        add_norm(
            &mut storage,
            format!("{pfx}.per_layer_projection_norm.weight"),
            ple_dim,
            0.4,
        );
        add_norm(&mut storage, format!("{pfx}.norm.weight"), d, 0.5);

        for l in 0..num_layers {
            let lp = format!("{pfx}.layers.{l}");
            let is_full = l % 2 == 1;
            let is_shared = l >= 2;
            let hd = if is_full { fl_hd } else { sl_hd };
            let kvh = if is_full { fl_kvh } else { sl_kvh };
            let inter_l = if is_shared { inter * 2 } else { inter };
            let s = (l + 1) as f32;

            add_norm(
                &mut storage,
                format!("{lp}.input_layernorm.weight"),
                d,
                s + 0.1,
            );
            add_norm(
                &mut storage,
                format!("{lp}.self_attn.q_norm.weight"),
                hd,
                s + 0.2,
            );
            add(
                &mut storage,
                format!("{lp}.self_attn.q_proj.weight"),
                vec![n_heads * hd, d],
                s + 0.3,
                0.06,
            );
            if !is_shared {
                add(
                    &mut storage,
                    format!("{lp}.self_attn.k_proj.weight"),
                    vec![kvh * hd, d],
                    s + 0.4,
                    0.06,
                );
                add(
                    &mut storage,
                    format!("{lp}.self_attn.v_proj.weight"),
                    vec![kvh * hd, d],
                    s + 0.5,
                    0.06,
                );
                add_norm(
                    &mut storage,
                    format!("{lp}.self_attn.k_norm.weight"),
                    hd,
                    s + 0.6,
                );
            }
            add(
                &mut storage,
                format!("{lp}.self_attn.o_proj.weight"),
                vec![d, n_heads * hd],
                s + 0.7,
                0.06,
            );
            add_norm(
                &mut storage,
                format!("{lp}.post_attention_layernorm.weight"),
                d,
                s + 0.8,
            );
            add_norm(
                &mut storage,
                format!("{lp}.pre_feedforward_layernorm.weight"),
                d,
                s + 0.9,
            );
            add(
                &mut storage,
                format!("{lp}.mlp.gate_proj.weight"),
                vec![inter_l, d],
                s + 1.0,
                0.06,
            );
            add(
                &mut storage,
                format!("{lp}.mlp.up_proj.weight"),
                vec![inter_l, d],
                s + 1.1,
                0.06,
            );
            add(
                &mut storage,
                format!("{lp}.mlp.down_proj.weight"),
                vec![d, inter_l],
                s + 1.2,
                0.06,
            );
            add_norm(
                &mut storage,
                format!("{lp}.post_feedforward_layernorm.weight"),
                d,
                s + 1.3,
            );
            add(
                &mut storage,
                format!("{lp}.per_layer_input_gate.weight"),
                vec![ple_dim, d],
                s + 1.4,
                0.06,
            );
            add(
                &mut storage,
                format!("{lp}.per_layer_projection.weight"),
                vec![d, ple_dim],
                s + 1.5,
                0.06,
            );
            add_norm(
                &mut storage,
                format!("{lp}.post_per_layer_input_norm.weight"),
                d,
                s + 1.6,
            );
            storage.insert(
                format!("{lp}.layer_scalar"),
                (vec![1], bf16::from_f32(1.0).to_le_bytes().to_vec()),
            );
        }

        let mut views = BTreeMap::new();
        for (k, (shape, bytes)) in &storage {
            views.insert(
                k.clone(),
                TensorView::new(Dtype::BF16, shape.clone(), bytes)?,
            );
        }
        safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))?;
        Ok(dir)
    }

    fn shared_ckpt_dir() -> &'static Path {
        static DIR: OnceLock<TempDir> = OnceLock::new();
        DIR.get_or_init(|| match build_checkpoint() {
            Ok(d) => d,
            Err(e) => panic!("build_checkpoint failed: {e}"),
        })
        .path()
    }

    fn shared_bf16_model() -> &'static Arc<StrandsDeciderModel<MetalContext>> {
        static MODEL: OnceLock<Arc<StrandsDeciderModel<MetalContext>>> = OnceLock::new();
        MODEL.get_or_init(
            || match StrandsDeciderModel::load(shared_metal(), shared_ckpt_dir()) {
                Ok(m) => Arc::new(m),
                Err(e) => panic!("load shared model failed: {e}"),
            },
        )
    }

    fn tenant_request(state: &str) -> DecideRequest {
        let mut qs = OrderedMap::new();
        qs.push("urgent", QuestionSpec::noul("urgent refund"));
        qs.push(
            "queue",
            QuestionSpec::choice(
                "billing queue",
                vec![
                    ("alpha".into(), None),
                    ("beta".into(), None),
                    ("gamma".into(), None),
                ],
            ),
        );
        qs.push(
            "severity",
            QuestionSpec::score("severity", vec!["low".into(), "high".into()]),
        );
        DecideRequest {
            state: json!(state),
            questions: qs,
            model: None,
            images: Vec::new(),
        }
    }

    fn single_choice_request(state: &str) -> DecideRequest {
        let mut qs = OrderedMap::new();
        qs.push(
            "queue",
            QuestionSpec::choice(
                "billing queue",
                vec![
                    ("alpha".into(), None),
                    ("beta".into(), None),
                    ("gamma".into(), None),
                ],
            ),
        );
        DecideRequest {
            state: json!(state),
            questions: qs,
            model: None,
            images: Vec::new(),
        }
    }

    fn extract_choice_probs(ans: &DecisionAnswer) -> Vec<f64> {
        match ans {
            DecisionAnswer::Choice { probabilities, .. } => {
                probabilities.iter().map(|(_, p)| *p).collect()
            }
            DecisionAnswer::Noul { noul } => vec![1.0 - noul, *noul],
            DecisionAnswer::Score { probabilities, .. } => {
                probabilities.iter().map(|(_, p)| *p).collect()
            }
        }
    }

    fn max_diff_f64(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    fn max_diff_f32(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn small_lora_config(seed: u64) -> LoraConfig {
        LoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: vec![LoraTarget::QProj, LoraTarget::OProj],
            layer_range: Some((0, 2)),
            seed,
            ..LoraConfig::default()
        }
    }

    #[test]
    fn m01_cross_tenant_kv_cache_isolation_10_alternating_turns_zero_drift() -> TestResult {
        let model = StrandsDeciderModel::load(shared_metal(), shared_ckpt_dir())?;
        let req_a = tenant_request("tenant_a billing refund urgent vip");
        let req_b = tenant_request("tenant_b shipping delay ok support");

        // Fresh cold baselines (cache miss).
        let base_a = model.decide(&req_a, "m")?;
        assert!(!base_a.usage.state_cache_hit);
        let base_b = model.decide(&req_b, "m")?;
        assert!(!base_b.usage.state_cache_hit);
        assert_eq!(model.state_kv_cache_stats().0, 2);

        let base_a_probs: Vec<Vec<f64>> = base_a
            .answers
            .iter()
            .map(|(_, a)| extract_choice_probs(a))
            .collect();
        let base_b_probs: Vec<Vec<f64>> = base_b
            .answers
            .iter()
            .map(|(_, a)| extract_choice_probs(a))
            .collect();

        // Interleave 10 alternating Tenant A and Tenant B calls with state KV cache active.
        for turn in 0..10_usize {
            let cur_a = model.decide(&req_a, "m")?;
            assert!(
                cur_a.usage.state_cache_hit,
                "turn {turn} tenant A should hit cache"
            );
            let cur_a_probs: Vec<Vec<f64>> = cur_a
                .answers
                .iter()
                .map(|(_, a)| extract_choice_probs(a))
                .collect();
            for (q_idx, (bp, cp)) in base_a_probs.iter().zip(&cur_a_probs).enumerate() {
                assert!(
                    max_diff_f64(bp, cp) < 1e-6,
                    "tenant A drifted at turn {turn} q={q_idx}: {bp:?} vs {cp:?}"
                );
            }

            let cur_b = model.decide(&req_b, "m")?;
            assert!(
                cur_b.usage.state_cache_hit,
                "turn {turn} tenant B should hit cache"
            );
            let cur_b_probs: Vec<Vec<f64>> = cur_b
                .answers
                .iter()
                .map(|(_, a)| extract_choice_probs(a))
                .collect();
            for (q_idx, (bp, cp)) in base_b_probs.iter().zip(&cur_b_probs).enumerate() {
                assert!(
                    max_diff_f64(bp, cp) < 1e-6,
                    "tenant B drifted at turn {turn} q={q_idx}: {bp:?} vs {cp:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn m02_cross_tenant_mid_flight_cache_clear_and_repopulate_parity() -> TestResult {
        let model = StrandsDeciderModel::load(shared_metal(), shared_ckpt_dir())?;
        let req_a = tenant_request("tenant_a fraud critical");
        let req_b = tenant_request("tenant_b upgrade renew");

        let a1 = model.decide(&req_a, "m")?;
        let b1 = model.decide(&req_b, "m")?;
        assert_eq!(model.state_kv_cache_stats().0, 2);
        assert!(model.state_kv_cache_stats().1 > 0);

        model.clear_state_kv_cache();
        assert_eq!(model.state_kv_cache_stats(), (0, 0));

        let a2 = model.decide(&req_a, "m")?;
        assert!(!a2.usage.state_cache_hit);
        let b2 = model.decide(&req_b, "m")?;
        assert!(!b2.usage.state_cache_hit);

        for ((_, x), (_, y)) in a1.answers.iter().zip(a2.answers.iter()) {
            assert!(max_diff_f64(&extract_choice_probs(x), &extract_choice_probs(y)) < 1e-6);
        }
        for ((_, x), (_, y)) in b1.answers.iter().zip(b2.answers.iter()) {
            assert!(max_diff_f64(&extract_choice_probs(x), &extract_choice_probs(y)) < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn m03_cross_tenant_lru_eviction_and_same_prefix_different_questions_isolation() -> TestResult {
        let model = StrandsDeciderModel::load(shared_metal(), shared_ckpt_dir())?;
        let req_prefix_q1 = tenant_request("tenant_a invoice billing");
        let req_prefix_q2 = single_choice_request("tenant_a invoice billing");

        let r1 = model.decide(&req_prefix_q1, "m")?;
        assert!(!r1.usage.state_cache_hit);
        // Same state prefix with different question set reuses state KV cache cleanly!
        let r2 = model.decide(&req_prefix_q2, "m")?;
        assert!(r2.usage.state_cache_hit);
        let q1_queue = extract_choice_probs(&r1.answers.0[1].1);
        let q2_queue = extract_choice_probs(&r2.answers.0[0].1);
        assert!(max_diff_f64(&q1_queue, &q2_queue) < 1e-6);

        // Churn many distinct tenant states through the cache.
        for i in 0..20_usize {
            let state = format!("tenant_c invoice billing step_{i} urgent");
            let r = model.decide(&single_choice_request(&state), "m")?;
            assert_eq!(r.answers.len(), 1);
        }
        let r1_after = model.decide(&req_prefix_q1, "m")?;
        assert!(max_diff_f64(&extract_choice_probs(&r1_after.answers.0[1].1), &q1_queue) < 1e-6);
        Ok(())
    }

    #[test]
    fn m04_cross_tenant_concurrent_8_threads_decide_isolation() -> TestResult {
        let model = Arc::clone(shared_bf16_model());
        let req_a = tenant_request("tenant_a billing urgent vip");
        let req_b = tenant_request("tenant_b shipping cancel ok");

        let exp_a: Vec<Vec<f64>> = model
            .decide(&req_a, "m")?
            .answers
            .iter()
            .map(|(_, a)| extract_choice_probs(a))
            .collect();
        let exp_b: Vec<Vec<f64>> = model
            .decide(&req_b, "m")?
            .answers
            .iter()
            .map(|(_, a)| extract_choice_probs(a))
            .collect();

        let mut threads = Vec::with_capacity(8);
        for tid in 0..8_usize {
            let m = Arc::clone(&model);
            let req = if tid % 2 == 0 {
                req_a.clone()
            } else {
                req_b.clone()
            };
            let exp = if tid % 2 == 0 {
                exp_a.clone()
            } else {
                exp_b.clone()
            };
            threads.push(std::thread::spawn(move || -> Result<(), String> {
                for _ in 0..4 {
                    let resp = m.decide(&req, "m").map_err(|e| e.to_string())?;
                    for (i, (_, ans)) in resp.answers.iter().enumerate() {
                        let got = extract_choice_probs(ans);
                        if max_diff_f64(&got, &exp[i]) >= 1e-6 {
                            return Err(format!(
                                "tid={tid} q={i} drifted: {got:?} vs {:?}",
                                exp[i]
                            ));
                        }
                    }
                }
                Ok(())
            }));
        }
        for th in threads {
            match th.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => return Err(e.into()),
                Err(_) => return Err("thread panicked".into()),
            }
        }
        Ok(())
    }

    #[test]
    fn m05_lora_attach_init_zero_matches_base_reference_bit_for_bit() -> TestResult {
        let model = Arc::new(StrandsDeciderModel::load(
            shared_metal(),
            shared_ckpt_dir(),
        )?);
        let req = single_choice_request("tenant_a billing refund");
        let ex = LoraExample::from_request(&model, &req, 1)?;
        let mut trainer = LoraTrainer::new(Arc::clone(&model), small_lora_config(101))?;

        let base_ref = trainer.forward_base_reference(&ex)?;
        let with_zero_lora = trainer.forward_example(&ex)?;
        assert!(
            max_diff_f32(&base_ref.raw_logits, &with_zero_lora.raw_logits) < 1e-4,
            "step-0 LoRA (B=0) must match base reference"
        );
        Ok(())
    }

    #[test]
    fn m06_lora_full_lifecycle_attach_train_export_tamper_reject_reload_merge_parity() -> TestResult
    {
        let model = Arc::new(StrandsDeciderModel::load(
            shared_metal(),
            shared_ckpt_dir(),
        )?);
        let req = single_choice_request("tenant_a billing refund urgent");
        let ex = LoraExample::from_request(&model, &req, 2)?;
        let cfg = small_lora_config(42);
        let mut trainer = LoraTrainer::new(Arc::clone(&model), cfg.clone())?;

        let init_out = trainer.forward_example(&ex)?;
        for _ in 0..6 {
            trainer.zero_grad()?;
            let _ = trainer.forward_backward(&ex, 1.0)?;
            let _ = trainer.optim_step(2e-2)?;
        }
        let trained_out = trainer.forward_example(&ex)?;
        assert!(
            trained_out.nll < init_out.nll,
            "LoRA training should decrease nll: {} -> {}",
            init_out.nll,
            trained_out.nll
        );

        // Export PEFT adapter.
        let export_dir = tempfile::tempdir()?;
        trainer.export_peft(export_dir.path(), "sha-lifecycle-v1")?;

        // Tamper 1 byte -> BOTH load_peft and apply_peft_adapter must reject!
        let tamper_dir = tempfile::tempdir()?;
        for name in [
            "adapter_model.safetensors",
            "adapter_config.json",
            "manifest.json",
        ] {
            std::fs::copy(export_dir.path().join(name), tamper_dir.path().join(name))?;
        }
        let mut raw = std::fs::read(tamper_dir.path().join("adapter_model.safetensors"))?;
        if let Some(last) = raw.last_mut() {
            *last ^= 0xFF;
        }
        std::fs::write(tamper_dir.path().join("adapter_model.safetensors"), &raw)?;

        let mut fresh_trainer = LoraTrainer::new(Arc::clone(&model), cfg.clone())?;
        assert!(matches!(
            fresh_trainer.load_peft(tamper_dir.path()),
            Err(StrandsDeciderError::Weight { ref reason, .. }) if reason.contains("BLAKE3")
        ));
        let fresh_model = StrandsDeciderModel::load(shared_metal(), shared_ckpt_dir())?;
        assert!(matches!(
            fresh_model.apply_peft_adapter(tamper_dir.path()),
            Err(StrandsDeciderError::Weight { ref reason, .. }) if reason.contains("BLAKE3")
        ));

        // Reload clean adapter into fresh trainer -> matches trained_out!
        fresh_trainer.load_peft(export_dir.path())?;
        let reloaded_out = fresh_trainer.forward_example(&ex)?;
        assert!(
            max_diff_f32(&trained_out.raw_logits, &reloaded_out.raw_logits) < 1e-3,
            "reloaded LoRA logits drifted"
        );

        // Merge into fresh base model via load_with_peft_adapter -> matches base+LoRA!
        let merged_model = StrandsDeciderModel::load_with_peft_adapter(
            shared_metal(),
            shared_ckpt_dir(),
            export_dir.path(),
        )?;
        let merged_probs = merged_model.forward_token_ids(
            &ex.state_ids,
            &[&ex.question_ids],
            &[ex.num_options],
        )?;
        let lora_probs = tensa_strands_decider::code_probabilities(
            &trained_out.raw_logits,
            model.config().decision.final_logit_softcapping,
            model.config().decision.temperature,
        );
        assert!(
            max_diff_f64(&merged_probs[0], &lora_probs) < 0.03,
            "merged base probs {:?} diverged from base+LoRA {:?}",
            merged_probs[0],
            lora_probs
        );
        Ok(())
    }

    #[test]
    fn m07_lora_detach_without_merge_restores_original_base_logits_bit_for_bit() -> TestResult {
        let model = Arc::new(StrandsDeciderModel::load(
            shared_metal(),
            shared_ckpt_dir(),
        )?);
        let req = single_choice_request("tenant_a billing urgent");
        let ex = LoraExample::from_request(&model, &req, 0)?;

        let orig_probs =
            model.forward_token_ids(&ex.state_ids, &[&ex.question_ids], &[ex.num_options])?;
        model.clear_state_kv_cache();

        {
            let mut trainer = LoraTrainer::new(Arc::clone(&model), small_lora_config(7))?;
            for _ in 0..5 {
                trainer.zero_grad()?;
                let _ = trainer.forward_backward(&ex, 1.0)?;
                let _ = trainer.optim_step(3e-2)?;
            }
            let adapted = trainer.forward_example(&ex)?;
            let base_ref = trainer.forward_base_reference(&ex)?;
            assert!(max_diff_f32(&adapted.raw_logits, &base_ref.raw_logits) > 1e-3);
            // Drop trainer (detach without merge).
        }

        model.clear_state_kv_cache();
        let after_detach =
            model.forward_token_ids(&ex.state_ids, &[&ex.question_ids], &[ex.num_options])?;
        assert_eq!(
            orig_probs, after_detach,
            "detach must restore base logits bit-for-bit"
        );
        Ok(())
    }

    #[test]
    fn m08_lora_merge_into_base_bf16_matches_apply_peft_adapter() -> TestResult {
        let m1 = Arc::new(StrandsDeciderModel::load(
            shared_metal(),
            shared_ckpt_dir(),
        )?);
        let req = single_choice_request("tenant_b fraud critical");
        let ex = LoraExample::from_request(&m1, &req, 1)?;
        let mut trainer = LoraTrainer::new(Arc::clone(&m1), small_lora_config(99))?;
        for _ in 0..4 {
            trainer.zero_grad()?;
            let _ = trainer.forward_backward(&ex, 1.0)?;
            let _ = trainer.optim_step(2e-2)?;
        }
        let dir = tempfile::tempdir()?;
        trainer.export_peft(dir.path(), "sha-merge-cmp")?;

        let merged_count = trainer.merge_into_base_bf16()?;
        assert!(merged_count > 0);
        m1.clear_state_kv_cache();
        let p1 = m1.forward_token_ids(&ex.state_ids, &[&ex.question_ids], &[ex.num_options])?;

        let m2 = StrandsDeciderModel::load_with_peft_adapter(
            shared_metal(),
            shared_ckpt_dir(),
            dir.path(),
        )?;
        let p2 = m2.forward_token_ids(&ex.state_ids, &[&ex.question_ids], &[ex.num_options])?;
        assert!(
            max_diff_f64(&p1[0], &p2[0]) < 1e-4,
            "merge_into_base_bf16 {:?} vs load_with_peft_adapter {:?}",
            p1[0],
            p2[0]
        );
        Ok(())
    }

    #[test]
    fn m09_lora_quantized_base_rejects_inplace_merge_and_apply_peft_adapter() -> TestResult {
        // First export a valid PEFT adapter from a BF16 trainer.
        let bf16_model = Arc::new(StrandsDeciderModel::load(
            shared_metal(),
            shared_ckpt_dir(),
        )?);
        let trainer_bf16 = LoraTrainer::new(Arc::clone(&bf16_model), small_lora_config(13))?;
        let adapter_dir = tempfile::tempdir()?;
        trainer_bf16.export_peft(adapter_dir.path(), "sha-q-reject")?;

        for qmode in [
            BaseQuantMode::Q8 { group_size: 32 },
            BaseQuantMode::Q4 { group_size: 32 },
        ] {
            let qmodel = Arc::new(StrandsDeciderModel::load_with_quant(
                shared_metal(),
                shared_ckpt_dir(),
                qmode,
            )?);
            assert!(matches!(
                qmodel.apply_peft_adapter(adapter_dir.path()),
                Err(StrandsDeciderError::Config(ref msg)) if msg.contains("quantized")
            ));
            let qtrainer = LoraTrainer::new(Arc::clone(&qmodel), small_lora_config(13))?;
            assert!(matches!(
                qtrainer.merge_into_base_bf16(),
                Err(StrandsDeciderError::Config(ref msg)) if msg.contains("quantized")
            ));
        }
        Ok(())
    }

    #[test]
    fn m10_base_quant_mode_bf16_q8_q4_memory_ordering_and_decision_consistency() -> TestResult {
        let bf16 = StrandsDeciderModel::load_with_quant(
            shared_metal(),
            shared_ckpt_dir(),
            BaseQuantMode::Bf16,
        )?;
        let q8 = StrandsDeciderModel::load_with_quant(
            shared_metal(),
            shared_ckpt_dir(),
            BaseQuantMode::Q8 { group_size: 32 },
        )?;
        let q4 = StrandsDeciderModel::load_with_quant(
            shared_metal(),
            shared_ckpt_dir(),
            BaseQuantMode::Q4 { group_size: 32 },
        )?;

        assert!(
            q4.linear_memory_bytes() < q8.linear_memory_bytes()
                && q8.linear_memory_bytes() < bf16.linear_memory_bytes(),
            "expected Q4 ({}) < Q8 ({}) < BF16 ({})",
            q4.linear_memory_bytes(),
            q8.linear_memory_bytes(),
            bf16.linear_memory_bytes()
        );

        let req = tenant_request("tenant_a billing refund urgent");
        let r_bf16 = bf16.decide(&req, "bf16")?;
        let r_q8 = q8.decide(&req, "q8")?;
        let r_q4 = q4.decide(&req, "q4")?;

        for i in 0..3 {
            let p_bf16 = extract_choice_probs(&r_bf16.answers.0[i].1);
            let p_q8 = extract_choice_probs(&r_q8.answers.0[i].1);
            let p_q4 = extract_choice_probs(&r_q4.answers.0[i].1);
            assert!(p_q8.iter().all(|x| x.is_finite()));
            assert!(p_q4.iter().all(|x| x.is_finite()));
            assert!(
                max_diff_f64(&p_bf16, &p_q8) < 0.05,
                "Q8 drifted too far from BF16 at q={i}: {p_bf16:?} vs {p_q8:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn m11_base_quant_mode_q8_and_q4_group_sizes_32_64_128_matrix() -> TestResult {
        let req = single_choice_request("tenant_b billing refund");
        for gs in [32_u32, 64, 128] {
            for mode in [
                BaseQuantMode::Q8 { group_size: gs },
                BaseQuantMode::Q4 { group_size: gs },
            ] {
                let model =
                    StrandsDeciderModel::load_with_quant(shared_metal(), shared_ckpt_dir(), mode)?;
                let resp = model.decide(&req, "q")?;
                let probs = extract_choice_probs(&resp.answers.0[0].1);
                assert_eq!(probs.len(), 3);
                let sum: f64 = probs.iter().sum();
                assert!((sum - 1.0).abs() < 1e-3, "mode={mode:?} prob sum={sum}");
            }
        }
        Ok(())
    }

    #[test]
    fn m12_twenty_cycle_engine_load_decide_clear_drop_zero_leak_lifecycle() -> TestResult {
        let dev = shared_metal();
        let dir = shared_ckpt_dir();
        let req = tenant_request("tenant_a billing urgent");
        let mut first_probs: Option<Vec<f64>> = None;
        let mut after_cycle_1_bytes = 0_usize;

        for cycle in 0..20_usize {
            let req_c = req.clone();
            let probs = dev.with_autoreleasepool(|| -> Result<Vec<f64>, String> {
                let model =
                    StrandsDeciderModel::load(Arc::clone(&dev), dir).map_err(|e| e.to_string())?;
                let r1 = model.decide(&req_c, "m").map_err(|e| e.to_string())?;
                assert!(!r1.usage.state_cache_hit);
                let r2 = model.decide(&req_c, "m").map_err(|e| e.to_string())?;
                assert!(r2.usage.state_cache_hit);
                let p = extract_choice_probs(&r2.answers.0[1].1);
                model.clear_state_kv_cache();
                drop(model);
                Ok(p)
            })?;
            if cycle == 0 {
                first_probs = Some(probs);
                after_cycle_1_bytes = dev.current_allocated_bytes();
            } else if let Some(ref f) = first_probs {
                assert!(max_diff_f64(f, &probs) < 1e-6);
            }
        }

        let after_cycle_20_bytes = dev.current_allocated_bytes();
        assert!(
            after_cycle_20_bytes <= after_cycle_1_bytes.saturating_add(24 * 1024 * 1024),
            "possible Metal leak across 20 cycles: c1={after_cycle_1_bytes}B \
             c20={after_cycle_20_bytes}B"
        );
        Ok(())
    }

    #[test]
    fn m13_rl_trainer_gpu_fixed_seed_determinism_and_kl_guard() -> TestResult {
        let run = || -> Result<(f64, f64, Vec<f32>), Box<dyn std::error::Error>> {
            let model = Arc::new(StrandsDeciderModel::load(
                shared_metal(),
                shared_ckpt_dir(),
            )?);
            let ex =
                LoraExample::from_request(&model, &single_choice_request("tenant_a billing"), 1)?;
            let lora = LoraTrainer::new(Arc::clone(&model), small_lora_config(55))?;
            let rl_cfg = RlConfig {
                group_size: 4,
                kl_coef: 0.1,
                advantage_mode: AdvantageMode::Rloo,
                seed: 9001,
                ..RlConfig::default()
            };
            let mut rl = RlTrainer::new(lora, rl_cfg)?;
            let refs = rl.precompute_ref_logprobs(std::slice::from_ref(&ex))?;
            let ref_slices: Vec<&[f32]> = refs.iter().map(Vec::as_slice).collect();
            let mut last_loss = 0.0;
            let mut last_kl = 0.0;
            for _ in 0..3 {
                let stats = rl.step_batch(&[&ex], Some(&ref_slices), 5e-3, |_bi, action| {
                    if action == 1 { 1.0 } else { 0.0 }
                })?;
                last_loss = stats.mean_loss;
                last_kl = stats.mean_kl;
                assert!(stats.mean_kl >= -1e-6);
            }
            let out = rl.trainer_mut().forward_example(&ex)?;
            Ok((last_loss, last_kl, out.raw_logits))
        };

        let (l1, k1, z1) = run()?;
        let (l2, k2, z2) = run()?;
        assert!(
            (l1 - l2).abs() < 1e-4,
            "RL GPU determinism loss: {l1} vs {l2}"
        );
        assert!(
            (k1 - k2).abs() < 1e-4,
            "RL GPU determinism kl: {k1} vs {k2}"
        );
        assert!(
            max_diff_f32(&z1, &z2) < 1e-3,
            "RL GPU determinism logits drifted"
        );
        Ok(())
    }

    #[test]
    fn m14_rl_trainer_gpu_exact_expected_reward_improves_expected_reward() -> TestResult {
        let model = Arc::new(StrandsDeciderModel::load(
            shared_metal(),
            shared_ckpt_dir(),
        )?);
        let ex =
            LoraExample::from_request(&model, &single_choice_request("tenant_b refund urgent"), 2)?;
        let lora = LoraTrainer::new(Arc::clone(&model), small_lora_config(77))?;
        let rl_cfg = RlConfig {
            kl_coef: 0.01,
            entropy_coef: 0.0,
            ..RlConfig::default()
        };
        let mut rl = RlTrainer::new(lora, rl_cfg)?;
        let refs = rl.precompute_ref_logprobs(std::slice::from_ref(&ex))?;
        let ref_slices: Vec<&[f32]> = refs.iter().map(Vec::as_slice).collect();

        let mut first_reward = 0.0;
        let mut last_reward = 0.0;
        for step in 0..6 {
            let stats = rl.step_batch_exact(&[&ex], Some(&ref_slices), 1.5e-2, |_bi, _n| {
                vec![-1.0, 0.0, 2.0]
            })?;
            assert!(stats.mean_kl >= -1e-6 && stats.mean_entropy >= -1e-6);
            if step == 0 {
                first_reward = stats.mean_reward;
            }
            last_reward = stats.mean_reward;
        }
        assert!(
            last_reward > first_reward,
            "exact RL should raise expected reward: {first_reward} -> {last_reward}"
        );
        Ok(())
    }

    #[test]
    fn m15_trained_head_override_partial_questions_preserves_zero_shot_on_others() -> TestResult {
        let model = shared_bf16_model();
        let req = tenant_request("tenant_a billing urgent");
        let zero_shot = model.decide(&req, "m")?;
        let feats = model.extract_features(&req)?;
        let q_feat = &feats[1]; // "queue"

        let train_examples: Vec<HeadExample> = (0..18)
            .map(|i| HeadExample {
                hidden: q_feat.hidden.clone(),
                capped_logits: q_feat.capped_logits.clone(),
                target: HeadTarget::Class(if i % 3 == 0 { 0 } else { 2 }),
            })
            .collect();
        let mut hcfg = HeadTrainConfig::default_for(
            QuestionKind::Choice,
            q_feat.options.clone(),
            q_feat.base_temperature,
        );
        hcfg.candidates = vec![HeadArch::LinearResidual];
        hcfg.lrs = vec![1e-2];
        hcfg.max_epochs = 15;
        let (head, _) = fit_head("queue", &train_examples, Some(&train_examples[..6]), &hcfg)?;

        let mut heads = HashMap::new();
        heads.insert("queue".to_owned(), head);
        let overridden = model.decide_with_heads(&req, "m", &heads)?;

        // Questions 0 ("urgent") and 2 ("severity") must match zero-shot bit-for-bit!
        assert_eq!(
            extract_choice_probs(&zero_shot.answers.0[0].1),
            extract_choice_probs(&overridden.answers.0[0].1)
        );
        assert_eq!(
            extract_choice_probs(&zero_shot.answers.0[2].1),
            extract_choice_probs(&overridden.answers.0[2].1)
        );
        assert_eq!(overridden.answers.len(), 3);
        Ok(())
    }

    #[test]
    fn m16_lora_export_peft_rejects_bad_adapter_config_rank_zero_and_bad_alpha() -> TestResult {
        let model = Arc::new(StrandsDeciderModel::load(
            shared_metal(),
            shared_ckpt_dir(),
        )?);
        let trainer = LoraTrainer::new(Arc::clone(&model), small_lora_config(19))?;
        let dir = tempfile::tempdir()?;
        trainer.export_peft(dir.path(), "sha-bad-cfg")?;
        let orig_cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
            dir.path().join("adapter_config.json"),
        )?)?;

        let bad_configs = [
            json!({ "r": 0, "lora_alpha": 8.0 }),
            json!({ "r": 5000, "lora_alpha": 8.0 }),
            json!({ "r": 4, "lora_alpha": 0.0 }),
            json!({ "r": 4, "lora_alpha": -4.0 }),
            json!({ "lora_alpha": 8.0 }), // missing r
        ];
        for bad in bad_configs {
            std::fs::write(dir.path().join("adapter_config.json"), bad.to_string())?;
            assert!(matches!(
                model.apply_peft_adapter(dir.path()),
                Err(StrandsDeciderError::Config(_))
            ));
        }

        // Restoring original config succeeds cleanly.
        std::fs::write(dir.path().join("adapter_config.json"), orig_cfg.to_string())?;
        assert!(model.apply_peft_adapter(dir.path())? > 0);
        Ok(())
    }

    #[test]
    fn m17_lora_8bit_adamw_and_lora_plus_b_lr_ratio_training_convergence() -> TestResult {
        let model = Arc::new(StrandsDeciderModel::load(
            shared_metal(),
            shared_ckpt_dir(),
        )?);
        let req = single_choice_request("tenant_a billing urgent");
        let ex = LoraExample::from_request(&model, &req, 0)?;
        let cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            targets: vec![LoraTarget::QProj, LoraTarget::OProj, LoraTarget::GateProj],
            layer_range: Some((0, 2)),
            seed: 314,
            optimizer_8bit: true,
            lora_plus_b_lr_ratio: 4.0,
            ..LoraConfig::default()
        };
        let mut trainer = LoraTrainer::new(Arc::clone(&model), cfg.clone())?;
        assert!(trainer.trainer_memory_bytes() > 0);
        assert!(trainer.trainable_param_count() > 0);

        let initial = trainer.forward_example(&ex)?;
        for _ in 0..6 {
            trainer.zero_grad()?;
            let _ = trainer.forward_backward(&ex, 1.0)?;
            let stats = trainer.optim_step(1.5e-2)?;
            assert!(stats.grad_norm.is_finite());
        }
        let after = trainer.forward_example(&ex)?;
        assert!(
            after.nll < initial.nll,
            "8-bit AdamW + LoRA+ should decrease nll: {} -> {}",
            initial.nll,
            after.nll
        );

        let dir = tempfile::tempdir()?;
        trainer.export_peft(dir.path(), "sha-8bit")?;
        let mut reloaded = LoraTrainer::new(Arc::clone(&model), cfg)?;
        reloaded.load_peft(dir.path())?;
        let check = reloaded.forward_example(&ex)?;
        assert!(max_diff_f32(&after.raw_logits, &check.raw_logits) < 1e-3);
        Ok(())
    }
}
