//! Orthogonal end-to-end integration tests for `wan-umt5` (`clade:VP-50`, Domain D36).
//!
//! Covers bidirectional relative position bucketing (exact linear region, logarithmic monotonicity,
//! custom bucket/distance configs), relative bias matrix invariants (single-token, head isolation,
//! diagonal constancy, directional asymmetry, empty sequence) on CPU, plus macOS Metal GPU tests
//! for `WanUmt5Encoder::load` error paths, `encoder.embed_tokens.weight` F32 alias loading,
//! whitespace normalization & EOS deduplication, truncation at `max_seq_len`, empty prompt
//! encoding, 2-layer sharded BF16 parity, exact zero-padding determinism, and VRAM reclamation.

#![forbid(unsafe_code)]

use tensa_wan::umt5::{build_umt5_rel_pos_bias, umt5_relative_position_bucket};

// ============================================================================
// 1. Cross-Platform CPU Relative Position Bucket & Bias Tests (7 tests)
// ============================================================================

#[test]
fn e2e_umt5_bucket_exact_linear_region_both_directions() {
    // num_buckets=32 -> half=16, max_exact=8.
    // Negative distances -7..=0 map 1-to-1 to 7..=0; positive 1..=7 map 1-to-1 to 17..=23.
    for d in 0..8i32 {
        assert_eq!(umt5_relative_position_bucket(-d, 32, 128), d as usize);
    }
    for d in 1..8i32 {
        assert_eq!(umt5_relative_position_bucket(d, 32, 128), 16 + d as usize);
    }
}

#[test]
fn e2e_umt5_bucket_logarithmic_monotonicity_and_range_bounds() {
    let mut prev_neg = 0usize;
    let mut prev_pos = 16usize;
    for d in 1..=1000i32 {
        let bn = umt5_relative_position_bucket(-d, 32, 128);
        let bp = umt5_relative_position_bucket(d, 32, 128);
        assert!(bn >= prev_neg && bn < 16, "neg non-monotone at d={d}: {bn}");
        assert!(
            bp >= prev_pos && (17..32).contains(&bp),
            "pos non-monotone at d={d}: {bp}"
        );
        prev_neg = bn;
        prev_pos = bp;
    }
    assert_eq!(prev_neg, 15);
    assert_eq!(prev_pos, 31);
}

#[test]
fn e2e_umt5_bucket_custom_small_buckets_and_max_distance() {
    // num_buckets=16, max_distance=64 -> half=8, max_exact=4.
    assert_eq!(umt5_relative_position_bucket(0, 16, 64), 0);
    assert_eq!(umt5_relative_position_bucket(-3, 16, 64), 3);
    assert_eq!(umt5_relative_position_bucket(3, 16, 64), 11);
    assert_eq!(umt5_relative_position_bucket(-500, 16, 64), 7);
    assert_eq!(umt5_relative_position_bucket(500, 16, 64), 15);

    // num_buckets=8, max_distance=16 -> half=4, max_exact=2.
    assert_eq!(umt5_relative_position_bucket(-1, 8, 16), 1);
    assert_eq!(umt5_relative_position_bucket(1, 8, 16), 5);
    assert_eq!(umt5_relative_position_bucket(-100, 8, 16), 3);
    assert_eq!(umt5_relative_position_bucket(100, 8, 16), 7);
}

#[test]
fn e2e_umt5_rel_pos_bias_single_token_uses_only_bucket_zero() {
    let (num_buckets, num_heads) = (32usize, 6usize);
    let mut table = vec![99.0_f32; num_buckets * num_heads];
    for (h, slot) in table.iter_mut().enumerate().take(num_heads) {
        *slot = (h as f32 + 1.0) * 0.25;
    }
    let bias = build_umt5_rel_pos_bias(&table, 1, num_heads, num_buckets, 128);
    assert_eq!(bias.len(), num_heads);
    for h in 0..num_heads {
        assert_eq!(bias[h], table[h]);
    }
}

#[test]
fn e2e_umt5_rel_pos_bias_head_isolation_and_diagonal_constancy() {
    let (num_buckets, num_heads, seq_len) = (32usize, 4usize, 7usize);
    let mut table = vec![0.0_f32; num_buckets * num_heads];
    for b in 0..num_buckets {
        for h in 0..num_heads {
            table[b * num_heads + h] = (h as f32) * 100.0 + (b as f32);
        }
    }
    let bias = build_umt5_rel_pos_bias(&table, seq_len, num_heads, num_buckets, 128);
    for h in 0..num_heads {
        let base = (h as f32) * 100.0;
        for qi in 0..seq_len {
            // Main diagonal always uses bucket 0 for head h.
            assert_eq!(bias[(h * seq_len + qi) * seq_len + qi], base);
            for ki in 0..seq_len {
                let v = bias[(h * seq_len + qi) * seq_len + ki];
                assert!(
                    v >= base && v < base + (num_buckets as f32),
                    "head leakage detected at h={h}, qi={qi}, ki={ki}: {v}"
                );
            }
        }
    }
}

#[test]
fn e2e_umt5_rel_pos_bias_directional_asymmetry_transpose_check() {
    let (num_buckets, num_heads, seq_len) = (32usize, 2usize, 5usize);
    let mut table = vec![0.0_f32; num_buckets * num_heads];
    // Negative buckets [0..16) -> negative values; positive buckets [16..32) -> positive values.
    for b in 0..num_buckets {
        let val = if b < 16 { -(b as f32) - 1.0 } else { b as f32 };
        for h in 0..num_heads {
            table[b * num_heads + h] = val;
        }
    }
    let bias = build_umt5_rel_pos_bias(&table, seq_len, num_heads, num_buckets, 128);
    for h in 0..num_heads {
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                // key > query (j - i > 0) is positive; key < query (i - j < 0) is negative.
                let forward = bias[(h * seq_len + i) * seq_len + j];
                let backward = bias[(h * seq_len + j) * seq_len + i];
                assert!(forward > 0.0 && backward < 0.0);
                assert_ne!(forward, backward);
            }
        }
    }
}

#[test]
fn e2e_umt5_rel_pos_bias_empty_seq_len_zero() {
    let table = vec![0.0_f32; 32 * 4];
    let bias = build_umt5_rel_pos_bias(&table, 0, 4, 32, 128);
    assert!(bias.is_empty());
}

// ============================================================================
// 2. macOS Metal GPU UMT5 Encoder End-to-End Tests (8 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        collections::BTreeMap,
        path::Path,
        sync::{Arc, RwLock},
    };

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::tempdir;
    use tensa_core::{Backend, quantize_f32_to_f8e4m3_per_tensor};
    use tensa_wan::{
        core::{ActiveBackend, WanError, WanGpu, WanUmt5Config},
        umt5::WanUmt5Encoder,
    };

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    struct OwnedTensor {
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * scale
            })
            .collect()
    }

    fn f32_t(shape: Vec<usize>, vals: &[f32]) -> OwnedTensor {
        OwnedTensor {
            dtype: Dtype::F32,
            shape,
            bytes: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn bf16_t(shape: Vec<usize>, vals: &[f32]) -> OwnedTensor {
        OwnedTensor {
            dtype: Dtype::BF16,
            shape,
            bytes: vals
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect(),
        }
    }

    fn add_linear(
        map: &mut BTreeMap<String, OwnedTensor>,
        prefix: &str,
        out_f: usize,
        in_f: usize,
        w_f32: &[f32],
        use_fp8: bool,
    ) {
        if use_fp8 {
            let (q, scale) = quantize_f32_to_f8e4m3_per_tensor(w_f32);
            map.insert(
                format!("{prefix}.weight"),
                OwnedTensor {
                    dtype: Dtype::F8_E4M3,
                    shape: vec![out_f, in_f],
                    bytes: q,
                },
            );
            map.insert(format!("{prefix}.scale_weight"), f32_t(vec![], &[scale]));
        } else {
            map.insert(format!("{prefix}.weight"), bf16_t(vec![out_f, in_f], w_f32));
        }
    }

    fn build_umt5_tensors(
        cfg: &WanUmt5Config,
        embed_key: &str,
        embed_f32: bool,
        use_fp8: bool,
    ) -> BTreeMap<String, OwnedTensor> {
        let (d, dff) = (cfg.d_model, cfg.d_ff);
        let mut t = BTreeMap::new();
        let emb_vals = det_vec(100, cfg.vocab_size * d, 0.5);
        t.insert(
            embed_key.to_owned(),
            if embed_f32 {
                f32_t(vec![cfg.vocab_size, d], &emb_vals)
            } else {
                bf16_t(vec![cfg.vocab_size, d], &emb_vals)
            },
        );
        let ones = vec![1.0_f32; d];
        for layer in 0..cfg.num_layers {
            let ls = (layer as u64) * 50;
            let p = format!("encoder.block.{layer}");
            t.insert(
                format!("{p}.layer.0.layer_norm.weight"),
                bf16_t(vec![d], &ones),
            );
            for (idx, sub) in ["q", "k", "v", "o"].iter().enumerate() {
                add_linear(
                    &mut t,
                    &format!("{p}.layer.0.SelfAttention.{sub}"),
                    d,
                    d,
                    &det_vec(200 + ls + idx as u64, d * d, 0.08),
                    use_fp8,
                );
            }
            t.insert(
                format!("{p}.layer.0.SelfAttention.relative_attention_bias.weight"),
                bf16_t(
                    vec![cfg.relative_attention_num_buckets, cfg.num_heads],
                    &det_vec(
                        210 + ls,
                        cfg.relative_attention_num_buckets * cfg.num_heads,
                        0.15,
                    ),
                ),
            );
            t.insert(
                format!("{p}.layer.1.layer_norm.weight"),
                bf16_t(vec![d], &ones),
            );
            add_linear(
                &mut t,
                &format!("{p}.layer.1.DenseReluDense.wi_0"),
                dff,
                d,
                &det_vec(220 + ls, dff * d, 0.08),
                use_fp8,
            );
            add_linear(
                &mut t,
                &format!("{p}.layer.1.DenseReluDense.wi_1"),
                dff,
                d,
                &det_vec(221 + ls, dff * d, 0.08),
                use_fp8,
            );
            add_linear(
                &mut t,
                &format!("{p}.layer.1.DenseReluDense.wo"),
                d,
                dff,
                &det_vec(222 + ls, d * dff, 0.08),
                use_fp8,
            );
        }
        t.insert(
            "encoder.final_layer_norm.weight".to_owned(),
            bf16_t(vec![d], &ones),
        );
        t
    }

    fn write_st(path: &Path, tensors: &BTreeMap<String, OwnedTensor>) -> TestResult {
        let mut views = Vec::with_capacity(tensors.len());
        for (k, v) in tensors {
            views.push((
                k.as_str(),
                TensorView::new(v.dtype, v.shape.clone(), &v.bytes)?,
            ));
        }
        safetensors::serialize_to_file(views, None, path)?;
        Ok(())
    }

    #[allow(clippy::disallowed_methods)]
    fn write_tokenizer(path: &Path) -> TestResult {
        let tok_json = r#"{
          "version": "1.0", "truncation": null, "padding": null,
          "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
          ],
          "normalizer": null,
          "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": null, "decoder": null,
          "model": {
            "type": "WordLevel",
            "vocab": {
              "<pad>": 0, "</s>": 1, "ocean": 2, "waves": 3, "forest": 4,
              "golden": 5, "sunset": 6, "mountain": 7, "river": 8, "wind": 9
            },
            "unk_token": "<pad>"
          }
        }"#;
        std::fs::write(path, tok_json)?;
        Ok(())
    }

    fn tiny_cfg(num_layers: usize, max_seq_len: usize) -> WanUmt5Config {
        WanUmt5Config {
            vocab_size: 16,
            d_model: 32,
            d_ff: 64,
            num_heads: 2,
            d_kv: 16,
            num_layers,
            relative_attention_num_buckets: 32,
            relative_attention_max_distance: 128,
            layer_norm_epsilon: 1e-6,
            max_seq_len,
            eos_token_id: 1,
            pad_token_id: 0,
        }
    }

    static VRAM_GATE: RwLock<()> = RwLock::new(());

    fn open_gpu() -> Result<(Arc<ActiveBackend>, WanGpu), Box<dyn std::error::Error>> {
        let backend = Arc::new(ActiveBackend::open()?);
        let gpu = WanGpu::from_shared(Arc::clone(&backend))?;
        Ok((backend, gpu))
    }

    #[test]
    fn e2e_metal_umt5_load_rejects_bad_tokenizer_and_missing_embed() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(1, 8);
        let dir = tempdir()?;

        let ckpt = dir.path().join("umt5.safetensors");
        write_st(
            &ckpt,
            &build_umt5_tensors(&cfg, "shared.weight", false, true),
        )?;

        // Missing tokenizer path -> WanError::Tokenizer
        let res_no_tok = WanUmt5Encoder::load(
            &gpu,
            cfg.clone(),
            std::slice::from_ref(&ckpt),
            &dir.path().join("missing_tok.json"),
        );
        assert!(matches!(res_no_tok, Err(WanError::Tokenizer(_))));

        // Corrupt tokenizer JSON -> WanError::Tokenizer
        let bad_tok = dir.path().join("bad_tok.json");
        #[allow(clippy::disallowed_methods)]
        std::fs::write(&bad_tok, "{not valid json")?;
        let res_bad_tok =
            WanUmt5Encoder::load(&gpu, cfg.clone(), std::slice::from_ref(&ckpt), &bad_tok);
        assert!(matches!(res_bad_tok, Err(WanError::Tokenizer(_))));

        // Missing embedding key -> WanError::Weight
        let good_tok = dir.path().join("tok.json");
        write_tokenizer(&good_tok)?;
        let mut no_embed = build_umt5_tensors(&cfg, "shared.weight", false, true);
        no_embed.remove("shared.weight");
        let no_embed_path = dir.path().join("no_embed.safetensors");
        write_st(&no_embed_path, &no_embed)?;
        let res_no_embed = WanUmt5Encoder::load(&gpu, cfg, &[no_embed_path], &good_tok);
        assert!(matches!(res_no_embed, Err(WanError::Weight(_))));
        Ok(())
    }

    #[test]
    fn e2e_metal_umt5_load_encoder_embed_tokens_alias_and_f32_embedding() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(1, 8);
        let dir = tempdir()?;
        let tok = dir.path().join("tok.json");
        write_tokenizer(&tok)?;

        let p_shared = dir.path().join("shared_bf16.safetensors");
        let p_alias = dir.path().join("alias_f32.safetensors");
        write_st(
            &p_shared,
            &build_umt5_tensors(&cfg, "shared.weight", false, true),
        )?;
        write_st(
            &p_alias,
            &build_umt5_tensors(&cfg, "encoder.embed_tokens.weight", true, true),
        )?;

        let enc_a = WanUmt5Encoder::load(&gpu, cfg.clone(), &[p_shared], &tok)?;
        let enc_b = WanUmt5Encoder::load(&gpu, cfg.clone(), &[p_alias], &tok)?;

        let buf_a = enc_a.encode(&gpu, "golden sunset")?;
        let buf_b = enc_b.encode(&gpu, "golden sunset")?;
        let out_a = gpu.read_bf16_as_f32(&buf_a, cfg.max_seq_len * cfg.d_model)?;
        let out_b = gpu.read_bf16_as_f32(&buf_b, cfg.max_seq_len * cfg.d_model)?;
        assert_eq!(out_a, out_b);
        Ok(())
    }

    #[test]
    fn e2e_metal_umt5_tokenize_whitespace_normalization_and_eos_dedup() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(1, 10);
        let dir = tempdir()?;
        let tok = dir.path().join("tok.json");
        write_tokenizer(&tok)?;
        let ckpt = dir.path().join("umt5.safetensors");
        write_st(
            &ckpt,
            &build_umt5_tensors(&cfg, "shared.weight", false, true),
        )?;
        let enc = WanUmt5Encoder::load(&gpu, cfg, &[ckpt], &tok)?;

        let clean = enc.tokenize("ocean waves")?;
        let messy = enc.tokenize("   ocean\t\n   waves   ")?;
        assert_eq!(clean, messy);
        assert_eq!(clean, vec![2, 3, 1]);

        // Already ending with </s> must NOT double-append EOS!
        let with_eos = enc.tokenize("ocean waves </s>")?;
        assert_eq!(with_eos, vec![2, 3, 1]);
        Ok(())
    }

    #[test]
    fn e2e_metal_umt5_tokenize_truncation_at_max_seq_len_preserves_eos() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(1, 4);
        let dir = tempdir()?;
        let tok = dir.path().join("tok.json");
        write_tokenizer(&tok)?;
        let ckpt = dir.path().join("umt5.safetensors");
        write_st(
            &ckpt,
            &build_umt5_tensors(&cfg, "shared.weight", false, true),
        )?;
        let enc = WanUmt5Encoder::load(&gpu, cfg.clone(), &[ckpt], &tok)?;

        // Exactly max_seq_len words (4) without EOS -> last token replaced with EOS.
        let exact = enc.tokenize("ocean waves forest golden")?;
        assert_eq!(exact.len(), 4);
        assert_eq!(exact, vec![2, 3, 4, 1]);

        // Longer than max_seq_len (7 words) -> truncated to 4 ending with EOS.
        let long = enc.tokenize("ocean waves forest golden sunset mountain river")?;
        assert_eq!(long.len(), 4);
        assert_eq!(long, vec![2, 3, 4, 1]);

        // Encoding a truncated full-length prompt fills all max_seq_len positions cleanly.
        let buf = enc.encode(&gpu, "ocean waves forest golden sunset mountain river")?;
        let out = gpu.read_bf16_as_f32(&buf, cfg.max_seq_len * cfg.d_model)?;
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v != 0.0));
        Ok(())
    }

    #[test]
    fn e2e_metal_umt5_tokenize_and_encode_empty_and_whitespace_prompt() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(1, 6);
        let dir = tempdir()?;
        let tok = dir.path().join("tok.json");
        write_tokenizer(&tok)?;
        let ckpt = dir.path().join("umt5.safetensors");
        write_st(
            &ckpt,
            &build_umt5_tensors(&cfg, "shared.weight", false, true),
        )?;
        let enc = WanUmt5Encoder::load(&gpu, cfg.clone(), &[ckpt], &tok)?;

        assert_eq!(enc.tokenize("")?, vec![1]);
        assert_eq!(enc.tokenize("   \t\n  ")?, vec![1]);

        let buf = enc.encode(&gpu, "")?;
        let out = gpu.read_bf16_as_f32(&buf, cfg.max_seq_len * cfg.d_model)?;
        assert!(out[..cfg.d_model].iter().all(|v| v.is_finite()));
        assert!(out[..cfg.d_model].iter().any(|&v| v != 0.0));
        // Positions 1..max_seq_len must be exact zero padding.
        assert!(out[cfg.d_model..].iter().all(|&v| v == 0.0));
        Ok(())
    }

    #[test]
    fn e2e_metal_umt5_multi_layer_bf16_sharded_checkpoint_parity() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(2, 8);
        let all = build_umt5_tensors(&cfg, "shared.weight", false, false);
        let dir = tempdir()?;
        let tok = dir.path().join("tok.json");
        write_tokenizer(&tok)?;

        let single = dir.path().join("single.safetensors");
        write_st(&single, &all)?;

        let mut s0 = BTreeMap::new();
        let mut s1 = BTreeMap::new();
        for (idx, (k, v)) in all.into_iter().enumerate() {
            if idx % 2 == 0 {
                s0.insert(k, v);
            } else {
                s1.insert(k, v);
            }
        }
        let p0 = dir.path().join("s0.safetensors");
        let p1 = dir.path().join("s1.safetensors");
        write_st(&p0, &s0)?;
        write_st(&p1, &s1)?;

        let enc_single = WanUmt5Encoder::load(&gpu, cfg.clone(), &[single], &tok)?;
        let enc_sharded = WanUmt5Encoder::load(&gpu, cfg.clone(), &[p0, p1], &tok)?;
        assert!(enc_sharded.gpu_memory_bytes() > 0);
        assert_eq!(
            enc_single.gpu_memory_bytes(),
            enc_sharded.gpu_memory_bytes()
        );
        assert!(!format!("{enc_sharded:?}").is_empty());

        let y_s = gpu.read_bf16_as_f32(
            &enc_single.encode(&gpu, "mountain river wind")?,
            cfg.max_seq_len * cfg.d_model,
        )?;
        let y_m = gpu.read_bf16_as_f32(
            &enc_sharded.encode(&gpu, "mountain river wind")?,
            cfg.max_seq_len * cfg.d_model,
        )?;
        assert_eq!(y_s, y_m);
        Ok(())
    }

    #[test]
    fn e2e_metal_umt5_encode_determinism_and_padding_boundary_across_lengths() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (_, gpu) = open_gpu()?;
        let cfg = tiny_cfg(1, 8);
        let dir = tempdir()?;
        let tok = dir.path().join("tok.json");
        write_tokenizer(&tok)?;
        let ckpt = dir.path().join("umt5.safetensors");
        write_st(
            &ckpt,
            &build_umt5_tensors(&cfg, "shared.weight", false, true),
        )?;
        let enc = WanUmt5Encoder::load(&gpu, cfg.clone(), &[ckpt], &tok)?;

        for (prompt, active_tokens) in [
            ("wind", 2usize),
            ("ocean waves sunset", 4usize),
            ("ocean waves forest golden sunset mountain river", 8usize),
        ] {
            let b1 = enc.encode(&gpu, prompt)?;
            let b2 = enc.encode(&gpu, prompt)?;
            let v1 = gpu.read_bf16_as_f32(&b1, cfg.max_seq_len * cfg.d_model)?;
            let v2 = gpu.read_bf16_as_f32(&b2, cfg.max_seq_len * cfg.d_model)?;
            assert_eq!(v1, v2);
            assert!(v1[..active_tokens * cfg.d_model].iter().any(|&v| v != 0.0));
            assert!(v1[active_tokens * cfg.d_model..].iter().all(|&v| v == 0.0));
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_umt5_gpu_memory_reclamation_on_drop() -> TestResult {
        let _exclusive = VRAM_GATE.write().map_err(|e| e.to_string())?;
        let (backend, gpu) = open_gpu()?;
        let cfg = tiny_cfg(2, 8);
        let dir = tempdir()?;
        let tok = dir.path().join("tok.json");
        write_tokenizer(&tok)?;
        let ckpt = dir.path().join("umt5.safetensors");
        write_st(
            &ckpt,
            &build_umt5_tensors(&cfg, "shared.weight", false, false),
        )?;

        let before = backend.current_allocated_bytes();
        {
            let enc = WanUmt5Encoder::load(&gpu, cfg.clone(), &[ckpt], &tok)?;
            assert!(enc.gpu_memory_bytes() > 0);
            let out = enc.encode(&gpu, "golden ocean waves")?;
            let vals = gpu.read_bf16_as_f32(&out, cfg.max_seq_len * cfg.d_model)?;
            assert!(vals.iter().all(|v| v.is_finite()));
        }
        let after = backend.current_allocated_bytes();
        assert!(
            after <= before + 2 * 1024 * 1024,
            "WanUmt5Encoder GPU memory leaked: before={before}, after={after}"
        );
        Ok(())
    }
}
