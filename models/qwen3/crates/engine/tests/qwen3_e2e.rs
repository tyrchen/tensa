//! End-to-end synthetic Q4/Q8 Qwen3 GPU verification for `tensa-qwen3` (`clade:DES-509`).
//!
//! Exercises `BidirQwen3`, `CausalQwen3`, linear KV prefix caching, batch GPU `argmax` (PLD
//! verification), `LoraAdapter` mount/unmount, and `trim_memory()` full lifecycle closure.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::disallowed_methods
)]

use std::{collections::HashMap, fs, path::Path};

use half::f16;
use safetensors::{Dtype, tensor::TensorView};
use tensa_qwen3::{Qwen3Config, convert_bytes_to_f16};

fn build_synthetic_qwen3_dir(dir: &Path) {
    build_synthetic_qwen3_dir_with_bits(dir, 4);
}

fn build_synthetic_qwen3_dir_with_bits(dir: &Path, linear_bits: usize) {
    let vocab = 64usize;
    let hidden = 128usize;
    let inter = 256usize;
    let n_heads = 2usize;
    let n_kv = 1usize;
    let head_dim = 64usize;
    let group_size = 64usize;
    let n_layers = 2usize;

    let cfg = serde_json::json!({
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": true,
        "quantization": {
            "bits": linear_bits,
            "group_size": group_size,
            "embed_bits": 8
        }
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut seed = 0x1234_5678_9ABC_DEF0_u64;

    fn push_f16(
        owned: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        val_fn: &mut dyn FnMut(usize) -> f32,
    ) {
        let count: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(count * 2);
        for i in 0..count {
            bytes.extend_from_slice(&f16::from_f32(val_fn(i)).to_le_bytes());
        }
        owned.push((name, Dtype::F16, shape, bytes));
    }

    fn push_quant(
        owned: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        seed: &mut u64,
        group_size: usize,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        bits: usize,
    ) {
        let u32_per_row = (in_dim * bits) / 32;
        let groups = in_dim / group_size;
        let mut w_bytes = Vec::with_capacity(out_dim * u32_per_row * 4);
        for _ in 0..(out_dim * u32_per_row) {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let word = (*seed >> 32) as u32;
            w_bytes.extend_from_slice(&word.to_le_bytes());
        }
        owned.push((
            format!("{prefix}.weight"),
            Dtype::U32,
            vec![out_dim, u32_per_row],
            w_bytes,
        ));
        let scale_val = if bits == 8 { 0.002_f32 } else { 0.02_f32 };
        let bias_val = if bits == 8 { -0.25_f32 } else { -0.15_f32 };
        push_f16(
            owned,
            format!("{prefix}.scales"),
            vec![out_dim, groups],
            &mut |i| scale_val * (1.0 + ((i % 5) as f32) * 0.1),
        );
        push_f16(
            owned,
            format!("{prefix}.biases"),
            vec![out_dim, groups],
            &mut |i| bias_val + ((i % 7) as f32) * 0.01,
        );
    }

    push_quant(
        &mut owned,
        &mut seed,
        group_size,
        "model.embed_tokens",
        vocab,
        hidden,
        8,
    );
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;
    for l in 0..n_layers {
        let p = format!("model.layers.{l}");
        push_f16(
            &mut owned,
            format!("{p}.input_layernorm.weight"),
            vec![hidden],
            &mut |_| 1.0,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.self_attn.q_proj"),
            q_dim,
            hidden,
            linear_bits,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.self_attn.k_proj"),
            kv_dim,
            hidden,
            linear_bits,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.self_attn.v_proj"),
            kv_dim,
            hidden,
            linear_bits,
        );
        push_f16(
            &mut owned,
            format!("{p}.self_attn.q_norm.weight"),
            vec![head_dim],
            &mut |_| 1.0,
        );
        push_f16(
            &mut owned,
            format!("{p}.self_attn.k_norm.weight"),
            vec![head_dim],
            &mut |_| 1.0,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.self_attn.o_proj"),
            hidden,
            q_dim,
            linear_bits,
        );
        push_f16(
            &mut owned,
            format!("{p}.post_attention_layernorm.weight"),
            vec![hidden],
            &mut |_| 1.0,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.mlp.gate_proj"),
            inter,
            hidden,
            linear_bits,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.mlp.up_proj"),
            inter,
            hidden,
            linear_bits,
        );
        push_quant(
            &mut owned,
            &mut seed,
            group_size,
            &format!("{p}.mlp.down_proj"),
            hidden,
            inter,
            linear_bits,
        );
    }
    push_f16(
        &mut owned,
        "model.norm.weight".to_owned(),
        vec![hidden],
        &mut |_| 1.0,
    );

    let mut views: HashMap<&str, TensorView<'_>> = HashMap::with_capacity(owned.len());
    for (name, dtype, shape, bytes) in &owned {
        views.insert(
            name.as_str(),
            TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
        );
    }
    let data = safetensors::serialize(&views, None).unwrap();
    fs::write(dir.join("model.safetensors"), data).unwrap();

    // Also emit a non-zero Rank-4 LoRA covering q_proj, o_proj, gate_proj, and down_proj.
    let rank = 4usize;
    let mut lora_owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add_lora = |name: String, rows: usize, cols: usize, amp: f32| {
        let mut bytes = Vec::with_capacity(rows * cols * 2);
        for i in 0..(rows * cols) {
            let v = (((i % 11) as f32) - 5.0) * amp;
            bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        lora_owned.push((name, vec![rows, cols], bytes));
    };
    add_lora(
        "model.layers.0.self_attn.q_proj.lora_A".to_owned(),
        rank,
        hidden,
        0.04,
    );
    add_lora(
        "model.layers.0.self_attn.q_proj.lora_B".to_owned(),
        q_dim,
        rank,
        0.04,
    );
    add_lora(
        "model.layers.0.mlp.gate_proj.lora_A".to_owned(),
        rank,
        hidden,
        0.03,
    );
    add_lora(
        "model.layers.0.mlp.gate_proj.lora_B".to_owned(),
        inter,
        rank,
        0.03,
    );
    add_lora(
        "model.layers.1.self_attn.o_proj.lora_A".to_owned(),
        rank,
        q_dim,
        0.05,
    );
    add_lora(
        "model.layers.1.self_attn.o_proj.lora_B".to_owned(),
        hidden,
        rank,
        0.05,
    );

    let mut l_views: HashMap<&str, TensorView<'_>> = HashMap::with_capacity(lora_owned.len());
    for (name, shape, bytes) in &lora_owned {
        l_views.insert(
            name.as_str(),
            TensorView::new(Dtype::F16, shape.clone(), bytes).unwrap(),
        );
    }
    fs::write(
        dir.join("lora.safetensors"),
        safetensors::serialize(&l_views, None).unwrap(),
    )
    .unwrap();
}

#[test]
fn config_defaults_and_f16_conversion_guards_work_without_gpu() {
    let dir = tempfile::tempdir().unwrap();
    build_synthetic_qwen3_dir(dir.path());
    let cfg: Qwen3Config =
        serde_json::from_str(&fs::read_to_string(dir.path().join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg.vocab_size, 64);
    assert_eq!(cfg.effective_head_dim(), 64);
    assert_eq!(cfg.effective_quant().bits, 4);
    assert_eq!(cfg.effective_quant().embed_bits, Some(8));

    let f32_bytes: Vec<u8> = [1.5_f32, -2.25_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let f16_bytes = convert_bytes_to_f16("ok", Dtype::F32, &f32_bytes).unwrap();
    assert_eq!(f16_bytes.len(), 4);

    let overflow_bytes = 1e6_f32.to_le_bytes();
    assert!(convert_bytes_to_f16("overflow", Dtype::F32, &overflow_bytes).is_err());

    // Malformed packed weight width (`[128, 1]` U32 vs `[128, 4]` scales at 4-bit g=64) must fail.
    let bad_st = dir.path().join("bad_quant.safetensors");
    let w_bytes = vec![0u8; 128 * 4];
    let sb_bytes = vec![0u8; 128 * 4 * 2];
    let mut views = HashMap::new();
    views.insert(
        "proj.weight",
        TensorView::new(Dtype::U32, vec![128, 1], &w_bytes).unwrap(),
    );
    views.insert(
        "proj.scales",
        TensorView::new(Dtype::F16, vec![128, 4], &sb_bytes).unwrap(),
    );
    views.insert(
        "proj.biases",
        TensorView::new(Dtype::F16, vec![128, 4], &sb_bytes).unwrap(),
    );
    fs::write(&bad_st, safetensors::serialize(&views, None).unwrap()).unwrap();
    let repo = tensa_core::SafetensorsRepo::open_file(&bad_st).unwrap();
    let mut builder = tensa_core::UnifiedArenaBuilder::new();
    assert!(
        tensa_qwen3::plan_quant_linear(&mut builder, &repo, &["proj".to_owned()], 4, 64).is_err(),
        "incompatible packed weight width must be rejected before GPU dispatch"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn bidir_and_causal_qwen3_metal_e2e_prefix_pld_lora_and_lifecycle() {
    use tensa_qwen3::{BidirQwen3, CausalQwen3};

    if tensa_metal::MetalContext::new().is_err() {
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    build_synthetic_qwen3_dir(dir.path());

    // 1. BidirQwen3 forward, sensitivity, bounds check, and trim_memory closure
    let mut bidir = BidirQwen3::load_metal(dir.path(), None, 32).unwrap();
    assert!(bidir.forward_hidden_f32(&[]).unwrap().is_empty());
    let h1 = bidir.forward_hidden_f32(&[1, 5, 9, 12]).unwrap();
    assert_eq!(h1.len(), 4 * 128);
    assert!(h1.iter().all(|v| v.is_finite()));
    let h2 = bidir.forward_hidden_f32(&[1, 5, 9, 13]).unwrap();
    assert_ne!(h1, h2);

    bidir.trim_memory();
    let h1_after_trim = bidir.forward_hidden_f32(&[1, 5, 9, 12]).unwrap();
    assert_eq!(
        h1, h1_after_trim,
        "trim_memory must preserve bit-exact output"
    );

    // 2. CausalQwen3 cold forward vs linear KV prefix reuse
    let mut causal = CausalQwen3::load_metal(dir.path(), 64).unwrap();
    assert!(
        causal
            .score_candidate_after_prefix(0, &[1], &[], 0.0)
            .is_err(),
        "scoring without initialized prefix logits must fail fast"
    );

    let seq = [2u32, 7, 15, 23, 31];
    let cold_last = causal.forward_last_logits(&seq, 0).unwrap();
    assert_eq!(cold_last.len(), 64);
    assert!(cold_last.iter().all(|v| v.is_finite()));

    // Prefix cache reuse: ensure `[2, 7, 15, 23]` then step `[31]` at pos 4.
    let prefix_logits = causal
        .ensure_prefix_with_logits(&seq[..4])
        .unwrap()
        .to_vec();
    assert_eq!(prefix_logits.len(), 64);
    assert_eq!(causal.checkout_prefix_lcp(&seq, 1), 4);
    let cached_last = causal.forward_last_logits(&seq[4..], 4).unwrap();
    // BF16 has 7 mantissa bits (1 ULP = 2^-7 * |x| ≈ 0.78% relative), so multi-token prefill
    // vs single-token decode can differ by 1-2 BF16 ULPs.
    for (i, (&a, &b)) in cold_last.iter().zip(cached_last.iter()).enumerate() {
        let tol = 2e-2 * a.abs().max(b.abs()).max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "KV prefix reuse mismatch at vocab {i}: cold={a} cached={b} (tol={tol})"
        );
    }

    // 3. Batch GPU argmax (`forward_argmax_seq`) vs per-token `forward_last_logits`
    let batch_argmax = causal.forward_argmax_seq(&seq, 0).unwrap();
    assert_eq!(batch_argmax.len(), seq.len());
    for pos in 0..seq.len() {
        let step_logits = causal.forward_last_logits(&seq[..=pos], 0).unwrap();
        let cpu_argmax = step_logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx as u32)
            .unwrap();
        assert_eq!(
            batch_argmax[pos], cpu_argmax,
            "batch GPU argmax mismatch at pos {pos}"
        );
    }

    // 4. Candidate scoring after cached prefix (with and without closure bonus)
    let _ = causal.ensure_prefix_with_logits(&seq[..3]).unwrap();
    let score_plain = causal
        .score_candidate_after_prefix(3, &[23, 31], &[], 0.0)
        .unwrap();
    let score_closed = causal
        .score_candidate_after_prefix(3, &[23, 31], &[0, 1], 0.5)
        .unwrap();
    assert!(score_plain.is_finite() && score_plain < 0.0);
    assert!(score_closed.is_finite() && score_closed < score_plain);

    // 5. LoRA mount changes logits; unmount restores exact base logits
    causal
        .mount_lora("test-lora", &dir.path().join("lora.safetensors"), 2.0)
        .unwrap();
    assert_eq!(causal.checkout_prefix_lcp(&seq, 1), 0);
    let lora_last = causal.forward_last_logits(&seq, 0).unwrap();
    assert!(lora_last.iter().all(|v| v.is_finite()));
    let max_diff = cold_last
        .iter()
        .zip(lora_last.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff > 1e-3, "mounted LoRA should alter output logits");

    causal.unmount_lora();
    let restored_last = causal.forward_last_logits(&seq, 0).unwrap();
    assert_eq!(
        cold_last, restored_last,
        "unmount_lora must restore exact base logits"
    );

    // 6. Overwriting cached KV slots via forward_last_logits must invalidate stale prefix metadata
    let prefix_a = [2u32, 7, 15];
    let prefix_b = [9u32, 18, 27];
    let _ = causal.ensure_prefix_with_logits(&prefix_a).unwrap();
    let _ = causal.forward_last_logits(&prefix_b, 0).unwrap();
    assert_eq!(
        causal.checkout_prefix_lcp(&prefix_a, 1),
        0,
        "overwriting pos 0 must invalidate cached prefix A"
    );
    let _ = causal.ensure_prefix_with_logits(&prefix_a).unwrap();
    let after_a_restored = causal.forward_last_logits(&[23, 31], 3).unwrap();
    for (i, (&a, &b)) in cold_last.iter().zip(after_a_restored.iter()).enumerate() {
        let tol = 2e-2 * a.abs().max(b.abs()).max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "restored prefix A KV mismatch at vocab {i}: cold={a} got={b} (tol={tol})"
        );
    }

    // 7. trim_memory clears KV/arena and cleanly recovers on next call
    causal.trim_memory();
    assert_eq!(causal.checkout_prefix_lcp(&seq, 1), 0);
    let post_trim = causal.forward_last_logits(&seq, 0).unwrap();
    assert_eq!(cold_last, post_trim);

    // 8. 8-bit linear weights must use unfused gate/up + swiglu_interleaved cleanly (m=1 & m>1)
    let dir8 = tempfile::tempdir().unwrap();
    build_synthetic_qwen3_dir_with_bits(dir8.path(), 8);
    let mut bidir8 = BidirQwen3::load_metal(dir8.path(), None, 32).unwrap();
    let h8 = bidir8.forward_hidden_f32(&[1, 2, 3]).unwrap();
    assert_eq!(h8.len(), 3 * 128);
    assert!(h8.iter().all(|v| v.is_finite()));
    let mut causal8 = CausalQwen3::load_metal(dir8.path(), 64).unwrap();
    let l8_single = causal8.forward_last_logits(&[4], 0).unwrap();
    let l8_multi = causal8.forward_last_logits(&[4, 5, 6], 0).unwrap();
    assert!(l8_single.iter().all(|v| v.is_finite()));
    assert!(l8_multi.iter().all(|v| v.is_finite()));

    // 9. Overflowing start_pos must return Err without panicking or corrupting cached KV
    let _ = causal.ensure_prefix_with_logits(&prefix_a).unwrap();
    assert!(causal.forward_last_logits(&[1], usize::MAX).is_err());
    assert!(causal.forward_argmax_seq(&[1], usize::MAX).is_err());
    assert_eq!(causal.checkout_prefix_lcp(&seq, 1), prefix_a.len());

    // 10. Mounting a LoRA with mismatched projection dimensions must be rejected cleanly
    let bad_lora_path = dir.path().join("bad_lora.safetensors");
    let bad_a: Vec<u8> = vec![0u8; 4 * 256 * 2];
    let bad_b: Vec<u8> = vec![0u8; 128 * 4 * 2];
    let mut bad_views = HashMap::new();
    bad_views.insert(
        "model.layers.0.self_attn.q_proj.lora_A.weight",
        TensorView::new(Dtype::F16, vec![4, 256], &bad_a).unwrap(),
    );
    bad_views.insert(
        "model.layers.0.self_attn.q_proj.lora_B.weight",
        TensorView::new(Dtype::F16, vec![128, 4], &bad_b).unwrap(),
    );
    fs::write(
        &bad_lora_path,
        safetensors::serialize(&bad_views, None).unwrap(),
    )
    .unwrap();
    assert!(
        causal.mount_lora("bad-lora", &bad_lora_path, 1.0).is_err(),
        "mismatched LoRA dimensions must fail validation before mounting"
    );

    // 11. Config-vs-safetensors architecture mismatch must be rejected on load
    let bad_cfg_dir = tempfile::tempdir().unwrap();
    build_synthetic_qwen3_dir(bad_cfg_dir.path());
    let orig_cfg = fs::read_to_string(bad_cfg_dir.path().join("config.json")).unwrap();
    let mismatch_cfg = orig_cfg.replace("\"hidden_size\": 128", "\"hidden_size\": 256");
    fs::write(bad_cfg_dir.path().join("config.json"), mismatch_cfg).unwrap();
    assert!(
        CausalQwen3::load_metal(bad_cfg_dir.path(), 64).is_err(),
        "config.json hidden_size mismatch must be rejected on load"
    );
}
