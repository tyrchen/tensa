//! Orthogonal E2E tests for Inference P0 Nemotron-H optimizations:
//! 1. Mamba-2 SSM state quantization (`Fp32` / `Fp16` / `Int8PerRow`) across 16-step `B=1` decode
//!    (exercising in-place conv1d + `devpos`/`devlen` attention + fused post-MoE) vs CPU oracle.
//! 2. Prefix-cache GPU D2D & Host snapshot/restore roundtrip for `Fp32`, `Fp16`, and `Int8PerRow`.
//! 3. `MAX_BATCH_DECODE == 32` batched decode across all 3 SSM state precisions.
//! 4. Load-time `lm_head` (`Q8`/`Q4`) & `attn_proj` (`Q8`) quantization parity on BF16 and NVFP4.
//! 5. Solo 1-step async overlap (`submit_decode_{greedy,topk}_async` + `finish_decode_*`) parity.
#![cfg(any(target_os = "macos", target_os = "ios", feature = "cuda"))]
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use half::bf16;
use nemotron_conformance::reference::{NemotronRefCache, NemotronRefLayer, NemotronRefModel};
use safetensors::{Dtype, tensor::TensorView};
#[cfg(feature = "cuda")]
use tensa_cuda::CudaContext as TestBackend;
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
use tensa_metal::MetalContext as TestBackend;
use tensa_nemotron::{
    LoadTimeQuantBits, MAX_BATCH_DECODE, NemotronBackend as _, NemotronCache, NemotronConfig,
    NemotronEngine, NemotronKvPrecision, NemotronPrefixCache, PREFILL_CHUNK_SIZE,
    SsmStatePrecision, load_nemotron_weights,
};

fn try_new_test_dev() -> Option<Arc<TestBackend>> {
    #[cfg(feature = "cuda")]
    {
        match TestBackend::with_ordinal(0) {
            Ok(ctx) => Some(Arc::new(ctx)),
            Err(tensa_core::BackendError::NoDevice) => None,
            Err(err) => panic!("unexpected CudaContext error: {err}"),
        }
    }
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    {
        Some(Arc::new(TestBackend::new().expect("MetalContext")))
    }
}

fn small_hybrid_config_json(extra_json: &str) -> String {
    format!(
        r#"{{
  "model_type": "nemotron_h",
  "architectures": ["NemotronHForCausalLM"],
  "vocab_size": 128,
  "hidden_size": 128,
  "num_hidden_layers": 5,
  "hybrid_override_pattern": "MEM*E",
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 32,
  "intermediate_size": 128,
  "moe_intermediate_size": 128,
  "moe_shared_expert_intermediate_size": 128,
  "n_routed_experts": 8,
  "n_shared_experts": 1,
  "num_experts_per_tok": 2,
  "n_group": 1,
  "topk_group": 1,
  "norm_topk_prob": true,
  "routed_scaling_factor": 2.5,
  "mamba_num_heads": 4,
  "mamba_head_dim": 16,
  "ssm_state_size": 16,
  "conv_kernel": 4,
  "n_groups": 2,
  "chunk_size": 4,
  "use_conv_bias": true,
  "layer_norm_epsilon": 1e-5,
  "max_position_embeddings": 1024,
  "tie_word_embeddings": false,
  "bos_token_id": 1,
  "eos_token_id": [2, 11],
  "pad_token_id": 0{extra_json}
}}"#
    )
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

fn put_bf16(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    vals: &[f32],
) {
    tensors.insert(name, (Dtype::BF16, shape, f32_to_bf16_bytes(vals)));
}

fn put_f32(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    vals: &[f32],
) {
    tensors.insert(name, (Dtype::F32, shape, f32_to_le_bytes(vals)));
}

const E2M1_POS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn e4m3_decode(code: u8) -> f32 {
    let exp = ((code >> 3) & 0x0F) as i32;
    let mant = (code & 0x07) as f32;
    if exp == 0 {
        (mant / 8.0) * 2.0f32.powi(-6)
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

fn f32_to_e4m3_byte(val: f32) -> u8 {
    let v = val.clamp(0.0, 448.0);
    if v == 0.0 {
        return 0;
    }
    let mut best_code = 1u8;
    let mut best_err = f32::INFINITY;
    for code in 1u8..=126u8 {
        let err = (e4m3_decode(code) - v).abs();
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    best_code
}

fn quantize_e2m1(x: f32) -> u8 {
    let sign = u8::from(x < 0.0) << 3;
    let ax = x.abs();
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for (i, &v) in E2M1_POS.iter().enumerate() {
        let err = (ax - v).abs();
        if err < best_err {
            best_err = err;
            best = i as u8;
        }
    }
    sign | best
}

fn put_nvfp4(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    vals: &[f32],
) {
    let max_abs = vals.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
    let outer_scale = max_abs / 24.0;
    let mut packed = vec![0u8; out_dim * (in_dim / 2)];
    let mut scales = vec![0u8; out_dim * (in_dim / 16)];
    for r in 0..out_dim {
        for g in 0..(in_dim / 16) {
            let base = r * in_dim + g * 16;
            let block = &vals[base..base + 16];
            let bmax = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let sc_code = f32_to_e4m3_byte((bmax / (6.0 * outer_scale)).max(1e-6));
            scales[r * (in_dim / 16) + g] = sc_code;
            let eff_s = (e4m3_decode(sc_code) * outer_scale).max(1e-8);
            for pair in 0..8 {
                let q0 = quantize_e2m1(block[pair * 2] / eff_s);
                let q1 = quantize_e2m1(block[pair * 2 + 1] / eff_s);
                packed[r * (in_dim / 2) + g * 8 + pair] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
    }
    tensors.insert(
        format!("{prefix}.weight"),
        (Dtype::U8, vec![out_dim, in_dim / 2], packed),
    );
    tensors.insert(
        format!("{prefix}.weight_scale"),
        (Dtype::F8_E4M3, vec![out_dim, in_dim / 16], scales),
    );
    tensors.insert(
        format!("{prefix}.weight_scale_2"),
        (Dtype::F32, vec![1], outer_scale.to_le_bytes().to_vec()),
    );
}

fn export_synthetic_dir(dir: &Path, ref_model: &NemotronRefModel, nvfp4: bool) {
    let cfg = &ref_model.cfg;
    let d = cfg.hidden_size;
    let mut tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();

    put_bf16(
        &mut tensors,
        "backbone.embeddings.weight".to_owned(),
        vec![cfg.vocab_size, d],
        &ref_model.embeddings,
    );
    put_bf16(
        &mut tensors,
        "backbone.norm_f.weight".to_owned(),
        vec![d],
        &ref_model.norm_f,
    );
    put_bf16(
        &mut tensors,
        "lm_head.weight".to_owned(),
        vec![cfg.vocab_size, d],
        &ref_model.lm_head,
    );

    let put_proj = |tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
                    prefix: &str,
                    out_dim: usize,
                    in_dim: usize,
                    vals: &[f32]| {
        if nvfp4 {
            put_nvfp4(tensors, prefix, out_dim, in_dim, vals);
        } else {
            put_bf16(
                tensors,
                format!("{prefix}.weight"),
                vec![out_dim, in_dim],
                vals,
            );
        }
    };

    for (l, layer) in ref_model.layers.iter().enumerate() {
        let pfx = format!("backbone.layers.{l}.mixer");
        match layer {
            NemotronRefLayer::Mamba(ml) => {
                put_bf16(
                    &mut tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &ml.norm_w,
                );
                put_proj(
                    &mut tensors,
                    &format!("{pfx}.in_proj"),
                    cfg.mamba_in_proj_dim(),
                    d,
                    &ml.in_proj_w,
                );
                put_proj(
                    &mut tensors,
                    &format!("{pfx}.out_proj"),
                    d,
                    cfg.mamba_d_inner(),
                    &ml.out_proj_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.conv1d.weight"),
                    vec![cfg.mamba_conv_dim(), 1, cfg.conv_kernel],
                    &ml.conv_w,
                );
                if let Some(ref b) = ml.conv_b {
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.conv1d.bias"),
                        vec![cfg.mamba_conv_dim()],
                        b,
                    );
                }
                put_f32(
                    &mut tensors,
                    format!("{pfx}.A_log"),
                    vec![cfg.mamba_num_heads],
                    &ml.a_log,
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.dt_bias"),
                    vec![cfg.mamba_num_heads],
                    &ml.dt_bias,
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.D"),
                    vec![cfg.mamba_num_heads],
                    &ml.d_skip,
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.norm.weight"),
                    vec![cfg.mamba_d_inner()],
                    &ml.gated_norm_w,
                );
            }
            NemotronRefLayer::Moe(moel) => {
                put_bf16(
                    &mut tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &moel.norm_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.gate.weight"),
                    vec![cfg.n_routed_experts, d],
                    &moel.router_w,
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.gate.e_score_correction_bias"),
                    vec![cfg.n_routed_experts],
                    &moel.router_bias,
                );
                for (ei, (up, dn)) in moel
                    .experts_up
                    .iter()
                    .zip(moel.experts_down.iter())
                    .enumerate()
                {
                    put_proj(
                        &mut tensors,
                        &format!("{pfx}.experts.{ei}.up_proj"),
                        cfg.moe_intermediate_size,
                        d,
                        up,
                    );
                    put_proj(
                        &mut tensors,
                        &format!("{pfx}.experts.{ei}.down_proj"),
                        d,
                        cfg.moe_intermediate_size,
                        dn,
                    );
                }
                if let Some((ref su, ref sd)) = moel.shared_expert {
                    put_proj(
                        &mut tensors,
                        &format!("{pfx}.shared_experts.up_proj"),
                        cfg.moe_shared_expert_intermediate_size,
                        d,
                        su,
                    );
                    put_proj(
                        &mut tensors,
                        &format!("{pfx}.shared_experts.down_proj"),
                        d,
                        cfg.moe_shared_expert_intermediate_size,
                        sd,
                    );
                }
            }
            NemotronRefLayer::Attention(al) => {
                put_bf16(
                    &mut tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &al.norm_w,
                );
                let q_dim = cfg.num_attention_heads * cfg.head_dim;
                let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                // Keep Attention projections in BF16 even for NVFP4 checkpoints (matches
                // ModelOpt!).
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.q_proj.weight"),
                    vec![q_dim, d],
                    &al.q_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.k_proj.weight"),
                    vec![kv_dim, d],
                    &al.k_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.v_proj.weight"),
                    vec![kv_dim, d],
                    &al.v_w,
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.o_proj.weight"),
                    vec![d, q_dim],
                    &al.o_w,
                );
            }
            NemotronRefLayer::Mlp(mlpl) => {
                put_bf16(
                    &mut tensors,
                    format!("backbone.layers.{l}.norm.weight"),
                    vec![d],
                    &mlpl.norm_w,
                );
                put_proj(
                    &mut tensors,
                    &format!("{pfx}.up_proj"),
                    cfg.intermediate_size,
                    d,
                    &mlpl.up_w,
                );
                put_proj(
                    &mut tensors,
                    &format!("{pfx}.down_proj"),
                    d,
                    cfg.intermediate_size,
                    &mlpl.down_w,
                );
            }
        }
    }

    fs::write(dir.join("config.json"), small_hybrid_config_json("")).expect("write config.json");
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, (dt, sh, bytes))| {
            (
                k.as_str(),
                TensorView::new(*dt, sh.clone(), bytes.as_slice()).expect("view"),
            )
        })
        .collect();
    let serialized = safetensors::serialize(views, None).expect("serialize");
    fs::write(dir.join("model.safetensors"), serialized).expect("write safetensors");
}

fn load_engine_with_opts(
    dev: Arc<TestBackend>,
    dir: &Path,
    ssm_precision: SsmStatePrecision,
    lm_head_quant: LoadTimeQuantBits,
    attn_proj_quant: LoadTimeQuantBits,
) -> NemotronEngine<TestBackend> {
    let mut cfg = NemotronConfig::from_checkpoint_dir(dir).expect("cfg");
    cfg.ssm_state_precision = ssm_precision;
    cfg.lm_head_quant = lm_head_quant;
    cfg.attn_proj_quant = attn_proj_quant;
    let ops = dev.load_nemotron_ops().expect("ops");
    let weights = load_nemotron_weights(dev.as_ref(), dir, &cfg).expect("weights");
    NemotronEngine::from_parts(dev, cfg, ops, weights, PREFILL_CHUNK_SIZE).expect("engine")
}

#[test]
fn e2e_ssm_state_precision_fp32_fp16_int8_16step_parity_and_memory() {
    let cfg =
        NemotronConfig::from_json_bytes(small_hybrid_config_json("").as_bytes()).expect("cfg");
    let mut ref_model = NemotronRefModel::synthetic(cfg.clone(), 0x55A4_2026);
    // Give synthetic MoE routers deterministic bias separation (> 1.0, exceeding the full (0, 1)
    // sigmoid span) so BF16 Tensor Core vs CPU FP32 rounding never flips an artificial near-tie
    // between top-2 experts across prefill and 16 decode steps x 2 MoE layers.
    for layer in &mut ref_model.layers {
        if let NemotronRefLayer::Moe(moel) = layer {
            for (ei, b) in moel.router_bias.iter_mut().enumerate() {
                *b += (ei as f32) * 1.2;
            }
        }
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    export_synthetic_dir(tmp.path(), &ref_model, false);

    let Some(dev) = try_new_test_dev() else {
        return;
    };
    let mut engine = NemotronEngine::load_from_dir(Arc::clone(&dev), tmp.path()).expect("load");

    let prompt = [1u32, 7, 15, 23, 31, 42, 55, 63];
    let decode_steps: Vec<u32> = (0..16).map(|i| ((i * 11 + 5) % 120) as u32).collect();

    // CPU golden reference trajectory.
    let mut ref_cache = NemotronRefCache::new(&cfg);
    let mut ref_logits_seq = Vec::with_capacity(1 + decode_steps.len());
    let prefill_all = ref_model.forward(&prompt, &mut ref_cache, true);
    ref_logits_seq.push(prefill_all[(prompt.len() - 1) * cfg.vocab_size..].to_vec());
    for &tok in &decode_steps {
        ref_logits_seq.push(ref_model.forward(&[tok], &mut ref_cache, false));
    }

    let mut mem_by_prec = Vec::new();
    let mut gpu_fp32_seq: Vec<Vec<f32>> = Vec::with_capacity(1 + decode_steps.len());
    for (prec, min_oracle_cos, min_gpu_cos) in [
        (SsmStatePrecision::Fp32, 0.995f32, 1.0f32),
        (SsmStatePrecision::Fp16, 0.993f32, 0.999f32),
        (SsmStatePrecision::Int8PerRow, 0.96f32, 0.985f32),
    ] {
        let mut cache = engine
            .new_cache_with_ssm_precision(128, NemotronKvPrecision::Bf16, prec)
            .expect("cache");
        assert_eq!(cache.ssm_precision(), prec);
        mem_by_prec.push(cache.memory_bytes());

        let prefill_logits = engine
            .forward_last_logits_f32(&prompt, &mut cache)
            .expect("prefill");
        assert!(prefill_logits.iter().all(|v| v.is_finite()));
        let cos0 = cosine(&prefill_logits, &ref_logits_seq[0]);
        if cos0 < min_oracle_cos {
            let mut seq_c = engine
                .new_cache_with_ssm_precision(128, NemotronKvPrecision::Bf16, prec)
                .expect("seq cache");
            let mut seq_last = Vec::new();
            for &tok in &prompt {
                seq_last = engine
                    .forward_last_logits_f32(&[tok], &mut seq_c)
                    .expect("seq step");
            }
            let cos_seq_oracle = cosine(&seq_last, &ref_logits_seq[0]);
            let cos_prefill_seq = cosine(&prefill_logits, &seq_last);
            panic!(
                "prefill cos={cos0} < {min_oracle_cos} for {prec:?} \
                 (seq_vs_oracle={cos_seq_oracle}, prefill_vs_seq={cos_prefill_seq})"
            );
        }
        if prec == SsmStatePrecision::Fp32 {
            gpu_fp32_seq.push(prefill_logits);
        } else {
            let gc0 = cosine(&prefill_logits, &gpu_fp32_seq[0]);
            assert!(
                gc0 >= min_gpu_cos,
                "prefill GPU vs Fp32 cos={gc0} < {min_gpu_cos} for {prec:?}"
            );
        }

        // 16 single-token steps exercise B=1 in-place conv1d + devpos/devlen attention + fused
        // post-MoE.
        for (step, &tok) in decode_steps.iter().enumerate() {
            let logits = engine
                .forward_last_logits_f32(&[tok], &mut cache)
                .expect("decode step");
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "non-finite logits at step {step} for {prec:?}"
            );
            let c = cosine(&logits, &ref_logits_seq[1 + step]);
            assert!(
                c >= min_oracle_cos,
                "step {step} oracle cos={c} < {min_oracle_cos} for {prec:?}"
            );
            if prec == SsmStatePrecision::Fp32 {
                gpu_fp32_seq.push(logits);
            } else {
                let gc = cosine(&logits, &gpu_fp32_seq[1 + step]);
                assert!(
                    gc >= min_gpu_cos,
                    "step {step} GPU vs Fp32 cos={gc} < {min_gpu_cos} for {prec:?}"
                );
            }
        }
        assert_eq!(cache.seq_len(), prompt.len() + decode_steps.len());
    }

    // Verify per-slot memory strictly shrinks: Int8PerRow < Fp16 < Fp32.
    assert!(
        mem_by_prec[2] < mem_by_prec[1] && mem_by_prec[1] < mem_by_prec[0],
        "expected SSM cache memory Int8 < Fp16 < Fp32, got {:?}",
        mem_by_prec
    );
}

#[test]
fn e2e_ssm_state_precision_prefix_cache_gpu_and_host_roundtrip() {
    let cfg =
        NemotronConfig::from_json_bytes(small_hybrid_config_json("").as_bytes()).expect("cfg");
    let ref_model = NemotronRefModel::synthetic(cfg, 0xCAFE_BEEF);
    let tmp = tempfile::tempdir().expect("tempdir");
    export_synthetic_dir(tmp.path(), &ref_model, false);

    let Some(dev) = try_new_test_dev() else {
        return;
    };
    let mut engine = NemotronEngine::load_from_dir(Arc::clone(&dev), tmp.path()).expect("load");
    let prefix = [1u32, 9, 18, 27, 36, 45, 54, 63];
    let suffix = [72u32, 81, 90, 99];

    for prec in [
        SsmStatePrecision::Fp32,
        SsmStatePrecision::Fp16,
        SsmStatePrecision::Int8PerRow,
    ] {
        // Continuous reference run.
        let mut full_tokens = prefix.to_vec();
        full_tokens.extend_from_slice(&suffix);
        let mut cont_cache = engine
            .new_cache_with_ssm_precision(128, NemotronKvPrecision::Bf16, prec)
            .expect("cont cache");
        let _ = engine
            .forward_last_logits_f32(&prefix, &mut cont_cache)
            .expect("cont prefill");
        let mut cont_logits = Vec::new();
        for &t in &suffix {
            cont_logits = engine
                .forward_last_logits_f32(&[t], &mut cont_cache)
                .expect("cont step");
        }

        // 1) GPU D2D prefix snapshot/restore.
        let mut pcache_gpu = NemotronPrefixCache::new(2);
        let mut src_cache = engine
            .new_cache_with_ssm_precision(128, NemotronKvPrecision::Bf16, prec)
            .expect("src cache");
        let _ = engine
            .forward_last_logits_f32(&prefix, &mut src_cache)
            .expect("src prefill");
        assert!(
            pcache_gpu
                .capture_gpu(dev.as_ref(), &engine.ops().mamba2, &src_cache)
                .expect("capture_gpu")
        );
        let mut dst_gpu = engine
            .new_cache_with_ssm_precision(128, NemotronKvPrecision::Bf16, prec)
            .expect("dst gpu");
        let matched_gpu = pcache_gpu
            .restore_longest_prefix_gpu(
                dev.as_ref(),
                &engine.ops().mamba2,
                &full_tokens,
                &mut dst_gpu,
            )
            .expect("restore_gpu");
        assert_eq!(matched_gpu, prefix.len());
        let mut gpu_logits = Vec::new();
        for &t in &suffix {
            gpu_logits = engine
                .forward_last_logits_f32(&[t], &mut dst_gpu)
                .expect("gpu suffix step");
        }
        assert!(
            cosine(&gpu_logits, &cont_logits) > 0.9999,
            "GPU prefix restore drift for {prec:?}"
        );
        assert_eq!(argmax(&gpu_logits), argmax(&cont_logits));

        // 2) Host RAM prefix snapshot/restore.
        let mut pcache_host = NemotronPrefixCache::new(2);
        assert!(
            pcache_host
                .capture(dev.as_ref(), &src_cache)
                .expect("capture_host")
        );
        let mut dst_host = engine
            .new_cache_with_ssm_precision(128, NemotronKvPrecision::Bf16, prec)
            .expect("dst host");
        let matched_host = pcache_host
            .restore_longest_prefix(dev.as_ref(), &full_tokens, &mut dst_host)
            .expect("restore_host");
        assert_eq!(matched_host, prefix.len());
        let mut host_logits = Vec::new();
        for &t in &suffix {
            host_logits = engine
                .forward_last_logits_f32(&[t], &mut dst_host)
                .expect("host suffix step");
        }
        assert!(
            cosine(&host_logits, &cont_logits) > 0.9999,
            "Host prefix restore drift for {prec:?}"
        );
        assert_eq!(argmax(&host_logits), argmax(&cont_logits));
    }
}

#[test]
fn e2e_batched_decode_b32_all_ssm_precisions() {
    assert_eq!(MAX_BATCH_DECODE, 32);

    let cfg =
        NemotronConfig::from_json_bytes(small_hybrid_config_json("").as_bytes()).expect("cfg");
    let ref_model = NemotronRefModel::synthetic(cfg, 0xB32B_3200);
    let tmp = tempfile::tempdir().expect("tempdir");
    export_synthetic_dir(tmp.path(), &ref_model, false);

    let Some(dev) = try_new_test_dev() else {
        return;
    };
    let mut engine = NemotronEngine::load_from_dir(Arc::clone(&dev), tmp.path()).expect("load");
    let prompt = [1u32, 4, 9, 16];

    for prec in [
        SsmStatePrecision::Fp32,
        SsmStatePrecision::Fp16,
        SsmStatePrecision::Int8PerRow,
    ] {
        let mut caches: Vec<NemotronCache<TestBackend>> = (0..32)
            .map(|_| {
                let mut c = engine
                    .new_cache_with_ssm_precision(64, NemotronKvPrecision::Bf16, prec)
                    .expect("slot cache");
                engine
                    .prefill_chunk_no_logits(&prompt, &mut c)
                    .expect("prefill slot");
                c
            })
            .collect();

        // Reference B=1 slot starting from identical prefix and stepping with slot 31's tokens.
        let mut solo_cache = engine
            .new_cache_with_ssm_precision(64, NemotronKvPrecision::Bf16, prec)
            .expect("solo cache");
        engine
            .prefill_chunk_no_logits(&prompt, &mut solo_cache)
            .expect("prefill solo");

        for step in 0..4usize {
            let step_tokens: Vec<u32> = (0..32)
                .map(|b| ((b * 3 + step * 7 + 5) % 120) as u32)
                .collect();
            let mut refs: Vec<&mut NemotronCache<TestBackend>> = caches.iter_mut().collect();
            let pending = engine
                .submit_decode_batch_topk_padded_async(&step_tokens, &refs, 32, 4)
                .expect("submit B=32");
            let (ids, vals) = engine
                .finish_decode_batch_topk(pending, &step_tokens, &mut refs)
                .expect("finish B=32");
            assert_eq!(ids.len(), 32 * 4);
            assert_eq!(vals.len(), 32 * 4);
            assert!(vals.iter().all(|v| v.is_finite()));

            let solo_tok = engine
                .decode_greedy_step(step_tokens[31], &mut solo_cache)
                .expect("solo step");
            assert_eq!(
                ids[31 * 4],
                solo_tok,
                "B=32 slot 31 top-1 diverged from B=1 at step {step} for {prec:?}"
            );
        }

        for c in &caches {
            assert_eq!(c.seq_len(), prompt.len() + 4);
        }
    }
}

#[test]
fn e2e_load_time_lm_head_and_attn_proj_quant_parity() {
    let cfg =
        NemotronConfig::from_json_bytes(small_hybrid_config_json("").as_bytes()).expect("cfg");
    let ref_model = NemotronRefModel::synthetic(cfg, 0x70AD_9000);

    for (label, nvfp4) in [("bf16", false), ("nvfp4", true)] {
        let tmp = tempfile::tempdir().expect("tempdir");
        export_synthetic_dir(tmp.path(), &ref_model, nvfp4);
        let Some(dev) = try_new_test_dev() else {
            return;
        };
        let prompt = [1u32, 12, 24, 36, 48, 60];

        let mut base = load_engine_with_opts(
            Arc::clone(&dev),
            tmp.path(),
            SsmStatePrecision::Fp32,
            LoadTimeQuantBits::None,
            LoadTimeQuantBits::None,
        );
        let mut c_base = base.new_cache(64, NemotronKvPrecision::Bf16).expect("c");
        let base_logits = base
            .forward_last_logits_f32(&prompt, &mut c_base)
            .expect("base logits");
        let base_step = base
            .forward_last_logits_f32(&[77], &mut c_base)
            .expect("base step");

        // Q8 lm_head
        let mut eng_q8 = load_engine_with_opts(
            Arc::clone(&dev),
            tmp.path(),
            SsmStatePrecision::Fp32,
            LoadTimeQuantBits::Q8,
            LoadTimeQuantBits::None,
        );
        let mut c_q8 = eng_q8.new_cache(64, NemotronKvPrecision::Bf16).expect("c");
        let q8_logits = eng_q8
            .forward_last_logits_f32(&prompt, &mut c_q8)
            .expect("q8 logits");
        let q8_step = eng_q8
            .forward_last_logits_f32(&[77], &mut c_q8)
            .expect("q8 step");
        assert!(
            cosine(&q8_logits, &base_logits) > 0.995,
            "{label} Q8 lm_head prefill cos={}",
            cosine(&q8_logits, &base_logits)
        );
        assert!(
            cosine(&q8_step, &base_step) > 0.995,
            "{label} Q8 lm_head step cos={}",
            cosine(&q8_step, &base_step)
        );
        assert_eq!(argmax(&q8_step), argmax(&base_step));

        // Q4 lm_head + Q8 attn projections
        let mut eng_q4_attn = load_engine_with_opts(
            Arc::clone(&dev),
            tmp.path(),
            SsmStatePrecision::Fp32,
            LoadTimeQuantBits::Q4,
            LoadTimeQuantBits::Q8,
        );
        assert!(eng_q4_attn.resident_bytes() < base.resident_bytes());
        let mut c_q4 = eng_q4_attn
            .new_cache(64, NemotronKvPrecision::Bf16)
            .expect("c");
        let q4_logits = eng_q4_attn
            .forward_last_logits_f32(&prompt, &mut c_q4)
            .expect("q4 logits");
        let q4_step = eng_q4_attn
            .forward_last_logits_f32(&[77], &mut c_q4)
            .expect("q4 step");
        assert!(q4_logits.iter().all(|v| v.is_finite()));
        assert!(
            cosine(&q4_logits, &base_logits) > 0.95,
            "{label} Q4 lm_head + Q8 attn prefill cos={}",
            cosine(&q4_logits, &base_logits)
        );
        assert!(
            cosine(&q4_step, &base_step) > 0.94,
            "{label} Q4 lm_head + Q8 attn step cos={}",
            cosine(&q4_step, &base_step)
        );
    }
}

#[test]
fn e2e_solo_async_overlap_greedy_and_topk_exact_parity() {
    let cfg =
        NemotronConfig::from_json_bytes(small_hybrid_config_json("").as_bytes()).expect("cfg");
    let ref_model = NemotronRefModel::synthetic(cfg, 0xA51C_0001);
    let tmp = tempfile::tempdir().expect("tempdir");
    export_synthetic_dir(tmp.path(), &ref_model, false);

    let Some(dev) = try_new_test_dev() else {
        return;
    };
    let mut engine = NemotronEngine::load_from_dir(Arc::clone(&dev), tmp.path()).expect("load");
    let prompt = [1u32, 5, 13, 29, 41];

    // 1) Greedy async vs sync across 8 steps.
    let mut c_sync = engine.new_cache(64, NemotronKvPrecision::Bf16).expect("c");
    let mut c_async = engine.new_cache(64, NemotronKvPrecision::Bf16).expect("c");
    let l0 = engine
        .forward_last_logits_f32(&prompt, &mut c_sync)
        .expect("prefill sync");
    let _ = engine
        .forward_last_logits_f32(&prompt, &mut c_async)
        .expect("prefill async");
    let mut tok_sync = argmax(&l0);
    let mut tok_async = tok_sync;
    for step in 0..8usize {
        tok_sync = engine
            .decode_greedy_step(tok_sync, &mut c_sync)
            .expect("sync greedy");
        let pending = engine
            .submit_decode_greedy_async(tok_async, &c_async)
            .expect("submit async greedy");
        tok_async = engine
            .finish_decode_greedy(pending, &mut c_async)
            .expect("finish async greedy");
        assert_eq!(tok_async, tok_sync, "greedy mismatch at step {step}");
    }

    // 2) Top-K (k=8) async vs sync across 8 steps.
    let mut c_sync_k = engine.new_cache(64, NemotronKvPrecision::Bf16).expect("c");
    let mut c_async_k = engine.new_cache(64, NemotronKvPrecision::Bf16).expect("c");
    let _ = engine
        .forward_last_logits_f32(&prompt, &mut c_sync_k)
        .expect("prefill sync k");
    let _ = engine
        .forward_last_logits_f32(&prompt, &mut c_async_k)
        .expect("prefill async k");
    let mut cur = 7u32;
    for step in 0..8usize {
        let (ids_s, vals_s) = engine
            .decode_topk_step(cur, &mut c_sync_k, 8)
            .expect("sync topk");
        let pending = engine
            .submit_decode_topk_async(cur, &c_async_k, 8)
            .expect("submit async topk");
        let (ids_a, vals_a) = engine
            .finish_decode_topk(pending, &mut c_async_k)
            .expect("finish async topk");
        assert_eq!(ids_a, ids_s, "topk ids mismatch at step {step}");
        for (va, vs) in vals_a.iter().zip(vals_s.iter()) {
            assert!((va - vs).abs() < 1e-4, "topk val mismatch at step {step}");
        }
        cur = ids_s[0];
    }
}
