//! Phase 2.4 conformance tests for `tensa-inkling2` (`clade:PLAN-121`, `clade:DES-525`):
//! - Layerwise numerical parity against PyTorch/transformers synthetic micro golden fixture
//!   (`visit_0..15`, Prefill + 2-step cached Decode, 100% greedy match);
//! - Self-contained pure-Rust micro checkpoint test (covers official split cross-pass query layout,
//!   NVFP4 L0..5 + MXFP8 L6..7, Cached-Decode == Full-Prefill parity, and atomic `LoopedStateCache`
//!   `snapshot` / `rollback_to_snapshot` / `reset` zero-ghost-state guarantee);
//! - Opt-in `#[ignore]` real `Inkling-2-Mini` checkpoint greedy test (`TENSA_INKLING2_MODEL_DIR`).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::disallowed_methods)]

#[cfg(target_os = "macos")]
mod metal_conformance {
    use std::{
        collections::BTreeMap,
        path::{Path, PathBuf},
        sync::Arc,
    };

    use half::bf16;
    use safetensors::tensor::{Dtype as StDtype, TensorView};
    use serde::Deserialize;
    use tensa_core::fp8::{f32_to_f8e4m3, f32_to_fp4_e2m1, f32_to_ue8m0_ceil};
    use tensa_inkling2::Inkling2Model;
    use tensa_metal::MetalContext;

    #[derive(Debug, Deserialize)]
    struct GoldenActivations {
        prompt: Vec<u32>,
        greedy_tokens: Vec<u32>,
        prefill_last_logits: Vec<f32>,
        dec1_logits: Vec<f32>,
        dec2_logits: Vec<f32>,
        prefill_visits: BTreeMap<String, Vec<f32>>,
        dec1_visits: BTreeMap<String, Vec<f32>>,
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "slice length mismatch");
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn rel_l2_err(actual: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(actual.len(), expected.len());
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&a, &e) in actual.iter().zip(expected.iter()) {
            let d = f64::from(a - e);
            num += d * d;
            den += f64::from(e) * f64::from(e);
        }
        if den == 0.0 {
            num.sqrt() as f32
        } else {
            (num.sqrt() / den.sqrt()) as f32
        }
    }

    /// Deterministic PRNG (xorshift64*) so self-contained micro weights are reproducible.
    struct DetRng(u64);

    impl DetRng {
        const fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn next_f32(&mut self, scale: f32) -> f32 {
            // Roughly symmetric in [-scale, +scale]
            let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }

        fn vec_bf16_bytes(&mut self, n: usize, scale: f32, bias: f32) -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                let v = bf16::from_f32(bias + self.next_f32(scale));
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }

        fn vec_f32(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next_f32(scale)).collect()
        }
    }

    fn f32_to_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn quantize_nvfp4(
        w: &[f32],
        e: usize,
        n: usize,
        k: usize,
    ) -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) {
        let denom = 448.0_f32 * 6.0_f32;
        let mut packed = vec![0_u8; e * n * (k / 2)];
        let mut scales = vec![0_u8; e * n * (k / 16)];
        let mut amax = vec![0.0_f32; e];

        for ei in 0..e {
            let e_off = ei * n * k;
            let mut mx = 1e-6_f32;
            for &v in &w[e_off..e_off + n * k] {
                mx = mx.max(v.abs());
            }
            amax[ei] = mx;
            let outer = mx / denom;
            for ni in 0..n {
                for b in 0..(k / 16) {
                    let base = e_off + ni * k + b * 16;
                    let mut bmax = 1e-8_f32;
                    for &v in &w[base..base + 16] {
                        bmax = bmax.max(v.abs());
                    }
                    let raw_sc = (bmax / (6.0 * outer)).min(448.0);
                    let sc_u8 = f32_to_f8e4m3(raw_sc);
                    let sc_f32 = tensa_core::fp8::f8e4m3_to_f32(sc_u8);
                    scales[(ei * n + ni) * (k / 16) + b] = sc_u8;
                    let eff = (sc_f32 * outer).max(1e-12);
                    for j in 0..8 {
                        let c0 = f32_to_fp4_e2m1(w[base + 2 * j] / eff);
                        let c1 = f32_to_fp4_e2m1(w[base + 2 * j + 1] / eff);
                        packed[(ei * n + ni) * (k / 2) + b * 8 + j] =
                            (c0 & 0x0F) | ((c1 & 0x0F) << 4);
                    }
                }
            }
        }
        (packed, scales, amax, vec![denom])
    }

    fn quantize_mxfp8(w: &[f32], e: usize, n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
        let mut q = vec![0_u8; e * n * k];
        let mut s = vec![0_u8; e * n * (k / 32)];
        for ei in 0..e {
            for ni in 0..n {
                for b in 0..(k / 32) {
                    let base = (ei * n + ni) * k + b * 32;
                    let mut bmax = 1e-12_f32;
                    for &v in &w[base..base + 32] {
                        bmax = bmax.max(v.abs());
                    }
                    let ue8m0 = f32_to_ue8m0_ceil(bmax / 448.0);
                    let sc = tensa_core::fp8::ue8m0_to_f32(ue8m0).max(1e-30);
                    s[(ei * n + ni) * (k / 32) + b] = ue8m0;
                    for j in 0..32 {
                        q[base + j] = f32_to_f8e4m3((w[base + j] / sc).clamp(-448.0, 448.0));
                    }
                }
            }
        }
        (q, s)
    }

    /// Builds a self-contained deterministic 8-physical / 16-logical layer micro `inkling2_loop`
    /// checkpoint in `dir` using the official split `middle_cycle_cross_pass_*_queries` naming.
    fn write_self_contained_micro_checkpoint(dir: &Path) {
        const D: usize = 64;
        const NL: usize = 8;
        const NH: usize = 4;
        const NKV: usize = 2;
        const HD: usize = 16;
        const DR: usize = 16;
        const EXT: usize = 8;
        const KCONV: usize = 4;
        const NE: usize = 8;
        const INTER: usize = 32;
        const VOCAB: usize = 128;
        const CORE_S: usize = 2;
        const CORE_E: usize = 6;
        const GRANK: usize = 16;

        let cfg_str = format!(
            r#"{{
  "dtype": "bfloat16",
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "model_type": "inkling2_loop",
  "eos_token_id": 119,
  "text_config": {{
    "model_type": "inkling2_loop_text",
    "model_max_length": 256,
    "torch_dtype": "bfloat16",
    "hidden_size": {D},
    "num_hidden_layers": {NL},
    "vocab_size": {VOCAB},
    "unpadded_vocab_size": 120,
    "num_attention_heads": {NH},
    "num_key_value_heads": {NKV},
    "head_dim": {HD},
    "swa_num_attention_heads": {NH},
    "swa_num_key_value_heads": {NKV},
    "swa_head_dim": {HD},
    "d_rel": {DR},
    "rel_extent": {EXT},
    "sliding_window_size": 6,
    "log_scaling_n_floor": 4,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "use_value_norm_no_gamma": true,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0, 2, 4, 6],
    "sconv_kernel_size": {KCONV},
    "final_logit_softcapping": 30.0,
    "n_layers_per_attn_res_block": 2,
    "attn_res_normalize_values": true,
    "n_routed_experts": {NE},
    "num_experts_per_tok": 2,
    "n_shared_experts": 0,
    "intermediate_size": {INTER},
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "use_gate_bias": true,
    "loop_config": {{
      "core_start": {CORE_S},
      "core_end": {CORE_E},
      "num_passes": 3,
      "gate_rank": {GRANK},
      "is_varloop": false
    }}
  }}
}}"#
        );
        std::fs::write(dir.join("config.json"), cfg_str).expect("write config");

        let mut rng = DetRng::new(0x5EED_2026_1226);
        let mut raw: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut add = |name: String, dtype: StDtype, shape: Vec<usize>, bytes: Vec<u8>| {
            raw.push((name, dtype, shape, bytes));
        };

        add(
            "model.llm.embed.weight".into(),
            StDtype::BF16,
            vec![VOCAB, D],
            rng.vec_bf16_bytes(VOCAB * D, 0.2, 0.0),
        );
        add(
            "model.llm.embed_norm.weight".into(),
            StDtype::BF16,
            vec![D],
            rng.vec_bf16_bytes(D, 0.05, 1.0),
        );
        add(
            "model.llm.norm.weight".into(),
            StDtype::BF16,
            vec![D],
            rng.vec_bf16_bytes(D, 0.05, 1.0),
        );
        add(
            "model.llm.unembed.weight".into(),
            StDtype::BF16,
            vec![VOCAB, D],
            rng.vec_bf16_bytes(VOCAB * D, 0.15, 0.0),
        );
        add(
            "model.llm.attn_res.output_query".into(),
            StDtype::F32,
            vec![D],
            f32_to_bytes(&rng.vec_f32(D, 0.1)),
        );
        // Official split cross-pass query naming!
        add(
            "model.llm.middle_cycle_cross_pass_queries".into(),
            StDtype::F32,
            vec![2 * (CORE_E - CORE_S), D],
            f32_to_bytes(&rng.vec_f32(2 * (CORE_E - CORE_S) * D, 0.1)),
        );
        add(
            "model.llm.middle_cycle_cross_pass_kv_queries".into(),
            StDtype::F32,
            vec![2 * (CORE_E - CORE_S), D],
            f32_to_bytes(&rng.vec_f32(2 * (CORE_E - CORE_S) * D, 0.1)),
        );

        for i in 0..NL {
            let is_swa = i % 2 == 0;
            if i > 0 {
                if is_swa {
                    add(
                        format!("model.llm.attn_res.attn_queries.{i}"),
                        StDtype::F32,
                        vec![D],
                        f32_to_bytes(&rng.vec_f32(D, 0.1)),
                    );
                } else {
                    add(
                        format!("model.llm.attn_res.attn_queries.{i}"),
                        StDtype::F32,
                        vec![3, D],
                        f32_to_bytes(&rng.vec_f32(3 * D, 0.1)),
                    );
                }
            }
            add(
                format!("model.llm.attn_res.mlp_queries.{i}"),
                StDtype::F32,
                vec![D],
                f32_to_bytes(&rng.vec_f32(D, 0.1)),
            );

            let p = format!("model.llm.layers.{i}");
            if is_swa {
                add(
                    format!("{p}.attn_norm.weight"),
                    StDtype::BF16,
                    vec![D],
                    rng.vec_bf16_bytes(D, 0.05, 1.0),
                );
                add(
                    format!("{p}.attn.k_sconv.weight"),
                    StDtype::BF16,
                    vec![NKV * HD, 1, KCONV],
                    rng.vec_bf16_bytes(NKV * HD * KCONV, 0.1, 0.0),
                );
                add(
                    format!("{p}.attn.v_sconv.weight"),
                    StDtype::BF16,
                    vec![NKV * HD, 1, KCONV],
                    rng.vec_bf16_bytes(NKV * HD * KCONV, 0.1, 0.0),
                );
            } else {
                for n in ["q_input_norm", "k_input_norm", "v_input_norm"] {
                    add(
                        format!("{p}.{n}.weight"),
                        StDtype::BF16,
                        vec![D],
                        rng.vec_bf16_bytes(D, 0.05, 1.0),
                    );
                }
                for kv in ["k_sconv", "v_sconv"] {
                    add(
                        format!("{p}.attn.{kv}.static_w"),
                        StDtype::BF16,
                        vec![KCONV, NKV * HD],
                        rng.vec_bf16_bytes(KCONV * NKV * HD, 0.1, 0.0),
                    );
                    add(
                        format!("{p}.attn.{kv}.weight_proj"),
                        StDtype::BF16,
                        vec![NKV * KCONV, D],
                        rng.vec_bf16_bytes(NKV * KCONV * D, 0.1, 0.0),
                    );
                }
            }

            add(
                format!("{p}.attn.wq_du.weight"),
                StDtype::BF16,
                vec![NH * HD, D],
                rng.vec_bf16_bytes(NH * HD * D, 0.1, 0.0),
            );
            add(
                format!("{p}.attn.wk_dv.weight"),
                StDtype::BF16,
                vec![NKV * HD, D],
                rng.vec_bf16_bytes(NKV * HD * D, 0.1, 0.0),
            );
            add(
                format!("{p}.attn.wv_dv.weight"),
                StDtype::BF16,
                vec![NKV * HD, D],
                rng.vec_bf16_bytes(NKV * HD * D, 0.1, 0.0),
            );
            add(
                format!("{p}.attn.wo_ud.weight"),
                StDtype::BF16,
                vec![D, NH * HD],
                rng.vec_bf16_bytes(D * NH * HD, 0.1, 0.0),
            );
            add(
                format!("{p}.attn.gate_attn.weight"),
                StDtype::BF16,
                vec![NH * HD, D],
                rng.vec_bf16_bytes(NH * HD * D, 0.1, 0.0),
            );
            add(
                format!("{p}.attn.wr_du.weight"),
                StDtype::BF16,
                vec![NH * DR, D],
                rng.vec_bf16_bytes(NH * DR * D, 0.1, 0.0),
            );
            add(
                format!("{p}.attn.attn_sink_proj.weight"),
                StDtype::BF16,
                vec![NH, D],
                rng.vec_bf16_bytes(NH * D, 0.1, 0.0),
            );
            add(
                format!("{p}.attn.q_l2_clip.scale"),
                StDtype::BF16,
                vec![NH, HD],
                rng.vec_bf16_bytes(NH * HD, 0.05, 1.0),
            );
            add(
                format!("{p}.attn.rel_l2_clip.scale"),
                StDtype::BF16,
                vec![NH, DR],
                rng.vec_bf16_bytes(NH * DR, 0.05, 1.0),
            );
            let layer_ext = if is_swa { 6 } else { EXT };
            add(
                format!("{p}.attn.rel_logits_proj.proj"),
                StDtype::BF16,
                vec![DR, layer_ext],
                rng.vec_bf16_bytes(DR * layer_ext, 0.1, 0.0),
            );
            add(
                format!("{p}.attn_sconv.weight"),
                StDtype::BF16,
                vec![D, 1, KCONV],
                rng.vec_bf16_bytes(D * KCONV, 0.1, 0.0),
            );
            add(
                format!("{p}.mlp_norm.weight"),
                StDtype::BF16,
                vec![D],
                rng.vec_bf16_bytes(D, 0.05, 1.0),
            );
            add(
                format!("{p}.mlp_sconv.weight"),
                StDtype::BF16,
                vec![D, 1, KCONV],
                rng.vec_bf16_bytes(D * KCONV, 0.1, 0.0),
            );

            if (CORE_S..CORE_E).contains(&i) {
                for c in ["attn", "k", "v", "mlp"] {
                    add(
                        format!("{p}.controllers.{c}.down_weight"),
                        StDtype::BF16,
                        vec![GRANK, 2 * D],
                        rng.vec_bf16_bytes(GRANK * 2 * D, 0.1, 0.0),
                    );
                    add(
                        format!("{p}.controllers.{c}.forget_weight"),
                        StDtype::BF16,
                        vec![D, GRANK],
                        rng.vec_bf16_bytes(D * GRANK, 0.1, 0.0),
                    );
                    add(
                        format!("{p}.controllers.{c}.gain_weight"),
                        StDtype::BF16,
                        vec![D, GRANK],
                        rng.vec_bf16_bytes(D * GRANK, 0.1, 0.0),
                    );
                }
            }

            add(
                format!("{p}.mlp.gate.weight"),
                StDtype::BF16,
                vec![NE, D],
                rng.vec_bf16_bytes(NE * D, 0.1, 0.0),
            );
            add(
                format!("{p}.mlp.gate.bias"),
                StDtype::F32,
                vec![NE],
                f32_to_bytes(&rng.vec_f32(NE, 0.05)),
            );

            let w13_f = rng.vec_f32(NE * 2 * INTER * D, 0.12);
            let w2_f = rng.vec_f32(NE * D * INTER, 0.12);
            if i < 6 {
                let (pk13, sc13, am13, dn13) = quantize_nvfp4(&w13_f, NE, 2 * INTER, D);
                let (pk2, sc2, am2, dn2) = quantize_nvfp4(&w2_f, NE, D, INTER);
                add(
                    format!("{p}.mlp.experts.w13_weight"),
                    StDtype::U8,
                    vec![NE, 2 * INTER, D / 2],
                    pk13,
                );
                add(
                    format!("{p}.mlp.experts.w13_weight_scale"),
                    StDtype::F8_E4M3,
                    vec![NE, 2 * INTER, D / 16],
                    sc13,
                );
                add(
                    format!("{p}.mlp.experts.w13_weight_amax"),
                    StDtype::F32,
                    vec![NE],
                    f32_to_bytes(&am13),
                );
                add(
                    format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"),
                    StDtype::F32,
                    vec![1],
                    f32_to_bytes(&dn13),
                );
                add(
                    format!("{p}.mlp.experts.w2_weight"),
                    StDtype::U8,
                    vec![NE, D, INTER / 2],
                    pk2,
                );
                add(
                    format!("{p}.mlp.experts.w2_weight_scale"),
                    StDtype::F8_E4M3,
                    vec![NE, D, INTER / 16],
                    sc2,
                );
                add(
                    format!("{p}.mlp.experts.w2_weight_amax"),
                    StDtype::F32,
                    vec![NE],
                    f32_to_bytes(&am2),
                );
                add(
                    format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"),
                    StDtype::F32,
                    vec![1],
                    f32_to_bytes(&dn2),
                );
            } else {
                let (q13, s13) = quantize_mxfp8(&w13_f, NE, 2 * INTER, D);
                let (q2, s2) = quantize_mxfp8(&w2_f, NE, D, INTER);
                add(
                    format!("{p}.mlp.experts.w13_weight"),
                    StDtype::F8_E4M3,
                    vec![NE, 2 * INTER, D],
                    q13,
                );
                add(
                    format!("{p}.mlp.experts.w13_weight_scale"),
                    StDtype::U8,
                    vec![NE, 2 * INTER, D / 32],
                    s13,
                );
                add(
                    format!("{p}.mlp.experts.w2_weight"),
                    StDtype::F8_E4M3,
                    vec![NE, D, INTER],
                    q2,
                );
                add(
                    format!("{p}.mlp.experts.w2_weight_scale"),
                    StDtype::U8,
                    vec![NE, D, INTER / 32],
                    s2,
                );
            }
        }

        let views: Vec<(String, TensorView<'_>)> = raw
            .iter()
            .map(|(name, dt, shape, data)| {
                (
                    name.clone(),
                    TensorView::new(*dt, shape.clone(), data).expect("valid tensor view"),
                )
            })
            .collect();
        let bytes = safetensors::serialize(views, None).expect("serialize safetensors");
        std::fs::write(dir.join("model.safetensors"), bytes).expect("write model.safetensors");
    }

    /// Verifies exact layerwise numerical parity (`visit_0..15`, Prefill + 2 cached Decode steps,
    /// greedy token match) against the Phase 0.3 PyTorch `transformers` reference golden fixture.
    #[test]
    fn synthetic_inkling2_layerwise_parity_against_pytorch_golden() {
        let fixture_dir = PathBuf::from(
            std::env::var("TENSA_INKLING2_GOLDEN_DIR").unwrap_or_else(|_| {
                "/tmp/tensa-spikes/inkling2-phase0/synthetic_golden".to_owned()
            }),
        );
        let golden_path = fixture_dir.join("golden_activations.json");
        if !golden_path.exists() {
            eprintln!(
                "skipping PyTorch golden parity test: {} not present (run gen_synthetic_golden.py)",
                golden_path.display()
            );
            return;
        }
        let golden: GoldenActivations = serde_json::from_str(
            &std::fs::read_to_string(&golden_path).expect("read golden_activations.json"),
        )
        .expect("parse golden_activations.json");

        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let model =
            Inkling2Model::load_official(Arc::clone(&dev), &fixture_dir).expect("load synthetic");
        let mut cache = model.alloc_cache(64).expect("alloc_cache");

        // 1. Prefill (10 tokens) with per-visit diagnostics
        let prefill = model
            .forward_tokens(&golden.prompt, &mut cache, true)
            .expect("prefill");
        assert_eq!(cache.committed_len(), golden.prompt.len());
        assert_eq!(
            prefill.visit_hidden_states.len(),
            golden.prefill_visits.len()
        );

        let mut ordered_visits: Vec<(&String, &Vec<f32>)> = golden.prefill_visits.iter().collect();
        ordered_visits.sort_by_key(|(k, _)| {
            k.strip_prefix("visit_")
                .and_then(|s| s.split('_').next())
                .and_then(|n| n.parse::<usize>().ok())
                .unwrap_or(usize::MAX)
        });
        for (key, expected) in ordered_visits {
            let actual = prefill
                .visit_hidden_states
                .get(key)
                .unwrap_or_else(|| panic!("missing prefill visit {key}"));
            assert!(
                actual.iter().all(|v| v.is_finite()),
                "non-finite prefill hidden at {key}"
            );
            let mad = max_abs_diff(actual, expected);
            let rl2 = rel_l2_err(actual, expected);
            assert!(
                mad <= 9.5e-2 && rl2 <= 6.5e-2,
                "prefill layer mismatch at {key}: max_abs={mad:.4e}, rel_l2={rl2:.4e}"
            );
        }
        let prefill_logits_diff = max_abs_diff(prefill.last_logits(), &golden.prefill_last_logits);
        let prefill_logits_rl2 = rel_l2_err(prefill.last_logits(), &golden.prefill_last_logits);
        let tok0 = prefill.greedy_next_token().expect("greedy tok0");
        assert_eq!(
            tok0, golden.greedy_tokens[0],
            "prefill greedy token mismatch"
        );
        assert!(
            prefill_logits_diff <= 1.0e-1 && prefill_logits_rl2 <= 3.0e-2,
            "prefill logits drift: max_abs={prefill_logits_diff:.4e}, \
             rel_l2={prefill_logits_rl2:.4e}"
        );

        // 2. Cached Decode step 1 (pos = 10)
        let dec1 = model
            .forward_tokens(&[tok0], &mut cache, true)
            .expect("dec1");
        assert_eq!(cache.committed_len(), golden.prompt.len() + 1);
        for (key, expected) in &golden.dec1_visits {
            let actual = dec1
                .visit_hidden_states
                .get(key)
                .unwrap_or_else(|| panic!("missing dec1 visit {key}"));
            assert!(
                actual.iter().all(|v| v.is_finite()),
                "non-finite dec1 hidden at {key}"
            );
            let mad = max_abs_diff(actual, expected);
            let rl2 = rel_l2_err(actual, expected);
            assert!(
                mad <= 9.5e-2 && rl2 <= 6.5e-2,
                "dec1 layer mismatch at {key}: max_abs={mad:.4e}, rel_l2={rl2:.4e}"
            );
        }
        let dec1_logits_diff = max_abs_diff(dec1.last_logits(), &golden.dec1_logits);
        let dec1_logits_rl2 = rel_l2_err(dec1.last_logits(), &golden.dec1_logits);
        let tok1 = dec1.greedy_next_token().expect("greedy tok1");
        assert_eq!(tok1, golden.greedy_tokens[1], "dec1 greedy token mismatch");
        assert!(
            dec1_logits_diff <= 1.0e-1 && dec1_logits_rl2 <= 3.0e-2,
            "dec1 logits drift: max_abs={dec1_logits_diff:.4e}, rel_l2={dec1_logits_rl2:.4e}"
        );

        // 3. Cached Decode step 2 (pos = 11)
        let dec2 = model
            .forward_tokens(&[tok1], &mut cache, false)
            .expect("dec2");
        let dec2_logits_diff = max_abs_diff(dec2.last_logits(), &golden.dec2_logits);
        let dec2_logits_rl2 = rel_l2_err(dec2.last_logits(), &golden.dec2_logits);
        let tok2 = dec2.greedy_next_token().expect("greedy tok2");
        assert_eq!(tok2, golden.greedy_tokens[2], "dec2 greedy token mismatch");
        assert!(
            dec2_logits_diff <= 1.0e-1 && dec2_logits_rl2 <= 3.0e-2,
            "dec2 logits drift: max_abs={dec2_logits_diff:.4e}, rel_l2={dec2_logits_rl2:.4e}"
        );
        eprintln!(
            "PyTorch golden parity PASS: greedy=[{tok0}, {tok1}, {tok2}], \
             logits_mad=[{prefill_logits_diff:.3e}, {dec1_logits_diff:.3e}, \
             {dec2_logits_diff:.3e}]"
        );
    }

    /// Self-contained test (no `/tmp` fixture dependency): validates split cross-pass query load,
    /// Cached-Decode vs Full-Prefill numerical equivalence, and bit-exact atomic
    /// `LoopedStateCache` `snapshot` / `rollback_to_snapshot` / `reset` lifecycle closure.
    #[test]
    fn self_contained_cached_vs_full_and_atomic_sconv_rollback() {
        let tmp = tempfile::tempdir().expect("tempdir");
        write_self_contained_micro_checkpoint(tmp.path());

        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let model = Inkling2Model::load_official(Arc::clone(&dev), tmp.path()).expect("load micro");
        let prompt = [3_u32, 17, 41, 8, 92, 5, 63, 29, 101, 14];

        // Branch A: Prefill(10) -> snapshot -> Decode(tok0) -> Decode(tok1)
        let mut cache = model.alloc_cache(64).expect("alloc_cache");
        // Error paths: empty tokens, out-of-range token_id, capacity overflow, rollback before
        // snapshot
        assert!(model.forward_tokens(&[], &mut cache, false).is_err());
        assert!(model.forward_tokens(&[128], &mut cache, false).is_err());
        assert!(
            model
                .forward_tokens(&vec![1u32; 65], &mut cache, false)
                .is_err()
        );
        assert!(
            cache
                .rollback_to_snapshot(dev.as_ref(), model.kernels())
                .is_err()
        );
        assert_eq!(cache.committed_len(), 0);

        let prefill_a = model
            .forward_tokens(&prompt, &mut cache, false)
            .expect("prefill_a");
        let tok0 = prefill_a.greedy_next_token().expect("tok0");
        cache
            .snapshot(dev.as_ref(), model.kernels())
            .expect("snapshot");

        let dec1_a = model
            .forward_tokens(&[tok0], &mut cache, false)
            .expect("dec1_a");
        let tok1 = dec1_a.greedy_next_token().expect("tok1");
        let dec2_a = model
            .forward_tokens(&[tok1], &mut cache, false)
            .expect("dec2_a");

        // Branch B: Speculative pollution + rollback must reproduce Branch A BIT-EXACTLY!
        cache
            .rollback_to_snapshot(dev.as_ref(), model.kernels())
            .expect("rollback 1");
        assert_eq!(cache.committed_len(), prompt.len());
        // Pollute all 16 slots x 4 SConv rolling windows & KV slots with unrelated tokens
        let _junk = model
            .forward_tokens(&[99, 77, 55, 11], &mut cache, false)
            .expect("speculative junk");
        assert_eq!(cache.committed_len(), prompt.len() + 4);

        cache
            .rollback_to_snapshot(dev.as_ref(), model.kernels())
            .expect("rollback 2");
        assert_eq!(cache.committed_len(), prompt.len());

        let dec1_b = model
            .forward_tokens(&[tok0], &mut cache, false)
            .expect("dec1_b");
        let dec2_b = model
            .forward_tokens(&[tok1], &mut cache, false)
            .expect("dec2_b");
        assert_eq!(
            max_abs_diff(dec1_a.last_logits(), dec1_b.last_logits()),
            0.0,
            "dec1 logits differed after SConv rollback (ghost state detected)"
        );
        assert_eq!(
            max_abs_diff(dec2_a.last_logits(), dec2_b.last_logits()),
            0.0,
            "dec2 logits differed after SConv rollback (ghost state detected)"
        );

        // Branch C: Full uncached prefill over all 12 tokens must match cached decode
        let mut full_seq = prompt.to_vec();
        full_seq.push(tok0);
        full_seq.push(tok1);
        cache.reset(dev.as_ref()).expect("reset");
        assert_eq!(cache.committed_len(), 0);
        // Reset must clear snapshot too
        assert!(
            cache
                .rollback_to_snapshot(dev.as_ref(), model.kernels())
                .is_err()
        );

        let full = model
            .forward_tokens(&full_seq, &mut cache, false)
            .expect("full");
        let v = full.vocab_size;
        let full_10 = &full.logits[10 * v..11 * v];
        let full_11 = &full.logits[11 * v..12 * v];
        let mad10 = max_abs_diff(dec1_a.last_logits(), full_10);
        let mad11 = max_abs_diff(dec2_a.last_logits(), full_11);
        assert!(
            mad10 <= 3.0e-2 && mad11 <= 3.0e-2,
            "cached decode vs full prefill drift: step10={mad10:.4e}, step11={mad11:.4e}"
        );

        // Branch D: Reset + re-run prefill must be bit-exact with Branch A, and
        // `forward_tokens_last_logits` must match `forward_tokens.last_logits()` bit-exactly.
        cache.reset(dev.as_ref()).expect("reset 2");
        let prefill_d = model
            .forward_tokens(&prompt, &mut cache, false)
            .expect("prefill_d");
        assert_eq!(
            max_abs_diff(prefill_a.last_logits(), prefill_d.last_logits()),
            0.0,
            "prefill after cache.reset() was not bit-exact"
        );
        cache.reset(dev.as_ref()).expect("reset 3");
        let prefill_last_only = model
            .forward_tokens_last_logits(&prompt, &mut cache, false)
            .expect("prefill_last_only");
        assert_eq!(prefill_last_only.num_tokens, 1);
        assert_eq!(
            max_abs_diff(prefill_a.last_logits(), prefill_last_only.last_logits()),
            0.0,
            "forward_tokens_last_logits diverged from forward_tokens"
        );
    }

    /// Optional real `Inkling-2-Mini` (~16.6 GB) serial greedy verification.
    /// Run with: `TENSA_INKLING2_MODEL_DIR=/path/to/Inkling-2-Mini cargo test -p
    /// inkling2-conformance -- --ignored --test-threads=1`
    #[test]
    #[ignore = "requires local 16.6 GB Inkling-2-Mini checkpoint via TENSA_INKLING2_MODEL_DIR"]
    fn real_inkling2_mini_greedy_smoke() {
        let dir = PathBuf::from(
            std::env::var("TENSA_INKLING2_MODEL_DIR")
                .expect("set TENSA_INKLING2_MODEL_DIR to run real Inkling-2-Mini test"),
        );
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let model = Inkling2Model::load_official(Arc::clone(&dev), &dir).expect("load model");
        let mut cache = model.alloc_cache(256).expect("alloc_cache");
        let mut tokens = vec![1_u32, 2, 3];
        let mut out = model
            .forward_tokens(&tokens, &mut cache, false)
            .expect("prefill");
        for _ in 0..3 {
            let next = out.greedy_next_token().expect("argmax");
            assert!(out.last_logits().iter().all(|v| v.is_finite()));
            tokens.push(next);
            out = model
                .forward_tokens(&[next], &mut cache, false)
                .expect("decode");
        }
        eprintln!("Real Inkling-2-Mini smoke tokens: {tokens:?}");
    }
}
