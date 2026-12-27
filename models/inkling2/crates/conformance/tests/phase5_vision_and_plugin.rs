//! Phase 5 (Milestone M3) conformance tests (`clade:PLAN-121` Phase 5):
//! 1. Self-contained multimodal `model.visual.*` ViT vision tower parity against an exact pure-CPU
//!    reference matching official `Inkling2VisionModel` (HWC patches + `-1.0` bottom/right padding,
//!    half-pixel `align_corners=False` bilinear pos-emb interpolation, 2D axial vision RoPE on Q/K,
//!    exact `erf` GELU, LayerScale residuals, 2x2 spatial merger, optional projector biases).
//! 2. Self-contained multimodal forward (`embed_norm` bypass + multi-span + full boundary/atomicity
//!    checks) using a deterministic Rust-generated 4-layer synthetic `inkling2_loop` checkpoint
//!    (zero dependency on `/tmp/tensa-spikes`).
//! 3. External pluggable [`tensa_inkling2::Inkling2WeightBackend`] contract verification
//!    (simulating a future open-spec `FV51` or custom quantized weight plugin with zero core graph
//!    edits).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::disallowed_methods)]

#[cfg(target_os = "macos")]
mod phase5_metal_tests {
    use std::{
        collections::BTreeMap,
        path::Path,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use half::bf16;
    use safetensors::{Dtype as StDtype, tensor::TensorView};
    use tensa_core::{Backend, SafetensorsRepo};
    use tensa_inkling2::{
        Inkling2Config, Inkling2ImagePreprocessConfig, Inkling2Kernels, Inkling2Model,
        Inkling2SideWeights, Inkling2TextConfig, Inkling2VisionConfig, Inkling2VisionTower,
        Inkling2WeightBackend, LinearTag, OfficialMixedWeights, PhysLayerIdx, SharedNvfpOps,
        compute_vision_axial_rope_cos_sin, interpolate_pos_embeddings_bilinear,
        preprocess_rgb_patches, save_synthetic_vision_safetensors,
    };
    use tensa_metal::MetalContext;

    fn synthetic_text_config() -> Inkling2TextConfig {
        serde_json::from_value(serde_json::json!({
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "vocab_size": 128,
            "unpadded_vocab_size": 128,
            "model_max_length": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "d_rel": 8,
            "rel_extent": 32,
            "sliding_window_size": 16,
            "local_layer_ids": [0, 1, 2, 4, 5],
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "intermediate_size": 32,
            "routed_scaling_factor": 2.0,
            "use_gate_bias": true,
            "sconv_kernel_size": 4,
            "rms_norm_eps": 1e-6,
            "n_layers_per_attn_res_block": 2,
            "loop_config": {
                "core_start": 2,
                "core_end": 4,
                "num_passes": 2,
                "gate_rank": 16
            }
        }))
        .expect("synthetic text config")
    }

    fn synthetic_vision_config(
        tc: &Inkling2TextConfig,
        projector_bias: bool,
    ) -> Inkling2VisionConfig {
        serde_json::from_value(serde_json::json!({
            "model_type": "inkling2_vision",
            "text_hidden_size": tc.hidden_size,
            "temporal_patch_size": 2,
            "native_patch_size": 4,
            "adapter_merge_size": 2,
            "projection_hidden_dim": 48,
            "projector_bias": projector_bias,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "mlp_ratio": 2.0,
            "posemb_grid_size": 4,
            "layer_norm_eps": 1e-5,
            "rope_theta": 10000.0
        }))
        .expect("synthetic vision config")
    }

    /// Writes a self-contained deterministic 4-layer (`core=1..3, loops=2` -> 6 logical visits)
    /// synthetic official `inkling2_loop` checkpoint (`config.json` + `model.safetensors`) with
    /// MXFP8 experts so Phase 5 conformance tests run unconditionally on any clean checkout.
    fn write_synthetic_text_checkpoint(dir: &Path, tc: &Inkling2TextConfig, seed: u64) {
        let cfg_json = serde_json::json!({
            "model_type": "inkling2_loop",
            "text_config": tc,
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg_json).expect("json"),
        )
        .expect("write config.json");

        let rng = std::cell::Cell::new(seed | 1);
        let next_f32 = |scale: f32| -> f32 {
            let mut s = rng.get();
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            rng.set(s);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };

        let mut tensors: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let insert_bf16_const = |map: &mut BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
                                 name: String,
                                 shape: Vec<usize>,
                                 val: f32| {
            let count: usize = shape.iter().product();
            let bits = bf16::from_f32(val).to_bits().to_le_bytes();
            let mut bytes = Vec::with_capacity(count * 2);
            for _ in 0..count {
                bytes.extend_from_slice(&bits);
            }
            map.insert(name, (StDtype::BF16, shape, bytes));
        };
        let insert_bf16_rand = |map: &mut BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
                                name: String,
                                shape: Vec<usize>,
                                scale: f32| {
            let count: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(count * 2);
            for _ in 0..count {
                bytes.extend_from_slice(&bf16::from_f32(next_f32(scale)).to_bits().to_le_bytes());
            }
            map.insert(name, (StDtype::BF16, shape, bytes));
        };
        let insert_f32_rand = |map: &mut BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
                               name: String,
                               shape: Vec<usize>,
                               scale: f32| {
            let count: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(count * 4);
            for _ in 0..count {
                bytes.extend_from_slice(&next_f32(scale).to_le_bytes());
            }
            map.insert(name, (StDtype::F32, shape, bytes));
        };

        let d = tc.hidden_size;
        let nh = tc.num_attention_heads;
        let nkv = tc.num_key_value_heads;
        let hd = tc.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let rel_dim = nh * tc.d_rel;
        let kconv = tc.sconv_kernel_size;
        let ne = tc.n_routed_experts;
        let inter = tc.intermediate_size;
        let grank = tc.loop_config.gate_rank;
        let core_len = tc.loop_config.core_end - tc.loop_config.core_start;

        insert_bf16_rand(
            &mut tensors,
            "model.llm.embed.weight".into(),
            vec![tc.vocab_size, d],
            0.08,
        );
        insert_bf16_const(
            &mut tensors,
            "model.llm.embed_norm.weight".into(),
            vec![d],
            1.0,
        );
        insert_bf16_rand(
            &mut tensors,
            "model.llm.unembed.weight".into(),
            vec![tc.vocab_size, d],
            0.5,
        );
        insert_bf16_const(&mut tensors, "model.llm.norm.weight".into(), vec![d], 1.0);
        insert_f32_rand(
            &mut tensors,
            "model.llm.attn_res.output_query".into(),
            vec![d],
            0.05,
        );
        insert_f32_rand(
            &mut tensors,
            "model.llm.message_input.query".into(),
            vec![core_len, 4, d],
            0.05,
        );

        for i in 0..tc.num_hidden_layers {
            let p = format!("model.llm.layers.{i}");
            let is_swa = tc.is_swa_layer(i);

            insert_bf16_rand(
                &mut tensors,
                format!("{p}.attn.wq_du.weight"),
                vec![q_dim, d],
                0.05,
            );
            insert_bf16_rand(
                &mut tensors,
                format!("{p}.attn.wk_dv.weight"),
                vec![kv_dim, d],
                0.05,
            );
            insert_bf16_rand(
                &mut tensors,
                format!("{p}.attn.wv_dv.weight"),
                vec![kv_dim, d],
                0.05,
            );
            insert_bf16_rand(
                &mut tensors,
                format!("{p}.attn.wo_ud.weight"),
                vec![d, q_dim],
                0.05,
            );
            insert_bf16_rand(
                &mut tensors,
                format!("{p}.attn.gate_attn.weight"),
                vec![q_dim, d],
                0.05,
            );
            insert_bf16_rand(
                &mut tensors,
                format!("{p}.attn.wr_du.weight"),
                vec![rel_dim, d],
                0.05,
            );
            insert_bf16_rand(
                &mut tensors,
                format!("{p}.attn.attn_sink_proj.weight"),
                vec![nh, d],
                0.05,
            );

            if is_swa {
                insert_bf16_const(&mut tensors, format!("{p}.attn_norm.weight"), vec![d], 1.0);
                insert_bf16_rand(
                    &mut tensors,
                    format!("{p}.attn.k_sconv.weight"),
                    vec![kv_dim, kconv],
                    0.05,
                );
                insert_bf16_rand(
                    &mut tensors,
                    format!("{p}.attn.v_sconv.weight"),
                    vec![kv_dim, kconv],
                    0.05,
                );
            } else {
                insert_bf16_const(
                    &mut tensors,
                    format!("{p}.q_input_norm.weight"),
                    vec![d],
                    1.0,
                );
                insert_bf16_const(
                    &mut tensors,
                    format!("{p}.k_input_norm.weight"),
                    vec![d],
                    1.0,
                );
                insert_bf16_const(
                    &mut tensors,
                    format!("{p}.v_input_norm.weight"),
                    vec![d],
                    1.0,
                );
                insert_bf16_rand(
                    &mut tensors,
                    format!("{p}.attn.k_sconv.static_w"),
                    vec![kconv, kv_dim],
                    0.05,
                );
                insert_bf16_rand(
                    &mut tensors,
                    format!("{p}.attn.v_sconv.static_w"),
                    vec![kconv, kv_dim],
                    0.05,
                );
                insert_bf16_rand(
                    &mut tensors,
                    format!("{p}.attn.k_sconv.weight_proj"),
                    vec![nkv * kconv, d],
                    0.05,
                );
                insert_bf16_rand(
                    &mut tensors,
                    format!("{p}.attn.v_sconv.weight_proj"),
                    vec![nkv * kconv, d],
                    0.05,
                );
            }

            if i > 0 {
                let qshape = if is_swa { vec![d] } else { vec![3, d] };
                insert_f32_rand(
                    &mut tensors,
                    format!("model.llm.attn_res.attn_queries.{i}"),
                    qshape,
                    0.05,
                );
            }
            insert_f32_rand(
                &mut tensors,
                format!("model.llm.attn_res.mlp_queries.{i}"),
                vec![d],
                0.05,
            );
            insert_bf16_const(&mut tensors, format!("{p}.mlp_norm.weight"), vec![d], 1.0);
            insert_bf16_const(
                &mut tensors,
                format!("{p}.attn.q_l2_clip.scale"),
                vec![nh, hd],
                1.0,
            );
            insert_bf16_const(
                &mut tensors,
                format!("{p}.attn.rel_l2_clip.scale"),
                vec![nh, tc.d_rel],
                1.0,
            );
            insert_bf16_rand(
                &mut tensors,
                format!("{p}.attn.rel_logits_proj.proj"),
                vec![tc.d_rel, tc.layer_rel_extent(i)],
                0.05,
            );
            insert_bf16_rand(
                &mut tensors,
                format!("{p}.attn_sconv.weight"),
                vec![d, kconv],
                0.05,
            );
            insert_bf16_rand(
                &mut tensors,
                format!("{p}.mlp_sconv.weight"),
                vec![d, kconv],
                0.05,
            );
            insert_bf16_rand(
                &mut tensors,
                format!("{p}.mlp.gate.weight"),
                vec![ne, d],
                0.05,
            );
            insert_f32_rand(&mut tensors, format!("{p}.mlp.gate.bias"), vec![ne], 0.02);

            if (tc.loop_config.core_start..tc.loop_config.core_end).contains(&i) {
                for c in ["attn", "k", "v", "mlp"] {
                    insert_bf16_rand(
                        &mut tensors,
                        format!("{p}.controllers.{c}.down_weight"),
                        vec![grank, 2 * d],
                        0.05,
                    );
                    insert_bf16_rand(
                        &mut tensors,
                        format!("{p}.controllers.{c}.forget_weight"),
                        vec![d, grank],
                        0.05,
                    );
                    insert_bf16_rand(
                        &mut tensors,
                        format!("{p}.controllers.{c}.gain_weight"),
                        vec![d, grank],
                        0.05,
                    );
                }
            }

            // MXFP8 routed experts (F8_E4M3 weights + UE8M0 U8 block scales = 123 -> 2^-4 = 0.0625)
            let w13_bytes: Vec<u8> = (0..ne * 2 * inter * d)
                .map(|k| ((k * 17 + i * 7) % 16) as u8)
                .collect();
            let ws13_bytes = vec![123u8; ne * 2 * inter * (d / 32)];
            let w2_bytes: Vec<u8> = (0..ne * d * inter)
                .map(|k| ((k * 13 + i * 5) % 16) as u8)
                .collect();
            let ws2_bytes = vec![123u8; ne * d * (inter / 32)];
            tensors.insert(
                format!("{p}.mlp.experts.w13_weight"),
                (StDtype::F8_E4M3, vec![ne, 2 * inter, d], w13_bytes),
            );
            tensors.insert(
                format!("{p}.mlp.experts.w13_weight_scale"),
                (StDtype::U8, vec![ne, 2 * inter, d / 32], ws13_bytes),
            );
            tensors.insert(
                format!("{p}.mlp.experts.w2_weight"),
                (StDtype::F8_E4M3, vec![ne, d, inter], w2_bytes),
            );
            tensors.insert(
                format!("{p}.mlp.experts.w2_weight_scale"),
                (StDtype::U8, vec![ne, d, inter / 32], ws2_bytes),
            );
        }

        let mut views = Vec::with_capacity(tensors.len());
        for (name, (dtype, shape, bytes)) in &tensors {
            let tv = TensorView::new(*dtype, shape.clone(), bytes).expect("tv");
            views.push((name.clone(), tv));
        }
        safetensors::serialize_to_file(views, None, &dir.join("model.safetensors"))
            .expect("serialize text checkpoint");
    }

    fn cpu_matmul_bias(
        x: &[f32],
        w: &[f32],
        b: Option<&[f32]>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = b.map_or(0.0, |bv| bv[col]);
                for kk in 0..k {
                    acc += x[row * k + kk] * w[col * k + kk];
                }
                out[row * n + col] = acc;
            }
        }
        out
    }

    fn cpu_layernorm(
        x: &[f32],
        w: &[f32],
        b: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            let sl = &x[r * cols..(r + 1) * cols];
            let mean: f32 = sl.iter().sum::<f32>() / (cols as f32);
            let var: f32 = sl.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (cols as f32);
            let inv = 1.0 / (var + eps).sqrt();
            for c in 0..cols {
                out[r * cols + c] = (sl[c] - mean) * inv * w[c] + b[c];
            }
        }
        out
    }

    /// Exact `erf`-based GELU matching PyTorch `F.gelu(x, approximate="none")` (max error <
    /// 1.5e-7).
    fn cpu_gelu_exact(x: f32) -> f32 {
        let z = f64::from(x) * std::f64::consts::FRAC_1_SQRT_2;
        let sign = if z < 0.0 { -1.0 } else { 1.0 };
        let ax = z.abs();
        let t = 1.0 / (1.0 + 0.327_591_1 * ax);
        let poly =
            (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
                + 0.254_829_592)
                * t;
        let erf = sign * (1.0 - poly * (-ax * ax).exp());
        (0.5 * f64::from(x) * (1.0 + erf)) as f32
    }

    fn cpu_apply_axial_rope_2d(
        x: &mut [f32],
        cos_sin: &[f32],
        seq_len: usize,
        nh: usize,
        hd: usize,
    ) {
        let half_hd = hd / 2;
        let dv = nh * hd;
        for tok in 0..seq_len {
            for head in 0..nh {
                let x_head = tok * dv + head * hd;
                for pair in 0..half_hd {
                    let c = cos_sin[tok * hd + 2 * pair];
                    let s = cos_sin[tok * hd + 2 * pair + 1];
                    let x0 = x[x_head + 2 * pair];
                    let x1 = x[x_head + 2 * pair + 1];
                    x[x_head + 2 * pair] = x0 * c - x1 * s;
                    x[x_head + 2 * pair + 1] = x1 * c + x0 * s;
                }
            }
        }
    }

    fn cpu_reference_vision(
        repo: &SafetensorsRepo,
        vcfg: &Inkling2VisionConfig,
        patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Vec<f32> {
        let dv = vcfg.hidden_size;
        let p_dim = vcfg.patch_dim();
        let n_patches = grid_h * grid_w;
        let seq_len = n_patches + 1;
        let mlp_dim = vcfg.mlp_intermediate_size();
        let nh = vcfg.num_attention_heads;
        let hd = vcfg.head_dim();
        let m = vcfg.adapter_merge_size;

        let cls = repo
            .load_f32_vec("model.visual.backbone.embeddings.class_embedding")
            .expect("cls");
        let cls_pos = repo
            .load_f32_vec("model.visual.backbone.embeddings.cls_position_embedding")
            .expect("cls_pos");
        let pos_emb = repo
            .load_f32_vec("model.visual.backbone.embeddings.position_embedding")
            .expect("pos_emb");
        let patch_w = repo
            .load_f32_vec("model.visual.backbone.embeddings.patch_embedding.weight")
            .expect("patch_w");

        let proj = cpu_matmul_bias(patches, &patch_w, None, n_patches, p_dim, dv);
        let pos = interpolate_pos_embeddings_bilinear(
            &pos_emb,
            vcfg.posemb_grid_size,
            grid_h,
            grid_w,
            dv,
        );
        let mut h = vec![0.0_f32; seq_len * dv];
        for c in 0..dv {
            h[c] = cls[c] + cls_pos[c];
        }
        for i in 0..n_patches * dv {
            h[dv + i] = proj[i] + pos[i];
        }

        let ln_pre_w = repo
            .load_f32_vec("model.visual.backbone.ln_pre.weight")
            .expect("ln_pre_w");
        let ln_pre_b = repo
            .load_f32_vec("model.visual.backbone.ln_pre.bias")
            .expect("ln_pre_b");
        h = cpu_layernorm(&h, &ln_pre_w, &ln_pre_b, seq_len, dv, vcfg.layer_norm_eps);

        let cos_sin = compute_vision_axial_rope_cos_sin(grid_h, grid_w, hd, vcfg.rope_theta)
            .expect("axial rope");

        for l in 0..vcfg.num_hidden_layers {
            let p = format!("model.visual.backbone.layers.{l}");
            let ln1_w = repo
                .load_f32_vec(&format!("{p}.ln_1.weight"))
                .expect("ln1_w");
            let ln1_b = repo.load_f32_vec(&format!("{p}.ln_1.bias")).expect("ln1_b");
            let ls1 = repo.load_f32_vec(&format!("{p}.ls_1.gamma")).expect("ls1");
            let x1 = cpu_layernorm(&h, &ln1_w, &ln1_b, seq_len, dv, vcfg.layer_norm_eps);
            let mut q = cpu_matmul_bias(
                &x1,
                &repo
                    .load_f32_vec(&format!("{p}.self_attn.q_proj.weight"))
                    .expect("wq"),
                Some(
                    &repo
                        .load_f32_vec(&format!("{p}.self_attn.q_proj.bias"))
                        .expect("bq"),
                ),
                seq_len,
                dv,
                dv,
            );
            let mut k = cpu_matmul_bias(
                &x1,
                &repo
                    .load_f32_vec(&format!("{p}.self_attn.k_proj.weight"))
                    .expect("wk"),
                Some(
                    &repo
                        .load_f32_vec(&format!("{p}.self_attn.k_proj.bias"))
                        .expect("bk"),
                ),
                seq_len,
                dv,
                dv,
            );
            let v = cpu_matmul_bias(
                &x1,
                &repo
                    .load_f32_vec(&format!("{p}.self_attn.v_proj.weight"))
                    .expect("wv"),
                Some(
                    &repo
                        .load_f32_vec(&format!("{p}.self_attn.v_proj.bias"))
                        .expect("bv"),
                ),
                seq_len,
                dv,
                dv,
            );
            cpu_apply_axial_rope_2d(&mut q, &cos_sin, seq_len, nh, hd);
            cpu_apply_axial_rope_2d(&mut k, &cos_sin, seq_len, nh, hd);

            let scale = 1.0_f32 / (hd as f32).sqrt();
            let mut attn = vec![0.0_f32; seq_len * dv];
            for head in 0..nh {
                for qi in 0..seq_len {
                    let mut scores = vec![0.0_f32; seq_len];
                    let mut mx = f32::NEG_INFINITY;
                    for ki in 0..seq_len {
                        let mut dot = 0.0_f32;
                        for d_i in 0..hd {
                            dot += q[qi * dv + head * hd + d_i] * k[ki * dv + head * hd + d_i];
                        }
                        scores[ki] = dot * scale;
                        mx = mx.max(scores[ki]);
                    }
                    let mut sum = 0.0_f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    for ki in 0..seq_len {
                        let prob = scores[ki] / sum;
                        for d_i in 0..hd {
                            attn[qi * dv + head * hd + d_i] += prob * v[ki * dv + head * hd + d_i];
                        }
                    }
                }
            }
            let o = cpu_matmul_bias(
                &attn,
                &repo
                    .load_f32_vec(&format!("{p}.self_attn.out_proj.weight"))
                    .expect("wo"),
                Some(
                    &repo
                        .load_f32_vec(&format!("{p}.self_attn.out_proj.bias"))
                        .expect("bo"),
                ),
                seq_len,
                dv,
                dv,
            );
            for t in 0..seq_len {
                for c in 0..dv {
                    h[t * dv + c] += o[t * dv + c] * ls1[c];
                }
            }

            let ln2_w = repo
                .load_f32_vec(&format!("{p}.ln_2.weight"))
                .expect("ln2_w");
            let ln2_b = repo.load_f32_vec(&format!("{p}.ln_2.bias")).expect("ln2_b");
            let ls2 = repo.load_f32_vec(&format!("{p}.ls_2.gamma")).expect("ls2");
            let x2 = cpu_layernorm(&h, &ln2_w, &ln2_b, seq_len, dv, vcfg.layer_norm_eps);
            let fc: Vec<f32> = cpu_matmul_bias(
                &x2,
                &repo
                    .load_f32_vec(&format!("{p}.mlp.c_fc.weight"))
                    .expect("fcw"),
                Some(
                    &repo
                        .load_f32_vec(&format!("{p}.mlp.c_fc.bias"))
                        .expect("fcb"),
                ),
                seq_len,
                dv,
                mlp_dim,
            )
            .into_iter()
            .map(cpu_gelu_exact)
            .collect();
            let mp = cpu_matmul_bias(
                &fc,
                &repo
                    .load_f32_vec(&format!("{p}.mlp.c_proj.weight"))
                    .expect("mpw"),
                Some(
                    &repo
                        .load_f32_vec(&format!("{p}.mlp.c_proj.bias"))
                        .expect("mpb"),
                ),
                seq_len,
                mlp_dim,
                dv,
            );
            for t in 0..seq_len {
                for c in 0..dv {
                    h[t * dv + c] += mp[t * dv + c] * ls2[c];
                }
            }
        }

        let out_h = grid_h / m;
        let out_w = grid_w / m;
        let merged_n = out_h * out_w;
        let merged_dim = vcfg.merged_dim();
        let mut merged = vec![0.0_f32; merged_n * merged_dim];
        for oy in 0..out_h {
            for ox in 0..out_w {
                let mut sub = 0usize;
                for dy in 0..m {
                    for dx in 0..m {
                        let py = oy * m + dy;
                        let px = ox * m + dx;
                        let src = (1 + py * grid_w + px) * dv;
                        let dst = (oy * out_w + ox) * merged_dim + sub * dv;
                        merged[dst..dst + dv].copy_from_slice(&h[src..src + dv]);
                        sub += 1;
                    }
                }
            }
        }

        let pin_b = vcfg.projector_bias.then(|| {
            repo.load_f32_vec("model.visual.proj_in.bias")
                .expect("pin_b")
        });
        let pout_b = vcfg.projector_bias.then(|| {
            repo.load_f32_vec("model.visual.proj_out.bias")
                .expect("pout_b")
        });
        let p_in: Vec<f32> = cpu_matmul_bias(
            &merged,
            &repo
                .load_f32_vec("model.visual.proj_in.weight")
                .expect("pin"),
            pin_b.as_deref(),
            merged_n,
            merged_dim,
            vcfg.projection_hidden_dim,
        )
        .into_iter()
        .map(cpu_gelu_exact)
        .collect();
        cpu_matmul_bias(
            &p_in,
            &repo
                .load_f32_vec("model.visual.proj_out.weight")
                .expect("pout"),
            pout_b.as_deref(),
            merged_n,
            vcfg.projection_hidden_dim,
            vcfg.text_hidden_size,
        )
    }

    /// Completely self-contained GPU-vs-CPU vision tower parity test (no external fixture).
    #[test]
    fn test_should_encode_rgb_image_matching_official_inkling2_vision_reference() {
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let tc = synthetic_text_config();
        let norm = Inkling2ImagePreprocessConfig::default();

        for projector_bias in [false, true] {
            let vcfg = synthetic_vision_config(&tc, projector_bias);
            let tmp = tempfile::tempdir().expect("tempdir");
            let vis_path = tmp.path().join("vision.safetensors");
            save_synthetic_vision_safetensors(&vis_path, &tc, &vcfg, 77).expect("save vision");
            let tower =
                Inkling2VisionTower::load_from_file(Arc::clone(&dev), &vis_path, &tc, &vcfg)
                    .expect("load vision");
            assert!(tower.resident_bytes() > 0);
            let vis_repo = SafetensorsRepo::open_file(&vis_path).expect("open vis repo");

            // Test native 4x4 grid (16x16), non-native 6x4 bilinear grid (16x24), AND unaligned
            // padded image (13x19 -> padded to 16x24 with -1.0 fill)
            for (w, h) in [(16usize, 16usize), (16usize, 24usize), (13usize, 19usize)] {
                let rgb: Vec<u8> = (0..w * h * 3)
                    .map(|i| ((i * 37 + 11) % 256) as u8)
                    .collect();
                let (patches, gh, gw) =
                    preprocess_rgb_patches(&rgb, w, h, &vcfg, norm).expect("prep");
                let (gpu_embeds, num_img_toks) =
                    tower.encode_rgb_image(&rgb, w, h, norm).expect("encode");
                assert_eq!(num_img_toks, (gh / 2) * (gw / 2));
                assert_eq!(gpu_embeds.len(), num_img_toks * tc.hidden_size);
                assert!(gpu_embeds.iter().all(|v| v.is_finite()));

                let cpu_embeds = cpu_reference_vision(&vis_repo, &vcfg, &patches, gh, gw);
                let max_diff = gpu_embeds
                    .iter()
                    .zip(&cpu_embeds)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff <= 2e-2,
                    "GPU ViT ({w}x{h}, bias={projector_bias}) vs CPU ref max_diff {max_diff:.4e} \
                     > 2e-2"
                );
            }

            // Boundary rejections on public encode_patches
            let valid_patch_len = 4 * 4 * vcfg.patch_dim();
            let mut nan_patches = vec![0.0_f32; valid_patch_len];
            nan_patches[0] = f32::NAN;
            assert!(tower.encode_patches(&nan_patches, 4, 4).is_err());
            assert!(
                tower
                    .encode_patches(&vec![0.0; 3 * 4 * vcfg.patch_dim()], 3, 4)
                    .is_err()
            );
            assert!(tower.encode_patches(&[], 0, 0).is_err());
        }
    }

    /// Completely self-contained multimodal bypass, multi-span, and boundary atomicity test.
    #[test]
    fn test_should_bypass_embed_norm_and_enforce_multimodal_boundary_atomicity() {
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let tc = synthetic_text_config();
        let vcfg = synthetic_vision_config(&tc, false);

        let tmp = tempfile::tempdir().expect("tempdir");
        write_synthetic_text_checkpoint(tmp.path(), &tc, 123);
        let vis_path = tmp.path().join("vision.safetensors");
        save_synthetic_vision_safetensors(&vis_path, &tc, &vcfg, 77).expect("save vision");

        let model = Inkling2Model::load_official(Arc::clone(&dev), tmp.path()).expect("load model");
        let tower = Inkling2VisionTower::load_from_file(Arc::clone(&dev), &vis_path, &tc, &vcfg)
            .expect("load vision");

        let rgb: Vec<u8> = (0..16 * 16 * 3)
            .map(|i| ((i * 29 + 3) % 256) as u8)
            .collect();
        let (img_embeds, num_img_toks) = tower
            .encode_rgb_image(&rgb, 16, 16, Inkling2ImagePreprocessConfig::default())
            .expect("encode");
        assert_eq!(num_img_toks, 4);

        // Two non-overlapping image spans interleaved with text tokens
        let mut tokens = vec![1_u32, 7];
        let span1 = tokens.len();
        tokens.extend(std::iter::repeat_n(0_u32, num_img_toks));
        tokens.extend_from_slice(&[19, 23]);
        let span2 = tokens.len();
        tokens.extend(std::iter::repeat_n(0_u32, num_img_toks));
        tokens.extend_from_slice(&[42, 11]);

        let mut c_mm = model.alloc_cache(64).expect("c_mm");
        let out_mm = model
            .forward_multimodal(
                &tokens,
                &[(span1, &img_embeds), (span2, &img_embeds)],
                &mut c_mm,
                true,
            )
            .expect("mm fwd");
        assert!(out_mm.logits.iter().all(|v| v.is_finite()));
        assert_eq!(c_mm.committed_len(), tokens.len());

        // Empty image_spans matches forward_tokens bit-for-bit
        let mut c_plain = model.alloc_cache(64).expect("c_plain");
        let mut c_empty_mm = model.alloc_cache(64).expect("c_empty_mm");
        let out_plain = model
            .forward_tokens_last_logits(&tokens, &mut c_plain, false)
            .expect("plain");
        let out_empty = model
            .forward_multimodal(&tokens, &[], &mut c_empty_mm, true)
            .expect("empty mm");
        assert_eq!(out_plain.logits, out_empty.logits);

        // 10x scaled image embeddings MUST change logits (proves embed_norm bypass!)
        let scaled_img: Vec<f32> = img_embeds.iter().map(|&v| v * 10.0).collect();
        let mut c_scaled = model.alloc_cache(64).expect("c_scaled");
        let out_scaled = model
            .forward_multimodal(
                &tokens,
                &[(span1, &scaled_img), (span2, &img_embeds)],
                &mut c_scaled,
                true,
            )
            .expect("scaled mm");
        let scale_diff = out_mm
            .logits
            .iter()
            .zip(&out_scaled.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            scale_diff > 1e-2,
            "10x image embedding scaling produced diff {scale_diff:.4e} (embed_norm bypass \
             broken?)"
        );

        // Full boundary rejections & cache atomicity (committed_len MUST stay 0 on every failure)
        let mut c_err = model.alloc_cache(64).expect("c_err");
        // 1. Overlapping spans
        assert!(
            model
                .forward_multimodal(
                    &tokens,
                    &[(span1, &img_embeds), (span1 + 1, &img_embeds)],
                    &mut c_err,
                    true,
                )
                .is_err()
        );
        // 2. Out-of-bounds span
        assert!(
            model
                .forward_multimodal(
                    &tokens,
                    &[(tokens.len() - 1, &img_embeds)],
                    &mut c_err,
                    true
                )
                .is_err()
        );
        // 3. Empty & misaligned spans
        assert!(
            model
                .forward_multimodal(&tokens, &[(0, &[])], &mut c_err, true)
                .is_err()
        );
        assert!(
            model
                .forward_multimodal(
                    &tokens,
                    &[(0, &img_embeds[..tc.hidden_size - 1])],
                    &mut c_err,
                    true
                )
                .is_err()
        );
        // 4. NaN & BF16-overflowing FP32 (3.4e38 is finite in f32, ±Inf in bf16)
        let mut nan_img = img_embeds.clone();
        nan_img[0] = f32::NAN;
        assert!(
            model
                .forward_multimodal(&tokens, &[(span1, &nan_img)], &mut c_err, true)
                .is_err()
        );
        let mut ovf_img = img_embeds.clone();
        ovf_img[0] = 3.4e38_f32;
        assert!(
            model
                .forward_multimodal(&tokens, &[(span1, &ovf_img)], &mut c_err, true)
                .is_err()
        );
        // 5. forward_inputs_embeds wrong len & NaN BF16 bits
        assert!(
            model
                .forward_inputs_embeds(&[0u16; 10], 1, &mut c_err, true)
                .is_err()
        );
        let mut bad_bf16 = vec![0u16; tc.hidden_size];
        bad_bf16[0] = bf16::NAN.to_bits();
        assert!(
            model
                .forward_inputs_embeds(&bad_bf16, 1, &mut c_err, true)
                .is_err()
        );
        // 6. Invalid tap_visit_id must fail BEFORE mutating cache pages/state
        assert!(
            model
                .forward_tokens_with_taps(&[1, 2], &mut c_err, false, true, &[999])
                .is_err()
        );
        assert_eq!(c_err.committed_len(), 0);
    }

    /// Simulates an external pluggable weight backend (such as a future open-spec `FV51` plugin)
    /// implementing `Inkling2WeightBackend<B>` without modifying any core execution graph code.
    #[derive(Debug)]
    struct InstrumentedExternalBackend<B: Backend> {
        inner: OfficialMixedWeights<B>,
        embed_calls: Arc<AtomicUsize>,
        linear_calls: Arc<AtomicUsize>,
        moe_calls: Arc<AtomicUsize>,
        lm_head_calls: Arc<AtomicUsize>,
    }

    impl<B: Backend> Inkling2WeightBackend<B> for InstrumentedExternalBackend<B> {
        fn embed_norm_bf16(
            &self,
            enc: &mut B::Batch,
            kernels: &Inkling2Kernels<B>,
            token_ids: B::View<'_>,
            out_bf16: B::View<'_>,
            num_tokens: usize,
            eps: f32,
        ) -> tensa_inkling2::Result<()> {
            self.embed_calls.fetch_add(1, Ordering::Relaxed);
            self.inner
                .embed_norm_bf16(enc, kernels, token_ids, out_bf16, num_tokens, eps)
        }

        fn linear_proj(
            &self,
            enc: &mut B::Batch,
            kernels: &Inkling2Kernels<B>,
            tag: LinearTag,
            phys: PhysLayerIdx,
            x: B::View<'_>,
            out: B::View<'_>,
            m: usize,
            x_is_f32: bool,
            out_is_f32: bool,
        ) -> tensa_inkling2::Result<()> {
            self.linear_calls.fetch_add(1, Ordering::Relaxed);
            self.inner
                .linear_proj(enc, kernels, tag, phys, x, out, m, x_is_f32, out_is_f32)
        }

        fn moe_forward_f32(
            &self,
            enc: &mut B::Batch,
            nvfp_ops: &SharedNvfpOps<B>,
            phys: PhysLayerIdx,
            x_bf16: B::View<'_>,
            topk_idx_u32: B::View<'_>,
            topk_w_f32: B::View<'_>,
            inter_bf16: B::View<'_>,
            out_f32: B::View<'_>,
            num_tokens: usize,
        ) -> tensa_inkling2::Result<()> {
            self.moe_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.moe_forward_f32(
                enc,
                nvfp_ops,
                phys,
                x_bf16,
                topk_idx_u32,
                topk_w_f32,
                inter_bf16,
                out_f32,
                num_tokens,
            )
        }

        fn lm_head_f32(
            &self,
            enc: &mut B::Batch,
            kernels: &Inkling2Kernels<B>,
            x_bf16: B::View<'_>,
            logits_f32: B::View<'_>,
            m: usize,
        ) -> tensa_inkling2::Result<()> {
            self.lm_head_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.lm_head_f32(enc, kernels, x_bf16, logits_f32, m)
        }

        fn side_weights(&self) -> &Inkling2SideWeights<B> {
            self.inner.side_weights()
        }

        fn resident_bytes(&self) -> u64 {
            self.inner.resident_bytes()
        }
    }

    #[test]
    fn test_should_run_external_pluggable_weight_backend_without_core_graph_edits() {
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let tc = synthetic_text_config();
        let tmp = tempfile::tempdir().expect("tempdir");
        write_synthetic_text_checkpoint(tmp.path(), &tc, 321);

        let ref_model =
            Inkling2Model::load_official(Arc::clone(&dev), tmp.path()).expect("load ref");
        let cfg = Inkling2Config::load_from_dir(tmp.path()).expect("cfg");
        let inner = OfficialMixedWeights::load_from_dir(dev.as_ref(), tmp.path(), &cfg.text_config)
            .expect("w");

        let embed_calls = Arc::new(AtomicUsize::new(0));
        let linear_calls = Arc::new(AtomicUsize::new(0));
        let moe_calls = Arc::new(AtomicUsize::new(0));
        let lm_head_calls = Arc::new(AtomicUsize::new(0));
        let plugin = InstrumentedExternalBackend {
            inner,
            embed_calls: Arc::clone(&embed_calls),
            linear_calls: Arc::clone(&linear_calls),
            moe_calls: Arc::clone(&moe_calls),
            lm_head_calls: Arc::clone(&lm_head_calls),
        };
        let plugin_model =
            Inkling2Model::from_weight_backend(Arc::clone(&dev), cfg, Box::new(plugin))
                .expect("from_weight_backend");

        let prompt = [1_u32, 7, 23, 42, 11, 88];
        let mut c_ref = ref_model.alloc_cache(64).expect("c_ref");
        let mut c_plug = plugin_model.alloc_cache(64).expect("c_plug");
        let out_ref = ref_model
            .forward_tokens_last_logits(&prompt, &mut c_ref, false)
            .expect("ref fwd");
        let out_plug = plugin_model
            .forward_tokens_last_logits(&prompt, &mut c_plug, false)
            .expect("plug fwd");

        assert_eq!(out_ref.logits, out_plug.logits);
        assert_eq!(embed_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            moe_calls.load(Ordering::Relaxed),
            plugin_model.schedule().steps().len()
        );
        assert!(linear_calls.load(Ordering::Relaxed) > 40);
        assert_eq!(lm_head_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn test_should_run_end_to_end_multimodal_chat_with_inline_png_and_reject_without_vision() {
        use std::sync::atomic::AtomicBool;

        use tensa_inkling2::{
            ChatMessage, ChatRole, GenerationOptions, Inkling2ChatModel, Inkling2Tokenizer,
            KvPrecision, ReasoningEffort, SessionId,
        };

        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let tc = synthetic_text_config();
        let vcfg = synthetic_vision_config(&tc, false);
        let tmp = tempfile::tempdir().expect("tempdir");
        write_synthetic_text_checkpoint(tmp.path(), &tc, 555);
        let vis_path = tmp.path().join("vision.safetensors");
        save_synthetic_vision_safetensors(&vis_path, &tc, &vcfg, 88).expect("save vision");

        // Build a tiny deterministic WordLevel tokenizer whose vocab fits inside tc.vocab_size
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "Describe": 1,
                    "this": 2,
                    "image": 3,
                    "hello": 4
                },
                "unk_token": "<unk>"
            }
        });
        let tok_bytes = serde_json::to_vec(&tok_json).expect("tok json");
        let tok_no_vis = Inkling2Tokenizer::from_bytes(&tok_bytes).expect("tok");
        let tok_vis = Inkling2Tokenizer::from_bytes(&tok_bytes).expect("tok");

        let model_no_vis =
            Inkling2Model::load_official(Arc::clone(&dev), tmp.path()).expect("load model");
        let mut chat_no_vis =
            Inkling2ChatModel::from_parts(model_no_vis, tok_no_vis, 64, KvPrecision::Bf16)
                .expect("chat_no_vis");
        assert!(!chat_no_vis.has_vision());

        let b64_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/\
                       x8AAwMCAO+ip1sAAAAASUVORK5CYII=";
        let img_uri = format!("data:image/png;base64,{b64_png}");
        let msgs = vec![ChatMessage::with_images(
            ChatRole::User,
            "Describe this image",
            vec![img_uri],
        )];
        let mut opts = GenerationOptions::default();
        opts.max_tokens = 4;
        opts.temperature = 0.0;
        opts.reasoning_effort = ReasoningEffort::None;
        let cancel = AtomicBool::new(false);

        // Without vision tower attached, multimodal chat must return a clear InvalidArgs error
        assert!(
            chat_no_vis
                .generate_chat(SessionId::new(), &msgs, &[], &opts, &cancel, |_| {})
                .is_err()
        );

        // With vision tower attached, inline base64 PNG decodes, encodes via GPU ViT, bypasses
        // embed_norm, and generates finite tokens cleanly
        let model_vis =
            Inkling2Model::load_official(Arc::clone(&dev), tmp.path()).expect("load model vis");
        let tower = Inkling2VisionTower::load_from_file(Arc::clone(&dev), &vis_path, &tc, &vcfg)
            .expect("load vision");
        let mut chat_vis = Inkling2ChatModel::from_parts(model_vis, tok_vis, 64, KvPrecision::Bf16)
            .expect("chat_vis")
            .with_vision(tower);
        assert!(chat_vis.has_vision());

        let res = chat_vis
            .generate_chat(SessionId::new(), &msgs, &[], &opts, &cancel, |_| {})
            .expect("multimodal chat generation");
        assert!(
            res.prompt_tokens > 4,
            "image tokens must expand prompt_tokens"
        );
        assert!(res.completion_tokens <= 4);
        assert!(!res.prefix_cache_hit);
    }

    /// Real-checkpoint end-to-end smoke test against the local Hugging Face cache snapshot of
    /// `thinkingmachines/Inkling-2-Mini`. Ignored by default because it requires the ~20 GB
    /// checkpoint and ~22 GiB unified memory; run serially with `-- --ignored --test-threads=1`.
    #[test]
    #[ignore = "requires local ~20 GB thinkingmachines/Inkling-2-Mini HF cache snapshot"]
    fn test_real_inkling2_mini_checkpoint_smoke() {
        use std::sync::atomic::AtomicBool;

        use tensa_inkling2::{
            ChatMessage, ChatRole, GenerationOptions, Inkling2ChatModel, KvPrecision,
            ReasoningEffort, SessionId,
        };
        let dir = std::env::var("INKLING2_MODEL_DIR").unwrap_or_else(|_| {
            let home = std::env::var("HOME").unwrap_or_default();
            let base = std::path::PathBuf::from(home)
                .join(".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots");
            std::fs::read_dir(&base)
                .ok()
                .and_then(|mut rd| rd.find_map(|e| e.ok().map(|e| e.path())))
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        });
        let dir_path = std::path::Path::new(&dir);
        assert!(
            dir_path.join("config.json").is_file(),
            "missing real checkpoint at {}",
            dir_path.display()
        );

        let t0 = std::time::Instant::now();
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let mut chat = Inkling2ChatModel::load_from_dir(dev, dir_path, 4096, KvPrecision::Bf16)
            .expect("load real Inkling-2-Mini");
        let load_s = t0.elapsed().as_secs_f64();
        assert!(
            chat.has_vision(),
            "official checkpoint must load vision tower"
        );
        assert!(
            chat.has_mtp(),
            "official checkpoint must load official DFlare MTP head"
        );

        let msgs = vec![ChatMessage::text(
            ChatRole::User,
            "What is 2 + 2? Answer with just the number.",
        )];
        let mut opts = GenerationOptions::default();
        opts.max_tokens = 32;
        opts.temperature = 0.0;
        opts.reasoning_effort = ReasoningEffort::None;
        let cancel = AtomicBool::new(false);

        let t1 = std::time::Instant::now();
        let res = chat
            .generate_chat(SessionId::new(), &msgs, &[], &opts, &cancel, |_| {})
            .expect("generate_chat real Inkling-2-Mini");
        let gen_s = t1.elapsed().as_secs_f64();
        eprintln!(
            "load={load_s:.2}s resident={:.2} GiB gen={gen_s:.2}s prompt_toks={} comp_toks={} \
             spec_steps={} spec_acc={} finish={:?} text={:?}",
            chat.resident_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            res.prompt_tokens,
            res.completion_tokens,
            res.speculative_steps,
            res.speculative_accepted_tokens,
            res.finish_reason,
            res.text,
        );
        assert!(
            res.text.contains('4'),
            "expected coherent answer containing '4', got text={:?} thinking={:?}",
            res.text,
            res.thinking
        );

        // 1. Official MTP Greedy 128-token benchmark (measures real acceptance rate & tok/s)
        let long_msgs = vec![ChatMessage::text(
            ChatRole::User,
            "Explain how speculative decoding with a multi-token prediction draft head works in \
             large language models, step by step with concrete math.",
        )];
        let mut g_opts = GenerationOptions::default();
        g_opts.max_tokens = 128;
        g_opts.temperature = 0.0;
        g_opts.reasoning_effort = ReasoningEffort::None;
        let mut ttft_greedy_ms: Option<f64> = None;
        let tg = std::time::Instant::now();
        let g_res = chat
            .generate_chat(SessionId::new(), &long_msgs, &[], &g_opts, &cancel, |_| {
                if ttft_greedy_ms.is_none() {
                    ttft_greedy_ms = Some(tg.elapsed().as_secs_f64() * 1000.0);
                }
            })
            .expect("mtp greedy 128");
        let g_total_ms = tg.elapsed().as_secs_f64() * 1000.0;
        let g_ttft = ttft_greedy_ms.unwrap_or(g_total_ms);
        let g_dec_ms = (g_total_ms - g_ttft).max(1.0);
        let g_toks_per_step = if g_res.speculative_steps > 0 {
            g_res.completion_tokens as f64 / g_res.speculative_steps as f64
        } else {
            1.0
        };
        let g_dec_tps = g_res.completion_tokens as f64 * 1000.0 / g_dec_ms;
        eprintln!(
            "MTP-GREEDY(128): TTFT={g_ttft:.1}ms | total={g_total_ms:.1}ms | comp={} | steps={} | \
             accepted={} | avg_tok/step={g_toks_per_step:.2} | decode={g_dec_tps:.2} tok/s | \
             e2e={:.2} tok/s",
            g_res.completion_tokens,
            g_res.speculative_steps,
            g_res.speculative_accepted_tokens,
            g_res.completion_tokens as f64 * 1000.0 / g_total_ms,
        );

        // 2. Official MTP Sampled (temperature=0.7, top_p=0.95 — Studio default!) 128-token bench
        let mut s_opts = GenerationOptions::default();
        s_opts.max_tokens = 128;
        s_opts.temperature = 0.7;
        s_opts.top_p = 0.95;
        s_opts.reasoning_effort = ReasoningEffort::None;
        let mut ttft_samp_ms: Option<f64> = None;
        let ts = std::time::Instant::now();
        let s_res = chat
            .generate_chat(SessionId::new(), &long_msgs, &[], &s_opts, &cancel, |_| {
                if ttft_samp_ms.is_none() {
                    ttft_samp_ms = Some(ts.elapsed().as_secs_f64() * 1000.0);
                }
            })
            .expect("mtp sampled 128");
        let s_total_ms = ts.elapsed().as_secs_f64() * 1000.0;
        let s_ttft = ttft_samp_ms.unwrap_or(s_total_ms);
        let s_dec_ms = (s_total_ms - s_ttft).max(1.0);
        let s_toks_per_step = if s_res.speculative_steps > 0 {
            s_res.completion_tokens as f64 / s_res.speculative_steps as f64
        } else {
            1.0
        };
        let s_dec_tps = s_res.completion_tokens as f64 * 1000.0 / s_dec_ms;
        eprintln!(
            "MTP-SAMPLED(T=0.7,128): TTFT={s_ttft:.1}ms | total={s_total_ms:.1}ms | comp={} | \
             steps={} | accepted={} | avg_tok/step={s_toks_per_step:.2} | decode={s_dec_tps:.2} \
             tok/s | e2e={:.2} tok/s",
            s_res.completion_tokens,
            s_res.speculative_steps,
            s_res.speculative_accepted_tokens,
            s_res.completion_tokens as f64 * 1000.0 / s_total_ms,
        );

        // 2b. Official MTP Structured Code / Reasoning 256-token benchmark
        let code_msgs = vec![ChatMessage::text(
            ChatRole::User,
            "Write a clean, well-documented Rust implementation of a thread-safe LRU cache with \
             O(1) get and put operations, plus unit tests.",
        )];
        let mut c_opts = GenerationOptions::default();
        c_opts.max_tokens = 256;
        c_opts.temperature = 0.0;
        c_opts.reasoning_effort = ReasoningEffort::None;
        let mut ttft_code_ms: Option<f64> = None;
        let tc_t = std::time::Instant::now();
        let c_res = chat
            .generate_chat(SessionId::new(), &code_msgs, &[], &c_opts, &cancel, |_| {
                if ttft_code_ms.is_none() {
                    ttft_code_ms = Some(tc_t.elapsed().as_secs_f64() * 1000.0);
                }
            })
            .expect("mtp code 256");
        let c_total_ms = tc_t.elapsed().as_secs_f64() * 1000.0;
        let c_ttft = ttft_code_ms.unwrap_or(c_total_ms);
        let c_dec_ms = (c_total_ms - c_ttft).max(1.0);
        let c_toks_per_step = if c_res.speculative_steps > 0 {
            c_res.completion_tokens as f64 / c_res.speculative_steps as f64
        } else {
            1.0
        };
        let c_dec_tps = c_res.completion_tokens as f64 * 1000.0 / c_dec_ms;
        eprintln!(
            "MTP-CODE(256): TTFT={c_ttft:.1}ms | total={c_total_ms:.1}ms | comp={} | steps={} | \
             accepted={} | avg_tok/step={c_toks_per_step:.2} | decode={c_dec_tps:.2} tok/s | \
             e2e={:.2} tok/s",
            c_res.completion_tokens,
            c_res.speculative_steps,
            c_res.speculative_accepted_tokens,
            c_res.completion_tokens as f64 * 1000.0 / c_total_ms,
        );

        // 3. Raw backbone timing: prefill(32), decode(16), and verify(8)
        let mut bench_cache = chat
            .model()
            .alloc_cache_with_precision(1024, KvPrecision::Bf16)
            .expect("bench_cache");
        let bench_prompt: Vec<u32> = (100..132).collect();
        let tp = std::time::Instant::now();
        let pre = chat
            .model()
            .forward_tokens_last_logits(&bench_prompt, &mut bench_cache, false)
            .expect("bench prefill");
        let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;
        let mut cur_tok = pre.greedy_next_token().unwrap_or(1);
        let n_dec = 16usize;
        let td = std::time::Instant::now();
        for _ in 0..n_dec {
            let out = chat
                .model()
                .forward_tokens_last_logits(&[cur_tok], &mut bench_cache, false)
                .expect("bench decode");
            cur_tok = out.greedy_next_token().unwrap_or(1);
        }
        let dec_ms = td.elapsed().as_secs_f64() * 1000.0;
        let ms_per_tok = dec_ms / n_dec as f64;
        let tok_per_s = 1000.0 / ms_per_tok;

        let v8_tokens: Vec<u32> = (200..208).collect();
        let tv8 = std::time::Instant::now();
        let _ = chat
            .model()
            .forward_tokens_with_taps(&v8_tokens, &mut bench_cache, false, false, &[5, 23, 41, 48])
            .expect("verify 8");
        let v8_ms = tv8.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "BENCH prefill(32)={prefill_ms:.1}ms ({:.1} tok/s) | decode(16)={dec_ms:.1}ms \
             ({ms_per_tok:.1} ms/tok, {tok_per_s:.2} tok/s) | verify(8)={v8_ms:.1}ms",
            32_000.0 / prefill_ms,
        );

        // 3b. Step-by-step official MTP timing & acceptance breakdown (10 steps)
        {
            use tensa_inkling2::{Inkling2MtpHead, verify_and_commit_speculative_step};
            let mut d_cache = chat.model().alloc_cache(1024).expect("d_cache");
            let mut mtp_h = Inkling2MtpHead::load_for_model(
                chat.model().device().as_ref(),
                chat.model(),
                dir_path,
                1024,
            )
            .expect("load mtp_h");
            let tok = chat.tokenizer();
            let prompt_txt = "Speculative decoding accelerates large language model inference by";
            let prompt_ids: Vec<u32> = tok
                .encode(prompt_txt, false)
                .expect("enc")
                .get_ids()
                .to_vec();
            let tap_ids = mtp_h.config().target_layer_ids.clone();
            let pre_out = chat
                .model()
                .forward_tokens_with_taps(&prompt_ids, &mut d_cache, false, true, &tap_ids)
                .expect("pre");
            mtp_h
                .observe_cache_taps(chat.model(), &d_cache, prompt_ids.len())
                .expect("obs");
            let mut anchor = pre_out.greedy_next_token().expect("anc");
            for st in 0..10 {
                let td = std::time::Instant::now();
                let drafts = mtp_h
                    .draft_tokens(chat.model(), &[], anchor, 7, d_cache.committed_len())
                    .expect("draft");
                let d_ms = td.elapsed().as_secs_f64() * 1000.0;
                let tv = std::time::Instant::now();
                let v = verify_and_commit_speculative_step(
                    chat.model(),
                    &mut d_cache,
                    anchor,
                    &drafts,
                    &tap_ids,
                )
                .expect("ver");
                let v_ms = tv.elapsed().as_secs_f64() * 1000.0;
                let to = std::time::Instant::now();
                mtp_h
                    .observe_cache_taps(chat.model(), &d_cache, v.committed_tokens.len())
                    .expect("obs2");
                let o_ms = to.elapsed().as_secs_f64() * 1000.0;
                let d_str = tok.decode(&drafts, false).unwrap_or_default();
                let c_str = tok.decode(&v.committed_tokens, false).unwrap_or_default();
                let b_str = tok.decode(&[v.next_token], false).unwrap_or_default();
                eprintln!(
                    "  step {st:2}: draft={d_ms:5.1}ms verify={v_ms:5.1}ms obs={o_ms:4.1}ms | \
                     acc={}/{} | committed={c_str:?} | bonus={b_str:?} | drafts={d_str:?}",
                    v.accepted_drafts, v.proposed_drafts,
                );
                anchor = v.next_token;
            }
        }

        // 4. Exact greedy equivalence check: drop MTP model first (single-model 64 GB budget!),
        //    reload with enable_mtp = false, and verify identical prefix text!
        let mtp_greedy_text = g_res.text.clone();
        drop(bench_cache);
        drop(chat);
        let dev2 = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let mut chat_no_mtp = Inkling2ChatModel::load_with_full_options(
            dev2,
            dir_path,
            4096,
            KvPrecision::Bf16,
            None,
            false,
            false,
        )
        .expect("load without mtp");
        let mut g_check = g_opts.clone();
        g_check.max_tokens = 32;
        let no_mtp_res = chat_no_mtp
            .generate_chat(SessionId::new(), &long_msgs, &[], &g_check, &cancel, |_| {})
            .expect("no-mtp greedy 32");
        eprintln!(
            "PARITY check: mtp_prefix={:?} | no_mtp={:?}",
            mtp_greedy_text.chars().take(120).collect::<String>(),
            no_mtp_res.text.chars().take(120).collect::<String>(),
        );
        // Verify exact prefix match before any near-tie NAX vs GEMV BF16 rounding flip (~1e-3
        // across 48 layers) and coherent long-form output.
        let shared_prefix_len = mtp_greedy_text
            .chars()
            .zip(no_mtp_res.text.chars())
            .take_while(|(a, b)| a == b)
            .count();
        assert!(
            shared_prefix_len >= 40,
            "MTP greedy diverged too early ({shared_prefix_len} chars):\nMTP: {:?}\nREF: {:?}",
            mtp_greedy_text,
            no_mtp_res.text
        );
    }
}
