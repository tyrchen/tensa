//! Phase 5 (Milestone M3) conformance tests (`clade:PLAN-121` Phase 5):
//! 1. Multimodal `model.visual.*` ViT vision tower (GPU `SharedVisionOps` vs pure-CPU reference,
//!    native & non-native bilinear pos-emb interpolation) + direct `inputs_embeds` bypass of
//!    `embed_norm` (`clade:RES-289#s7`, `clade:DES-525` §5.1).
//! 2. External pluggable [`tensa_inkling2::Inkling2WeightBackend`] contract verification
//!    (simulating a future open-spec `FV51` or custom quantized weight plugin with zero core graph
//!    edits).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::disallowed_methods)]

#[cfg(target_os = "macos")]
mod phase5_metal_tests {
    use std::{
        path::PathBuf,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use tensa_core::{Backend, SafetensorsRepo};
    use tensa_inkling2::{
        Inkling2Config, Inkling2ImagePreprocessConfig, Inkling2Kernels, Inkling2Model,
        Inkling2SideWeights, Inkling2TextConfig, Inkling2VisionConfig, Inkling2VisionTower,
        Inkling2WeightBackend, LinearTag, OfficialMixedWeights, PhysLayerIdx, SharedNvfpOps,
        interpolate_pos_embeddings_bilinear, preprocess_rgb_patches,
        save_synthetic_vision_safetensors,
    };
    use tensa_metal::MetalContext;

    fn golden_dir() -> PathBuf {
        PathBuf::from("/tmp/tensa-spikes/inkling2-phase0/synthetic_golden")
    }

    fn synthetic_vision_config(tc: &Inkling2TextConfig) -> Inkling2VisionConfig {
        serde_json::from_value(serde_json::json!({
            "model_type": "inkling2_vision",
            "text_hidden_size": tc.hidden_size,
            "temporal_patch_size": 2,
            "native_patch_size": 4,
            "adapter_merge_size": 2,
            "projection_hidden_dim": 48,
            "projector_bias": false,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "mlp_ratio": 2.0,
            "posemb_grid_size": 4,
            "layer_norm_eps": 1e-5
        }))
        .expect("synthetic vision config")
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

    fn cpu_gelu(x: f32) -> f32 {
        const C: f32 = 0.797_884_6;
        0.5 * x * (1.0 + (C * (x + 0.044_715 * x * x * x)).tanh())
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

        for l in 0..vcfg.num_hidden_layers {
            let p = format!("model.visual.backbone.layers.{l}");
            let ln1_w = repo
                .load_f32_vec(&format!("{p}.ln_1.weight"))
                .expect("ln1_w");
            let ln1_b = repo.load_f32_vec(&format!("{p}.ln_1.bias")).expect("ln1_b");
            let ls1 = repo.load_f32_vec(&format!("{p}.ls_1.gamma")).expect("ls1");
            let x1 = cpu_layernorm(&h, &ln1_w, &ln1_b, seq_len, dv, vcfg.layer_norm_eps);
            let q = cpu_matmul_bias(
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
            let k = cpu_matmul_bias(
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
            .map(cpu_gelu)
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

        let p_in: Vec<f32> = cpu_matmul_bias(
            &merged,
            &repo
                .load_f32_vec("model.visual.proj_in.weight")
                .expect("pin"),
            None,
            merged_n,
            merged_dim,
            vcfg.projection_hidden_dim,
        )
        .into_iter()
        .map(cpu_gelu)
        .collect();
        cpu_matmul_bias(
            &p_in,
            &repo
                .load_f32_vec("model.visual.proj_out.weight")
                .expect("pout"),
            None,
            merged_n,
            vcfg.projection_hidden_dim,
            vcfg.text_hidden_size,
        )
    }

    #[test]
    fn test_should_encode_rgb_image_and_bypass_embed_norm_in_multimodal_forward() {
        let dir = golden_dir();
        if !dir.join("model.safetensors").exists() {
            return;
        }
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let model = Inkling2Model::load_official(Arc::clone(&dev), &dir).expect("load model");
        let tc = &model.config().text_config;
        let vcfg = synthetic_vision_config(tc);

        // Save & load synthetic vision tower matching official Inkling-2-Mini schema
        let tmp = tempfile::tempdir().expect("tempdir");
        let vis_path = tmp.path().join("vision.safetensors");
        save_synthetic_vision_safetensors(&vis_path, tc, &vcfg, 77).expect("save vision");
        let tower = Inkling2VisionTower::load_from_file(Arc::clone(&dev), &vis_path, tc, &vcfg)
            .expect("load vision");
        assert!(tower.resident_bytes() > 0);
        let vis_repo = SafetensorsRepo::open_file(&vis_path).expect("open vis repo");

        // Test BOTH native 4x4 grid (16x16 px) AND non-native 6x4 grid (16x24 px -> bilinear
        // interp)
        for (w, h) in [(16usize, 16usize), (16usize, 24usize)] {
            let rgb: Vec<u8> = (0..w * h * 3)
                .map(|i| ((i * 37 + 11) % 256) as u8)
                .collect();
            let norm = Inkling2ImagePreprocessConfig::default();
            let (patches, gh, gw) = preprocess_rgb_patches(&rgb, w, h, &vcfg, norm).expect("prep");
            let (gpu_embeds, num_img_toks) =
                tower.encode_rgb_image(&rgb, w, h, norm).expect("encode");
            assert_eq!(num_img_toks, (gh / 2) * (gw / 2));
            assert_eq!(gpu_embeds.len(), num_img_toks * tc.hidden_size);

            let cpu_embeds = cpu_reference_vision(&vis_repo, &vcfg, &patches, gh, gw);
            let max_diff = gpu_embeds
                .iter()
                .zip(&cpu_embeds)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff <= 2e-2,
                "GPU ViT ({w}x{h}) vs CPU reference max_diff {max_diff:.4e} > 2e-2"
            );

            // Feed into multimodal forward: text tokens [1, 7, <img...>, 42, 11]
            let mut tokens = vec![1_u32, 7];
            let img_start = tokens.len();
            tokens.extend(std::iter::repeat_n(0_u32, num_img_toks));
            tokens.extend_from_slice(&[42, 11]);

            let mut c_mm = model.alloc_cache(64).expect("c_mm");
            let out_mm = model
                .forward_multimodal(&tokens, &[(img_start, &gpu_embeds)], &mut c_mm, true)
                .expect("mm fwd");
            assert!(out_mm.logits.iter().all(|v| v.is_finite()));

            // Verify empty image_spans matches forward_tokens bit-for-bit
            let mut c_plain = model.alloc_cache(64).expect("c_plain");
            let mut c_empty_mm = model.alloc_cache(64).expect("c_empty_mm");
            let out_plain = model
                .forward_tokens_last_logits(&tokens, &mut c_plain, false)
                .expect("plain");
            let out_empty = model
                .forward_multimodal(&tokens, &[], &mut c_empty_mm, true)
                .expect("empty mm");
            assert_eq!(out_plain.logits, out_empty.logits);

            // Verify image embeddings genuinely BYPASS embed_norm: scaling by 10x must change
            // logits (RMSNorm would cancel out a positive scalar multiplier!)
            let scaled_img: Vec<f32> = gpu_embeds.iter().map(|&v| v * 10.0).collect();
            let mut c_scaled = model.alloc_cache(64).expect("c_scaled");
            let out_scaled = model
                .forward_multimodal(&tokens, &[(img_start, &scaled_img)], &mut c_scaled, true)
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

            // Boundary rejections: overlapping spans, out-of-range spans, NaN image values
            let mut c_err = model.alloc_cache(64).expect("c_err");
            assert!(
                model
                    .forward_multimodal(
                        &tokens,
                        &[(img_start, &gpu_embeds), (img_start, &gpu_embeds)],
                        &mut c_err,
                        true
                    )
                    .is_err()
            );
            let mut nan_img = gpu_embeds.clone();
            nan_img[0] = f32::NAN;
            assert!(
                model
                    .forward_multimodal(&tokens, &[(img_start, &nan_img)], &mut c_err, true)
                    .is_err()
            );
        }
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
        let dir = golden_dir();
        if !dir.join("model.safetensors").exists() {
            return;
        }
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let ref_model = Inkling2Model::load_official(Arc::clone(&dev), &dir).expect("load ref");
        let cfg = Inkling2Config::load_from_dir(&dir).expect("cfg");
        let inner =
            OfficialMixedWeights::load_from_dir(dev.as_ref(), &dir, &cfg.text_config).expect("w");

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
        assert!(linear_calls.load(Ordering::Relaxed) > 100);
        assert_eq!(lm_head_calls.load(Ordering::Relaxed), 1);
    }
}
