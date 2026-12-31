use super::prelude::*;

impl<B: Qwen4Backend> Qwen4Model<B> {
    /// Loads a Qwen4-35B-A3B safetensors checkpoint directly into the GPU memory of backend
    /// `B` and optional load-time GPU dense compression (`native` | `6` | `4`).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files/tensors or GPU allocation errors.
    pub fn from_dir(model_dir: &Path, dense_bits: DenseBits) -> Result<Self> {
        Self::from_dir_with_load_options(
            model_dir,
            &ModelLoadOptions {
                dense_bits,
                ..ModelLoadOptions::default()
            },
        )
    }

    /// Loads a Qwen4-35B-A3B safetensors checkpoint directly into the GPU memory of backend
    /// `B`, optional GPU dense compression (`native` | `6` | `4`), and optional
    /// embedded Lightning MTP draft head loading.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files/tensors or GPU allocation errors.
    pub fn from_dir_with_options(
        model_dir: &Path,
        dense_bits: DenseBits,
        include_mtp: bool,
    ) -> Result<Self> {
        Self::from_dir_with_load_options(
            model_dir,
            &ModelLoadOptions {
                dense_bits,
                include_mtp,
                ..ModelLoadOptions::default()
            },
        )
    }

    /// Loads a Qwen4-35B-A3B checkpoint with full [`ModelLoadOptions`] (`--dense-bits`,
    /// `--vocab-filter`, `--lm-head-bits`, `--ple-bits`, `--ple-resident`, `clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files/tensors, invalid tokenizer path, or GPU
    /// allocation errors.
    pub fn from_dir_with_load_options(model_dir: &Path, opts: &ModelLoadOptions) -> Result<Self> {
        let ctx = Arc::new(B::open()?);
        Self::from_dir_on(ctx, model_dir, opts)
    }

    /// Loads a Qwen4-35B-A3B checkpoint onto a shared GPU context `ctx` (used by `tensa-runtime`
    /// so multiple models share one Metal/CUDA context and memory budget).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files/tensors, invalid tokenizer path, or GPU
    /// allocation errors.
    pub fn from_dir_on(ctx: Arc<B>, model_dir: &Path, opts: &ModelLoadOptions) -> Result<Self> {
        Self::from_dir_on_with_accelerator(ctx, model_dir, opts, None)
    }

    /// Loads a Qwen4-35B-A3B checkpoint onto a shared GPU context `ctx` with an optional
    /// out-of-tree [`PrefillAcceleratorFactory`] (`clade:DES-566`).
    ///
    /// When `accel_factory` is provided, its background initialization runs concurrently with GPU
    /// weight loading; any load error, panic, or model-validation rejection logs a warning and
    /// falls back cleanly to standard GPU prefill.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files/tensors, invalid tokenizer path, or GPU
    /// allocation errors.
    pub fn from_dir_on_with_accelerator(
        ctx: Arc<B>,
        model_dir: &Path,
        opts: &ModelLoadOptions,
        accel_factory: Option<Arc<dyn PrefillAcceleratorFactory<B>>>,
    ) -> Result<Self> {
        if crate::engine::gguf_loader::is_gguf_model_path(model_dir) {
            return crate::engine::gguf_loader::load_qwen4_from_gguf(
                ctx,
                model_dir,
                opts,
                accel_factory,
            );
        }
        let dense_bits = opts.dense_bits;
        let include_mtp = opts.include_mtp;
        let t0 = Instant::now();
        let pipes = Qwen4Kernels::load(ctx.as_ref())?;
        let config = Qwen4Config::from_dir(model_dir)?;
        let pending_accel = accel_factory.as_deref().map(|factory| {
            (
                factory.name().to_owned(),
                factory.spawn_load(model_dir, &config, opts),
            )
        });
        let repo = Arc::new(SafetensorsRepo::open(model_dir)?);
        let tc = &config.text_config;
        let ple_disk = opts.ple_disk || ple_disk_from_env();
        let estimated_weight_bytes = {
            let total = repo.total_payload_bytes();
            if ple_disk {
                // Layer-1 PLE n-gram hash table (~12.23 GiB) is streamed from disk when `ple_disk`.
                let ple_bytes = repo
                    .tensor_names()
                    .filter(|n| n.contains("ple") || n.contains("ngram"))
                    .filter_map(|n| repo.meta(n).map(|m| m.len_bytes as u64))
                    .fold(0_u64, u64::saturating_add);
                total.saturating_sub(ple_bytes)
            } else {
                total
            }
        };
        let _load_reservation =
            SafetensorsRepo::preflight_bytes(ctx.as_ref(), estimated_weight_bytes, "qwen4")?;

        // Detect weight prefix & HF/mlx-vlm offset-norm (`1 + w`) convention.
        let (root_pfx, lm_head_key, fold_one) = detect_prefix_and_fold(&repo)?;
        let eos_ids = config.all_eos_token_ids();
        let eos_token_id =
            i32::try_from(eos_ids.first().copied().unwrap_or(248_046)).unwrap_or(248_046);

        let embed = load_quant_linear(
            &*ctx,
            &repo,
            &format!("{root_pfx}embed_tokens"),
            tc.hidden_size,
        )?;
        let mut lm_head = load_quant_linear(&*ctx, &repo, &lm_head_key, tc.hidden_size)?;

        // Optional output-head language pruning (`--vocab-filter zh-en`, `clade:DES-399`):
        // compacts ONLY `lm_head` (and downstream 3-bit `draft_lm_head`) while leaving
        // `embed_tokens` and the 12.23 GiB Layer-1 PLE n-gram hash table 100% untouched!
        let vocab_map: Option<Arc<VocabProjectionMap<B>>> = match opts.vocab_filter {
            VocabFilter::All => None,
            VocabFilter::ZhEn => {
                let tok_path = opts
                    .tokenizer_path
                    .clone()
                    .unwrap_or_else(|| model_dir.join("tokenizer.json"));
                let keep_ids = build_zh_en_vocab_keep_ids(&tok_path, tc.vocab_size, &eos_ids)?;
                let vm = VocabProjectionMap::from_keep_ids(&*ctx, &keep_ids, tc.vocab_size)?;
                lm_head = lm_head.compact_rows(&*ctx, &keep_ids)?;
                Some(Arc::new(vm))
            }
        };

        let expert_cache_budget_mib = opts
            .expert_cache_mib
            .or_else(expert_cache_mib_from_env)
            .filter(|_| pipes.has_paged_moe());
        let mut paged_disk_layouts: Vec<LayerExpertDiskLayout> = Vec::new();
        let mut paged_slot_layout = None;
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);

        for i in 0..tc.num_hidden_layers {
            let lp = format!("{root_pfx}layers.{i}");
            let ple = if let Some(ple_idx) = tc.ple_index_for_layer(i) {
                Some(load_ple(
                    &ctx,
                    &pipes,
                    &repo,
                    &format!("{lp}.ple"),
                    tc,
                    ple_idx,
                    fold_one,
                    opts.ple_bits,
                    ple_disk,
                )?)
            } else {
                None
            };

            let attn_hc = load_hc(
                &*ctx,
                &repo,
                &format!("{lp}.attn_hyper_connection"),
                tc,
                fold_one,
                true,
            )?;

            let mixer = if tc.is_full_attention(i) {
                Mixer::Qsa(load_qsa(
                    &*ctx,
                    &repo,
                    &format!("{lp}.self_attn"),
                    tc,
                    fold_one,
                )?)
            } else {
                Mixer::Gdn(load_gdn(&*ctx, &repo, &format!("{lp}.linear_attn"), tc)?)
            };

            let mlp_hc = load_hc(
                &*ctx,
                &repo,
                &format!("{lp}.mlp_hyper_connection"),
                tc,
                fold_one,
                true,
            )?;

            let mlp = if expert_cache_budget_mib.is_some() {
                let (disk, layout) = LayerExpertDiskLayout::from_repo(
                    &repo,
                    &format!("{lp}.mlp"),
                    tc.num_experts as usize,
                )?;
                if let Some(prev) = paged_slot_layout {
                    if prev != layout {
                        return Err(EngineError::InvalidConfig(format!(
                            "layer {i} switch_mlp expert layout differs from layer 0"
                        )));
                    }
                } else {
                    paged_slot_layout = Some(layout);
                }
                paged_disk_layouts.push(disk);
                load_moe_paged(&*ctx, &repo, &format!("{lp}.mlp"), tc, i)?
            } else {
                load_moe(&*ctx, &repo, &format!("{lp}.mlp"), tc)?
            };

            layers.push(Layer {
                ple,
                attn_hc,
                mixer,
                mlp_hc,
                mlp,
            });
        }

        let mut final_hc = load_hc(
            &*ctx,
            &repo,
            &format!("{root_pfx}hyper_connection_mixer"),
            tc,
            fold_one,
            false,
        )?;

        let (compressed_count, marlin_repack_ms) =
            super::loader_repack::repack_and_requantize_layers(
                &*ctx,
                &pipes,
                tc,
                dense_bits,
                &mut layers,
                &mut final_hc,
            )?;

        // Detect and load embedded 1-layer Lightning MTP draft head + 3-bit shortlist
        // `draft_lm_head` BEFORE optional 4-bit `lm_head` requantization so 3-bit drafting
        // quantizes straight from the higher-precision 6-bit source (`clade:DES-399`).
        let mtp = if include_mtp {
            MtpHead::try_load(
                &*ctx,
                &pipes,
                &repo,
                tc,
                &lm_head,
                fold_one,
                dense_bits,
                vocab_map.clone(),
            )?
        } else {
            None
        };

        // Optional load-time 6-bit -> 4-bit GPU compression on `lm_head` (`clade:DES-399`,
        // `clade:RFC-132` P2: `--dense-bits 4` also compresses `lm_head` to 4-bit Marlin after
        // `MtpHead` is loaded from the full-precision source, halving `lm_head` HBM traffic).
        let lm_head_target = opts
            .lm_head_bits
            .target_bits()
            .or_else(|| (dense_bits == DenseBits::Bits4).then_some(4));
        if let Some(target_bits) = lm_head_target
            && lm_head.bits > target_bits
        {
            lm_head = lm_head.requantize(&*ctx, &pipes, target_bits)?;
        }

        // Repack `lm_head` to SM80+ Marlin (lossless 6-bit -> 8-bit Marlin or 4-bit Marlin)
        // when Marlin is enabled, dropping the raw `lm_head` buffers immediately.
        let lm_head = if pipes.has_marlin()
            && matches!(lm_head.bits, 4 | 6 | 8)
            && matches!(lm_head.group_size, 64 | 128)
            && lm_head.in_dim.is_multiple_of(64)
        {
            let mut batch = ctx.begin_batch()?;
            let m = pipes.marlin_repack_linear(&*ctx, &mut batch, &lm_head)?;
            batch.commit_and_wait()?;
            LinearWeight::Marlin(m)
        } else {
            LinearWeight::Raw(lm_head)
        };

        let (dflash2_dir_eff, dflash2_fmt_eff) = if let Some(dir) = opts.dflash2_dir.clone() {
            (Some(dir), opts.dflash2_format)
        } else {
            (
                dflash2_dir_from_env(),
                crate::engine::dflash2::DFlash2WeightFormat::from_env(),
            )
        };
        let dflash2 = if let Some(df_dir) = dflash2_dir_eff
            && pipes.has_dflash2()
        {
            let df_cfg = DFlash2Config::from_dir(&df_dir, tc)?;
            let mask_emb =
                extract_quant_embed_row(&*ctx, &pipes, &embed, tc, df_cfg.mask_token_id)?;
            Some(Arc::new(DFlash2Model::load(
                &*ctx,
                &df_dir,
                tc,
                mask_emb,
                dflash2_fmt_eff,
            )?))
        } else {
            None
        };

        let expert_cache = if let (Some(budget_mib), Some(layout)) =
            (expert_cache_budget_mib, paged_slot_layout)
        {
            let min_experts = (tc.num_experts_per_tok as usize).max(8);
            Some(Arc::new(ExpertSlabCache::new(
                &*ctx,
                Arc::clone(&repo),
                paged_disk_layouts,
                layout,
                tc.num_experts as usize,
                budget_mib,
                min_experts,
            )?))
        } else {
            None
        };

        // Keep all active model weight buffers resident through the backend residency set (a
        // queue-attached `MTLResidencySet` on Metal, eliminating per-token IOAccelerator
        // wire/unwire overhead across ~1,800+ model buffers!).
        let residency = {
            let mut bufs: Vec<&B::Buffer> = Vec::with_capacity(1900);
            fn push_qw<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, q: &'a QuantWeight<B>) {
                v.push(&q.w_q);
                v.push(&q.scales);
                v.push(&q.biases);
            }
            fn push_hc<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, h: &'a GatedResidual<B>) {
                v.push(&h.hc_norm);
                h.down.push_buffers(v);
                h.up.push_buffers(v);
            }
            push_qw(&mut bufs, &embed);
            lm_head.push_buffers(&mut bufs);
            if let Some(vm) = &vocab_map {
                bufs.push(&vm.compact_to_orig);
                bufs.push(&vm.orig_to_compact);
            }
            push_hc(&mut bufs, &final_hc);
            if let Some(m) = &mtp {
                m.collect_buffers(&mut bufs);
            }
            for l in &layers {
                if let Some(p) = &l.ple {
                    if let PleTable::Resident(ResidentPleBuffers {
                        mults,
                        head_sizes,
                        head_row_offs,
                        table_w,
                        table_s,
                        table_b,
                        ..
                    }) = &p.table
                    {
                        bufs.push(mults);
                        bufs.push(head_sizes);
                        bufs.push(head_row_offs);
                        if opts.ple_resident {
                            bufs.push(table_w);
                            bufs.push(table_s);
                            bufs.push(table_b);
                        }
                    }
                    push_qw(&mut bufs, &p.key_proj);
                    push_qw(&mut bufs, &p.value_proj);
                    bufs.push(&p.norm_key);
                    bufs.push(&p.norm_query);
                    bufs.push(&p.norm_conv);
                    bufs.push(&p.conv_w);
                }
                push_hc(&mut bufs, &l.attn_hc);
                push_hc(&mut bufs, &l.mlp_hc);
                match &l.mixer {
                    Mixer::Gdn(g) => {
                        g.in_proj.push_buffers(&mut bufs);
                        bufs.push(&g.conv_w);
                        bufs.push(&g.a_log);
                        bufs.push(&g.dt_bias);
                        bufs.push(&g.norm_w);
                        g.out_proj.push_buffers(&mut bufs);
                    }
                    Mixer::Qsa(q) => {
                        q.in_proj.push_buffers(&mut bufs);
                        bufs.push(&q.q_norm);
                        bufs.push(&q.k_norm);
                        bufs.push(&q.idx_q_norm);
                        bufs.push(&q.idx_k_norm);
                        q.o_proj.push_buffers(&mut bufs);
                    }
                }
                bufs.push(&l.mlp.gate_w);
                l.mlp.routed.push_buffers(&mut bufs);
                l.mlp.shared_gate_up.push_buffers(&mut bufs);
                l.mlp.shared_down.push_buffers(&mut bufs);
                push_qw(&mut bufs, &l.mlp.shared_gate);
            }
            if let Some(ec) = &expert_cache {
                ec.with_residency_buffers(|ec_bufs| {
                    let mut all: Vec<&B::Buffer> = Vec::with_capacity(bufs.len() + ec_bufs.len());
                    all.extend_from_slice(&bufs);
                    all.extend_from_slice(ec_bufs);
                    ctx.wire_buffers(&all).ok()
                })
            } else {
                ctx.wire_buffers(&bufs).ok()
            }
        };

        let lm_head_mib = lm_head.len_bytes() / (1024 * 1024);
        let (ple_bits_actual, ple_mib) =
            layers
                .iter()
                .find_map(|l| l.ple.as_ref())
                .map_or((0, 0), |p| {
                    let bytes = match &p.table {
                        PleTable::Resident(ResidentPleBuffers {
                            table_w,
                            table_s,
                            table_b,
                            ..
                        }) => table_w.len_bytes() + table_s.len_bytes() + table_b.len_bytes(),
                        PleTable::Disk(_) | PleTable::Progressive { .. } => 0,
                    };
                    (p.bits, bytes / (1024 * 1024))
                });

        const GIB: u64 = 1024 * 1024 * 1024;
        let requested_gdn_dtype = if opts.gdn_state_dtype.is_compact() {
            opts.gdn_state_dtype
        } else if let Ok(v) = std::env::var("TENSA_GDN_STATE_DTYPE") {
            GdnStateDtype::from_env_str(&v).unwrap_or(GdnStateDtype::Fp32)
        } else if ctx.caps().is_wide_gpu
            && ctx.recommended_max_working_set_bytes() >= 36 * GIB
            && pipes.has_gdn_int8_state()
        {
            // Bank-conflict-free INT8 GDN (`clade:RFC-132` R3) is both faster than FP16 on A100
            // (22.95 vs 23.99 ms/cyc at B=32 K=2) and halves GDN state VRAM.
            GdnStateDtype::Int8PerRow
        } else if ctx.caps().is_wide_gpu
            && ctx.recommended_max_working_set_bytes() >= 60 * GIB
            && pipes.has_gdn_fp16_state()
        {
            GdnStateDtype::Fp16
        } else {
            GdnStateDtype::Fp32
        };
        let gdn_state_dtype = match requested_gdn_dtype {
            GdnStateDtype::Int8PerRow if pipes.has_gdn_int8_state() => GdnStateDtype::Int8PerRow,
            GdnStateDtype::Int8PerRow if pipes.has_gdn_fp16_state() => GdnStateDtype::Fp16,
            GdnStateDtype::Fp16 if pipes.has_gdn_fp16_state() => GdnStateDtype::Fp16,
            _ => GdnStateDtype::Fp32,
        };

        let (paged_kv_policy, paged_kv_mode) = if let Ok(v) = std::env::var("TENSA_QWEN4_PAGED_KV")
        {
            let low = v.trim().to_ascii_lowercase();
            match low.as_str() {
                "off" | "0" | "false" | "no" | "disabled" => {
                    (PagedKvPolicy::Off, QsaKvMode::ContiguousBf16)
                }
                "auto" => (PagedKvPolicy::Auto, QsaKvMode::PagedQ4Nvme),
                "bf16" | "paged_bf16" => (PagedKvPolicy::On, QsaKvMode::PagedBf16),
                "q4" | "paged_q4" => (PagedKvPolicy::On, QsaKvMode::PagedQ4),
                "1" | "true" | "yes" | "on" | "enabled" | "nvme" | "paged_q4_nvme" => {
                    (PagedKvPolicy::On, QsaKvMode::PagedQ4Nvme)
                }
                _ => (opts.paged_kv_policy, opts.paged_kv_mode),
            }
        } else {
            let mode = if opts.paged_kv_mode == QsaKvMode::ContiguousBf16 {
                QsaKvMode::PagedQ4Nvme
            } else {
                opts.paged_kv_mode
            };
            (opts.paged_kv_policy, mode)
        };
        let paged_kv_threshold = std::env::var("TENSA_QWEN4_PAGED_KV_THRESHOLD")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(opts.paged_kv_threshold);
        let paged_kv_hot_tokens = std::env::var("TENSA_QWEN4_KV_HOT_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v >= PAGE_TOKENS)
            .unwrap_or_else(|| opts.paged_kv_hot_tokens.max(PAGE_TOKENS));
        let paged_kv_spill_dir = opts
            .paged_kv_spill_dir
            .clone()
            .or_else(|| std::env::var_os("TENSA_QWEN4_KV_SPILL_DIR").map(std::path::PathBuf::from));
        let kv_snapshot_dir = opts
            .kv_snapshot_dir
            .clone()
            .unwrap_or_else(default_snapshot_dir);
        let quant_tag = format!(
            "dense={}|ple={}|lm={}|vocab={}",
            dense_bits, opts.ple_bits, opts.lm_head_bits, opts.vocab_filter
        );
        let snapshot_fingerprint =
            ModelFingerprint::compute(&config.text_config, model_dir, &quant_tag);

        tracing::info!(
            device = ctx.device_name(),
            load_secs = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            marlin_repack_ms = format_args!("{marlin_repack_ms:.1}"),
            dense_bits = %dense_bits,
            gdn_state_dtype = ?gdn_state_dtype,
            paged_kv_policy = %paged_kv_policy,
            paged_kv_threshold,
            paged_kv_mode = ?paged_kv_mode,
            paged_kv_hot_tokens,
            vocab_filter = %opts.vocab_filter,
            active_vocab = lm_head.out_dim(),
            lm_head_bits = lm_head.bits(),
            lm_head_mib,
            ple_bits = ple_bits_actual,
            ple_mib,
            ple_resident = opts.ple_resident && !ple_disk,
            ple_disk,
            compressed_count,
            fold_one,
            has_mtp = mtp.is_some(),
            wired_mib = residency.as_ref().map_or(0, |r| r.allocated_bytes() / (1024 * 1024)),
            "loaded 40-layer Qwen4Model"
        );

        let vision = LazyVisionTower::init(
            &*ctx,
            model_dir,
            &repo,
            config.vision_config.as_ref(),
            opts.vision_policy,
        )?;
        let mut model = Self {
            ctx,
            pipes,
            config,
            embed,
            layers,
            final_hc,
            lm_head,
            vocab_map,
            mtp,
            dflash2,
            vision,
            eos_token_id,
            gdn_state_dtype,
            paged_kv_policy,
            paged_kv_threshold,
            paged_kv_mode,
            paged_kv_hot_tokens,
            paged_kv_spill_dir,
            kv_snapshot_dir,
            snapshot_fingerprint,
            expert_cache,
            lora_adapter: None,
            prefill_accelerator: None,
            prefill_accelerated_chunks: AtomicUsize::new(0),
            _residency: residency,
        };
        if let Some((accel_name, pending)) = pending_accel {
            let accel = finalize_pending_accelerator(&accel_name, pending, |a| {
                a.validate_model(&model.prefill_context())
            });
            model.prefill_accelerator = accel;
        }
        // Eager startup GPU residency page-in (opt-out via `TENSA_STARTUP_PAGE_IN=0` or
        // `ModelLoadOptions::startup_page_in = false`, `clade:DES-566`) so the first inference
        // request avoids cold `IOAccelerator` page-table wiring stalls.
        if opts.startup_page_in && startup_page_in_from_env() && model._residency.is_some() {
            let handled_by_accel = model
                .prefill_accelerator
                .as_deref()
                .and_then(|accel| match accel.warmup_page_in(&model.prefill_context()) {
                    Ok(handled) => Some(handled),
                    Err(err) => {
                        tracing::warn!(
                            accelerator = accel.name(),
                            error = %err,
                            "prefill accelerator startup page-in failed; falling back to generic GPU page-in"
                        );
                        None
                    }
                })
                .unwrap_or(false);
            if !handled_by_accel {
                model.run_generic_startup_page_in();
            }
        }
        if let Some(lora_dir) = opts.lora_dir.clone().or_else(lora_dir_from_env) {
            let mounted = model.load_lora_dir(&lora_dir)?;
            tracing::info!(
                lora_dir = %lora_dir.display(),
                mounted_slices = mounted,
                "hot-mounted LoRA adapter at load time"
            );
        }
        Ok(model)
    }

    /// Assembles a [`Qwen4Model`] from already-loaded layers and weights (used by the GGUF loader
    /// to share GPU residency wiring, GDN state dtype selection, Paged KV setup, startup page-in,
    /// and LoRA mounting with the SafeTensors loader).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_from_gguf_parts(
        ctx: Arc<B>,
        pipes: Qwen4Kernels<B>,
        config: Qwen4Config,
        embed: QuantWeight<B>,
        layers: Vec<Layer<B>>,
        final_hc: GatedResidual<B>,
        lm_head: LinearWeight<B>,
        vocab_map: Option<Arc<VocabProjectionMap<B>>>,
        dflash2: Option<Arc<DFlash2Model<B>>>,
        eos_token_id: i32,
        model_path: &Path,
        opts: &ModelLoadOptions,
        pending_accel: Option<(String, crate::engine::PendingPrefillAccelerator<B>)>,
        load_started: Instant,
        quant_summary: &str,
    ) -> Result<Self> {
        let residency = {
            let mut bufs: Vec<&B::Buffer> = Vec::with_capacity(1900);
            fn push_qw<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, q: &'a QuantWeight<B>) {
                v.push(&q.w_q);
                v.push(&q.scales);
                v.push(&q.biases);
            }
            fn push_hc<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, h: &'a GatedResidual<B>) {
                v.push(&h.hc_norm);
                h.down.push_buffers(v);
                h.up.push_buffers(v);
            }
            push_qw(&mut bufs, &embed);
            lm_head.push_buffers(&mut bufs);
            if let Some(vm) = &vocab_map {
                bufs.push(&vm.compact_to_orig);
                bufs.push(&vm.orig_to_compact);
            }
            push_hc(&mut bufs, &final_hc);
            for l in &layers {
                if let Some(p) = &l.ple {
                    push_qw(&mut bufs, &p.key_proj);
                    push_qw(&mut bufs, &p.value_proj);
                    bufs.push(&p.norm_key);
                    bufs.push(&p.norm_query);
                    bufs.push(&p.norm_conv);
                    bufs.push(&p.conv_w);
                }
                push_hc(&mut bufs, &l.attn_hc);
                push_hc(&mut bufs, &l.mlp_hc);
                match &l.mixer {
                    Mixer::Gdn(g) => {
                        g.in_proj.push_buffers(&mut bufs);
                        bufs.push(&g.conv_w);
                        bufs.push(&g.a_log);
                        bufs.push(&g.dt_bias);
                        bufs.push(&g.norm_w);
                        g.out_proj.push_buffers(&mut bufs);
                    }
                    Mixer::Qsa(q) => {
                        q.in_proj.push_buffers(&mut bufs);
                        bufs.push(&q.q_norm);
                        bufs.push(&q.k_norm);
                        bufs.push(&q.idx_q_norm);
                        bufs.push(&q.idx_k_norm);
                        q.o_proj.push_buffers(&mut bufs);
                    }
                }
                bufs.push(&l.mlp.gate_w);
                l.mlp.routed.push_buffers(&mut bufs);
                l.mlp.shared_gate_up.push_buffers(&mut bufs);
                l.mlp.shared_down.push_buffers(&mut bufs);
                push_qw(&mut bufs, &l.mlp.shared_gate);
            }
            ctx.wire_buffers(&bufs).ok()
        };

        const GIB: u64 = 1024 * 1024 * 1024;
        let requested_gdn_dtype = if opts.gdn_state_dtype.is_compact() {
            opts.gdn_state_dtype
        } else if let Ok(v) = std::env::var("TENSA_GDN_STATE_DTYPE") {
            GdnStateDtype::from_env_str(&v).unwrap_or(GdnStateDtype::Fp32)
        } else if ctx.caps().is_wide_gpu
            && ctx.recommended_max_working_set_bytes() >= 36 * GIB
            && pipes.has_gdn_int8_state()
        {
            GdnStateDtype::Int8PerRow
        } else if ctx.caps().is_wide_gpu
            && ctx.recommended_max_working_set_bytes() >= 60 * GIB
            && pipes.has_gdn_fp16_state()
        {
            GdnStateDtype::Fp16
        } else {
            GdnStateDtype::Fp32
        };
        let gdn_state_dtype = match requested_gdn_dtype {
            GdnStateDtype::Int8PerRow if pipes.has_gdn_int8_state() => GdnStateDtype::Int8PerRow,
            GdnStateDtype::Int8PerRow if pipes.has_gdn_fp16_state() => GdnStateDtype::Fp16,
            GdnStateDtype::Fp16 if pipes.has_gdn_fp16_state() => GdnStateDtype::Fp16,
            _ => GdnStateDtype::Fp32,
        };

        let (paged_kv_policy, paged_kv_mode) = if let Ok(v) = std::env::var("TENSA_QWEN4_PAGED_KV")
        {
            let low = v.trim().to_ascii_lowercase();
            match low.as_str() {
                "off" | "0" | "false" | "no" | "disabled" => {
                    (PagedKvPolicy::Off, QsaKvMode::ContiguousBf16)
                }
                "auto" => (PagedKvPolicy::Auto, QsaKvMode::PagedQ4Nvme),
                "bf16" | "paged_bf16" => (PagedKvPolicy::On, QsaKvMode::PagedBf16),
                "q4" | "paged_q4" => (PagedKvPolicy::On, QsaKvMode::PagedQ4),
                "1" | "true" | "yes" | "on" | "enabled" | "nvme" | "paged_q4_nvme" => {
                    (PagedKvPolicy::On, QsaKvMode::PagedQ4Nvme)
                }
                _ => (opts.paged_kv_policy, opts.paged_kv_mode),
            }
        } else {
            let mode = if opts.paged_kv_mode == QsaKvMode::ContiguousBf16 {
                QsaKvMode::PagedQ4Nvme
            } else {
                opts.paged_kv_mode
            };
            (opts.paged_kv_policy, mode)
        };
        let paged_kv_threshold = std::env::var("TENSA_QWEN4_PAGED_KV_THRESHOLD")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(opts.paged_kv_threshold);
        let paged_kv_hot_tokens = std::env::var("TENSA_QWEN4_KV_HOT_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v >= PAGE_TOKENS)
            .unwrap_or_else(|| opts.paged_kv_hot_tokens.max(PAGE_TOKENS));
        let paged_kv_spill_dir = opts
            .paged_kv_spill_dir
            .clone()
            .or_else(|| std::env::var_os("TENSA_QWEN4_KV_SPILL_DIR").map(std::path::PathBuf::from));
        let kv_snapshot_dir = opts
            .kv_snapshot_dir
            .clone()
            .unwrap_or_else(default_snapshot_dir);
        let quant_tag = format!(
            "gguf={quant_summary}|dense={}|lm={}|vocab={}",
            opts.dense_bits, opts.lm_head_bits, opts.vocab_filter
        );
        let fp_dir = if model_path.is_file() {
            model_path.parent().unwrap_or(model_path)
        } else {
            model_path
        };
        let snapshot_fingerprint =
            ModelFingerprint::compute(&config.text_config, fp_dir, &quant_tag);

        tracing::info!(
            device = ctx.device_name(),
            load_secs = format_args!("{:.2}", load_started.elapsed().as_secs_f64()),
            layers = layers.len(),
            gguf_quant = quant_summary,
            dense_bits = %opts.dense_bits,
            gdn_state_dtype = ?gdn_state_dtype,
            active_vocab = lm_head.out_dim(),
            lm_head_bits = lm_head.bits(),
            ple_disk = true,
            wired_mib = residency.as_ref().map_or(0, |r| r.allocated_bytes() / (1024 * 1024)),
            "loaded GGUF Qwen4Model (native 3D GGUF MoE + on-disk GGUF PLE)"
        );

        let mut model = Self {
            ctx,
            pipes,
            config,
            embed,
            layers,
            final_hc,
            lm_head,
            vocab_map,
            mtp: None,
            dflash2,
            vision: LazyVisionTower::Disabled,
            eos_token_id,
            gdn_state_dtype,
            paged_kv_policy,
            paged_kv_threshold,
            paged_kv_mode,
            paged_kv_hot_tokens,
            paged_kv_spill_dir,
            kv_snapshot_dir,
            snapshot_fingerprint,
            expert_cache: None,
            lora_adapter: None,
            prefill_accelerator: None,
            prefill_accelerated_chunks: AtomicUsize::new(0),
            _residency: residency,
        };
        if let Some((accel_name, pending)) = pending_accel {
            let accel = finalize_pending_accelerator(&accel_name, pending, |a| {
                a.validate_model(&model.prefill_context())
            });
            model.prefill_accelerator = accel;
        }
        if opts.startup_page_in && startup_page_in_from_env() && model._residency.is_some() {
            let handled_by_accel = model
                .prefill_accelerator
                .as_deref()
                .and_then(|accel| match accel.warmup_page_in(&model.prefill_context()) {
                    Ok(handled) => Some(handled),
                    Err(err) => {
                        tracing::warn!(
                            accelerator = accel.name(),
                            error = %err,
                            "prefill accelerator startup page-in failed; falling back to generic GPU page-in"
                        );
                        None
                    }
                })
                .unwrap_or(false);
            if !handled_by_accel {
                model.run_generic_startup_page_in();
            }
        }
        if let Some(lora_dir) = opts.lora_dir.clone().or_else(lora_dir_from_env) {
            let mounted = model.load_lora_dir(&lora_dir)?;
            tracing::info!(
                lora_dir = %lora_dir.display(),
                mounted_slices = mounted,
                "hot-mounted LoRA adapter at load time"
            );
        }
        Ok(model)
    }
}
