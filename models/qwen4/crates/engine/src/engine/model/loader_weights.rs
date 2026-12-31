use super::prelude::*;

pub(super) fn detect_prefix_and_fold(repo: &SafetensorsRepo) -> Result<(String, String, bool)> {
    if repo
        .meta("language_model.model.embed_tokens.weight")
        .is_some()
    {
        let has_ple_shards = repo
            .meta("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight")
            .is_some();
        return Ok((
            "language_model.model.".to_owned(),
            "language_model.lm_head".to_owned(),
            has_ple_shards,
        ));
    }
    if repo
        .meta("model.language_model.embed_tokens.weight")
        .is_some()
    {
        return Ok((
            "model.language_model.".to_owned(),
            "lm_head".to_owned(),
            true,
        ));
    }
    if repo.meta("model.embed_tokens.weight").is_some() {
        return Ok(("model.".to_owned(), "lm_head".to_owned(), false));
    }
    Err(EngineError::InvalidConfig(
        "could not detect Qwen4 tensor prefix in safetensors repo".to_owned(),
    ))
}

pub(crate) fn load_quant_linear<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    in_dim: u32,
) -> Result<QuantWeight<B>> {
    let (w_meta, w_q) = repo.load_buffer(ctx, &format!("{prefix}.weight"))?;
    let (s_meta, scales) = repo.load_buffer(ctx, &format!("{prefix}.scales"))?;
    let (_, biases) = repo.load_buffer(ctx, &format!("{prefix}.biases"))?;
    let out_dim = u32::try_from(*w_meta.shape.first().unwrap_or(&0)).unwrap_or(0);
    let w_cols = u32::try_from(*w_meta.shape.get(1).unwrap_or(&0)).unwrap_or(0);
    let s_cols = u32::try_from(*s_meta.shape.get(1).unwrap_or(&1)).unwrap_or(1);
    let group_size = in_dim / s_cols.max(1);
    let bits = (w_cols * 32) / in_dim.max(1);
    Ok(QuantWeight {
        w_q,
        scales,
        biases,
        out_dim,
        in_dim,
        bits,
        group_size,
    })
}

pub(crate) fn load_hc<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
    fold_one: bool,
    emit_inject: bool,
) -> Result<GatedResidual<B>> {
    let hc_d = tc
        .hc_count
        .checked_mul(tc.hidden_size)
        .ok_or_else(|| EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned()))?;
    let hc_norm = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.hc_norm.weight"), fold_one)?;
    let down_base = load_quant_linear(ctx, repo, &format!("{prefix}.input_mix_weight_down"), hc_d)?;
    let down = if emit_inject
        && repo
            .meta(&format!("{prefix}.block_inject_weight.weight"))
            .is_some()
    {
        let inj = load_quant_linear(ctx, repo, &format!("{prefix}.block_inject_weight"), hc_d)?;
        QuantWeight::concat_rows(ctx, &[&down_base, &inj])?
    } else {
        down_base
    };
    let up = load_quant_linear(
        ctx,
        repo,
        &format!("{prefix}.input_mix_weight_up"),
        tc.hc_lowrank_dim,
    )?;
    Ok(GatedResidual {
        hc_norm,
        down: LinearWeight::Raw(down),
        up: LinearWeight::Raw(up),
        emit_inject,
    })
}

pub(super) fn load_gdn<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
) -> Result<Gdn<B>> {
    let d = tc.hidden_size;
    let qkv = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_qkv"), d)?;
    let z = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_z"), d)?;
    let b = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_b"), d)?;
    let a = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_a"), d)?;
    let s1 = qkv
        .out_dim
        .checked_add(z.out_dim)
        .ok_or_else(|| EngineError::InvalidConfig("GDN in_proj split1 overflow".to_owned()))?;
    let s2 = s1
        .checked_add(b.out_dim)
        .ok_or_else(|| EngineError::InvalidConfig("GDN in_proj split2 overflow".to_owned()))?;
    let splits = [qkv.out_dim, s1, s2];
    let in_proj = QuantWeight::concat_rows(ctx, &[&qkv, &z, &b, &a])?;
    let (_, conv_w) = repo.load_buffer(ctx, &format!("{prefix}.conv1d.weight"))?;
    let a_log = repo.load_f32_buffer(ctx, &format!("{prefix}.A_log"))?;
    let dt_bias = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.dt_bias"), false)?;
    // Note: `linear_attn.norm.weight` is NEVER `1 + w` folded!
    let norm_w = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.norm.weight"), false)?;
    let out_in_dim = tc
        .linear_num_value_heads
        .checked_mul(tc.linear_value_head_dim)
        .ok_or_else(|| {
            EngineError::InvalidConfig(
                "GDN linear_num_value_heads * linear_value_head_dim overflow".to_owned(),
            )
        })?;
    let out_proj = load_quant_linear(ctx, repo, &format!("{prefix}.out_proj"), out_in_dim)?;
    Ok(Gdn {
        in_proj: LinearWeight::Raw(in_proj),
        splits,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        out_proj: LinearWeight::Raw(out_proj),
        lora_in: None,
        lora_out: None,
    })
}

pub(crate) fn load_qsa<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
    fold_one: bool,
) -> Result<Qsa<B>> {
    let d = tc.hidden_size;
    let q = load_quant_linear(ctx, repo, &format!("{prefix}.q_proj"), d)?;
    let k = load_quant_linear(ctx, repo, &format!("{prefix}.k_proj"), d)?;
    let v = load_quant_linear(ctx, repo, &format!("{prefix}.v_proj"), d)?;
    let idx = load_quant_linear(ctx, repo, &format!("{prefix}.indexer.index_qk_proj"), d)?;
    let s1 = q
        .out_dim
        .checked_add(k.out_dim)
        .ok_or_else(|| EngineError::InvalidConfig("QSA in_proj split1 overflow".to_owned()))?;
    let s2 = s1
        .checked_add(v.out_dim)
        .ok_or_else(|| EngineError::InvalidConfig("QSA in_proj split2 overflow".to_owned()))?;
    let splits = [q.out_dim, s1, s2];
    let in_proj = QuantWeight::concat_rows(ctx, &[&q, &k, &v, &idx])?;
    let q_norm = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.q_norm.weight"), fold_one)?;
    let k_norm = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.k_norm.weight"), fold_one)?;
    let idx_q_norm = repo.load_bf16_norm_weight(
        ctx,
        &format!("{prefix}.indexer.q_layernorm.weight"),
        fold_one,
    )?;
    let idx_k_norm = repo.load_bf16_norm_weight(
        ctx,
        &format!("{prefix}.indexer.k_layernorm.weight"),
        fold_one,
    )?;
    let o_in_dim = tc
        .num_attention_heads
        .checked_mul(tc.head_dim)
        .ok_or_else(|| {
            EngineError::InvalidConfig("QSA num_attention_heads * head_dim overflow".to_owned())
        })?;
    let o_proj = load_quant_linear(ctx, repo, &format!("{prefix}.o_proj"), o_in_dim)?;
    Ok(Qsa {
        in_proj: LinearWeight::Raw(in_proj),
        splits,
        q_norm,
        k_norm,
        idx_q_norm,
        idx_k_norm,
        o_proj: LinearWeight::Raw(o_proj),
        lora_in: None,
        lora_o: None,
    })
}

pub(crate) fn load_moe<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
) -> Result<Moe<B>> {
    let d = tc.hidden_size;
    let (_, gate_w) = repo.load_buffer(ctx, &format!("{prefix}.gate.weight"))?;
    let (_, switch_gate_w) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.gate_proj.weight"))?;
    let (_, switch_gate_s) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.gate_proj.scales"))?;
    let (_, switch_gate_b) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.gate_proj.biases"))?;
    let (_, switch_up_w) = repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.up_proj.weight"))?;
    let (_, switch_up_s) = repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.up_proj.scales"))?;
    let (_, switch_up_b) = repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.up_proj.biases"))?;
    let (_, switch_down_w) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.down_proj.weight"))?;
    let (_, switch_down_s) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.down_proj.scales"))?;
    let (_, switch_down_b) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.down_proj.biases"))?;

    let sh_g = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert.gate_proj"), d)?;
    let sh_u = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert.up_proj"), d)?;
    let shared_gate_up = QuantWeight::concat_rows(ctx, &[&sh_g, &sh_u])?;
    let shared_down = load_quant_linear(
        ctx,
        repo,
        &format!("{prefix}.shared_expert.down_proj"),
        tc.shared_expert_intermediate_size,
    )?;
    let shared_gate = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert_gate"), d)?;

    Ok(Moe {
        gate_w,
        routed: MoeRoutedWeights::Raw {
            switch_gate_w,
            switch_gate_s,
            switch_gate_b,
            switch_up_w,
            switch_up_s,
            switch_up_b,
            switch_down_w,
            switch_down_s,
            switch_down_b,
        },
        shared_gate_up: LinearWeight::Raw(shared_gate_up),
        shared_down: LinearWeight::Raw(shared_down),
        shared_gate,
        lora_shared_gate_up: None,
        lora_shared_down: None,
    })
}

pub(super) fn load_moe_paged<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
    layer_idx: usize,
) -> Result<Moe<B>> {
    let d = tc.hidden_size;
    let (_, gate_w) = repo.load_buffer(ctx, &format!("{prefix}.gate.weight"))?;
    let sh_g = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert.gate_proj"), d)?;
    let sh_u = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert.up_proj"), d)?;
    let shared_gate_up = QuantWeight::concat_rows(ctx, &[&sh_g, &sh_u])?;
    let shared_down = load_quant_linear(
        ctx,
        repo,
        &format!("{prefix}.shared_expert.down_proj"),
        tc.shared_expert_intermediate_size,
    )?;
    let shared_gate = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert_gate"), d)?;
    Ok(Moe {
        gate_w,
        routed: MoeRoutedWeights::Paged { layer_idx },
        shared_gate_up: LinearWeight::Raw(shared_gate_up),
        shared_down: LinearWeight::Raw(shared_down),
        shared_gate,
        lora_shared_gate_up: None,
        lora_shared_down: None,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_ple<B: Qwen4Backend>(
    ctx: &Arc<B>,
    kernels: &Qwen4Kernels<B>,
    repo: &Arc<SafetensorsRepo>,
    prefix: &str,
    tc: &TextConfig,
    ple_idx: usize,
    fold_one: bool,
    ple_bits: PleBits,
    ple_disk: bool,
) -> Result<Ple<B>> {
    let layout = NgramLayout::build(
        tc.vocab_size as usize,
        tc.ngram_size,
        tc.heads_per_ngram,
        tc.ngram_vocab_size_base,
        tc.seed,
        ple_idx,
    );

    let ng_pfx = format!("{prefix}.ple_embedding.ngram_embedding");
    let num_shards = (0..)
        .take_while(|i| repo.meta(&format!("{ng_pfx}.shards.{i}.weight")).is_some())
        .count();

    let (prefixes, first_w, first_s) = if num_shards > 0 {
        let pfx_list: Vec<String> = (0..num_shards)
            .map(|i| format!("{ng_pfx}.shards.{i}"))
            .collect();
        (
            pfx_list,
            format!("{ng_pfx}.shards.0.weight"),
            format!("{ng_pfx}.shards.0.scales"),
        )
    } else {
        let pfx_list: Vec<String> = (0..layout.ngram_heads)
            .map(|h| format!("{ng_pfx}.{h}"))
            .collect();
        (
            pfx_list,
            format!("{ng_pfx}.0.weight"),
            format!("{ng_pfx}.0.scales"),
        )
    };

    let m0 = repo
        .meta(&first_w)
        .ok_or_else(|| EngineError::InvalidConfig(format!("missing {first_w}")))?;
    let s0 = repo
        .meta(&first_s)
        .ok_or_else(|| EngineError::InvalidConfig(format!("missing {first_s}")))?;
    let w_cols = *m0.shape.get(1).unwrap_or(&16) as u32;
    let s_cols = *s0.shape.get(1).unwrap_or(&4) as u32;
    let head_dim = tc.hidden_size / u32::try_from(layout.ngram_heads).unwrap_or(16);
    let src_bits = (w_cols * 32) / head_dim.max(1);
    let src_group_size = head_dim / s_cols.max(1);

    let progressive = !ple_disk && ple_bits != PleBits::Bits3 && ple_progressive_from_env();
    let (table, bits, group_size) = if ple_disk {
        let disk = DiskPleTable::from_repo(
            &**ctx,
            Arc::clone(repo),
            &prefixes,
            &layout,
            head_dim,
            src_bits,
            src_group_size,
            tc.ngram_size,
            tc.heads_per_ngram,
        )?;
        (PleTable::Disk(disk), src_bits, src_group_size)
    } else if progressive {
        let disk = DiskPleTable::from_repo(
            &**ctx,
            Arc::clone(repo),
            &prefixes,
            &layout,
            head_dim,
            src_bits,
            src_group_size,
            tc.ngram_size,
            tc.heads_per_ngram,
        )?;
        let resident: Arc<OnceLock<ResidentPleBuffers<B>>> = Arc::new(OnceLock::new());
        let resident_bg = Arc::clone(&resident);
        let ctx_bg = Arc::clone(ctx);
        let repo_bg = Arc::clone(repo);
        let prefixes_bg = prefixes.clone();
        let mults_v = layout.multipliers.clone();
        let head_sizes_v = layout.head_vocab_sizes.clone();
        let head_offs_v = layout.head_offsets.clone();
        let handle = std::thread::Builder::new()
            .name("tensa-ple-warmup".to_owned())
            .spawn(move || {
                let t0 = Instant::now();
                let load_res = (|| -> Result<ResidentPleBuffers<B>> {
                    let mults = ctx_bg.buffer_from_slice(&mults_v)?;
                    let head_sizes = ctx_bg.buffer_from_slice(&head_sizes_v)?;
                    let head_row_offs = ctx_bg.buffer_from_slice(&head_offs_v)?;
                    let load_part = |part: &str| -> Result<B::Buffer> {
                        let names: Vec<String> =
                            prefixes_bg.iter().map(|p| format!("{p}.{part}")).collect();
                        Ok(repo_bg.load_concat_parallel(&*ctx_bg, &names)?)
                    };
                    let table_w = load_part("weight")?;
                    let table_s = load_part("scales")?;
                    let table_b = load_part("biases")?;
                    let residency = ctx_bg
                        .wire_buffers(&[
                            &mults,
                            &head_sizes,
                            &head_row_offs,
                            &table_w,
                            &table_s,
                            &table_b,
                        ])
                        .ok();
                    Ok(ResidentPleBuffers {
                        mults,
                        head_sizes,
                        head_row_offs,
                        table_w,
                        table_s,
                        table_b,
                        _residency: residency,
                    })
                })();
                match load_res {
                    Ok(bufs) => {
                        let mib = (bufs.table_w.len_bytes()
                            + bufs.table_s.len_bytes()
                            + bufs.table_b.len_bytes())
                            / (1024 * 1024);
                        let _ = resident_bg.set(bufs);
                        tracing::info!(
                            ple_mib = mib,
                            elapsed_secs = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
                            "progressive background PLE GPU warmup complete; switched to resident GPU table"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "progressive background PLE warmup failed; staying on DiskPleTable + HotPleRowCache"
                        );
                    }
                }
            })
            .ok();
        (
            PleTable::Progressive {
                disk,
                resident,
                _loader: Mutex::new(handle),
            },
            src_bits,
            src_group_size,
        )
    } else {
        let mults = ctx.buffer_from_slice(&layout.multipliers)?;
        let head_sizes = ctx.buffer_from_slice(&layout.head_vocab_sizes)?;
        let head_row_offs = ctx.buffer_from_slice(&layout.head_offsets)?;
        let (table_w, table_s, table_b, bits, group_size) = if ple_bits == PleBits::Bits3
            && src_bits > 3
        {
            let (tw, ts, tb) = repo.load_concat_ple_requantized_3bit(
                &**ctx,
                kernels,
                &prefixes,
                head_dim,
                src_bits,
                src_group_size,
            )?;
            (tw, ts, tb, 3_u32, 64_u32)
        } else {
            let load_part = |part: &str| -> Result<B::Buffer> {
                let names: Vec<String> = prefixes.iter().map(|p| format!("{p}.{part}")).collect();
                Ok(repo.load_concat_parallel(&**ctx, &names)?)
            };
            (
                load_part("weight")?,
                load_part("scales")?,
                load_part("biases")?,
                src_bits,
                src_group_size,
            )
        };
        (
            PleTable::Resident(ResidentPleBuffers {
                mults,
                head_sizes,
                head_row_offs,
                table_w,
                table_s,
                table_b,
                _residency: None,
            }),
            bits,
            group_size,
        )
    };

    let key_proj = load_quant_linear(&**ctx, repo, &format!("{prefix}.key_proj"), tc.hidden_size)?;
    let value_proj = load_quant_linear(
        &**ctx,
        repo,
        &format!("{prefix}.value_proj"),
        tc.hidden_size,
    )?;
    let norm_key =
        repo.load_bf16_norm_weight(&**ctx, &format!("{prefix}.norm_key.weight"), fold_one)?;
    let norm_query =
        repo.load_bf16_norm_weight(&**ctx, &format!("{prefix}.norm_query.weight"), fold_one)?;
    let norm_conv =
        repo.load_bf16_norm_weight(&**ctx, &format!("{prefix}.norm_conv.weight"), fold_one)?;
    let (_, conv_w) = repo.load_buffer(&**ctx, &format!("{prefix}.conv1d.weight"))?;

    Ok(Ple {
        table,
        head_dim,
        bits,
        group_size,
        num_heads: u32::try_from(layout.ngram_heads).unwrap_or(16),
        key_proj,
        value_proj,
        norm_key,
        norm_query,
        norm_conv,
        conv_w,
    })
}
