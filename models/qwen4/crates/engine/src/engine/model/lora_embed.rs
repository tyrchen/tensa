use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Returns the active hot-mounted LoRA adapter name, if any (`clade:DES-478` V5-P4).
    #[must_use]
    pub fn active_lora_name(&self) -> Option<&str> {
        self.lora_adapter.as_deref().map(|a| a.name.as_str())
    }

    /// Loads a PEFT / `tensa train` LoRA directory (`adapter_config.json` +
    /// `adapter_model.safetensors`) onto GPU and hot-mounts it onto this model without touching
    /// the 4-bit base weights or rebuilding `MTLResidencySet`.
    ///
    /// Returns the number of mounted LoRA projection slices.
    ///
    /// # Errors
    ///
    /// Propagates file/safetensors errors or dimension mismatches against the target model.
    pub fn load_lora_dir(&mut self, dir: &Path) -> Result<usize> {
        let adapter = Arc::new(LoraAdapter::from_dir(self.ctx.as_ref(), dir)?);
        self.attach_lora_adapter(adapter)
    }

    /// Hot-mounts a preloaded [`LoraAdapter`] onto matching QSA/GDN/Shared-MLP projections.
    /// Replaces any previously mounted adapter atomically; base 4-bit weights are untouched.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] if backend LoRA kernels are unavailable or if any
    /// adapter slice exceeds the target projection's input/output dimensions.
    pub fn attach_lora_adapter(&mut self, adapter: Arc<LoraAdapter<B>>) -> Result<usize> {
        if !self.pipes.has_lora() {
            return Err(EngineError::InvalidConfig(
                "LoRA GPU kernels are unavailable on this backend".to_owned(),
            ));
        }
        self.detach_lora_adapter();
        let d = self.config.text_config.hidden_size;
        let shared_inter = self.config.text_config.shared_expert_intermediate_size;
        let mut mounted = 0_usize;

        for (li, layer) in self.layers.iter_mut().enumerate() {
            match &mut layer.mixer {
                Mixer::Qsa(qsa) => {
                    let mut in_slices = Vec::new();
                    let in_stride = qsa.in_proj.out_dim();
                    for (target, col_off) in [
                        (LoraTargetModule::QsaInProj, 0_u32),
                        (LoraTargetModule::QsaQ, 0_u32),
                        (LoraTargetModule::QsaK, qsa.splits[0]),
                        (LoraTargetModule::QsaV, qsa.splits[1]),
                    ] {
                        if let Some(pair) = adapter.pairs.get(&(li, target)) {
                            if pair.in_dim != d || col_off.saturating_add(pair.out_dim) > in_stride
                            {
                                return Err(EngineError::InvalidConfig(format!(
                                    "layer {li} {target:?} LoRA shape ({}, {}) incompatible with \
                                     qsa.in_proj ({d}, {in_stride}) at offset {col_off}",
                                    pair.in_dim, pair.out_dim
                                )));
                            }
                            in_slices.push(LoraBoundSlice {
                                pair: pair.clone(),
                                col_offset: col_off,
                            });
                            mounted += 1;
                        }
                    }
                    if !in_slices.is_empty() {
                        qsa.lora_in = Some(Arc::new(LoraProjectionHook {
                            slices: in_slices,
                            mid_buf: adapter.mid_buf.clone(),
                        }));
                    }
                    if let Some(pair) = adapter.pairs.get(&(li, LoraTargetModule::QsaO)) {
                        let o_in = self.config.text_config.num_attention_heads
                            * self.config.text_config.head_dim;
                        if pair.in_dim != o_in || pair.out_dim > qsa.o_proj.out_dim() {
                            return Err(EngineError::InvalidConfig(format!(
                                "layer {li} QsaO LoRA shape ({}, {}) incompatible with qsa.o_proj \
                                 ({o_in}, {})",
                                pair.in_dim,
                                pair.out_dim,
                                qsa.o_proj.out_dim()
                            )));
                        }
                        qsa.lora_o = Some(Arc::new(LoraProjectionHook {
                            slices: vec![LoraBoundSlice {
                                pair: pair.clone(),
                                col_offset: 0,
                            }],
                            mid_buf: adapter.mid_buf.clone(),
                        }));
                        mounted += 1;
                    }
                }
                Mixer::Gdn(gdn) => {
                    if let Some(pair) = adapter.pairs.get(&(li, LoraTargetModule::GdnInProj)) {
                        if pair.in_dim != d || pair.out_dim > gdn.in_proj.out_dim() {
                            return Err(EngineError::InvalidConfig(format!(
                                "layer {li} GdnInProj LoRA shape ({}, {}) incompatible with \
                                 gdn.in_proj ({d}, {})",
                                pair.in_dim,
                                pair.out_dim,
                                gdn.in_proj.out_dim()
                            )));
                        }
                        gdn.lora_in = Some(Arc::new(LoraProjectionHook {
                            slices: vec![LoraBoundSlice {
                                pair: pair.clone(),
                                col_offset: 0,
                            }],
                            mid_buf: adapter.mid_buf.clone(),
                        }));
                        mounted += 1;
                    }
                    if let Some(pair) = adapter.pairs.get(&(li, LoraTargetModule::GdnOutProj)) {
                        let gdn_o_in = self.config.text_config.linear_num_value_heads
                            * self.config.text_config.linear_value_head_dim;
                        if pair.in_dim != gdn_o_in || pair.out_dim > gdn.out_proj.out_dim() {
                            return Err(EngineError::InvalidConfig(format!(
                                "layer {li} GdnOutProj LoRA shape ({}, {}) incompatible with \
                                 gdn.out_proj ({gdn_o_in}, {})",
                                pair.in_dim,
                                pair.out_dim,
                                gdn.out_proj.out_dim()
                            )));
                        }
                        gdn.lora_out = Some(Arc::new(LoraProjectionHook {
                            slices: vec![LoraBoundSlice {
                                pair: pair.clone(),
                                col_offset: 0,
                            }],
                            mid_buf: adapter.mid_buf.clone(),
                        }));
                        mounted += 1;
                    }
                }
            }

            let mut sh_gu_slices = Vec::new();
            let sh_gu_stride = layer.mlp.shared_gate_up.out_dim();
            for (target, col_off) in [
                (LoraTargetModule::SharedGate, 0_u32),
                (LoraTargetModule::SharedUp, shared_inter),
            ] {
                if let Some(pair) = adapter.pairs.get(&(li, target)) {
                    if pair.in_dim != d || col_off.saturating_add(pair.out_dim) > sh_gu_stride {
                        return Err(EngineError::InvalidConfig(format!(
                            "layer {li} {target:?} LoRA shape ({}, {}) incompatible with \
                             shared_gate_up ({d}, {sh_gu_stride}) at offset {col_off}",
                            pair.in_dim, pair.out_dim
                        )));
                    }
                    sh_gu_slices.push(LoraBoundSlice {
                        pair: pair.clone(),
                        col_offset: col_off,
                    });
                    mounted += 1;
                }
            }
            if !sh_gu_slices.is_empty() {
                layer.mlp.lora_shared_gate_up = Some(Arc::new(LoraProjectionHook {
                    slices: sh_gu_slices,
                    mid_buf: adapter.mid_buf.clone(),
                }));
            }
            if let Some(pair) = adapter.pairs.get(&(li, LoraTargetModule::SharedDown)) {
                if pair.in_dim != shared_inter || pair.out_dim > layer.mlp.shared_down.out_dim() {
                    return Err(EngineError::InvalidConfig(format!(
                        "layer {li} SharedDown LoRA shape ({}, {}) incompatible with shared_down \
                         ({shared_inter}, {})",
                        pair.in_dim,
                        pair.out_dim,
                        layer.mlp.shared_down.out_dim()
                    )));
                }
                layer.mlp.lora_shared_down = Some(Arc::new(LoraProjectionHook {
                    slices: vec![LoraBoundSlice {
                        pair: pair.clone(),
                        col_offset: 0,
                    }],
                    mid_buf: adapter.mid_buf.clone(),
                }));
                mounted += 1;
            }
        }

        self.lora_adapter = Some(adapter);
        Ok(mounted)
    }

    /// Detaches any mounted LoRA adapter, restoring bit-identical base model forward execution
    /// with zero GPU launches or barriers.
    pub fn detach_lora_adapter(&mut self) {
        for layer in &mut self.layers {
            match &mut layer.mixer {
                Mixer::Qsa(qsa) => {
                    qsa.lora_in = None;
                    qsa.lora_o = None;
                }
                Mixer::Gdn(gdn) => {
                    gdn.lora_in = None;
                    gdn.lora_out = None;
                }
            }
            layer.mlp.lora_shared_gate_up = None;
            layer.mlp.lora_shared_down = None;
        }
        self.lora_adapter = None;
    }

    /// Extracts one dequantized FP32 embedding vector `[hidden_size]` for `token_id`.
    ///
    /// # Errors
    ///
    /// Propagates GPU backend or out-of-range errors.
    pub fn embed_row_f32(&self, token_id: u32) -> Result<Vec<f32>> {
        let mut out = vec![0.0_f32; self.config.text_config.hidden_size as usize];
        self.embed_row_f32_into(token_id, &mut out)?;
        Ok(out)
    }

    /// Extracts one target `embed_tokens` row directly into `out` (`len == hidden_size`) with
    /// zero heap allocation on unified-memory backends (`clade:DES-477` V4-P2).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if `token_id` or `out.len()` is out of range.
    pub fn embed_row_f32_into(&self, token_id: u32, out: &mut [f32]) -> Result<()> {
        extract_quant_embed_row_into(
            &*self.ctx,
            &self.pipes,
            &self.embed,
            &self.config.text_config,
            token_id,
            out,
        )
    }
}

/// Extracts one dequantized FP32 embedding vector `[hidden_size]` from the target model's
/// quantized (or dense BF16) `embed_tokens` table. Uses a zero-GPU-sync host fast path (~2 µs)
/// on unified-memory backends (Apple Silicon Metal) and falls back to `embedding_tile` (`hc = 1`)
/// on discrete-VRAM backends (CUDA), matching `embedding_affine_tile` bit-for-bit across all bit
/// widths (`0/4/6/8`).
pub(super) fn extract_quant_embed_row<B: Backend>(
    ctx: &B,
    pipes: &Qwen4Kernels<B>,
    embed: &QuantWeight<B>,
    tc: &TextConfig,
    token_id: u32,
) -> Result<Vec<f32>> {
    let mut out = vec![0.0_f32; tc.hidden_size as usize];
    extract_quant_embed_row_into(ctx, pipes, embed, tc, token_id, &mut out)?;
    Ok(out)
}

pub(super) fn extract_quant_embed_row_into<B: Backend>(
    ctx: &B,
    pipes: &Qwen4Kernels<B>,
    embed: &QuantWeight<B>,
    tc: &TextConfig,
    token_id: u32,
    out: &mut [f32],
) -> Result<()> {
    if token_id >= embed.out_dim {
        return Err(EngineError::InvalidInput(format!(
            "embed token_id {token_id} out of range (vocab {})",
            embed.out_dim
        )));
    }
    let d = tc.hidden_size as usize;
    if out.len() != d {
        return Err(EngineError::InvalidInput(format!(
            "embed_row_f32_into output len {} != hidden_size {d}",
            out.len()
        )));
    }
    let tok = token_id as usize;
    if matches!(embed.bits, 0 | 4 | 6 | 8)
        && let Ok(wq_all) = embed.w_q.as_bytes()
    {
        if embed.bits == 0 {
            let off = tok * d * 2;
            if let Some(row) = wq_all.get(off..off + d * 2) {
                for (c, slot) in out.iter_mut().enumerate() {
                    let bits = u16::from_le_bytes([row[2 * c], row[2 * c + 1]]);
                    *slot = half::bf16::from_bits(bits).to_f32();
                }
                return Ok(());
            }
        } else if let (Ok(sc_all), Ok(bi_all)) = (embed.scales.as_bytes(), embed.biases.as_bytes())
        {
            let gs = embed.group_size as usize;
            let n_groups = d / gs;
            let row_bytes = (d * (embed.bits as usize)) >> 3;
            let w_off = tok * row_bytes;
            let sb_off = tok * n_groups * 2;
            if let (Some(row), Some(sc_row), Some(bi_row)) = (
                wq_all.get(w_off..w_off + row_bytes),
                sc_all.get(sb_off..sb_off + n_groups * 2),
                bi_all.get(sb_off..sb_off + n_groups * 2),
            ) {
                for (c, slot) in out.iter_mut().enumerate() {
                    let q = match embed.bits {
                        8 => u32::from(row[c]),
                        4 => {
                            let bv = row[c >> 1];
                            u32::from(if (c & 1) != 0 { bv >> 4 } else { bv & 0x0f })
                        }
                        _ => {
                            let grp = c >> 2;
                            let rem = c & 3;
                            let b0 = u32::from(row[grp * 3]);
                            let b1 = u32::from(row[grp * 3 + 1]);
                            let b2 = u32::from(row[grp * 3 + 2]);
                            match rem {
                                0 => b0 & 0x3f,
                                1 => ((b0 >> 6) | (b1 << 2)) & 0x3f,
                                2 => ((b1 >> 4) | (b2 << 4)) & 0x3f,
                                _ => (b2 >> 2) & 0x3f,
                            }
                        }
                    };
                    let g_idx = c / gs;
                    let sc = half::bf16::from_bits(u16::from_le_bytes([
                        sc_row[2 * g_idx],
                        sc_row[2 * g_idx + 1],
                    ]))
                    .to_f32();
                    let bi = half::bf16::from_bits(u16::from_le_bytes([
                        bi_row[2 * g_idx],
                        bi_row[2 * g_idx + 1],
                    ]))
                    .to_f32();
                    let bf = half::bf16::from_f32((q as f32).mul_add(sc, bi));
                    *slot = bf.to_f32();
                }
                return Ok(());
            }
        }
    }

    let d_u32 = tc.hidden_size;
    let tok_i32 = i32::try_from(token_id).map_err(|_| {
        EngineError::InvalidInput(format!("embed token_id {token_id} exceeds i32::MAX"))
    })?;
    let tok_buf = ctx.buffer_from_slice(&[tok_i32])?;
    let out_buf = ctx.alloc_zeroed_buffer(d * 2, Placement::Host)?;
    let mut batch = ctx.begin_batch()?;
    pipes.embedding_tile(
        &mut batch,
        tok_buf.view(),
        embed.w_q.view(),
        embed.scales.view(),
        embed.biases.view(),
        out_buf.view(),
        EmbedParams {
            s: 1,
            d: d_u32,
            hc: 1,
            bits: embed.bits,
            g: embed.group_size,
        },
    )?;
    batch.commit_and_wait()?;
    let mut raw = vec![0_u16; d];
    out_buf.read_into(&mut raw)?;
    for (slot, bits) in out.iter_mut().zip(raw) {
        *slot = half::bf16::from_bits(bits).to_f32();
    }
    Ok(())
}

#[allow(clippy::cast_possible_truncation)]
pub(super) fn qwen4_extract_bf16_row_topk_logprobs(
    row_bytes: &[u8],
    top_k: usize,
    temperature: f32,
    c2o: Option<&[u32]>,
    out_ids: &mut Vec<u32>,
    out_lps: &mut Vec<f32>,
) {
    let chunks = row_bytes.as_chunks::<2>().0;
    let inv_t = 1.0_f32 / temperature;
    let k = top_k.min(chunks.len());
    let mut row_max = f32::NEG_INFINITY;
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    let mut min_top = f32::NEG_INFINITY;

    for (idx, &b) in chunks.iter().enumerate() {
        let v = bf16::from_le_bytes(b).to_f32() * inv_t;
        if v > row_max {
            row_max = v;
        }
        if top.len() < k {
            top.push((v, idx as u32));
            if top.len() == k {
                top.sort_by(|a, b| b.0.total_cmp(&a.0));
                min_top = top[k - 1].0;
            }
        } else if v > min_top {
            let pos = top.partition_point(|&(x, _)| x >= v);
            if pos < k {
                top.insert(pos, (v, idx as u32));
                top.truncate(k);
                min_top = top[k - 1].0;
            }
        }
    }
    if top.len() < k {
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
    }

    let mut sum_exp = 0.0_f64;
    for &b in chunks {
        let v = bf16::from_le_bytes(b).to_f32() * inv_t;
        sum_exp += f64::from(v - row_max).exp();
    }
    let lse = f64::from(row_max) + sum_exp.max(1e-30).ln();

    for &(v, compact_id) in &top {
        let orig_id = match c2o {
            Some(tbl) => tbl.get(compact_id as usize).copied().unwrap_or(compact_id),
            None => compact_id,
        };
        out_ids.push(orig_id);
        out_lps.push((f64::from(v) - lse).min(0.0) as f32);
    }
    for _ in top.len()..top_k {
        out_ids.push(u32::MAX);
        out_lps.push(-1e9_f32);
    }
}
