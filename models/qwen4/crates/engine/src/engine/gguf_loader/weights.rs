use std::{path::Path, sync::Arc, time::Instant};

use half::bf16;
use tensa_qwen4_backend::{
    Backend, CommandList, GgmlType, GgufMoeWeight, GgufRepo, QuantWeight, Qwen4Backend,
    Qwen4Kernels, Qwen4QuantExt, SafetensorsRepo,
};

use super::{companions::load_gguf_embedded_mtp, config_from_gguf, discover_gguf_files};
use crate::{
    core::DenseBits,
    engine::{
        accelerator::PrefillAcceleratorFactory,
        config::{NgramLayout, TextConfig},
        dflash2::{DFlash2Config, DFlash2Model, dflash2_dir_from_env},
        disk_ple::DiskPleTable,
        error::{EngineError, Result},
        model::{
            GatedResidual, Gdn, Layer, LinearWeight, Mixer, Moe, MoeRoutedWeights, Ple, PleTable,
            Qsa, Qwen4Model,
        },
        vision::LazyVisionTower,
        vocab::{ModelLoadOptions, VocabProjectionMap, build_zh_en_vocab_keep_ids},
    },
};

pub(super) fn choose_dense_bits_and_gs(
    ggml_type: GgmlType,
    in_dim: usize,
    dense_bits: DenseBits,
) -> Result<(u32, u32)> {
    let gs = if in_dim.is_multiple_of(64) {
        64
    } else if in_dim.is_multiple_of(32) {
        32
    } else {
        return Err(EngineError::InvalidConfig(format!(
            "GGUF dense projection in_dim={in_dim} must be a multiple of 32"
        )));
    };
    let bits = match dense_bits {
        DenseBits::Bits4 => 4,
        DenseBits::Native | DenseBits::Bits6 => match ggml_type {
            GgmlType::Q4_0 | GgmlType::Q4K | GgmlType::Iq4Nl | GgmlType::Iq4Xs | GgmlType::Q3K => 4,
            _ => 8,
        },
    };
    Ok((bits, gs))
}

pub(super) fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(2));
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

pub(super) fn load_gguf_bf16_buf<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    name: &str,
) -> Result<B::Buffer> {
    let (_, vals) = repo.load_f32_vec(name)?;
    let bytes = f32_to_bf16_bytes(&vals);
    Ok(ctx.device_buffer_from_slice(&bytes)?)
}

fn load_gguf_ssm_a_log<B: Backend>(ctx: &B, repo: &GgufRepo, name: &str) -> Result<B::Buffer> {
    let (_, vals) = repo.load_f32_vec(name)?;
    // GGUF `ssm_a` stores `-exp(A_log)` (strictly negative), whereas Qwen4's GDN kernel computes
    // `a_exp = exp(a_log[h])` and `g = exp(-a_exp * softplus(a + dt_bias))`.
    let a_log: Vec<f32> = vals.into_iter().map(|v| (-v).max(1e-30).ln()).collect();
    Ok(ctx.device_buffer_from_slice(&a_log)?)
}

pub(super) fn load_gguf_quant_linear<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    name: &str,
    expected_in_dim: u32,
    dense_bits: DenseBits,
) -> Result<QuantWeight<B>> {
    let (info, vals) = repo.load_f32_vec(name)?;
    let shape = info.row_major_shape();
    let (out_dim, in_dim) = match shape.as_slice() {
        &[rows, cols] => (rows, cols),
        &[cols] => (1_usize, cols),
        other => {
            return Err(EngineError::InvalidConfig(format!(
                "GGUF linear `{name}` expected 1D/2D shape, got {other:?}"
            )));
        }
    };
    if in_dim != expected_in_dim as usize {
        return Err(EngineError::InvalidConfig(format!(
            "GGUF linear `{name}` in_dim={in_dim} != expected {expected_in_dim}"
        )));
    }
    let (bits, gs) = choose_dense_bits_and_gs(info.ggml_type, in_dim, dense_bits)?;
    let bytes = f32_to_bf16_bytes(&vals);
    Ok(QuantWeight::from_bf16_bytes(
        ctx, &bytes, out_dim, in_dim, bits, gs,
    )?)
}

fn load_gguf_quant_concat<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    names: &[&str],
    expected_in_dim: u32,
    dense_bits: DenseBits,
) -> Result<(QuantWeight<B>, Vec<u32>)> {
    let in_dim = expected_in_dim as usize;
    let mut total_rows = 0_usize;
    let mut part_rows = Vec::with_capacity(names.len());
    let mut bf16_all = Vec::new();
    let mut highest_bits = 4_u32;
    let mut gs = 64_u32;

    for &name in names {
        let (info, vals) = repo.load_f32_vec(name)?;
        let shape = info.row_major_shape();
        let (rows, cols) = match shape.as_slice() {
            &[r, c] => (r, c),
            &[c] => (1_usize, c),
            other => {
                return Err(EngineError::InvalidConfig(format!(
                    "GGUF linear `{name}` expected 1D/2D shape, got {other:?}"
                )));
            }
        };
        if cols != in_dim {
            return Err(EngineError::InvalidConfig(format!(
                "GGUF linear `{name}` in_dim={cols} != expected {in_dim}"
            )));
        }
        let (b, g) = choose_dense_bits_and_gs(info.ggml_type, in_dim, dense_bits)?;
        highest_bits = highest_bits.max(b);
        gs = g;
        total_rows = total_rows.checked_add(rows).ok_or_else(|| {
            EngineError::InvalidConfig("concatenated GGUF out_dim overflow".to_owned())
        })?;
        part_rows.push(u32::try_from(rows).map_err(|_| {
            EngineError::InvalidConfig("concatenated GGUF part out_dim exceeds u32".to_owned())
        })?);
        bf16_all.reserve(vals.len().saturating_mul(2));
        for v in vals {
            bf16_all.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
    }

    let qw = QuantWeight::from_bf16_bytes(ctx, &bf16_all, total_rows, in_dim, highest_bits, gs)?;
    Ok((qw, part_rows))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_gguf_hc<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    norm_key: &str,
    down_key: &str,
    up_key: &str,
    tc: &TextConfig,
    emit_inject: bool,
    dense_bits: DenseBits,
) -> Result<GatedResidual<B>> {
    let hc_d = tc
        .hc_count
        .checked_mul(tc.hidden_size)
        .ok_or_else(|| EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned()))?;
    let hc_norm = load_gguf_bf16_buf(ctx, repo, norm_key)?;
    let down = load_gguf_quant_linear(ctx, repo, down_key, hc_d, dense_bits)?;
    let up = load_gguf_quant_linear(ctx, repo, up_key, tc.hc_lowrank_dim, dense_bits)?;
    Ok(GatedResidual {
        hc_norm,
        down: LinearWeight::Raw(down),
        up: LinearWeight::Raw(up),
        emit_inject,
    })
}

fn load_gguf_gdn<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    layer_idx: usize,
    tc: &TextConfig,
    dense_bits: DenseBits,
) -> Result<Gdn<B>> {
    let d = tc.hidden_size;
    let qkv_gate_k = format!("blk.{layer_idx}.attn_qkv_gate.weight");
    let ba_k = format!("blk.{layer_idx}.ssm_beta_alpha.weight");
    let (in_proj, _part_rows) =
        load_gguf_quant_concat(ctx, repo, &[&qkv_gate_k, &ba_k], d, dense_bits)?;

    let conv_dim = (2 * tc.linear_num_key_heads + tc.linear_num_value_heads)
        .checked_mul(tc.linear_key_head_dim)
        .ok_or_else(|| EngineError::InvalidConfig("GDN conv_dim overflow".to_owned()))?;
    let z_dim = tc
        .linear_num_value_heads
        .checked_mul(tc.linear_value_head_dim)
        .ok_or_else(|| EngineError::InvalidConfig("GDN z_dim overflow".to_owned()))?;
    let s1 = conv_dim
        .checked_add(z_dim)
        .ok_or_else(|| EngineError::InvalidConfig("GDN split1 overflow".to_owned()))?;
    let s2 = s1
        .checked_add(tc.linear_num_value_heads)
        .ok_or_else(|| EngineError::InvalidConfig("GDN split2 overflow".to_owned()))?;
    let expected_total = s2
        .checked_add(tc.linear_num_value_heads)
        .ok_or_else(|| EngineError::InvalidConfig("GDN total in_proj overflow".to_owned()))?;
    if in_proj.out_dim != expected_total {
        return Err(EngineError::InvalidConfig(format!(
            "layer {layer_idx} GDN in_proj out_dim={} != expected {expected_total}",
            in_proj.out_dim
        )));
    }

    let conv_w = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ssm_conv1d.weight"))?;
    let a_log = load_gguf_ssm_a_log(ctx, repo, &format!("blk.{layer_idx}.ssm_a"))?;
    let dt_bias = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ssm_dt.bias"))?;
    let norm_w = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ssm_norm.weight"))?;
    let out_proj = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.ssm_out.weight"),
        z_dim,
        dense_bits,
    )?;

    Ok(Gdn {
        in_proj: LinearWeight::Raw(in_proj),
        splits: [conv_dim, s1, s2],
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        out_proj: LinearWeight::Raw(out_proj),
        lora_in: None,
        lora_out: None,
    })
}

pub(super) fn load_gguf_qsa<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    layer_idx: usize,
    tc: &TextConfig,
    dense_bits: DenseBits,
) -> Result<Qsa<B>> {
    let d = tc.hidden_size;
    let q_k = format!("blk.{layer_idx}.attn_q.weight");
    let k_k = format!("blk.{layer_idx}.attn_k.weight");
    let v_k = format!("blk.{layer_idx}.attn_v.weight");
    let iq_k = format!("blk.{layer_idx}.indexer.q_proj.weight");
    let ik_k = format!("blk.{layer_idx}.indexer.k_proj.weight");

    let (in_proj, part_rows) =
        load_gguf_quant_concat(ctx, repo, &[&q_k, &k_k, &v_k, &iq_k, &ik_k], d, dense_bits)?;
    let s0 = part_rows[0];
    let s1 = s0
        .checked_add(part_rows[1])
        .ok_or_else(|| EngineError::InvalidConfig("QSA split1 overflow".to_owned()))?;
    let s2 = s1
        .checked_add(part_rows[2])
        .ok_or_else(|| EngineError::InvalidConfig("QSA split2 overflow".to_owned()))?;

    let q_norm = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.attn_q_norm.weight"))?;
    let k_norm = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.attn_k_norm.weight"))?;
    let idx_q_norm =
        load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.indexer.q_norm.weight"))?;
    let idx_k_norm =
        load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.indexer.k_norm.weight"))?;
    let o_in_dim = tc
        .num_attention_heads
        .checked_mul(tc.head_dim)
        .ok_or_else(|| EngineError::InvalidConfig("QSA o_proj in_dim overflow".to_owned()))?;
    let o_proj = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.attn_output.weight"),
        o_in_dim,
        dense_bits,
    )?;

    Ok(Qsa {
        in_proj: LinearWeight::Raw(in_proj),
        splits: [s0, s1, s2],
        q_norm,
        k_norm,
        idx_q_norm,
        idx_k_norm,
        o_proj: LinearWeight::Raw(o_proj),
        lora_in: None,
        lora_o: None,
    })
}

pub(super) fn load_gguf_moe<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    layer_idx: usize,
    tc: &TextConfig,
    dense_bits: DenseBits,
) -> Result<Moe<B>> {
    let d = tc.hidden_size;
    let gate_w = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ffn_gate_inp.weight"))?;

    let gate =
        GgufMoeWeight::from_gguf_repo(ctx, repo, &format!("blk.{layer_idx}.ffn_gate_exps.weight"))?;
    let up =
        GgufMoeWeight::from_gguf_repo(ctx, repo, &format!("blk.{layer_idx}.ffn_up_exps.weight"))?;
    let down =
        GgufMoeWeight::from_gguf_repo(ctx, repo, &format!("blk.{layer_idx}.ffn_down_exps.weight"))?;

    if gate.num_experts != tc.num_experts
        || gate.out_dim != tc.moe_intermediate_size
        || gate.in_dim != d
        || down.num_experts != tc.num_experts
        || down.out_dim != d
        || down.in_dim != tc.moe_intermediate_size
    {
        return Err(EngineError::InvalidConfig(format!(
            "layer {layer_idx} GGUF MoE 3D shape mismatch: gate=({}, {}, {}), down=({}, {}, {}), \
             expected E={}, I={}, D={}",
            gate.num_experts,
            gate.out_dim,
            gate.in_dim,
            down.num_experts,
            down.out_dim,
            down.in_dim,
            tc.num_experts,
            tc.moe_intermediate_size,
            d
        )));
    }

    let sh_g_k = format!("blk.{layer_idx}.ffn_gate_shexp.weight");
    let sh_u_k = format!("blk.{layer_idx}.ffn_up_shexp.weight");
    let (shared_gate_up, _) =
        load_gguf_quant_concat(ctx, repo, &[&sh_g_k, &sh_u_k], d, dense_bits)?;
    let shared_down = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.ffn_down_shexp.weight"),
        tc.shared_expert_intermediate_size,
        dense_bits,
    )?;
    let shared_gate = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight"),
        d,
        dense_bits,
    )?;

    Ok(Moe {
        gate_w,
        routed: MoeRoutedWeights::Gguf { gate, up, down },
        shared_gate_up: LinearWeight::Raw(shared_gate_up),
        shared_down: LinearWeight::Raw(shared_down),
        shared_gate,
        lora_shared_gate_up: None,
        lora_shared_down: None,
    })
}

fn load_gguf_ple<B: Backend>(
    ctx: &B,
    repo: &Arc<GgufRepo>,
    layer_idx: usize,
    ple_idx: usize,
    tc: &TextConfig,
    dense_bits: DenseBits,
) -> Result<Ple<B>> {
    let layout = NgramLayout::build(
        tc.vocab_size as usize,
        tc.ngram_size,
        tc.heads_per_ngram,
        tc.ngram_vocab_size_base,
        tc.seed,
        ple_idx,
    );
    let num_heads = u32::try_from(layout.ngram_heads).unwrap_or(16);
    let head_dim = tc.hidden_size / num_heads.max(1);

    if !repo.contains("per_layer_token_embd.weight") {
        return Err(EngineError::InvalidConfig(
            "missing GGUF PLE tensor `per_layer_token_embd.weight`: ensure Shard 2 \
             (`*-00002-of-00002.gguf`) is placed in the same directory as Shard 1"
                .to_owned(),
        ));
    }
    let disk = DiskPleTable::from_gguf_repo(
        ctx,
        Arc::clone(repo),
        "per_layer_token_embd.weight",
        &layout,
        head_dim,
        tc.ngram_size,
        tc.heads_per_ngram,
    )?;

    let key_proj = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.ple_key.weight"),
        tc.hidden_size,
        dense_bits,
    )?;
    let value_proj = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.ple_value.weight"),
        tc.hidden_size,
        dense_bits,
    )?;
    let norm_key = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ple_norm_key.weight"))?;
    let norm_query =
        load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ple_norm_query.weight"))?;
    let norm_conv =
        load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ple_norm_conv.weight"))?;
    let conv_w = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ple_conv1d.weight"))?;

    Ok(Ple {
        table: PleTable::Disk(disk),
        head_dim,
        bits: 4,
        group_size: 32,
        num_heads,
        key_proj,
        value_proj,
        norm_key,
        norm_query,
        norm_conv,
        conv_w,
    })
}

/// Loads a Qwen4-35B-A3B model from a GGUF checkpoint directory (or shard `.gguf` file path).
///
/// # Errors
///
/// Returns [`EngineError`] on missing shards, unsupported GGUF architecture/types, or GPU
/// allocation/kernel loading failures.
#[allow(clippy::too_many_lines)]
pub(crate) fn load_qwen4_from_gguf<B: Qwen4Backend>(
    ctx: Arc<B>,
    model_path: &Path,
    opts: &ModelLoadOptions,
    accel_factory: Option<Arc<dyn PrefillAcceleratorFactory<B>>>,
) -> Result<Qwen4Model<B>> {
    let t0 = Instant::now();
    let companions = discover_gguf_files(model_path)?;
    let repo = Arc::new(GgufRepo::open_files(&companions.main_shards)?);
    let config = config_from_gguf(&repo)?;
    let tc = &config.text_config;

    let pending_accel = accel_factory.as_deref().map(|factory| {
        (
            factory.name().to_owned(),
            factory.spawn_load(model_path, &config, opts),
        )
    });

    // Exclude Shard 2 PLE (`per_layer_token_embd.weight`) from GPU preflight reservation since
    // GGUF PLE is served directly from disk via `DiskPleTable` (0 GiB GPU VRAM).
    let ple_bytes = repo
        .meta("per_layer_token_embd.weight")
        .map_or(0, |m| m.byte_len);
    let est_gpu_bytes = repo.total_file_bytes().saturating_sub(ple_bytes);
    let _load_reservation =
        SafetensorsRepo::preflight_bytes(ctx.as_ref(), est_gpu_bytes, "qwen4-gguf")?;

    let pipes = Qwen4Kernels::load_with_gguf_moe(ctx.as_ref(), true)?;
    let dense_bits = opts.dense_bits;

    let eos_ids = config.all_eos_token_ids();
    let eos_token_id =
        i32::try_from(eos_ids.first().copied().unwrap_or(248_046)).unwrap_or(248_046);

    let embed = load_gguf_quant_linear(
        &*ctx,
        &repo,
        "token_embd.weight",
        tc.hidden_size,
        dense_bits,
    )?;
    let lm_head_key = if repo.contains("output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };

    let (vocab_map, mut lm_head) = match opts.vocab_filter {
        crate::core::VocabFilter::All => (
            None,
            load_gguf_quant_linear(&*ctx, &repo, lm_head_key, tc.hidden_size, dense_bits)?,
        ),
        crate::core::VocabFilter::ZhEn => {
            let base_dir = if model_path.is_file() {
                model_path.parent().unwrap_or(model_path)
            } else {
                model_path
            };
            let tok_path = opts
                .tokenizer_path
                .clone()
                .unwrap_or_else(|| base_dir.join("tokenizer.json"));
            let keep_ids = build_zh_en_vocab_keep_ids(&tok_path, tc.vocab_size, &eos_ids)?;
            let vm = VocabProjectionMap::from_keep_ids(&*ctx, &keep_ids, tc.vocab_size)?;
            let (info, all_vals) = repo.load_f32_vec(lm_head_key)?;
            let d = tc.hidden_size as usize;
            let (bits, gs) = choose_dense_bits_and_gs(info.ggml_type, d, dense_bits)?;
            let mut kept_bf16 =
                Vec::with_capacity(keep_ids.len().saturating_mul(d).saturating_mul(2));
            for &id in &keep_ids {
                let row_start = (id as usize).saturating_mul(d);
                let row_slice = all_vals.get(row_start..row_start + d).ok_or_else(|| {
                    EngineError::InvalidConfig(format!(
                        "vocab_filter keep_id {id} out of range for `{lm_head_key}`"
                    ))
                })?;
                for &v in row_slice {
                    kept_bf16.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
            let compacted =
                QuantWeight::from_bf16_bytes(&*ctx, &kept_bf16, keep_ids.len(), d, bits, gs)?;
            (Some(Arc::new(vm)), compacted)
        }
    };

    let mut layers = Vec::with_capacity(tc.num_hidden_layers);
    let mut moe_type_tag = String::new();
    for i in 0..tc.num_hidden_layers {
        let ple = if let Some(ple_idx) = tc.ple_index_for_layer(i) {
            Some(load_gguf_ple(&*ctx, &repo, i, ple_idx, tc, dense_bits)?)
        } else {
            None
        };
        let attn_hc = load_gguf_hc(
            &*ctx,
            &repo,
            &format!("blk.{i}.hc_attn_norm.weight"),
            &format!("blk.{i}.hc_attn_down_inject.weight"),
            &format!("blk.{i}.hc_attn_up.weight"),
            tc,
            true,
            dense_bits,
        )?;
        let mixer = if tc.is_full_attention(i) {
            Mixer::Qsa(load_gguf_qsa(&*ctx, &repo, i, tc, dense_bits)?)
        } else {
            Mixer::Gdn(load_gguf_gdn(&*ctx, &repo, i, tc, dense_bits)?)
        };
        let mlp_hc = load_gguf_hc(
            &*ctx,
            &repo,
            &format!("blk.{i}.hc_ffn_norm.weight"),
            &format!("blk.{i}.hc_ffn_down_inject.weight"),
            &format!("blk.{i}.hc_ffn_up.weight"),
            tc,
            true,
            dense_bits,
        )?;
        let mlp = load_gguf_moe(&*ctx, &repo, i, tc, dense_bits)?;
        if i == 0
            && let MoeRoutedWeights::Gguf { gate, down, .. } = &mlp.routed
        {
            moe_type_tag = format!("{}+{}", gate.ggml_type.name(), down.ggml_type.name());
        }
        layers.push(Layer {
            ple,
            attn_hc,
            mixer,
            mlp_hc,
            mlp,
        });
    }

    let mut final_hc = load_gguf_hc(
        &*ctx,
        &repo,
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        tc,
        false,
        dense_bits,
    )?;

    // Optional SM80+ Marlin repack on converted dense weights + `lm_head`.
    if pipes.has_marlin() {
        let repack_lw = |lw: &mut LinearWeight<B>| -> Result<()> {
            if let LinearWeight::Raw(q) = lw
                && matches!(q.bits, 4 | 6 | 8)
                && matches!(q.group_size, 64 | 128)
                && q.in_dim.is_multiple_of(64)
            {
                let mut batch = ctx.begin_batch()?;
                let m = pipes.marlin_repack_linear(&*ctx, &mut batch, q)?;
                batch.commit_and_wait()?;
                *lw = LinearWeight::Marlin(m);
            }
            Ok(())
        };
        for l in &mut layers {
            repack_lw(&mut l.attn_hc.down)?;
            repack_lw(&mut l.attn_hc.up)?;
            repack_lw(&mut l.mlp_hc.down)?;
            repack_lw(&mut l.mlp_hc.up)?;
            match &mut l.mixer {
                Mixer::Gdn(g) => {
                    repack_lw(&mut g.in_proj)?;
                    repack_lw(&mut g.out_proj)?;
                }
                Mixer::Qsa(qsa) => {
                    repack_lw(&mut qsa.in_proj)?;
                    repack_lw(&mut qsa.o_proj)?;
                }
            }
            repack_lw(&mut l.mlp.shared_gate_up)?;
            repack_lw(&mut l.mlp.shared_down)?;
        }
        repack_lw(&mut final_hc.down)?;
        repack_lw(&mut final_hc.up)?;
    }

    // Load optional embedded `blk.{num_layers}.nextn.*` Lightning MTP draft head BEFORE optional
    // 4-bit `lm_head` requantization so shortlist drafting quantizes from higher precision.
    let mtp = if opts.include_mtp {
        load_gguf_embedded_mtp(
            &*ctx,
            &pipes,
            &repo,
            tc,
            &lm_head,
            dense_bits,
            vocab_map.clone(),
        )?
    } else {
        None
    };

    let lm_head_target = opts
        .lm_head_bits
        .target_bits()
        .or_else(|| (dense_bits == DenseBits::Bits4).then_some(4));
    if let Some(target_bits) = lm_head_target
        && lm_head.bits > target_bits
    {
        lm_head = lm_head.requantize(&*ctx, &pipes, target_bits)?;
    }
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
        let mut mask_emb = vec![0.0_f32; tc.hidden_size as usize];
        let (_, tok_vals) = repo.load_f32_vec("token_embd.weight")?;
        let d = tc.hidden_size as usize;
        let off = (df_cfg.mask_token_id as usize).saturating_mul(d);
        if let Some(src) = tok_vals.get(off..off + d) {
            mask_emb.copy_from_slice(src);
        }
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

    let vision = if let Some(ref mmproj_path) = companions.mmproj_path {
        LazyVisionTower::init_gguf(&*ctx, mmproj_path, opts.vision_policy)?
    } else {
        LazyVisionTower::Disabled
    };
    let mut config = config;
    if let Some(vcfg) = vision.config() {
        config.vision_config = Some(vcfg.clone());
    }

    if companions.mmproj_path.is_some()
        || companions.mtp_path.is_some()
        || companions.dflash_path.is_some()
        || mtp.is_some()
    {
        tracing::info!(
            mmproj = ?companions.mmproj_path,
            mtp = ?companions.mtp_path,
            dflash = ?companions.dflash_path,
            loaded_embedded_mtp = mtp.is_some(),
            vision_available = vision.is_available(),
            "attached optional Qwen4 GGUF companion / embedded MTP artifacts"
        );
    }

    let mut model = Qwen4Model::assemble_from_gguf_parts(
        ctx,
        pipes,
        config,
        embed,
        layers,
        final_hc,
        lm_head,
        vocab_map,
        dflash2,
        eos_token_id,
        model_path,
        opts,
        pending_accel,
        t0,
        &moe_type_tag,
    )?;
    model.mtp = mtp;
    model.vision = vision;
    Ok(model)
}
