//! SafeTensors (BF16 / 2D Block-FP8) and GGUF `deepseek2` checkpoint weight loaders for
//! [`super::MlaLmWeights`] (`clade:RFC-176`, `clade:DES-604`).
#![forbid(unsafe_code)]

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, GgufRepo, SafetensorsRepo, dequantize_block_fp8_e4m3_to_f32};
use tensa_model_kit::ModelWeightLoader;
use tensa_ops::GgufMoeWeight;

use super::{
    DenseSwiGlu, MlaAttentionWeights, MlaEmbedding, MlaLayerWeights, MlaLinear, MlaLmWeights,
    MlaMlpWeights, MlaQueryWeights, MlaRoutedExperts, split_kv_b_proj_bf16,
};
use crate::{
    config::MlaLmConfig,
    error::{MlaLmError, Result},
};

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(2));
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn find_fp8_scale_key<B: Backend>(loader: &ModelWeightLoader<B>, prefix: &str) -> Option<String> {
    let primary = format!("{prefix}.weight_scale_inv");
    if loader.contains(&primary) {
        return Some(primary);
    }
    let alt = format!("{prefix}.scale_inv");
    if loader.contains(&alt) {
        return Some(alt);
    }
    None
}

fn load_st_linear<B: Backend>(
    loader: &ModelWeightLoader<B>,
    repo: &SafetensorsRepo,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    fp8_block: [usize; 2],
) -> Result<MlaLinear<B>> {
    let w_key = format!("{prefix}.weight");
    if let (Some(sk), Some(meta)) = (find_fp8_scale_key(loader, prefix), repo.meta(&w_key))
        && meta.dtype == StDtype::F8_E4M3
    {
        let w = loader.load_block_fp8_weight(
            &w_key,
            &sk,
            out_dim,
            in_dim,
            fp8_block[0],
            fp8_block[1],
        )?;
        return Ok(MlaLinear::BlockFp8(w));
    }
    Ok(MlaLinear::Dense(
        loader.load_linear(prefix, out_dim, in_dim, None, None)?,
    ))
}

fn load_st_kv_b_bf16_bytes<B: Backend>(
    loader: &ModelWeightLoader<B>,
    repo: &SafetensorsRepo,
    prefix: &str,
    rows: usize,
    cols: usize,
    fp8_block: [usize; 2],
) -> Result<Vec<u8>> {
    let w_key = format!("{prefix}.weight");
    if let (Some(sk), Some(meta)) = (find_fp8_scale_key(loader, prefix), repo.meta(&w_key))
        && meta.dtype == StDtype::F8_E4M3
    {
        loader.validate_tensor(&w_key, &[rows, cols])?;
        let sr = rows.div_ceil(fp8_block[0]);
        let sc = cols.div_ceil(fp8_block[1]);
        let (_, w_fp8) = repo.read_vec(&w_key)?;
        let scale_inv = loader.load_f32_vec(&sk, sr * sc)?;
        let bn = u32::try_from(fp8_block[0])
            .map_err(|_| MlaLmError::InvalidConfig("fp8 block_n exceeds u32".to_owned()))?;
        let bk = u32::try_from(fp8_block[1])
            .map_err(|_| MlaLmError::InvalidConfig("fp8 block_k exceeds u32".to_owned()))?;
        let deq = dequantize_block_fp8_e4m3_to_f32(&w_fp8, &scale_inv, rows, cols, bn, bk)?;
        return Ok(f32_to_bf16_bytes(&deq));
    }
    loader.validate_tensor(&w_key, &[rows, cols])?;
    Ok(loader.load_bf16_bytes(&w_key, rows * cols)?)
}

fn load_st_swiglu<B: Backend>(
    loader: &ModelWeightLoader<B>,
    repo: &SafetensorsRepo,
    prefix: &str,
    hidden: usize,
    inter: usize,
    fp8_block: [usize; 2],
) -> Result<DenseSwiGlu<B>> {
    Ok(DenseSwiGlu {
        gate_proj: load_st_linear(
            loader,
            repo,
            &format!("{prefix}.gate_proj"),
            inter,
            hidden,
            fp8_block,
        )?,
        up_proj: load_st_linear(
            loader,
            repo,
            &format!("{prefix}.up_proj"),
            inter,
            hidden,
            fp8_block,
        )?,
        down_proj: load_st_linear(
            loader,
            repo,
            &format!("{prefix}.down_proj"),
            hidden,
            inter,
            fp8_block,
        )?,
    })
}

fn load_st_routed_experts<B: Backend>(
    loader: &ModelWeightLoader<B>,
    repo: &SafetensorsRepo,
    mlp_prefix: &str,
    cfg: &MlaLmConfig,
) -> Result<MlaRoutedExperts<B>> {
    let dev = loader.dev().as_ref();
    let (e_cnt, d, inter, fp8) = (
        cfg.n_routed_experts,
        cfg.hidden_size,
        cfg.moe_intermediate_size,
        cfg.fp8_block_size,
    );
    let e0_gate_w = format!("{mlp_prefix}.experts.0.gate_proj.weight");
    let is_fp8_or_quant = repo
        .meta(&e0_gate_w)
        .is_some_and(|m| m.dtype == StDtype::F8_E4M3)
        || loader.contains(&format!(
            "{mlp_prefix}.experts.0.gate_proj.weight_scale_inv"
        ))
        || loader.contains(&format!("{mlp_prefix}.experts.0.gate_proj.scales"));

    if is_fp8_or_quant {
        let mut experts = Vec::with_capacity(e_cnt);
        for e in 0..e_cnt {
            experts.push(load_st_swiglu(
                loader,
                repo,
                &format!("{mlp_prefix}.experts.{e}"),
                d,
                inter,
                fp8,
            )?);
        }
        return Ok(MlaRoutedExperts::PerExpert(experts));
    }

    let mut w_gate = Vec::with_capacity(e_cnt * inter * d * 2);
    let mut w_up = Vec::with_capacity(e_cnt * inter * d * 2);
    let mut w_down = Vec::with_capacity(e_cnt * d * inter * 2);
    for e in 0..e_cnt {
        let ep = format!("{mlp_prefix}.experts.{e}");
        let (gk, uk, dk) = (
            format!("{ep}.gate_proj.weight"),
            format!("{ep}.up_proj.weight"),
            format!("{ep}.down_proj.weight"),
        );
        loader.validate_tensor(&gk, &[inter, d])?;
        loader.validate_tensor(&uk, &[inter, d])?;
        loader.validate_tensor(&dk, &[d, inter])?;
        w_gate.extend_from_slice(&loader.load_bf16_bytes(&gk, inter * d)?);
        w_up.extend_from_slice(&loader.load_bf16_bytes(&uk, inter * d)?);
        w_down.extend_from_slice(&loader.load_bf16_bytes(&dk, d * inter)?);
    }
    Ok(MlaRoutedExperts::StackedBf16 {
        w_gate: dev.device_buffer_from_slice(&w_gate)?,
        w_up: dev.device_buffer_from_slice(&w_up)?,
        w_down: dev.device_buffer_from_slice(&w_down)?,
    })
}

pub(super) fn load_safetensors_weights<B: Backend>(
    loader: &ModelWeightLoader<B>,
    repo: &SafetensorsRepo,
    cfg: MlaLmConfig,
) -> Result<MlaLmWeights<B>> {
    let dev = loader.dev().as_ref();
    let (d, h, dn, dr, dv, dk, fp8) = (
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.qk_nope_head_dim,
        cfg.qk_rope_head_dim,
        cfg.v_head_dim,
        cfg.kv_lora_rank,
        cfg.fp8_block_size,
    );
    let qk_total = h * (dn + dr);
    let v_total = h * dv;

    let embed_tokens = MlaEmbedding::Bf16 {
        buf: loader.load_bf16("model.embed_tokens.weight", &[cfg.vocab_size, d])?,
        vocab_size: cfg.vocab_size,
        hidden_size: d,
    };
    let final_norm = loader.load_norm_bf16("model.norm.weight", d, false)?;
    let lm_head = if cfg.tie_word_embeddings || !loader.contains("lm_head.weight") {
        None
    } else {
        Some(load_st_linear(
            loader,
            repo,
            "lm_head",
            cfg.vocab_size,
            d,
            fp8,
        )?)
    };

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("model.layers.{l}");
        let input_layernorm =
            loader.load_norm_bf16(&format!("{lp}.input_layernorm.weight"), d, false)?;
        let post_attention_layernorm =
            loader.load_norm_bf16(&format!("{lp}.post_attention_layernorm.weight"), d, false)?;

        let ap = format!("{lp}.self_attn");
        let query = match cfg.q_lora_rank {
            None => MlaQueryWeights::Direct(load_st_linear(
                loader,
                repo,
                &format!("{ap}.q_proj"),
                qk_total,
                d,
                fp8,
            )?),
            Some(qr) => MlaQueryWeights::Compressed {
                q_a_proj: load_st_linear(loader, repo, &format!("{ap}.q_a_proj"), qr, d, fp8)?,
                q_a_layernorm: loader.load_norm_bf16(
                    &format!("{ap}.q_a_layernorm.weight"),
                    qr,
                    false,
                )?,
                q_b_proj: load_st_linear(
                    loader,
                    repo,
                    &format!("{ap}.q_b_proj"),
                    qk_total,
                    qr,
                    fp8,
                )?,
            },
        };
        let kv_a_proj_with_mqa = load_st_linear(
            loader,
            repo,
            &format!("{ap}.kv_a_proj_with_mqa"),
            dk + dr,
            d,
            fp8,
        )?;
        let kv_a_layernorm =
            loader.load_norm_bf16(&format!("{ap}.kv_a_layernorm.weight"), dk, false)?;
        let kv_b_bytes = load_st_kv_b_bf16_bytes(
            loader,
            repo,
            &format!("{ap}.kv_b_proj"),
            h * (dn + dv),
            dk,
            fp8,
        )?;
        let (w_uk, w_uv) = split_kv_b_proj_bf16(dev, &kv_b_bytes, h, dn, dv, dk)?;
        let o_proj = load_st_linear(loader, repo, &format!("{ap}.o_proj"), d, v_total, fp8)?;

        let mp = format!("{lp}.mlp");
        let mlp = if !cfg.is_moe_layer(l) {
            MlaMlpWeights::Dense(load_st_swiglu(
                loader,
                repo,
                &mp,
                d,
                cfg.intermediate_size,
                fp8,
            )?)
        } else {
            let router_weight = load_st_linear(
                loader,
                repo,
                &format!("{mp}.gate"),
                cfg.n_routed_experts,
                d,
                fp8,
            )?;
            let e_score_correction_bias = loader.load_optional_bias_f32(
                &format!("{mp}.gate.e_score_correction_bias"),
                cfg.n_routed_experts,
            )?;
            let routed = load_st_routed_experts(loader, repo, &mp, &cfg)?;
            let shared_inter = cfg.effective_shared_intermediate_size();
            let shared = if shared_inter > 0
                && loader.contains(&format!("{mp}.shared_experts.gate_proj.weight"))
            {
                Some(load_st_swiglu(
                    loader,
                    repo,
                    &format!("{mp}.shared_experts"),
                    d,
                    shared_inter,
                    fp8,
                )?)
            } else {
                None
            };
            MlaMlpWeights::Moe {
                router_weight,
                e_score_correction_bias,
                routed,
                shared,
            }
        };

        layers.push(MlaLayerWeights {
            input_layernorm,
            attn: MlaAttentionWeights {
                query,
                kv_a_proj_with_mqa,
                kv_a_layernorm,
                w_uk,
                w_uv,
                o_proj,
            },
            post_attention_layernorm,
            mlp,
        });
    }

    Ok(MlaLmWeights {
        config: cfg,
        embed_tokens,
        layers,
        final_norm,
        lm_head,
    })
}

fn can_use_native_gguf_linear(repo: &GgufRepo, name: &str, in_dim: usize) -> bool {
    let Some(info) = repo.meta(name) else {
        return false;
    };
    info.ggml_type.has_fused_gpu_kernel()
        && info
            .ggml_type
            .block_size()
            .is_some_and(|bs| bs > 0 && in_dim.is_multiple_of(bs))
}

fn load_gguf_linear<B: Backend>(
    loader: &ModelWeightLoader<B>,
    repo: &GgufRepo,
    name: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<MlaLinear<B>> {
    if can_use_native_gguf_linear(repo, name, in_dim) {
        Ok(MlaLinear::Gguf(
            loader.load_gguf_weight(name, out_dim, in_dim)?,
        ))
    } else {
        Ok(MlaLinear::Dense(
            loader.load_linear_bf16(name, out_dim, in_dim)?,
        ))
    }
}

fn load_gguf_kv_b_pair<B: Backend>(
    loader: &ModelWeightLoader<B>,
    repo: &GgufRepo,
    layer_idx: usize,
    cfg: &MlaLmConfig,
) -> Result<(B::Buffer, B::Buffer)> {
    let dev = loader.dev().as_ref();
    let (h, dn, dv, dk) = (
        cfg.num_attention_heads,
        cfg.qk_nope_head_dim,
        cfg.v_head_dim,
        cfg.kv_lora_rank,
    );
    let combined_key = format!("blk.{layer_idx}.attn_kv_b.weight");
    if repo.contains(&combined_key) {
        let vals = loader.load_f32_auto(&combined_key, &[h * (dn + dv), dk])?;
        let bf16_bytes = f32_to_bf16_bytes(&vals);
        return split_kv_b_proj_bf16(dev, &bf16_bytes, h, dn, dv, dk);
    }

    let k_b_key = format!("blk.{layer_idx}.attn_k_b.weight");
    let v_b_key = format!("blk.{layer_idx}.attn_v_b.weight");
    if !repo.contains(&k_b_key) || !repo.contains(&v_b_key) {
        return Err(MlaLmError::MissingTensor {
            name: format!("{combined_key} | ({k_b_key} + {v_b_key})"),
        });
    }

    let w_uk = load_gguf_3d_head_matrix(loader, &k_b_key, h, dk, dn)?;
    let w_uv = load_gguf_3d_head_matrix(loader, &v_b_key, h, dv, dk)?;
    Ok((w_uk, w_uv))
}

fn load_gguf_3d_head_matrix<B: Backend>(
    loader: &ModelWeightLoader<B>,
    key: &str,
    h: usize,
    rows: usize,
    cols: usize,
) -> Result<B::Buffer> {
    let shape = loader.tensor_shape(key).unwrap_or_default();
    if shape == [h, rows, cols] {
        return Ok(loader.load_bf16_auto(key, &[h, rows, cols])?);
    }
    if shape == [h, cols, rows] {
        let vals = loader.load_f32_auto(key, &[h, cols, rows])?;
        let mut transposed = vec![0_u8; h * rows * cols * 2];
        for hi in 0..h {
            for c in 0..cols {
                for r in 0..rows {
                    let bits = bf16::from_f32(vals[(hi * cols + c) * rows + r]).to_le_bytes();
                    let dst = ((hi * rows + r) * cols + c) * 2;
                    transposed[dst] = bits[0];
                    transposed[dst + 1] = bits[1];
                }
            }
        }
        return Ok(loader.dev().device_buffer_from_slice(&transposed)?);
    }
    Err(MlaLmError::ShapeMismatch {
        name: key.to_owned(),
        expected: vec![h, rows, cols],
        actual: shape,
    })
}

fn check_moe_3d_shape<B: Backend>(
    name: &str,
    w: &GgufMoeWeight<B>,
    expected: [usize; 3],
) -> Result<()> {
    let actual = [
        w.num_experts as usize,
        w.out_dim as usize,
        w.in_dim as usize,
    ];
    if actual != expected {
        return Err(MlaLmError::ShapeMismatch {
            name: name.to_owned(),
            expected: expected.to_vec(),
            actual: actual.to_vec(),
        });
    }
    Ok(())
}

fn load_gguf_routed_experts<B: Backend>(
    loader: &ModelWeightLoader<B>,
    repo: &GgufRepo,
    layer_idx: usize,
    cfg: &MlaLmConfig,
) -> Result<MlaRoutedExperts<B>> {
    let dev = loader.dev().as_ref();
    let (e_cnt, d, inter) = (
        cfg.n_routed_experts,
        cfg.hidden_size,
        cfg.moe_intermediate_size,
    );
    let gk = format!("blk.{layer_idx}.ffn_gate_exps.weight");
    let uk = format!("blk.{layer_idx}.ffn_up_exps.weight");
    let dk = format!("blk.{layer_idx}.ffn_down_exps.weight");

    if can_use_native_gguf_linear(repo, &gk, d)
        && can_use_native_gguf_linear(repo, &uk, d)
        && can_use_native_gguf_linear(repo, &dk, inter)
    {
        let w_gate = GgufMoeWeight::from_gguf_repo(dev, repo, &gk)?;
        let w_up = GgufMoeWeight::from_gguf_repo(dev, repo, &uk)?;
        let w_down = GgufMoeWeight::from_gguf_repo(dev, repo, &dk)?;
        check_moe_3d_shape(&gk, &w_gate, [e_cnt, inter, d])?;
        check_moe_3d_shape(&uk, &w_up, [e_cnt, inter, d])?;
        check_moe_3d_shape(&dk, &w_down, [e_cnt, d, inter])?;
        return Ok(MlaRoutedExperts::Gguf3d {
            w_gate,
            w_up,
            w_down,
        });
    }

    Ok(MlaRoutedExperts::StackedBf16 {
        w_gate: loader.load_bf16_auto(&gk, &[e_cnt, inter, d])?,
        w_up: loader.load_bf16_auto(&uk, &[e_cnt, inter, d])?,
        w_down: loader.load_bf16_auto(&dk, &[e_cnt, d, inter])?,
    })
}

pub(super) fn load_gguf_weights<B: Backend>(
    loader: &ModelWeightLoader<B>,
    repo: &GgufRepo,
    cfg: MlaLmConfig,
) -> Result<MlaLmWeights<B>> {
    let (d, h, dn, dr, dv, dk) = (
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.qk_nope_head_dim,
        cfg.qk_rope_head_dim,
        cfg.v_head_dim,
        cfg.kv_lora_rank,
    );
    let qk_total = h * (dn + dr);
    let v_total = h * dv;

    let embed_tokens = if can_use_native_gguf_linear(repo, "token_embd.weight", d) {
        MlaEmbedding::Gguf(loader.load_gguf_weight("token_embd.weight", cfg.vocab_size, d)?)
    } else {
        MlaEmbedding::Bf16 {
            buf: loader.load_bf16_auto("token_embd.weight", &[cfg.vocab_size, d])?,
            vocab_size: cfg.vocab_size,
            hidden_size: d,
        }
    };
    let final_norm = loader.load_norm_bf16("output_norm.weight", d, false)?;
    let lm_head = if cfg.tie_word_embeddings || !repo.contains("output.weight") {
        None
    } else {
        Some(load_gguf_linear(
            loader,
            repo,
            "output.weight",
            cfg.vocab_size,
            d,
        )?)
    };

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let bp = format!("blk.{l}");
        let input_layernorm = loader.load_norm_bf16(&format!("{bp}.attn_norm.weight"), d, false)?;
        let post_attention_layernorm =
            loader.load_norm_bf16(&format!("{bp}.ffn_norm.weight"), d, false)?;

        let query = match cfg.q_lora_rank {
            None => MlaQueryWeights::Direct(load_gguf_linear(
                loader,
                repo,
                &format!("{bp}.attn_q.weight"),
                qk_total,
                d,
            )?),
            Some(qr) => MlaQueryWeights::Compressed {
                q_a_proj: load_gguf_linear(loader, repo, &format!("{bp}.attn_q_a.weight"), qr, d)?,
                q_a_layernorm: loader.load_norm_bf16(
                    &format!("{bp}.attn_q_a_norm.weight"),
                    qr,
                    false,
                )?,
                q_b_proj: load_gguf_linear(
                    loader,
                    repo,
                    &format!("{bp}.attn_q_b.weight"),
                    qk_total,
                    qr,
                )?,
            },
        };
        let kv_a_proj_with_mqa = load_gguf_linear(
            loader,
            repo,
            &format!("{bp}.attn_kv_a_mqa.weight"),
            dk + dr,
            d,
        )?;
        let kv_a_layernorm =
            loader.load_norm_bf16(&format!("{bp}.attn_kv_a_norm.weight"), dk, false)?;
        let (w_uk, w_uv) = load_gguf_kv_b_pair(loader, repo, l, &cfg)?;
        let o_proj = load_gguf_linear(
            loader,
            repo,
            &format!("{bp}.attn_output.weight"),
            d,
            v_total,
        )?;

        let mlp = if !cfg.is_moe_layer(l) {
            MlaMlpWeights::Dense(DenseSwiGlu {
                gate_proj: load_gguf_linear(
                    loader,
                    repo,
                    &format!("{bp}.ffn_gate.weight"),
                    cfg.intermediate_size,
                    d,
                )?,
                up_proj: load_gguf_linear(
                    loader,
                    repo,
                    &format!("{bp}.ffn_up.weight"),
                    cfg.intermediate_size,
                    d,
                )?,
                down_proj: load_gguf_linear(
                    loader,
                    repo,
                    &format!("{bp}.ffn_down.weight"),
                    d,
                    cfg.intermediate_size,
                )?,
            })
        } else {
            let router_weight = load_gguf_linear(
                loader,
                repo,
                &format!("{bp}.ffn_gate_inp.weight"),
                cfg.n_routed_experts,
                d,
            )?;
            let e_score_correction_bias = if repo.contains(&format!("{bp}.exp_probs_b.bias")) {
                Some(loader.load_f32(&format!("{bp}.exp_probs_b.bias"), &[cfg.n_routed_experts])?)
            } else {
                loader.load_optional_bias_f32(
                    &format!("{bp}.ffn_gate_inp.bias"),
                    cfg.n_routed_experts,
                )?
            };
            let routed = load_gguf_routed_experts(loader, repo, l, &cfg)?;
            let shared_inter = cfg.effective_shared_intermediate_size();
            let shared =
                if shared_inter > 0 && repo.contains(&format!("{bp}.ffn_gate_shexp.weight")) {
                    Some(DenseSwiGlu {
                        gate_proj: load_gguf_linear(
                            loader,
                            repo,
                            &format!("{bp}.ffn_gate_shexp.weight"),
                            shared_inter,
                            d,
                        )?,
                        up_proj: load_gguf_linear(
                            loader,
                            repo,
                            &format!("{bp}.ffn_up_shexp.weight"),
                            shared_inter,
                            d,
                        )?,
                        down_proj: load_gguf_linear(
                            loader,
                            repo,
                            &format!("{bp}.ffn_down_shexp.weight"),
                            d,
                            shared_inter,
                        )?,
                    })
                } else {
                    None
                };
            MlaMlpWeights::Moe {
                router_weight,
                e_score_correction_bias,
                routed,
                shared,
            }
        };

        layers.push(MlaLayerWeights {
            input_layernorm,
            attn: MlaAttentionWeights {
                query,
                kv_a_proj_with_mqa,
                kv_a_layernorm,
                w_uk,
                w_uv,
                o_proj,
            },
            post_attention_layernorm,
            mlp,
        });
    }

    Ok(MlaLmWeights {
        config: cfg,
        embed_tokens,
        layers,
        final_norm,
        lm_head,
    })
}
