//! Safetensors loader, reusable scratch allocator, and synthetic fixture writer for native
//! 3-layer MTP (`mtp.safetensors`) speculative decoding (`clade:PLAN-121` Phase 4.1).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tensa_core::{Backend, DeviceBuffer, Placement, SafetensorsRepo};

use crate::{
    config::{Inkling2MtpConfig, Inkling2TextConfig},
    error::{Inkling2Error, Result},
    weights_io::{load_bf16_shaped, resolve_name},
};

#[derive(Debug)]
pub(crate) struct MtpLayerWeights<B: Backend> {
    pub(crate) input_norm_bf16: B::Buffer,
    pub(crate) post_attn_norm_bf16: B::Buffer,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) wq: B::Buffer,
    pub(crate) wk: B::Buffer,
    pub(crate) wv: B::Buffer,
    pub(crate) wo: B::Buffer,
    pub(crate) wk_ctx: B::Buffer,
    pub(crate) wv_ctx: B::Buffer,
    pub(crate) w_gate: B::Buffer,
    pub(crate) w_up: B::Buffer,
    pub(crate) w_down: B::Buffer,
}

#[derive(Debug)]
pub(crate) struct MtpScratch<B: Backend> {
    pub(crate) tok_id: B::Buffer,
    pub(crate) ctx_f32: B::Buffer,
    pub(crate) ctx_bf16: B::Buffer,
    pub(crate) ctx_k_layers: Vec<B::Buffer>,
    pub(crate) ctx_v_layers: Vec<B::Buffer>,
    pub(crate) emb_bf16: B::Buffer,
    pub(crate) h_f32: B::Buffer,
    pub(crate) norm_bf16: B::Buffer,
    pub(crate) q_f32: B::Buffer,
    pub(crate) k_f32: B::Buffer,
    pub(crate) v_f32: B::Buffer,
    pub(crate) attn_bf16: B::Buffer,
    pub(crate) o_f32: B::Buffer,
    pub(crate) gate_f32: B::Buffer,
    pub(crate) up_f32: B::Buffer,
    pub(crate) swiglu_bf16: B::Buffer,
    pub(crate) down_f32: B::Buffer,
    pub(crate) r_in_f32: B::Buffer,
    pub(crate) r_prev_bf16: B::Buffer,
    pub(crate) r_hid_f32: B::Buffer,
    pub(crate) r_cur_bf16: B::Buffer,
    pub(crate) delta_f32: B::Buffer,
    pub(crate) logits_f32: B::Buffer,
}

pub(crate) struct LoadedMtpParts<B: Backend> {
    pub(crate) n_heads: usize,
    pub(crate) n_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) inter_size: usize,
    pub(crate) fuse_weight: Vec<f32>,
    pub(crate) layers: Vec<MtpLayerWeights<B>>,
    pub(crate) final_norm_bf16: B::Buffer,
    pub(crate) markov_in: B::Buffer,
    pub(crate) markov_hidden: B::Buffer,
    pub(crate) markov_out: B::Buffer,
    pub(crate) scratch: MtpScratch<B>,
    pub(crate) resident_bytes: u64,
}

pub(crate) fn load_mtp_parts<B: Backend>(
    dev: &B,
    dir: &Path,
    tc: &Inkling2TextConfig,
    mtp_cfg: &Inkling2MtpConfig,
) -> Result<LoadedMtpParts<B>> {
    mtp_cfg.validate(tc)?;
    let mtp_path = dir.join("mtp.safetensors");
    let repo = SafetensorsRepo::open_file(&mtp_path)?;

    let d = mtp_cfg.hidden_size;
    let nh = mtp_cfg.effective_num_heads(tc);
    let nkv = mtp_cfg.effective_num_kv_heads(tc);
    let hd = mtp_cfg.effective_head_dim(tc);
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let inter = mtp_cfg.effective_intermediate_size(tc);
    let n_taps = mtp_cfg.target_layer_ids.len();
    let rank = mtp_cfg.markov_rank;

    let mut total_bytes = 0u64;
    let mut track = |buf: B::Buffer| -> B::Buffer {
        total_bytes = total_bytes.saturating_add(buf.len_bytes() as u64);
        buf
    };

    let fuse_name = resolve_name(&repo, &["mtp.fuse_weight", "model.mtp.fuse_weight"])?;
    let fuse_weight = repo.load_f32_vec(fuse_name)?;
    if fuse_weight.len() != n_taps * n_taps {
        return Err(Inkling2Error::WeightFormat {
            name: fuse_name.to_owned(),
            reason: format!(
                "expected fuse_weight len {} ([{n_taps}, {n_taps}]), got {}",
                n_taps * n_taps,
                fuse_weight.len()
            ),
        });
    }

    let mut layers = Vec::with_capacity(mtp_cfg.num_hidden_layers);
    for l in 0..mtp_cfg.num_hidden_layers {
        let p0 = format!("mtp.layers.{l}");
        let p1 = format!("model.mtp.layers.{l}");

        let load_vec = |s0: &str, s1: &str, expected: usize| -> Result<Vec<f32>> {
            let k0 = format!("{p0}.{s0}");
            let k1 = format!("{p1}.{s1}");
            let name = resolve_name(&repo, &[&k0, &k1])?;
            let v = repo.load_f32_vec(name)?;
            if v.len() != expected {
                return Err(Inkling2Error::WeightFormat {
                    name: name.to_owned(),
                    reason: format!("expected {expected} elements, got {}", v.len()),
                });
            }
            Ok(v)
        };

        let input_norm_bf16 = track(load_bf16_shaped(
            dev,
            &repo,
            &[
                &format!("{p0}.input_layernorm.weight"),
                &format!("{p1}.input_layernorm.weight"),
            ],
            &[&[d]],
        )?);
        let post_attn_norm_bf16 = track(load_bf16_shaped(
            dev,
            &repo,
            &[
                &format!("{p0}.post_attention_layernorm.weight"),
                &format!("{p1}.post_attention_layernorm.weight"),
            ],
            &[&[d]],
        )?);
        let q_norm = load_vec("self_attn.q_norm.weight", "self_attn.q_norm.weight", hd)?;
        let k_norm = load_vec("self_attn.k_norm.weight", "self_attn.k_norm.weight", hd)?;

        let load_mat = |s0: &str, s1: &str, rows: usize, cols: usize| -> Result<B::Buffer> {
            let k0 = format!("{p0}.{s0}");
            let k1 = format!("{p1}.{s1}");
            load_bf16_shaped(dev, &repo, &[&k0, &k1], &[&[rows, cols]])
        };

        let wq = track(load_mat(
            "self_attn.q_proj.weight",
            "self_attn.q_proj.weight",
            q_dim,
            d,
        )?);
        let wk = track(load_mat(
            "self_attn.k_proj.weight",
            "self_attn.k_proj.weight",
            kv_dim,
            d,
        )?);
        let wv = track(load_mat(
            "self_attn.v_proj.weight",
            "self_attn.v_proj.weight",
            kv_dim,
            d,
        )?);
        let wo = track(load_mat(
            "self_attn.o_proj.weight",
            "self_attn.o_proj.weight",
            d,
            q_dim,
        )?);
        let wk_ctx = track(load_mat(
            "self_attn.k_proj_ctx.weight",
            "self_attn.k_proj_ctx.weight",
            kv_dim,
            d,
        )?);
        let wv_ctx = track(load_mat(
            "self_attn.v_proj_ctx.weight",
            "self_attn.v_proj_ctx.weight",
            kv_dim,
            d,
        )?);
        let w_gate = track(load_mat(
            "mlp.gate_proj.weight",
            "mlp.gate_proj.weight",
            inter,
            d,
        )?);
        let w_up = track(load_mat(
            "mlp.up_proj.weight",
            "mlp.up_proj.weight",
            inter,
            d,
        )?);
        let w_down = track(load_mat(
            "mlp.down_proj.weight",
            "mlp.down_proj.weight",
            d,
            inter,
        )?);

        layers.push(MtpLayerWeights {
            input_norm_bf16,
            post_attn_norm_bf16,
            q_norm,
            k_norm,
            wq,
            wk,
            wv,
            wo,
            wk_ctx,
            wv_ctx,
            w_gate,
            w_up,
            w_down,
        });
    }

    let final_norm_bf16 = track(load_bf16_shaped(
        dev,
        &repo,
        &["mtp.norm.weight", "model.mtp.norm.weight"],
        &[&[d]],
    )?);

    let markov_in = track(load_bf16_shaped(
        dev,
        &repo,
        &[
            "mtp.markov_head.in_proj.weight",
            "model.mtp.markov_head.in_proj.weight",
        ],
        &[&[rank, d]],
    )?);
    let markov_hidden = track(load_bf16_shaped(
        dev,
        &repo,
        &[
            "mtp.markov_head.rnn_hidden.weight",
            "model.mtp.markov_head.rnn_hidden.weight",
        ],
        &[&[rank, rank]],
    )?);
    let markov_out = track(load_bf16_shaped(
        dev,
        &repo,
        &[
            "mtp.markov_head.out_proj.weight",
            "model.mtp.markov_head.out_proj.weight",
        ],
        &[&[d, rank]],
    )?);

    let eff_vocab = tc.effective_vocab_size();
    let mut alloc_host = |bytes: usize| -> Result<B::Buffer> {
        Ok(track(
            dev.alloc_zeroed_buffer(bytes.max(64), Placement::Host)?,
        ))
    };
    let mut ctx_k_layers = Vec::with_capacity(layers.len());
    let mut ctx_v_layers = Vec::with_capacity(layers.len());
    for _ in 0..layers.len() {
        ctx_k_layers.push(alloc_host(kv_dim * 4)?);
        ctx_v_layers.push(alloc_host(kv_dim * 4)?);
    }
    let scratch = MtpScratch {
        tok_id: alloc_host(4)?,
        ctx_f32: alloc_host(d * 4)?,
        ctx_bf16: alloc_host(d * 2)?,
        ctx_k_layers,
        ctx_v_layers,
        emb_bf16: alloc_host(d * 2)?,
        h_f32: alloc_host(d * 4)?,
        norm_bf16: alloc_host(d * 2)?,
        q_f32: alloc_host(q_dim * 4)?,
        k_f32: alloc_host(kv_dim * 4)?,
        v_f32: alloc_host(kv_dim * 4)?,
        attn_bf16: alloc_host(q_dim * 2)?,
        o_f32: alloc_host(d * 4)?,
        gate_f32: alloc_host(inter * 4)?,
        up_f32: alloc_host(inter * 4)?,
        swiglu_bf16: alloc_host(inter * 2)?,
        down_f32: alloc_host(d * 4)?,
        r_in_f32: alloc_host(rank * 4)?,
        r_prev_bf16: alloc_host(rank * 2)?,
        r_hid_f32: alloc_host(rank * 4)?,
        r_cur_bf16: alloc_host(rank * 2)?,
        delta_f32: alloc_host(d * 4)?,
        logits_f32: alloc_host(eff_vocab * 4)?,
    };

    Ok(LoadedMtpParts {
        n_heads: nh,
        n_kv_heads: nkv,
        head_dim: hd,
        inter_size: inter,
        fuse_weight,
        layers,
        final_norm_bf16,
        markov_in,
        markov_hidden,
        markov_out,
        scratch,
        resident_bytes: total_bytes,
    })
}

/// Writes a deterministic synthetic 3-layer `mtp.safetensors` file for conformance & unit tests.
///
/// # Errors
///
/// Propagates config validation or safetensors serialization errors.
pub fn save_synthetic_mtp_safetensors(
    path: &Path,
    tc: &Inkling2TextConfig,
    mtp_cfg: &Inkling2MtpConfig,
    seed: u64,
) -> Result<()> {
    mtp_cfg.validate(tc)?;
    let d = mtp_cfg.hidden_size;
    let nh = mtp_cfg.effective_num_heads(tc);
    let nkv = mtp_cfg.effective_num_kv_heads(tc);
    let hd = mtp_cfg.effective_head_dim(tc);
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let inter = mtp_cfg.effective_intermediate_size(tc);
    let n_taps = mtp_cfg.target_layer_ids.len();
    let rank = mtp_cfg.markov_rank;

    let mut rng = seed | 1;
    let mut next_f32 = |scale: f32| -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    let mut tensors: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let insert_f32 = |map: &mut BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
                      name: String,
                      shape: Vec<usize>,
                      vals: Vec<f32>| {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        map.insert(name, (StDtype::F32, shape, bytes));
    };
    let mut insert_bf16 = |map: &mut BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
                           name: String,
                           shape: Vec<usize>,
                           count: usize,
                           scale: f32| {
        let mut bytes = Vec::with_capacity(count * 2);
        for _ in 0..count {
            let b = bf16::from_f32(next_f32(scale)).to_bits();
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        map.insert(name, (StDtype::BF16, shape, bytes));
    };

    let mut fuse = vec![0.0_f32; n_taps * n_taps];
    for i in 0..n_taps {
        if let Some(slot) = fuse.get_mut(i * n_taps + i) {
            *slot = 1.0;
        }
    }
    insert_f32(
        &mut tensors,
        "mtp.fuse_weight".to_owned(),
        vec![n_taps, n_taps],
        fuse,
    );

    for l in 0..mtp_cfg.num_hidden_layers {
        let p = format!("mtp.layers.{l}");
        insert_f32(
            &mut tensors,
            format!("{p}.input_layernorm.weight"),
            vec![d],
            vec![1.0; d],
        );
        insert_f32(
            &mut tensors,
            format!("{p}.post_attention_layernorm.weight"),
            vec![d],
            vec![1.0; d],
        );
        insert_f32(
            &mut tensors,
            format!("{p}.self_attn.q_norm.weight"),
            vec![hd],
            vec![1.0; hd],
        );
        insert_f32(
            &mut tensors,
            format!("{p}.self_attn.k_norm.weight"),
            vec![hd],
            vec![1.0; hd],
        );

        insert_bf16(
            &mut tensors,
            format!("{p}.self_attn.q_proj.weight"),
            vec![q_dim, d],
            q_dim * d,
            0.04,
        );
        insert_bf16(
            &mut tensors,
            format!("{p}.self_attn.k_proj.weight"),
            vec![kv_dim, d],
            kv_dim * d,
            0.04,
        );
        insert_bf16(
            &mut tensors,
            format!("{p}.self_attn.v_proj.weight"),
            vec![kv_dim, d],
            kv_dim * d,
            0.04,
        );
        insert_bf16(
            &mut tensors,
            format!("{p}.self_attn.o_proj.weight"),
            vec![d, q_dim],
            d * q_dim,
            0.04,
        );
        insert_bf16(
            &mut tensors,
            format!("{p}.self_attn.k_proj_ctx.weight"),
            vec![kv_dim, d],
            kv_dim * d,
            0.04,
        );
        insert_bf16(
            &mut tensors,
            format!("{p}.self_attn.v_proj_ctx.weight"),
            vec![kv_dim, d],
            kv_dim * d,
            0.04,
        );
        insert_bf16(
            &mut tensors,
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter, d],
            inter * d,
            0.04,
        );
        insert_bf16(
            &mut tensors,
            format!("{p}.mlp.up_proj.weight"),
            vec![inter, d],
            inter * d,
            0.04,
        );
        insert_bf16(
            &mut tensors,
            format!("{p}.mlp.down_proj.weight"),
            vec![d, inter],
            d * inter,
            0.04,
        );
    }

    insert_f32(
        &mut tensors,
        "mtp.norm.weight".to_owned(),
        vec![d],
        vec![1.0; d],
    );
    insert_bf16(
        &mut tensors,
        "mtp.markov_head.in_proj.weight".to_owned(),
        vec![rank, d],
        rank * d,
        0.05,
    );
    insert_bf16(
        &mut tensors,
        "mtp.markov_head.rnn_hidden.weight".to_owned(),
        vec![rank, rank],
        rank * rank,
        0.05,
    );
    insert_bf16(
        &mut tensors,
        "mtp.markov_head.out_proj.weight".to_owned(),
        vec![d, rank],
        d * rank,
        0.05,
    );

    let mut views = Vec::with_capacity(tensors.len());
    for (name, (dtype, shape, bytes)) in &tensors {
        let tv = TensorView::new(*dtype, shape.clone(), bytes).map_err(|err| {
            Inkling2Error::WeightFormat {
                name: name.clone(),
                reason: err.to_string(),
            }
        })?;
        views.push((name.clone(), tv));
    }
    safetensors::serialize_to_file(views, None, path).map_err(|err| {
        Inkling2Error::WeightFormat {
            name: path.display().to_string(),
            reason: err.to_string(),
        }
    })?;
    Ok(())
}
