//! Synthetic safetensors writer for native 3-layer MTP (`mtp.safetensors`) conformance and unit
//! tests (`clade:PLAN-121` Phase 4.1).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};

use crate::{
    config::{Inkling2MtpConfig, Inkling2TextConfig},
    error::{Inkling2Error, Result},
};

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
