//! Safetensors loader and deterministic synthetic fixture generator for the multimodal
//! `model.visual.*` ViT vision tower (`clade:PLAN-121` Phase 5.1).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tensa_core::{Backend, DeviceBuffer, SafetensorsRepo};

use crate::{
    config::{Inkling2TextConfig, Inkling2VisionConfig},
    error::{Inkling2Error, Result},
    weights_io::{
        load_bf16_shaped, load_f32_shaped, require_meta, resolve_name, validate_shape_any,
    },
};

#[derive(Debug)]
pub(crate) struct VisionLayerWeights<B: Backend> {
    pub(crate) ln_1_w: B::Buffer,
    pub(crate) ln_1_b: B::Buffer,
    pub(crate) ln_2_w: B::Buffer,
    pub(crate) ln_2_b: B::Buffer,
    pub(crate) ls_1_gamma: B::Buffer,
    pub(crate) ls_2_gamma: B::Buffer,
    pub(crate) wq: B::Buffer,
    pub(crate) bq: B::Buffer,
    pub(crate) wk: B::Buffer,
    pub(crate) bk: B::Buffer,
    pub(crate) wv: B::Buffer,
    pub(crate) bv: B::Buffer,
    pub(crate) wo: B::Buffer,
    pub(crate) bo: B::Buffer,
    pub(crate) mlp_fc_w: B::Buffer,
    pub(crate) mlp_fc_b: B::Buffer,
    pub(crate) mlp_proj_w: B::Buffer,
    pub(crate) mlp_proj_b: B::Buffer,
}

pub(crate) struct LoadedVisionWeights<B: Backend> {
    pub(crate) class_embedding: Vec<f32>,
    pub(crate) cls_position_embedding: Vec<f32>,
    pub(crate) position_embedding: Vec<f32>,
    pub(crate) patch_embedding_w: B::Buffer,
    pub(crate) ln_pre_w: B::Buffer,
    pub(crate) ln_pre_b: B::Buffer,
    pub(crate) layers: Vec<VisionLayerWeights<B>>,
    pub(crate) proj_in_w: B::Buffer,
    pub(crate) proj_in_b: Option<B::Buffer>,
    pub(crate) proj_out_w: B::Buffer,
    pub(crate) proj_out_b: Option<B::Buffer>,
    pub(crate) resident_bytes: u64,
}

fn load_host_f32_vec(
    repo: &SafetensorsRepo,
    names: &[&str],
    allowed_shapes: &[&[usize]],
) -> Result<Vec<f32>> {
    let resolved = resolve_name(repo, names)?;
    let meta = require_meta(repo, resolved)?;
    validate_shape_any(resolved, meta, allowed_shapes)?;
    let expected_len: usize = meta.shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| Inkling2Error::WeightFormat {
                name: resolved.to_owned(),
                reason: "tensor element count overflow".to_owned(),
            })
    })?;
    let vals = repo.load_f32_vec(resolved)?;
    if vals.len() != expected_len || !vals.iter().all(|v| v.is_finite()) {
        return Err(Inkling2Error::WeightFormat {
            name: resolved.to_owned(),
            reason: format!(
                "expected {expected_len} finite elements, got len {}",
                vals.len()
            ),
        });
    }
    Ok(vals)
}

pub(crate) fn load_vision_weights<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    tc: &Inkling2TextConfig,
    vcfg: &Inkling2VisionConfig,
) -> Result<LoadedVisionWeights<B>> {
    vcfg.validate(tc)?;
    let dv = vcfg.hidden_size;
    let p_dim = vcfg.patch_dim();
    let grid_n = vcfg.posemb_grid_size * vcfg.posemb_grid_size;
    let mlp_dim = vcfg.mlp_intermediate_size();
    let merged_dim = vcfg.merged_dim();
    let proj_dim = vcfg.projection_hidden_dim;
    let text_d = vcfg.text_hidden_size;

    let mut total_bytes = 0u64;
    let mut track = |buf: B::Buffer| -> B::Buffer {
        total_bytes = total_bytes.saturating_add(buf.len_bytes() as u64);
        buf
    };

    let class_embedding = load_host_f32_vec(
        repo,
        &[
            "model.visual.backbone.embeddings.class_embedding",
            "visual.backbone.embeddings.class_embedding",
        ],
        &[&[dv]],
    )?;
    let cls_position_embedding = load_host_f32_vec(
        repo,
        &[
            "model.visual.backbone.embeddings.cls_position_embedding",
            "visual.backbone.embeddings.cls_position_embedding",
        ],
        &[&[dv]],
    )?;
    let position_embedding = load_host_f32_vec(
        repo,
        &[
            "model.visual.backbone.embeddings.position_embedding",
            "visual.backbone.embeddings.position_embedding",
        ],
        &[&[grid_n, dv]],
    )?;
    let patch_embedding_w = track(load_bf16_shaped(
        dev,
        repo,
        &[
            "model.visual.backbone.embeddings.patch_embedding.weight",
            "visual.backbone.embeddings.patch_embedding.weight",
        ],
        &[&[dv, p_dim]],
    )?);
    let ln_pre_w = track(load_f32_shaped(
        dev,
        repo,
        &[
            "model.visual.backbone.ln_pre.weight",
            "visual.backbone.ln_pre.weight",
        ],
        &[&[dv]],
    )?);
    let ln_pre_b = track(load_f32_shaped(
        dev,
        repo,
        &[
            "model.visual.backbone.ln_pre.bias",
            "visual.backbone.ln_pre.bias",
        ],
        &[&[dv]],
    )?);

    let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
    for l in 0..vcfg.num_hidden_layers {
        let p0 = format!("model.visual.backbone.layers.{l}");
        let p1 = format!("visual.backbone.layers.{l}");
        let lf32 = |suffix: &str, len: usize| -> Result<B::Buffer> {
            let k0 = format!("{p0}.{suffix}");
            let k1 = format!("{p1}.{suffix}");
            load_f32_shaped(dev, repo, &[&k0, &k1], &[&[len]])
        };
        let lbf16 = |suffix: &str, shape: &[usize]| -> Result<B::Buffer> {
            let k0 = format!("{p0}.{suffix}");
            let k1 = format!("{p1}.{suffix}");
            load_bf16_shaped(dev, repo, &[&k0, &k1], &[shape])
        };

        let ln_1_w = track(lf32("ln_1.weight", dv)?);
        let ln_1_b = track(lf32("ln_1.bias", dv)?);
        let ln_2_w = track(lf32("ln_2.weight", dv)?);
        let ln_2_b = track(lf32("ln_2.bias", dv)?);
        let ls_1_gamma = track(lf32("ls_1.gamma", dv)?);
        let ls_2_gamma = track(lf32("ls_2.gamma", dv)?);

        let wq = track(lbf16("self_attn.q_proj.weight", &[dv, dv])?);
        let bq = track(lbf16("self_attn.q_proj.bias", &[dv])?);
        let wk = track(lbf16("self_attn.k_proj.weight", &[dv, dv])?);
        let bk = track(lbf16("self_attn.k_proj.bias", &[dv])?);
        let wv = track(lbf16("self_attn.v_proj.weight", &[dv, dv])?);
        let bv = track(lbf16("self_attn.v_proj.bias", &[dv])?);
        let wo = track(lbf16("self_attn.out_proj.weight", &[dv, dv])?);
        let bo = track(lbf16("self_attn.out_proj.bias", &[dv])?);
        let mlp_fc_w = track(lbf16("mlp.c_fc.weight", &[mlp_dim, dv])?);
        let mlp_fc_b = track(lbf16("mlp.c_fc.bias", &[mlp_dim])?);
        let mlp_proj_w = track(lbf16("mlp.c_proj.weight", &[dv, mlp_dim])?);
        let mlp_proj_b = track(lbf16("mlp.c_proj.bias", &[dv])?);

        layers.push(VisionLayerWeights {
            ln_1_w,
            ln_1_b,
            ln_2_w,
            ln_2_b,
            ls_1_gamma,
            ls_2_gamma,
            wq,
            bq,
            wk,
            bk,
            wv,
            bv,
            wo,
            bo,
            mlp_fc_w,
            mlp_fc_b,
            mlp_proj_w,
            mlp_proj_b,
        });
    }

    let proj_in_w = track(load_bf16_shaped(
        dev,
        repo,
        &["model.visual.proj_in.weight", "visual.proj_in.weight"],
        &[&[proj_dim, merged_dim]],
    )?);
    let proj_in_b = if vcfg.projector_bias {
        Some(track(load_bf16_shaped(
            dev,
            repo,
            &["model.visual.proj_in.bias", "visual.proj_in.bias"],
            &[&[proj_dim]],
        )?))
    } else {
        None
    };
    let proj_out_w = track(load_bf16_shaped(
        dev,
        repo,
        &["model.visual.proj_out.weight", "visual.proj_out.weight"],
        &[&[text_d, proj_dim]],
    )?);
    let proj_out_b = if vcfg.projector_bias {
        Some(track(load_bf16_shaped(
            dev,
            repo,
            &["model.visual.proj_out.bias", "visual.proj_out.bias"],
            &[&[text_d]],
        )?))
    } else {
        None
    };

    Ok(LoadedVisionWeights {
        class_embedding,
        cls_position_embedding,
        position_embedding,
        patch_embedding_w,
        ln_pre_w,
        ln_pre_b,
        layers,
        proj_in_w,
        proj_in_b,
        proj_out_w,
        proj_out_b,
        resident_bytes: total_bytes,
    })
}

/// Writes a deterministic synthetic `model.visual.*` safetensors file matching the official
/// `Inkling-2-Mini` vision tower tensor schema for unit & conformance tests.
///
/// # Errors
///
/// Propagates config validation or safetensors serialization errors.
pub fn save_synthetic_vision_safetensors(
    path: &Path,
    tc: &Inkling2TextConfig,
    vcfg: &Inkling2VisionConfig,
    seed: u64,
) -> Result<()> {
    vcfg.validate(tc)?;
    let dv = vcfg.hidden_size;
    let p_dim = vcfg.patch_dim();
    let grid_n = vcfg.posemb_grid_size * vcfg.posemb_grid_size;
    let mlp_dim = vcfg.mlp_intermediate_size();
    let merged_dim = vcfg.merged_dim();
    let proj_dim = vcfg.projection_hidden_dim;
    let text_d = vcfg.text_hidden_size;

    let mut rng = seed | 1;
    let mut next_f32 = |scale: f32| -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    let mut tensors: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let insert_bf16_const = |map: &mut BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
                             name: String,
                             shape: Vec<usize>,
                             count: usize,
                             val: f32| {
        let bits = bf16::from_f32(val).to_bits().to_le_bytes();
        let mut bytes = Vec::with_capacity(count * 2);
        for _ in 0..count {
            bytes.extend_from_slice(&bits);
        }
        map.insert(name, (StDtype::BF16, shape, bytes));
    };
    let mut insert_bf16_rand = |map: &mut BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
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

    insert_bf16_rand(
        &mut tensors,
        "model.visual.backbone.embeddings.class_embedding".to_owned(),
        vec![dv],
        dv,
        0.05,
    );
    insert_bf16_rand(
        &mut tensors,
        "model.visual.backbone.embeddings.cls_position_embedding".to_owned(),
        vec![dv],
        dv,
        0.02,
    );
    insert_bf16_rand(
        &mut tensors,
        "model.visual.backbone.embeddings.patch_embedding.weight".to_owned(),
        vec![dv, p_dim],
        dv * p_dim,
        0.05,
    );
    insert_bf16_rand(
        &mut tensors,
        "model.visual.backbone.embeddings.position_embedding".to_owned(),
        vec![grid_n, dv],
        grid_n * dv,
        0.02,
    );
    insert_bf16_const(
        &mut tensors,
        "model.visual.backbone.ln_pre.weight".to_owned(),
        vec![dv],
        dv,
        1.0,
    );
    insert_bf16_const(
        &mut tensors,
        "model.visual.backbone.ln_pre.bias".to_owned(),
        vec![dv],
        dv,
        0.0,
    );

    for l in 0..vcfg.num_hidden_layers {
        let p = format!("model.visual.backbone.layers.{l}");
        for s in ["ln_1.weight", "ln_2.weight"] {
            insert_bf16_const(&mut tensors, format!("{p}.{s}"), vec![dv], dv, 1.0);
        }
        for s in ["ln_1.bias", "ln_2.bias"] {
            insert_bf16_const(&mut tensors, format!("{p}.{s}"), vec![dv], dv, 0.0);
        }
        for s in ["ls_1.gamma", "ls_2.gamma"] {
            insert_bf16_const(&mut tensors, format!("{p}.{s}"), vec![dv], dv, 0.1);
        }
        for s in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            insert_bf16_rand(
                &mut tensors,
                format!("{p}.self_attn.{s}.weight"),
                vec![dv, dv],
                dv * dv,
                0.04,
            );
            insert_bf16_const(
                &mut tensors,
                format!("{p}.self_attn.{s}.bias"),
                vec![dv],
                dv,
                0.0,
            );
        }
        insert_bf16_rand(
            &mut tensors,
            format!("{p}.mlp.c_fc.weight"),
            vec![mlp_dim, dv],
            mlp_dim * dv,
            0.04,
        );
        insert_bf16_const(
            &mut tensors,
            format!("{p}.mlp.c_fc.bias"),
            vec![mlp_dim],
            mlp_dim,
            0.0,
        );
        insert_bf16_rand(
            &mut tensors,
            format!("{p}.mlp.c_proj.weight"),
            vec![dv, mlp_dim],
            dv * mlp_dim,
            0.04,
        );
        insert_bf16_const(
            &mut tensors,
            format!("{p}.mlp.c_proj.bias"),
            vec![dv],
            dv,
            0.0,
        );
    }

    insert_bf16_rand(
        &mut tensors,
        "model.visual.proj_in.weight".to_owned(),
        vec![proj_dim, merged_dim],
        proj_dim * merged_dim,
        0.04,
    );
    if vcfg.projector_bias {
        insert_bf16_const(
            &mut tensors,
            "model.visual.proj_in.bias".to_owned(),
            vec![proj_dim],
            proj_dim,
            0.0,
        );
    }
    insert_bf16_rand(
        &mut tensors,
        "model.visual.proj_out.weight".to_owned(),
        vec![text_d, proj_dim],
        text_d * proj_dim,
        0.04,
    );
    if vcfg.projector_bias {
        insert_bf16_const(
            &mut tensors,
            "model.visual.proj_out.bias".to_owned(),
            vec![text_d],
            text_d,
            0.0,
        );
    }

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
