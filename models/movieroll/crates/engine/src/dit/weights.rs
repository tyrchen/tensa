//! Safetensors loader for `MovieRoll-16164-MMDiT` supporting FP32, BF16, and pre-quantized
//! `int8_rowwise_w8a8` + `AdaLN-128` checkpoints (`clade:DES-578` §4).
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{fs::File, io::Read, path::Path};

use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

use crate::{
    backend::MovieRollLinear,
    core::{
        config::MovieRollArchConfig,
        error::{MovieRollError, Result},
        quant::{AdaLnBasis, INT8_QUANTIZATION_TAG},
    },
    dit::{
        ByT5Mapper, FeedForwardMlp, FinalLayer, MMDoubleStreamBlock, MovieRollDit, PatchEmbed1x1x1,
        SingleTokenRefiner, TimestepEmbedder, TokenRefinerBlock,
    },
};

impl MovieRollDit {
    /// Loads a [`MovieRollDit`] from a `.safetensors` checkpoint file (FP32, BF16, or
    /// `int8_rowwise_w8a8` + `AdaLN-128`).
    ///
    /// Automatically handles both fused `*_attn_qkv` projections and legacy separate
    /// `*_attn_{q,k,v}` projections, and loads `adaln_basis` when present.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Io`], [`MovieRollError::Weight`], or
    /// [`MovieRollError::InvalidConfig`].
    pub fn from_safetensors_file(
        path: &Path,
        arch: MovieRollArchConfig,
        full_history_block_num: usize,
    ) -> Result<Self> {
        arch.validate()?;
        let mut file = File::open(path).map_err(|source| MovieRollError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|source| MovieRollError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        Self::from_safetensors_bytes(&bytes, arch, full_history_block_num)
    }

    /// Parses a [`MovieRollDit`] from an in-memory `.safetensors` byte slice.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Weight`] or [`MovieRollError::InvalidConfig`].
    pub fn from_safetensors_bytes(
        bytes: &[u8],
        arch: MovieRollArchConfig,
        full_history_block_num: usize,
    ) -> Result<Self> {
        arch.validate()?;
        let (_, meta) = SafeTensors::read_metadata(bytes).map_err(|e| {
            MovieRollError::Weight(format!("safetensors metadata parse failed: {e}"))
        })?;
        let is_int8_ckpt = meta
            .metadata()
            .as_ref()
            .and_then(|m| m.get("quantization"))
            .is_some_and(|v| v == INT8_QUANTIZATION_TAG);

        let st = SafeTensors::deserialize(bytes)
            .map_err(|e| MovieRollError::Weight(format!("safetensors deserialize failed: {e}")))?;

        let adaln_basis = if st.tensor("adaln_basis").is_ok() {
            let tv = st
                .tensor("adaln_basis")
                .map_err(|e| MovieRollError::Weight(e.to_string()))?;
            let shape = tv.shape();
            if shape.len() != 2 {
                return Err(MovieRollError::Weight(format!(
                    "expected 2D adaln_basis, got {shape:?}"
                )));
            }
            let rank = shape.first().copied().unwrap_or(0);
            let hidden = shape.get(1).copied().unwrap_or(0);
            if hidden != arch.hidden_size {
                return Err(MovieRollError::Weight(format!(
                    "adaln_basis hidden dim ({hidden}) != arch.hidden_size ({})",
                    arch.hidden_size
                )));
            }
            Some(AdaLnBasis {
                rank,
                hidden_size: hidden,
                basis: tensor_to_f32(&tv)?,
            })
        } else {
            None
        };

        let img_in = PatchEmbed1x1x1 {
            in_channels: arch.in_channels,
            proj: load_patch_embed_linear(
                &st,
                "img_in.proj",
                arch.hidden_size,
                arch.patch_embed_in_channels(),
            )?,
        };
        let time_in = load_timestep_embedder(&st, "time_in", arch.hidden_size)?;
        let txt_in = load_token_refiner(&st, &arch)?;
        let byt5_in = load_optional_byt5_mapper(&st, arch.hidden_size)?;
        let cond_type_emb = load_cond_type_emb(&st, arch.hidden_size)?;

        let mod_in_dim = adaln_basis.as_ref().map_or(arch.hidden_size, |b| b.rank);
        let h = arch.hidden_size;
        let d = arch.head_dim();
        let mlp_h = h * arch.mlp_width_ratio;

        let mut double_blocks = Vec::with_capacity(arch.mm_double_blocks_depth);
        for idx in 0..arch.mm_double_blocks_depth {
            let p = format!("double_blocks.{idx}");
            let img_mod = load_linear(
                &st,
                &format!("{p}.img_mod.linear"),
                6 * h,
                mod_in_dim,
                false,
            )?;
            let img_attn_qkv = load_qkv_linear(&st, &format!("{p}.img_attn"), h, is_int8_ckpt)?;
            let img_attn_q_norm = load_vec_or_ones(&st, &format!("{p}.img_attn_q_norm.weight"), d)?;
            let img_attn_k_norm = load_vec_or_ones(&st, &format!("{p}.img_attn_k_norm.weight"), d)?;
            let img_attn_proj =
                load_linear(&st, &format!("{p}.img_attn_proj"), h, h, is_int8_ckpt)?;
            let img_mlp = FeedForwardMlp {
                fc1: load_linear(&st, &format!("{p}.img_mlp.fc1"), mlp_h, h, is_int8_ckpt)?,
                fc2: load_linear(&st, &format!("{p}.img_mlp.fc2"), h, mlp_h, is_int8_ckpt)?,
            };

            let txt_mod = load_linear(
                &st,
                &format!("{p}.txt_mod.linear"),
                6 * h,
                mod_in_dim,
                false,
            )?;
            let txt_attn_qkv = load_qkv_linear(&st, &format!("{p}.txt_attn"), h, is_int8_ckpt)?;
            let txt_attn_q_norm = load_vec_or_ones(&st, &format!("{p}.txt_attn_q_norm.weight"), d)?;
            let txt_attn_k_norm = load_vec_or_ones(&st, &format!("{p}.txt_attn_k_norm.weight"), d)?;
            let txt_attn_proj =
                load_linear(&st, &format!("{p}.txt_attn_proj"), h, h, is_int8_ckpt)?;
            let txt_mlp = FeedForwardMlp {
                fc1: load_linear(&st, &format!("{p}.txt_mlp.fc1"), mlp_h, h, is_int8_ckpt)?,
                fc2: load_linear(&st, &format!("{p}.txt_mlp.fc2"), h, mlp_h, is_int8_ckpt)?,
            };

            double_blocks.push(MMDoubleStreamBlock {
                hidden_size: h,
                heads_num: arch.heads_num,
                head_dim: d,
                img_mod,
                img_attn_qkv,
                img_attn_q_norm,
                img_attn_k_norm,
                img_attn_proj,
                img_mlp,
                txt_mod,
                txt_attn_qkv,
                txt_attn_q_norm,
                txt_attn_k_norm,
                txt_attn_proj,
                txt_mlp,
            });
        }

        let final_layer = FinalLayer {
            hidden_size: h,
            out_channels: arch.out_channels,
            adaln_mod: load_linear(&st, "final_layer.adaLN_modulation.1", 2 * h, h, false)?,
            linear: load_linear(&st, "final_layer.linear", arch.out_channels, h, false)?,
        };

        Ok(Self {
            arch,
            full_history_block_num,
            adaln_basis,
            img_in,
            time_in,
            txt_in,
            byt5_in,
            cond_type_emb,
            double_blocks,
            final_layer,
        })
    }
}

fn load_patch_embed_linear(
    st: &SafeTensors<'_>,
    prefix: &str,
    out_f: usize,
    in_f: usize,
) -> Result<MovieRollLinear> {
    let w_key = format!("{prefix}.weight");
    let tv = st
        .tensor(&w_key)
        .map_err(|e| MovieRollError::Weight(format!("missing `{w_key}`: {e}")))?;
    let w = tensor_to_f32(&tv)?;
    let b = load_optional_vec(st, &format!("{prefix}.bias"))?;
    MovieRollLinear::new_dense(out_f, in_f, w, b)
}

fn load_timestep_embedder(
    st: &SafeTensors<'_>,
    prefix: &str,
    hidden: usize,
) -> Result<TimestepEmbedder> {
    let w0_key = format!("{prefix}.mlp.0.weight");
    let tv0 = st
        .tensor(&w0_key)
        .map_err(|e| MovieRollError::Weight(format!("missing `{w0_key}`: {e}")))?;
    let freq_dim = tv0.shape().get(1).copied().ok_or_else(|| {
        MovieRollError::Weight(format!("expected 2D `{w0_key}`, got {:?}", tv0.shape()))
    })?;
    let mlp_0 = load_linear(st, &format!("{prefix}.mlp.0"), hidden, freq_dim, false)?;
    let mlp_2 = load_linear(st, &format!("{prefix}.mlp.2"), hidden, hidden, false)?;
    Ok(TimestepEmbedder {
        frequency_dim: freq_dim,
        mlp_0,
        mlp_2,
    })
}

fn load_token_refiner(
    st: &SafeTensors<'_>,
    arch: &MovieRollArchConfig,
) -> Result<SingleTokenRefiner> {
    let h = arch.hidden_size;
    let mlp_h = h * arch.mlp_width_ratio;
    let input_embedder = load_linear(st, "txt_in.input_embedder", h, arch.text_states_dim, false)?;
    let t_embedder = load_timestep_embedder(st, "txt_in.t_embedder", h)?;
    let c_linear_1 = load_linear(
        st,
        "txt_in.c_embedder.linear_1",
        h,
        arch.text_states_dim,
        false,
    )?;
    let c_linear_2 = load_linear(st, "txt_in.c_embedder.linear_2", h, h, false)?;

    let mut blocks = Vec::new();
    let mut idx = 0usize;
    loop {
        let p = format!("txt_in.individual_token_refiner.blocks.{idx}");
        if st.tensor(&format!("{p}.self_attn_qkv.weight")).is_err() {
            break;
        }
        blocks.push(TokenRefinerBlock {
            hidden_size: h,
            heads_num: arch.heads_num,
            norm1_w: load_vec_or_ones(st, &format!("{p}.norm1.weight"), h)?,
            norm1_b: load_vec_or_zeros(st, &format!("{p}.norm1.bias"), h)?,
            qkv: load_linear(st, &format!("{p}.self_attn_qkv"), 3 * h, h, false)?,
            proj: load_linear(st, &format!("{p}.self_attn_proj"), h, h, false)?,
            norm2_w: load_vec_or_ones(st, &format!("{p}.norm2.weight"), h)?,
            norm2_b: load_vec_or_zeros(st, &format!("{p}.norm2.bias"), h)?,
            mlp_fc1: load_linear(st, &format!("{p}.mlp.fc1"), mlp_h, h, false)?,
            mlp_fc2: load_linear(st, &format!("{p}.mlp.fc2"), h, mlp_h, false)?,
            adaln_mod: load_linear(st, &format!("{p}.adaLN_modulation.1"), 2 * h, h, false)?,
        });
        idx += 1;
    }

    Ok(SingleTokenRefiner {
        hidden_size: h,
        input_embedder,
        t_embedder,
        c_linear_1,
        c_linear_2,
        blocks,
    })
}

fn load_optional_byt5_mapper(st: &SafeTensors<'_>, hidden: usize) -> Result<Option<ByT5Mapper>> {
    let Ok(tv1) = st.tensor("byt5_in.fc1.weight") else {
        return Ok(None);
    };
    let h1 = tv1.shape().first().copied().unwrap_or(0);
    let in_dim = tv1.shape().get(1).copied().unwrap_or(0);
    let tv2 = st
        .tensor("byt5_in.fc2.weight")
        .map_err(|e| MovieRollError::Weight(format!("missing `byt5_in.fc2.weight`: {e}")))?;
    let h2 = tv2.shape().first().copied().unwrap_or(0);
    Ok(Some(ByT5Mapper {
        fc1: load_linear(st, "byt5_in.fc1", h1, in_dim, false)?,
        fc2: load_linear(st, "byt5_in.fc2", h2, h1, false)?,
        fc3: load_linear(st, "byt5_in.fc3", hidden, h2, false)?,
        norm_w: load_vec_or_ones(st, "byt5_in.layernorm.weight", hidden)?,
        norm_b: load_vec_or_zeros(st, "byt5_in.layernorm.bias", hidden)?,
    }))
}

fn load_cond_type_emb(st: &SafeTensors<'_>, hidden: usize) -> Result<[Vec<f32>; 2]> {
    let Ok(tv) = st.tensor("cond_type_embedding.weight") else {
        return Ok([vec![0.0; hidden], vec![0.0; hidden]]);
    };
    let vals = tensor_to_f32(&tv)?;
    if vals.len() < 2 * hidden {
        return Err(MovieRollError::Weight(format!(
            "cond_type_embedding.weight too short: {} < {}",
            vals.len(),
            2 * hidden
        )));
    }
    let e0 = vals.get(0..hidden).unwrap_or_default().to_vec();
    let e1 = vals.get(hidden..2 * hidden).unwrap_or_default().to_vec();
    Ok([e0, e1])
}

fn load_qkv_linear(
    st: &SafeTensors<'_>,
    prefix: &str,
    hidden: usize,
    allow_int8: bool,
) -> Result<MovieRollLinear> {
    let fused_prefix = format!("{prefix}_qkv");
    if st.tensor(&format!("{fused_prefix}.weight")).is_ok() {
        return load_linear(st, &fused_prefix, 3 * hidden, hidden, allow_int8);
    }
    // Fallback: fuse separate `_q`, `_k`, `_v` projections (matches upstream
    // `_load_from_state_dict`).
    let mut w = Vec::with_capacity(3 * hidden * hidden);
    let mut b_all = Vec::new();
    let mut has_bias = false;
    for suffix in ["q", "k", "v"] {
        let w_key = format!("{prefix}_{suffix}.weight");
        let tv = st
            .tensor(&w_key)
            .map_err(|e| MovieRollError::Weight(format!("missing `{w_key}`: {e}")))?;
        w.extend_from_slice(&tensor_to_f32(&tv)?);
        if let Some(b) = load_optional_vec(st, &format!("{prefix}_{suffix}.bias"))? {
            has_bias = true;
            b_all.extend_from_slice(&b);
        }
    }
    MovieRollLinear::new_dense(3 * hidden, hidden, w, has_bias.then_some(b_all))
}

fn load_linear(
    st: &SafeTensors<'_>,
    prefix: &str,
    out_f: usize,
    in_f: usize,
    allow_int8: bool,
) -> Result<MovieRollLinear> {
    let w_key = format!("{prefix}.weight");
    let tv = st
        .tensor(&w_key)
        .map_err(|e| MovieRollError::Weight(format!("missing `{w_key}`: {e}")))?;
    let bias = load_optional_vec(st, &format!("{prefix}.bias"))?;
    if allow_int8 && tv.dtype() == Dtype::I8 {
        let s_key = format!("{prefix}.weight_scale");
        let sv = st
            .tensor(&s_key)
            .map_err(|e| MovieRollError::Weight(format!("missing INT8 scale `{s_key}`: {e}")))?;
        let weight: Vec<i8> = tv.data().iter().map(|&b| b as i8).collect();
        let scales = tensor_to_f32(&sv)?;
        return MovieRollLinear::new_int8(out_f, in_f, weight, scales, bias);
    }
    let w = tensor_to_f32(&tv)?;
    MovieRollLinear::new_dense(out_f, in_f, w, bias)
}

fn load_optional_vec(st: &SafeTensors<'_>, key: &str) -> Result<Option<Vec<f32>>> {
    let Ok(tv) = st.tensor(key) else {
        return Ok(None);
    };
    Ok(Some(tensor_to_f32(&tv)?))
}

fn load_vec_or_ones(st: &SafeTensors<'_>, key: &str, len: usize) -> Result<Vec<f32>> {
    Ok(load_optional_vec(st, key)?.unwrap_or_else(|| vec![1.0; len]))
}

fn load_vec_or_zeros(st: &SafeTensors<'_>, key: &str, len: usize) -> Result<Vec<f32>> {
    Ok(load_optional_vec(st, key)?.unwrap_or_else(|| vec![0.0; len]))
}

fn tensor_to_f32(tv: &TensorView<'_>) -> Result<Vec<f32>> {
    let data = tv.data();
    match tv.dtype() {
        Dtype::F32 => Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        Dtype::BF16 => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect()),
        Dtype::F16 => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect()),
        other => Err(MovieRollError::Weight(format!(
            "unsupported tensor dtype {other:?} for f32 conversion"
        ))),
    }
}
