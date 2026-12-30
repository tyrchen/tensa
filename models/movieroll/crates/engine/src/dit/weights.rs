//! Streaming, zero-`unsafe` safetensors loader for `MovieRoll-16164-MMDiT` supporting FP32,
//! BF16, and pre-quantized `int8_rowwise_w8a8` + `AdaLN-128` checkpoints (`clade:DES-578` §4).
//!
//! Reads only the bounded JSON header upfront and seeks/reads one tensor at a time directly from
//! disk so 33 GB FP32 checkpoints never double-buffer in host RAM.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    collections::HashMap,
    fs::File,
    io::{Cursor, Read, Seek, SeekFrom},
    path::Path,
};

use half::{bf16, f16};

use crate::{
    backend::MovieRollLinear,
    core::{
        config::MovieRollArchConfig,
        error::{MovieRollError, Result},
        quant::AdaLnBasis,
    },
    dit::{
        ByT5Mapper, FeedForwardMlp, FinalLayer, MMDoubleStreamBlock, MovieRollDit, PatchEmbed1x1x1,
        SingleTokenRefiner, TimestepEmbedder, TokenRefinerBlock,
    },
};

/// Maximum JSON header size accepted (`64 MiB`).
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum single-tensor byte payload accepted (`2 GiB`) to prevent OOM on corrupt headers.
const MAX_TENSOR_BYTES: usize = 2 * 1024 * 1024 * 1024;

#[derive(Debug, Clone)]
struct TensorEntry {
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

/// Offset-seeking safetensors reader supporting both `File` (streaming from disk) and
/// `Cursor<&[u8]>`.
pub(crate) struct StreamingSafetensors<R: Read + Seek> {
    reader: R,
    data_offset: u64,
    tensors: HashMap<String, TensorEntry>,
}

/// Non-block head/tail modules shared between CPU [`MovieRollDit`] and GPU
/// [`crate::dit::GpuMovieRollDit`].
pub(crate) struct DitHeaderModules {
    pub adaln_basis: Option<AdaLnBasis>,
    pub img_in: PatchEmbed1x1x1,
    pub time_in: TimestepEmbedder,
    pub txt_in: SingleTokenRefiner,
    pub byt5_in: Option<ByT5Mapper>,
    pub cond_type_emb: [Vec<f32>; 2],
    pub final_layer: FinalLayer,
}

impl<R: Read + Seek> StreamingSafetensors<R> {
    pub(crate) fn open(mut reader: R) -> Result<Self> {
        let mut len_buf = [0u8; 8];
        reader.read_exact(&mut len_buf).map_err(|e| {
            MovieRollError::Weight(format!("failed reading safetensors length: {e}"))
        })?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > MAX_HEADER_BYTES {
            return Err(MovieRollError::Weight(format!(
                "invalid safetensors header length {header_len}"
            )));
        }
        let header_len_usize = usize::try_from(header_len)
            .map_err(|_| MovieRollError::Weight("safetensors header length overflow".to_owned()))?;
        let mut header_bytes = vec![0u8; header_len_usize];
        reader.read_exact(&mut header_bytes).map_err(|e| {
            MovieRollError::Weight(format!("failed reading safetensors header: {e}"))
        })?;
        let val: serde_json::Value = serde_json::from_slice(&header_bytes)?;
        let obj = val.as_object().ok_or_else(|| {
            MovieRollError::Weight("safetensors header must be a JSON object".to_owned())
        })?;

        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| MovieRollError::Weight(format!("tensor `{k}` missing dtype")))?
                .to_owned();
            let shape_arr = v
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| MovieRollError::Weight(format!("tensor `{k}` missing shape")))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d = dim
                    .as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or_else(|| MovieRollError::Weight(format!("invalid shape dim in `{k}`")))?;
                shape.push(d);
            }
            let offsets = v
                .get("data_offsets")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| {
                    MovieRollError::Weight(format!("tensor `{k}` missing data_offsets"))
                })?;
            let start = offsets
                .first()
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| MovieRollError::Weight(format!("invalid start offset in `{k}`")))?;
            let end = offsets
                .get(1)
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| MovieRollError::Weight(format!("invalid end offset in `{k}`")))?;
            if end < start {
                return Err(MovieRollError::Weight(format!(
                    "inverted data_offsets [{start}, {end}] in `{k}`"
                )));
            }
            tensors.insert(
                k.clone(),
                TensorEntry {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }

        let data_offset = 8u64
            .checked_add(header_len)
            .ok_or_else(|| MovieRollError::Weight("safetensors data offset overflow".to_owned()))?;
        Ok(Self {
            reader,
            data_offset,
            tensors,
        })
    }

    fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    fn entry(&self, key: &str) -> Result<&TensorEntry> {
        self.tensors
            .get(key)
            .ok_or_else(|| MovieRollError::Weight(format!("missing tensor `{key}`")))
    }

    fn read_raw(&mut self, key: &str) -> Result<(String, Vec<usize>, Vec<u8>)> {
        let entry = self.entry(key)?.clone();
        let byte_len = usize::try_from(entry.end - entry.start)
            .map_err(|_| MovieRollError::Weight(format!("tensor `{key}` size overflow")))?;
        if byte_len > MAX_TENSOR_BYTES {
            return Err(MovieRollError::Weight(format!(
                "tensor `{key}` size ({byte_len}) exceeds limit"
            )));
        }
        let abs_pos = self
            .data_offset
            .checked_add(entry.start)
            .ok_or_else(|| MovieRollError::Weight(format!("seek overflow for `{key}`")))?;
        self.reader
            .seek(SeekFrom::Start(abs_pos))
            .map_err(|e| MovieRollError::Weight(format!("seek failed for `{key}`: {e}")))?;
        let mut buf = vec![0u8; byte_len];
        self.reader
            .read_exact(&mut buf)
            .map_err(|e| MovieRollError::Weight(format!("read failed for `{key}`: {e}")))?;
        Ok((entry.dtype, entry.shape, buf))
    }

    fn read_f32(&mut self, key: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (dtype, shape, buf) = self.read_raw(key)?;
        let vals = decode_f32(&dtype, &buf, key)?;
        Ok((shape, vals))
    }
}

fn decode_f32(dtype: &str, data: &[u8], key: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        "BF16" => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect()),
        "F16" => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect()),
        other => Err(MovieRollError::Weight(format!(
            "unsupported tensor dtype `{other}` for f32 conversion in `{key}`"
        ))),
    }
}

impl MovieRollDit {
    /// Streams a [`MovieRollDit`] directly from a `.safetensors` file on disk (FP32, BF16, or
    /// `int8_rowwise_w8a8` + `AdaLN-128`), loading one tensor at a time without double-buffering
    /// the entire file in RAM.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Io`], [`MovieRollError::Weight`], or
    /// [`MovieRollError::InvalidConfig`].
    pub fn from_safetensors_file(
        path: &Path,
        arch: MovieRollArchConfig,
        full_history_block_num: usize,
    ) -> Result<Self> {
        let file = File::open(path).map_err(|source| MovieRollError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut st = StreamingSafetensors::open(file)?;
        Self::load_from_reader(&mut st, arch, full_history_block_num)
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
        let mut st = StreamingSafetensors::open(Cursor::new(bytes))?;
        Self::load_from_reader(&mut st, arch, full_history_block_num)
    }

    fn load_from_reader<R: Read + Seek>(
        st: &mut StreamingSafetensors<R>,
        arch: MovieRollArchConfig,
        full_history_block_num: usize,
    ) -> Result<Self> {
        arch.validate()?;
        if full_history_block_num > arch.mm_double_blocks_depth {
            return Err(MovieRollError::InvalidConfig(format!(
                "full_history_block_num ({full_history_block_num}) exceeds mm_double_blocks_depth \
                 ({})",
                arch.mm_double_blocks_depth
            )));
        }

        let header = load_dit_header_modules(st, &arch)?;
        let mod_in_dim = header
            .adaln_basis
            .as_ref()
            .map_or(arch.hidden_size, |b| b.rank);

        let mut double_blocks = Vec::with_capacity(arch.mm_double_blocks_depth);
        for idx in 0..arch.mm_double_blocks_depth {
            double_blocks.push(load_single_double_block(st, &arch, idx, mod_in_dim)?);
        }

        Ok(Self {
            arch,
            full_history_block_num,
            adaln_basis: header.adaln_basis,
            img_in: header.img_in,
            time_in: header.time_in,
            txt_in: header.txt_in,
            byt5_in: header.byt5_in,
            cond_type_emb: header.cond_type_emb,
            double_blocks,
            final_layer: header.final_layer,
        })
    }
}

pub(crate) fn load_dit_header_modules<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
    arch: &MovieRollArchConfig,
) -> Result<DitHeaderModules> {
    let adaln_basis = if st.contains("adaln_basis") {
        let (shape, basis) = st.read_f32("adaln_basis")?;
        if shape.len() != 2 {
            return Err(MovieRollError::Weight(format!(
                "expected 2D adaln_basis, got {shape:?}"
            )));
        }
        let rank = shape.first().copied().unwrap_or(0);
        let hidden = shape.get(1).copied().unwrap_or(0);
        if rank == 0 || hidden != arch.hidden_size {
            return Err(MovieRollError::Weight(format!(
                "invalid adaln_basis shape {shape:?}: expected [rank >= 1, {}]",
                arch.hidden_size
            )));
        }
        Some(AdaLnBasis {
            rank,
            hidden_size: hidden,
            basis,
        })
    } else {
        None
    };

    let h = arch.hidden_size;
    let img_in = PatchEmbed1x1x1 {
        in_channels: arch.in_channels,
        proj: load_patch_embed_linear(st, "img_in.proj", h, arch.patch_embed_in_channels())?,
    };
    let time_in = load_timestep_embedder(st, "time_in", h)?;
    let txt_in = load_token_refiner(st, arch)?;
    let byt5_in = load_optional_byt5_mapper(st, h)?;
    let cond_type_emb = load_cond_type_emb(st, h)?;
    let final_layer = FinalLayer {
        hidden_size: h,
        out_channels: arch.out_channels,
        adaln_mod: load_linear(st, "final_layer.adaLN_modulation.1", 2 * h, h, false)?,
        linear: load_linear(st, "final_layer.linear", arch.out_channels, h, false)?,
    };

    Ok(DitHeaderModules {
        adaln_basis,
        img_in,
        time_in,
        txt_in,
        byt5_in,
        cond_type_emb,
        final_layer,
    })
}

pub(crate) fn load_single_double_block<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
    arch: &MovieRollArchConfig,
    idx: usize,
    mod_in_dim: usize,
) -> Result<MMDoubleStreamBlock> {
    let h = arch.hidden_size;
    let d = arch.head_dim();
    let mlp_h = h * arch.mlp_width_ratio;
    let p = format!("double_blocks.{idx}");
    let img_mod = load_linear(st, &format!("{p}.img_mod.linear"), 6 * h, mod_in_dim, false)?;
    let img_attn_qkv = load_qkv_linear(st, &format!("{p}.img_attn"), h, true)?;
    let img_attn_q_norm = load_vec_or_ones(st, &format!("{p}.img_attn_q_norm.weight"), d)?;
    let img_attn_k_norm = load_vec_or_ones(st, &format!("{p}.img_attn_k_norm.weight"), d)?;
    let img_attn_proj = load_linear(st, &format!("{p}.img_attn_proj"), h, h, true)?;
    let img_mlp = FeedForwardMlp {
        fc1: load_linear(st, &format!("{p}.img_mlp.fc1"), mlp_h, h, true)?,
        fc2: load_linear(st, &format!("{p}.img_mlp.fc2"), h, mlp_h, true)?,
    };

    let txt_mod = load_linear(st, &format!("{p}.txt_mod.linear"), 6 * h, mod_in_dim, false)?;
    let txt_attn_qkv = load_qkv_linear(st, &format!("{p}.txt_attn"), h, true)?;
    let txt_attn_q_norm = load_vec_or_ones(st, &format!("{p}.txt_attn_q_norm.weight"), d)?;
    let txt_attn_k_norm = load_vec_or_ones(st, &format!("{p}.txt_attn_k_norm.weight"), d)?;
    let txt_attn_proj = load_linear(st, &format!("{p}.txt_attn_proj"), h, h, true)?;
    let txt_mlp = FeedForwardMlp {
        fc1: load_linear(st, &format!("{p}.txt_mlp.fc1"), mlp_h, h, true)?,
        fc2: load_linear(st, &format!("{p}.txt_mlp.fc2"), h, mlp_h, true)?,
    };

    Ok(MMDoubleStreamBlock {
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
    })
}

fn load_patch_embed_linear<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
    prefix: &str,
    out_f: usize,
    in_f: usize,
) -> Result<MovieRollLinear> {
    let w_key = format!("{prefix}.weight");
    let (shape, w) = st.read_f32(&w_key)?;
    let total_elems: usize = shape.iter().product();
    let expected = out_f
        .checked_mul(in_f)
        .ok_or_else(|| MovieRollError::Weight(format!("patch embed shape overflow `{w_key}`")))?;
    if shape.first().copied() != Some(out_f) || total_elems != expected {
        return Err(MovieRollError::Weight(format!(
            "`{w_key}` shape mismatch: got {shape:?}, expected [{out_f}, {in_f}, ...]"
        )));
    }
    let b = load_optional_vec(st, &format!("{prefix}.bias"), out_f)?;
    MovieRollLinear::new_dense(out_f, in_f, w, b)
}

fn load_timestep_embedder<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
    prefix: &str,
    hidden: usize,
) -> Result<TimestepEmbedder> {
    let w0_key = format!("{prefix}.mlp.0.weight");
    let entry = st.entry(&w0_key)?;
    let freq_dim = entry.shape.get(1).copied().ok_or_else(|| {
        MovieRollError::Weight(format!("expected 2D `{w0_key}`, got {:?}", entry.shape))
    })?;
    let mlp_0 = load_linear(st, &format!("{prefix}.mlp.0"), hidden, freq_dim, false)?;
    let mlp_2 = load_linear(st, &format!("{prefix}.mlp.2"), hidden, hidden, false)?;
    Ok(TimestepEmbedder {
        frequency_dim: freq_dim,
        mlp_0,
        mlp_2,
    })
}

fn load_token_refiner<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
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
        if !st.contains(&format!("{p}.self_attn_qkv.weight")) {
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
    if blocks.is_empty() {
        return Err(MovieRollError::Weight(
            "txt_in.individual_token_refiner must contain at least 1 block".to_owned(),
        ));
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

fn load_optional_byt5_mapper<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
    hidden: usize,
) -> Result<Option<ByT5Mapper>> {
    if !st.contains("byt5_in.fc1.weight") {
        return Ok(None);
    }
    let s1 = st.entry("byt5_in.fc1.weight")?.shape.clone();
    let h1 = s1.first().copied().unwrap_or(0);
    let in_dim = s1.get(1).copied().unwrap_or(0);
    let s2 = st.entry("byt5_in.fc2.weight")?.shape.clone();
    let h2 = s2.first().copied().unwrap_or(0);
    Ok(Some(ByT5Mapper {
        fc1: load_linear(st, "byt5_in.fc1", h1, in_dim, false)?,
        fc2: load_linear(st, "byt5_in.fc2", h2, h1, false)?,
        fc3: load_linear(st, "byt5_in.fc3", hidden, h2, false)?,
        norm_w: load_vec_or_ones(st, "byt5_in.layernorm.weight", in_dim)?,
        norm_b: load_vec_or_zeros(st, "byt5_in.layernorm.bias", in_dim)?,
    }))
}

fn load_cond_type_emb<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
    hidden: usize,
) -> Result<[Vec<f32>; 2]> {
    if !st.contains("cond_type_embedding.weight") {
        return Ok([vec![0.0; hidden], vec![0.0; hidden]]);
    }
    let (_, vals) = st.read_f32("cond_type_embedding.weight")?;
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

fn load_qkv_linear<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
    prefix: &str,
    hidden: usize,
    allow_int8: bool,
) -> Result<MovieRollLinear> {
    let fused_prefix = format!("{prefix}_qkv");
    if st.contains(&format!("{fused_prefix}.weight")) {
        return load_linear(st, &fused_prefix, 3 * hidden, hidden, allow_int8);
    }
    // Fallback: fuse separate `_q`, `_k`, `_v` projections (supports both dense and INT8).
    let first_dtype = st.entry(&format!("{prefix}_q.weight"))?.dtype.clone();
    if allow_int8 && first_dtype == "I8" {
        let mut w_q = Vec::with_capacity(3 * hidden * hidden);
        let mut s_all = Vec::with_capacity(3 * hidden);
        let mut b_all = Vec::new();
        let mut bias_count = 0usize;
        for suffix in ["q", "k", "v"] {
            let w_key = format!("{prefix}_{suffix}.weight");
            let s_key = format!("{prefix}_{suffix}.weight_scale");
            let (dt, shape, raw) = st.read_raw(&w_key)?;
            if dt != "I8" {
                return Err(MovieRollError::Weight(format!(
                    "mixed dtype in `{w_key}`: expected I8, got {dt}"
                )));
            }
            if shape != [hidden, hidden] {
                return Err(MovieRollError::Weight(format!(
                    "`{w_key}` shape mismatch: got {shape:?}, expected [{hidden}, {hidden}]"
                )));
            }
            w_q.extend(raw.into_iter().map(|b| b as i8));
            let (_, scales) = st.read_f32(&s_key)?;
            if scales.len() != hidden {
                return Err(MovieRollError::Weight(format!(
                    "`{s_key}` length mismatch: got {}, expected {hidden}",
                    scales.len()
                )));
            }
            s_all.extend_from_slice(&scales);
            if let Some(b) = load_optional_vec(st, &format!("{prefix}_{suffix}.bias"), hidden)? {
                bias_count += 1;
                b_all.extend_from_slice(&b);
            }
        }
        if bias_count != 0 && bias_count != 3 {
            return Err(MovieRollError::Weight(format!(
                "inconsistent Q/K/V bias presence under `{prefix}` ({bias_count}/3 present)"
            )));
        }
        return MovieRollLinear::new_int8(
            3 * hidden,
            hidden,
            w_q,
            s_all,
            (bias_count == 3).then_some(b_all),
        );
    }

    let mut w = Vec::with_capacity(3 * hidden * hidden);
    let mut b_all = Vec::new();
    let mut bias_count = 0usize;
    for suffix in ["q", "k", "v"] {
        let w_key = format!("{prefix}_{suffix}.weight");
        let (shape, part) = st.read_f32(&w_key)?;
        if shape != [hidden, hidden] {
            return Err(MovieRollError::Weight(format!(
                "`{w_key}` shape mismatch: got {shape:?}, expected [{hidden}, {hidden}]"
            )));
        }
        w.extend_from_slice(&part);
        if let Some(b) = load_optional_vec(st, &format!("{prefix}_{suffix}.bias"), hidden)? {
            bias_count += 1;
            b_all.extend_from_slice(&b);
        }
    }
    if bias_count != 0 && bias_count != 3 {
        return Err(MovieRollError::Weight(format!(
            "inconsistent Q/K/V bias presence under `{prefix}` ({bias_count}/3 present)"
        )));
    }
    MovieRollLinear::new_dense(3 * hidden, hidden, w, (bias_count == 3).then_some(b_all))
}

fn load_linear<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
    prefix: &str,
    out_f: usize,
    in_f: usize,
    allow_int8: bool,
) -> Result<MovieRollLinear> {
    let w_key = format!("{prefix}.weight");
    let bias = load_optional_vec(st, &format!("{prefix}.bias"), out_f)?;
    let (dtype, shape, raw) = st.read_raw(&w_key)?;
    if shape != [out_f, in_f] {
        return Err(MovieRollError::Weight(format!(
            "`{w_key}` shape mismatch: got {shape:?}, expected [{out_f}, {in_f}]"
        )));
    }
    if allow_int8 && dtype == "I8" {
        let s_key = format!("{prefix}.weight_scale");
        let (_, scales) = st.read_f32(&s_key)?;
        let weight: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
        return MovieRollLinear::new_int8(out_f, in_f, weight, scales, bias);
    }
    let w = decode_f32(&dtype, &raw, &w_key)?;
    MovieRollLinear::new_dense(out_f, in_f, w, bias)
}

fn load_optional_vec<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
    key: &str,
    expected_len: usize,
) -> Result<Option<Vec<f32>>> {
    if !st.contains(key) {
        return Ok(None);
    }
    let (_, vec) = st.read_f32(key)?;
    if vec.len() != expected_len {
        return Err(MovieRollError::Weight(format!(
            "`{key}` length mismatch: got {}, expected {expected_len}",
            vec.len()
        )));
    }
    Ok(Some(vec))
}

fn load_vec_or_ones<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
    key: &str,
    len: usize,
) -> Result<Vec<f32>> {
    Ok(load_optional_vec(st, key, len)?.unwrap_or_else(|| vec![1.0; len]))
}

fn load_vec_or_zeros<R: Read + Seek>(
    st: &mut StreamingSafetensors<R>,
    key: &str,
    len: usize,
) -> Result<Vec<f32>> {
    Ok(load_optional_vec(st, key, len)?.unwrap_or_else(|| vec![0.0; len]))
}
