//! Companion GGUF loaders for Qwen4 `mmproj-*.gguf` vision towers and embedded
//! `blk.{num_layers}.nextn.*` Lightning MTP heads (`clade:RFC-176`, `clade:DES-604`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_qwen4_backend::{GgufRepo, QuantWeight, Qwen4Backend, Qwen4Kernels};

use super::weights::{
    choose_dense_bits_and_gs, f32_to_bf16_bytes, load_gguf_bf16_buf, load_gguf_hc, load_gguf_moe,
    load_gguf_qsa, load_gguf_quant_linear,
};
use crate::{
    core::DenseBits,
    engine::{
        config::{TextConfig, VisionConfig, VisionRopeParams},
        error::{EngineError, Result},
        mtp::MtpHead,
        vocab::VocabProjectionMap,
    },
};

fn req_clip_u32(repo: &GgufRepo, key: &str) -> Result<u32> {
    repo.get_u32(key).ok_or_else(|| {
        EngineError::InvalidConfig(format!("missing required mmproj GGUF metadata key `{key}`"))
    })
}

/// Parses a [`VisionConfig`] from a companion `mmproj-*.gguf` [`GgufRepo`]'s `clip.vision.*`
/// header metadata and tensor dimensions (`clade:RFC-176`, `clade:DES-604`).
///
/// # Errors
///
/// Returns [`EngineError::InvalidConfig`] if `clip.vision.*` required dimensions are missing or
/// inconsistent (for example `num_heads == 0` or `hidden_size % num_heads != 0`).
pub fn load_gguf_mmproj_vision_config(repo: &GgufRepo) -> Result<VisionConfig> {
    if let Some(arch) = repo.architecture()
        && !matches!(arch, "clip" | "qwen4vl" | "qwen3vl" | "qwen2vl")
    {
        return Err(EngineError::InvalidConfig(format!(
            "unsupported mmproj GGUF architecture `{arch}` (expected `clip`)"
        )));
    }

    let depth = req_clip_u32(repo, "clip.vision.block_count")? as usize;
    let hidden_size = req_clip_u32(repo, "clip.vision.embedding_length")?;
    let intermediate_size = req_clip_u32(repo, "clip.vision.feed_forward_length")?;
    let num_heads = req_clip_u32(repo, "clip.vision.attention.head_count")?;
    if depth == 0 || hidden_size == 0 || intermediate_size == 0 || num_heads == 0 {
        return Err(EngineError::InvalidConfig(
            "mmproj clip.vision dimensions must all be > 0".to_owned(),
        ));
    }
    if !hidden_size.is_multiple_of(num_heads) {
        return Err(EngineError::InvalidConfig(format!(
            "mmproj hidden_size={hidden_size} is not divisible by num_heads={num_heads}"
        )));
    }

    let in_channels = repo.get_u32("clip.vision.in_channels").unwrap_or(3);
    let patch_size = repo.get_u32("clip.vision.patch_size").unwrap_or(16);
    let spatial_merge_size = repo
        .get_u32("clip.vision.spatial_merge_size")
        .or_else(|| repo.get_u32("clip.vision.merge_size"))
        .unwrap_or(2);
    let temporal_patch_size = repo.get_u32("clip.vision.temporal_patch_size").unwrap_or(2);
    if in_channels == 0 || patch_size == 0 || spatial_merge_size == 0 || temporal_patch_size == 0 {
        return Err(EngineError::InvalidConfig(
            "mmproj patch/merge/channel dimensions must all be > 0".to_owned(),
        ));
    }

    let out_hidden_size = repo
        .get_u32("clip.vision.projection_dim")
        .or_else(|| {
            repo.meta("mm.2.weight")
                .and_then(|m| m.row_major_shape().first().copied())
                .and_then(|v| u32::try_from(v).ok())
        })
        .unwrap_or(2048);

    let num_position_embeddings = repo
        .get_u32("clip.vision.num_position_embeddings")
        .map(|v| v as usize)
        .or_else(|| {
            repo.meta("v.position_embd.weight")
                .and_then(|m| m.row_major_shape().first().copied())
        })
        .unwrap_or(2304);
    if num_position_embeddings == 0 {
        return Err(EngineError::InvalidConfig(
            "mmproj num_position_embeddings must be > 0".to_owned(),
        ));
    }

    let rope_parameters = repo
        .get_f32("clip.vision.rope.freq_base")
        .map(|rope_theta| VisionRopeParams { rope_theta });

    Ok(VisionConfig {
        depth,
        hidden_size,
        intermediate_size,
        num_heads,
        in_channels,
        patch_size,
        spatial_merge_size,
        temporal_patch_size,
        out_hidden_size,
        num_position_embeddings,
        hidden_act: "gelu_pytorch_tanh".to_owned(),
        rope_parameters,
        deepstack_visual_indexes: Vec::new(),
    })
}

/// Detects and loads an embedded Qwen4 Lightning MTP draft head stored at
/// `blk.{num_layers}.nextn.*` inside a GGUF checkpoint (e.g. `blk.40.nextn.*` in
/// `unsloth/Qwen4-35B-A3B-GGUF`, `clade:RFC-176`, `clade:DES-604`).
///
/// Returns `Ok(None)` cleanly (with a diagnostic log) if embedded MTP tensors are absent or
/// incomplete.
///
/// # Errors
///
/// Propagates GPU allocation, dequantization, or quantization errors when MTP tensors are
/// present and malformed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_gguf_embedded_mtp<B: Qwen4Backend>(
    ctx: &B,
    pipes: &Qwen4Kernels<B>,
    repo: &GgufRepo,
    tc: &TextConfig,
    lm_head: &QuantWeight<B>,
    dense_bits: DenseBits,
    vocab_map: Option<Arc<VocabProjectionMap<B>>>,
) -> Result<Option<MtpHead<B>>> {
    let idx = tc.num_hidden_layers;
    let eh_proj_key = format!("blk.{idx}.nextn.eh_proj.weight");
    let fc_emb_key = format!("blk.{idx}.nextn.fc_embedding.weight");
    let fc_hid_key = format!("blk.{idx}.nextn.fc_hidden.weight");

    let has_split_fc = repo.contains(&fc_emb_key) && repo.contains(&fc_hid_key);
    let has_eh_proj = repo.contains(&eh_proj_key);
    if !has_split_fc && !has_eh_proj {
        tracing::debug!(
            mtp_block = idx,
            "no embedded GGUF nextn MTP tensors found; running without embedded MTP"
        );
        return Ok(None);
    }

    let enorm_key = first_present_key(
        repo,
        &[
            format!("blk.{idx}.nextn.enorm.weight"),
            format!("blk.{idx}.nextn.pre_fc_norm_embedding.weight"),
        ],
    );
    let hnorm_key = first_present_key(
        repo,
        &[
            format!("blk.{idx}.nextn.hnorm.weight"),
            format!("blk.{idx}.nextn.pre_fc_norm_hidden.weight"),
        ],
    );
    let final_hc_keys = [
        (
            format!("blk.{idx}.nextn.output_hc_norm.weight"),
            format!("blk.{idx}.nextn.output_hc_down.weight"),
            format!("blk.{idx}.nextn.output_hc_up.weight"),
        ),
        (
            format!("blk.{idx}.nextn.hc_norm.weight"),
            format!("blk.{idx}.nextn.hc_down.weight"),
            format!("blk.{idx}.nextn.hc_up.weight"),
        ),
        (
            format!("blk.{idx}.hc_out_norm.weight"),
            format!("blk.{idx}.hc_out_down.weight"),
            format!("blk.{idx}.hc_out_up.weight"),
        ),
    ]
    .into_iter()
    .find(|(n, d, u)| repo.contains(n) && repo.contains(d) && repo.contains(u));

    let layer_ready = repo.contains(&format!("blk.{idx}.hc_attn_norm.weight"))
        && repo.contains(&format!("blk.{idx}.attn_q.weight"))
        && repo.contains(&format!("blk.{idx}.hc_ffn_norm.weight"))
        && repo.contains(&format!("blk.{idx}.ffn_gate_exps.weight"));

    let (Some(enorm_key), Some(hnorm_key), Some((fhc_norm, fhc_down, fhc_up))) =
        (enorm_key, hnorm_key, final_hc_keys)
    else {
        tracing::warn!(
            mtp_block = idx,
            "embedded GGUF `blk.{idx}.nextn.*` MTP is missing required norm or final HC tensors; \
             skipping embedded MTP"
        );
        return Ok(None);
    };
    if !layer_ready {
        tracing::warn!(
            mtp_block = idx,
            "embedded GGUF `blk.{idx}.nextn.*` MTP is missing QSA/MoE layer tensors; skipping \
             embedded MTP"
        );
        return Ok(None);
    }

    let d = tc.hidden_size;
    let pre_fc_norm_embedding = load_gguf_bf16_buf(ctx, repo, &enorm_key)?;
    let pre_fc_norm_hidden = load_gguf_bf16_buf(ctx, repo, &hnorm_key)?;

    let (fc_embedding, fc_hidden) = if has_split_fc {
        let fe = load_gguf_quant_linear(ctx, repo, &fc_emb_key, d, dense_bits)?;
        let fh = load_gguf_quant_linear(ctx, repo, &fc_hid_key, d, dense_bits)?;
        (fe, fh)
    } else {
        load_split_eh_proj(ctx, repo, &eh_proj_key, idx, d, dense_bits)?
    };

    let attn_hc = load_gguf_hc(
        ctx,
        repo,
        &format!("blk.{idx}.hc_attn_norm.weight"),
        &format!("blk.{idx}.hc_attn_down_inject.weight"),
        &format!("blk.{idx}.hc_attn_up.weight"),
        tc,
        true,
        dense_bits,
    )?;
    let qsa = load_gguf_qsa(ctx, repo, idx, tc, dense_bits)?;
    let mlp_hc = load_gguf_hc(
        ctx,
        repo,
        &format!("blk.{idx}.hc_ffn_norm.weight"),
        &format!("blk.{idx}.hc_ffn_down_inject.weight"),
        &format!("blk.{idx}.hc_ffn_up.weight"),
        tc,
        true,
        dense_bits,
    )?;
    let mlp = load_gguf_moe(ctx, repo, idx, tc, dense_bits)?;
    let final_hc = load_gguf_hc(
        ctx, repo, &fhc_norm, &fhc_down, &fhc_up, tc, false, dense_bits,
    )?;

    let head = MtpHead::from_loaded_parts(
        ctx,
        pipes,
        tc,
        pre_fc_norm_embedding,
        pre_fc_norm_hidden,
        fc_embedding,
        fc_hidden,
        attn_hc,
        qsa,
        mlp_hc,
        mlp,
        final_hc,
        lm_head,
        dense_bits,
        vocab_map,
    )?;
    tracing::info!(
        mtp_block = idx,
        "loaded embedded GGUF Lightning MTP draft head"
    );
    Ok(Some(head))
}

fn first_present_key(repo: &GgufRepo, candidates: &[String]) -> Option<String> {
    candidates.iter().find(|k| repo.contains(k)).cloned()
}

/// Splits a fused `blk.{idx}.nextn.eh_proj.weight` `[D, 2*D]` projection into separate
/// `fc_embedding [D, D]` and `fc_hidden [D, D]` [`QuantWeight`]s (or pairs `[D, D]` `eh_proj` with
/// `hh_proj`).
fn load_split_eh_proj<B: Qwen4Backend>(
    ctx: &B,
    repo: &GgufRepo,
    eh_proj_key: &str,
    idx: usize,
    d: u32,
    dense_bits: DenseBits,
) -> Result<(QuantWeight<B>, QuantWeight<B>)> {
    let d_usize = d as usize;
    let two_d = d_usize
        .checked_mul(2)
        .ok_or_else(|| EngineError::InvalidConfig("MTP hidden_size * 2 overflow".to_owned()))?;
    let (info, vals) = repo.load_f32_vec(eh_proj_key)?;
    let shape = info.row_major_shape();

    if shape == [d_usize, two_d] {
        let mut emb_f32 = Vec::with_capacity(d_usize.saturating_mul(d_usize));
        let mut hid_f32 = Vec::with_capacity(d_usize.saturating_mul(d_usize));
        for row in vals.chunks_exact(two_d) {
            emb_f32.extend_from_slice(&row[..d_usize]);
            hid_f32.extend_from_slice(&row[d_usize..]);
        }
        let (bits, gs) = choose_dense_bits_and_gs(info.ggml_type, d_usize, dense_bits)?;
        let emb_bytes = f32_to_bf16_bytes(&emb_f32);
        let hid_bytes = f32_to_bf16_bytes(&hid_f32);
        let fe = QuantWeight::from_bf16_bytes(ctx, &emb_bytes, d_usize, d_usize, bits, gs)?;
        let fh = QuantWeight::from_bf16_bytes(ctx, &hid_bytes, d_usize, d_usize, bits, gs)?;
        return Ok((fe, fh));
    }

    let hh_key = format!("blk.{idx}.nextn.hh_proj.weight");
    if shape == [d_usize, d_usize] && repo.contains(&hh_key) {
        let (bits, gs) = choose_dense_bits_and_gs(info.ggml_type, d_usize, dense_bits)?;
        let emb_bytes = f32_to_bf16_bytes(&vals);
        let fe = QuantWeight::from_bf16_bytes(ctx, &emb_bytes, d_usize, d_usize, bits, gs)?;
        let fh = load_gguf_quant_linear(ctx, repo, &hh_key, d, dense_bits)?;
        return Ok((fe, fh));
    }

    Err(EngineError::InvalidConfig(format!(
        "unexpected `{eh_proj_key}` shape {shape:?}: expected [{d_usize}, {two_d}] or [{d_usize}, \
         {d_usize}] with `{hh_key}`"
    )))
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]
mod tests {
    use tensa_qwen4_backend::GgufRepo;

    use super::*;
    use crate::engine::gguf_loader::tests::{TestKv, write_gguf_file};
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    use crate::engine::gguf_loader::{
        config_from_gguf,
        tests::{TestTensor, make_f32_bytes, make_q8_0_tensor},
        weights::load_gguf_quant_linear,
    };

    #[test]
    fn test_should_parse_mmproj_clip_vision_config_and_reject_invalid() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mm_path = dir.path().join("mmproj-bf16.gguf");
        let kvs = [
            ("general.architecture", TestKv::Str("clip")),
            ("clip.vision.block_count", TestKv::U32(27)),
            ("clip.vision.embedding_length", TestKv::U32(1152)),
            ("clip.vision.feed_forward_length", TestKv::U32(4304)),
            ("clip.vision.attention.head_count", TestKv::U32(16)),
            ("clip.vision.patch_size", TestKv::U32(16)),
            ("clip.vision.spatial_merge_size", TestKv::U32(2)),
            ("clip.vision.projection_dim", TestKv::U32(2048)),
            ("clip.vision.num_position_embeddings", TestKv::U32(2304)),
            ("clip.vision.rope.freq_base", TestKv::F32(10_000.0)),
        ];
        write_gguf_file(&mm_path, &kvs, &[]);

        let repo = GgufRepo::open_file(&mm_path).expect("open mmproj");
        let vcfg = load_gguf_mmproj_vision_config(&repo).expect("parse clip.vision.*");
        assert_eq!(vcfg.depth, 27);
        assert_eq!(vcfg.hidden_size, 1152);
        assert_eq!(vcfg.intermediate_size, 4304);
        assert_eq!(vcfg.num_heads, 16);
        assert_eq!(vcfg.head_dim(), 72);
        assert_eq!(vcfg.patch_size, 16);
        assert_eq!(vcfg.spatial_merge_size, 2);
        assert_eq!(vcfg.out_hidden_size, 2048);
        assert_eq!(vcfg.num_position_embeddings, 2304);
        assert!((vcfg.rope_theta() - 10_000.0).abs() < 1e-3);

        let bad_path = dir.path().join("bad-mmproj.gguf");
        write_gguf_file(
            &bad_path,
            &[("general.architecture", TestKv::Str("llama"))],
            &[],
        );
        let bad_repo = GgufRepo::open_file(&bad_path).expect("open bad");
        assert!(load_gguf_mmproj_vision_config(&bad_repo).is_err());

        let bad_heads = dir.path().join("bad-heads.gguf");
        write_gguf_file(
            &bad_heads,
            &[
                ("general.architecture", TestKv::Str("clip")),
                ("clip.vision.block_count", TestKv::U32(1)),
                ("clip.vision.embedding_length", TestKv::U32(100)),
                ("clip.vision.feed_forward_length", TestKv::U32(256)),
                ("clip.vision.attention.head_count", TestKv::U32(3)),
            ],
            &[],
        );
        let bh_repo = GgufRepo::open_file(&bad_heads).expect("open bad heads");
        assert!(load_gguf_mmproj_vision_config(&bh_repo).is_err());
    }

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    #[test]
    fn test_should_load_tiny_synthetic_mmproj_vision_tower_and_embedded_nextn_mtp() {
        use tensa_qwen4_backend::GgmlType;

        let Ok(ctx) = tensa_metal::MetalContext::new() else {
            return;
        };
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Tiny synthetic 1-block mmproj-*.gguf (with split Conv3d `v.patch_embd.weight` + `.1`).
        let mm_path = dir.path().join("mmproj-tiny.gguf");
        let (vd, v_inter, v_heads, v_patch, v_merge, v_out, v_pos) = (64, 128, 4, 2, 2, 256, 16);
        let v_merger_d = vd * v_merge * v_merge;
        let mut mm_tensors = Vec::new();
        let push_f =
            |dst: &mut Vec<TestTensor<'static>>, name: &'static str, dims: Vec<u64>, v: f32| {
                let n: usize = dims.iter().map(|&x| x as usize).product();
                dst.push(TestTensor {
                    name,
                    gguf_dims: dims,
                    ggml_type: GgmlType::F32,
                    bytes: make_f32_bytes(&vec![v; n]),
                });
            };
        for (name, dims, val) in [
            ("v.patch_embd.weight", vec![v_patch, v_patch, 3, vd], 0.01),
            ("v.patch_embd.weight.1", vec![v_patch, v_patch, 3, vd], 0.02),
            ("v.patch_embd.bias", vec![vd], 0.0),
            ("v.position_embd.weight", vec![vd, v_pos], 0.01),
            ("v.blk.0.ln1.weight", vec![vd], 1.0),
            ("v.blk.0.ln1.bias", vec![vd], 0.0),
            ("v.blk.0.ln2.weight", vec![vd], 1.0),
            ("v.blk.0.ln2.bias", vec![vd], 0.0),
            ("v.blk.0.attn_qkv.weight", vec![vd, 3 * vd], 0.01),
            ("v.blk.0.attn_qkv.bias", vec![3 * vd], 0.0),
            ("v.blk.0.attn_out.weight", vec![vd, vd], 0.01),
            ("v.blk.0.attn_out.bias", vec![vd], 0.0),
            ("v.blk.0.ffn_up.weight", vec![vd, v_inter], 0.01),
            ("v.blk.0.ffn_up.bias", vec![v_inter], 0.0),
            ("v.blk.0.ffn_down.weight", vec![v_inter, vd], 0.01),
            ("v.blk.0.ffn_down.bias", vec![vd], 0.0),
            ("v.post_ln.weight", vec![vd], 1.0),
            ("v.post_ln.bias", vec![vd], 0.0),
            ("mm.0.weight", vec![v_merger_d, v_merger_d], 0.01),
            ("mm.0.bias", vec![v_merger_d], 0.0),
            ("mm.2.weight", vec![v_merger_d, v_out], 0.01),
            ("mm.2.bias", vec![v_out], 0.0),
        ] {
            push_f(&mut mm_tensors, name, dims, val);
        }

        write_gguf_file(
            &mm_path,
            &[
                ("general.architecture", TestKv::Str("clip")),
                ("clip.vision.block_count", TestKv::U32(1)),
                ("clip.vision.embedding_length", TestKv::U32(vd as u32)),
                (
                    "clip.vision.feed_forward_length",
                    TestKv::U32(v_inter as u32),
                ),
                (
                    "clip.vision.attention.head_count",
                    TestKv::U32(v_heads as u32),
                ),
                ("clip.vision.patch_size", TestKv::U32(v_patch as u32)),
                (
                    "clip.vision.spatial_merge_size",
                    TestKv::U32(v_merge as u32),
                ),
                ("clip.vision.projection_dim", TestKv::U32(v_out as u32)),
                (
                    "clip.vision.num_position_embeddings",
                    TestKv::U32(v_pos as u32),
                ),
            ],
            &mm_tensors,
        );

        let mm_repo = GgufRepo::open_file(&mm_path).expect("open tiny mmproj");
        let vcfg = load_gguf_mmproj_vision_config(&mm_repo).expect("vcfg");
        let tower = crate::engine::vision::Qwen4VisionTower::load_from_gguf(&ctx, &mm_repo, &vcfg)
            .expect("load_from_gguf");
        assert_eq!(tower.config().depth, 1);
        assert!(tower.memory_bytes() > 0);

        let off = crate::engine::vision::LazyVisionTower::init_gguf(
            &ctx,
            &mm_path,
            crate::core::VisionLoadPolicy::Off,
        )
        .expect("off");
        assert!(!off.is_available());
        let lazy = crate::engine::vision::LazyVisionTower::init_gguf(
            &ctx,
            &mm_path,
            crate::core::VisionLoadPolicy::Lazy,
        )
        .expect("lazy");
        assert!(lazy.is_available());
        assert_eq!(lazy.memory_bytes(), 0);
        let loaded = lazy.get_or_load(&ctx).expect("lazy get_or_load");
        assert!(loaded.memory_bytes() > 0);

        // 2. Embedded `blk.1.nextn.*` MTP detection & loading on a tiny 1-layer (+1 nextn) GGUF.
        let mtp_path = dir.path().join("tiny-nextn.gguf");
        let (d, hc, lr, vocab, num_experts, moe_inter) = (256_usize, 4, 64, 64, 32, 256);
        let hc_d = hc * d;
        let (qsa_hq, qsa_hkv, qsa_dh, idx_nh, idx_hd) = (4_usize, 2, 64, 2, 64);

        let mut mt: Vec<TestTensor<'static>> = Vec::new();
        let push_q8 =
            |dst: &mut Vec<TestTensor<'static>>, name: &'static str, in_d: usize, out_d: usize| {
                dst.push(TestTensor {
                    name,
                    gguf_dims: vec![in_d as u64, out_d as u64],
                    ggml_type: GgmlType::Q8_0,
                    bytes: make_q8_0_tensor(out_d, in_d, 0.01, 1),
                });
            };
        push_f(
            &mut mt,
            "token_embd.weight",
            vec![d as u64, vocab as u64],
            0.01,
        );
        push_f(&mut mt, "blk.1.nextn.enorm.weight", vec![d as u64], 1.0);
        push_f(&mut mt, "blk.1.nextn.hnorm.weight", vec![hc_d as u64], 1.0);
        push_q8(&mut mt, "blk.1.nextn.eh_proj.weight", 2 * d, d);
        push_f(&mut mt, "blk.1.hc_attn_norm.weight", vec![hc_d as u64], 1.0);
        push_q8(&mut mt, "blk.1.hc_attn_down_inject.weight", hc_d, lr + hc);
        push_q8(&mut mt, "blk.1.hc_attn_up.weight", lr, hc_d);
        push_q8(&mut mt, "blk.1.attn_q.weight", d, 2 * qsa_hq * qsa_dh);
        push_q8(&mut mt, "blk.1.attn_k.weight", d, qsa_hkv * qsa_dh);
        push_q8(&mut mt, "blk.1.attn_v.weight", d, qsa_hkv * qsa_dh);
        push_q8(&mut mt, "blk.1.indexer.q_proj.weight", d, idx_nh * idx_hd);
        push_q8(&mut mt, "blk.1.indexer.k_proj.weight", d, idx_hd);
        push_f(
            &mut mt,
            "blk.1.attn_q_norm.weight",
            vec![qsa_dh as u64],
            1.0,
        );
        push_f(
            &mut mt,
            "blk.1.attn_k_norm.weight",
            vec![qsa_dh as u64],
            1.0,
        );
        push_f(
            &mut mt,
            "blk.1.indexer.q_norm.weight",
            vec![idx_hd as u64],
            1.0,
        );
        push_f(
            &mut mt,
            "blk.1.indexer.k_norm.weight",
            vec![idx_hd as u64],
            1.0,
        );
        push_q8(&mut mt, "blk.1.attn_output.weight", qsa_hq * qsa_dh, d);
        push_f(&mut mt, "blk.1.hc_ffn_norm.weight", vec![hc_d as u64], 1.0);
        push_q8(&mut mt, "blk.1.hc_ffn_down_inject.weight", hc_d, lr + hc);
        push_q8(&mut mt, "blk.1.hc_ffn_up.weight", lr, hc_d);
        push_f(
            &mut mt,
            "blk.1.ffn_gate_inp.weight",
            vec![d as u64, num_experts as u64],
            0.05,
        );
        for (name, in_d, out_d) in [
            ("blk.1.ffn_gate_exps.weight", d, moe_inter),
            ("blk.1.ffn_up_exps.weight", d, moe_inter),
            ("blk.1.ffn_down_exps.weight", moe_inter, d),
        ] {
            mt.push(TestTensor {
                name,
                gguf_dims: vec![in_d as u64, out_d as u64, num_experts as u64],
                ggml_type: GgmlType::Q8_0,
                bytes: make_q8_0_tensor(num_experts * out_d, in_d, 0.005, 1),
            });
        }
        push_q8(&mut mt, "blk.1.ffn_gate_shexp.weight", d, moe_inter);
        push_q8(&mut mt, "blk.1.ffn_up_shexp.weight", d, moe_inter);
        push_q8(&mut mt, "blk.1.ffn_down_shexp.weight", moe_inter, d);
        push_f(
            &mut mt,
            "blk.1.ffn_gate_inp_shexp.weight",
            vec![d as u64],
            0.01,
        );
        push_f(
            &mut mt,
            "blk.1.nextn.output_hc_norm.weight",
            vec![hc_d as u64],
            1.0,
        );
        push_q8(&mut mt, "blk.1.nextn.output_hc_down.weight", hc_d, lr);
        push_q8(&mut mt, "blk.1.nextn.output_hc_up.weight", lr, hc_d);

        write_gguf_file(
            &mtp_path,
            &[
                ("general.architecture", TestKv::Str("qwen4exp")),
                ("qwen4exp.block_count", TestKv::U32(2)),
                ("qwen4exp.nextn_predict_layers", TestKv::U32(1)),
                ("qwen4exp.embedding_length", TestKv::U32(d as u32)),
                ("qwen4exp.attention.head_count", TestKv::U32(qsa_hq as u32)),
                (
                    "qwen4exp.attention.head_count_kv",
                    TestKv::U32(qsa_hkv as u32),
                ),
                ("qwen4exp.attention.key_length", TestKv::U32(qsa_dh as u32)),
                ("qwen4exp.hyper_connection.count", TestKv::U32(hc as u32)),
                ("qwen4exp.hyper_connection.low_rank", TestKv::U32(lr as u32)),
                ("qwen4exp.expert_count", TestKv::U32(num_experts as u32)),
                ("qwen4exp.expert_used_count", TestKv::U32(8)),
                (
                    "qwen4exp.expert_feed_forward_length",
                    TestKv::U32(moe_inter as u32),
                ),
                (
                    "qwen4exp.expert_shared_feed_forward_length",
                    TestKv::U32(moe_inter as u32),
                ),
            ],
            &mt,
        );

        let mtp_repo = GgufRepo::open_file(&mtp_path).expect("open mtp gguf");
        let cfg = config_from_gguf(&mtp_repo).expect("cfg");
        assert_eq!(cfg.text_config.num_hidden_layers, 1);
        let pipes =
            tensa_qwen4_backend::Qwen4Kernels::load_with_gguf_moe(&ctx, true).expect("pipes");
        let lm_head = load_gguf_quant_linear(
            &ctx,
            &mtp_repo,
            "token_embd.weight",
            d as u32,
            DenseBits::Native,
        )
        .expect("lm_head");
        let loaded_mtp = load_gguf_embedded_mtp(
            &ctx,
            &pipes,
            &mtp_repo,
            &cfg.text_config,
            &lm_head,
            DenseBits::Native,
            None,
        )
        .expect("load_gguf_embedded_mtp");
        assert!(loaded_mtp.is_some(), "expected embedded MTP head to load");

        let absent_path = dir.path().join("no-mtp.gguf");
        write_gguf_file(&absent_path, &[], &[]);
        let absent_repo = GgufRepo::open_file(&absent_path).expect("open absent");
        let none_mtp = load_gguf_embedded_mtp(
            &ctx,
            &pipes,
            &absent_repo,
            &cfg.text_config,
            &lm_head,
            DenseBits::Native,
            None,
        )
        .expect("absent mtp ok");
        assert!(none_mtp.is_none());
    }
}
