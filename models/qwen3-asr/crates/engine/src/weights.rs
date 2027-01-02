//! Weight & dual-path Audio/Decoder `LoRA` arena planners for `Qwen3-ASR` (`clade:DES-509`).

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use half::bf16;
use serde::Deserialize;
use tensa_core::{Backend, SafetensorsRepo, UnifiedArenaBuilder};
use tensa_model_kit::{
    blueprint::{BlueprintLoraOverlay, BlueprintLoraTarget},
    weight_loader::read_bf16_bytes,
};
use tensa_ops::RuntimeLoraOverlay;
use tensa_qwen3::{
    QuantLinear, WeightSpan, convert_bytes_to_f16, plan_f16_norm, plan_f16_norm_exact,
    plan_quant_linear, require_quant_dims,
};

use crate::{
    config::AsrVoiceConfig,
    error::{AsrError, Result},
};

#[derive(Debug, Clone, Deserialize, Default)]
struct LoraMetaJson {
    scale: Option<f32>,
    alpha: Option<f32>,
    rank: Option<usize>,
    quant_parity: Option<String>,
    vocab_size: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AsrLoraPair {
    pub(crate) a_mat: WeightSpan,
    pub(crate) b_mat: WeightSpan,
    pub(crate) rank: u32,
    pub(crate) in_dim: u32,
    pub(crate) out_dim: u32,
    pub(crate) scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DenseLinear {
    pub(crate) weight: WeightSpan,
    pub(crate) bias: WeightSpan,
    pub(crate) out_dim: u32,
    pub(crate) in_dim: u32,
}

#[derive(Debug)]
pub(crate) struct AudioLayerWeights {
    pub(crate) attn_ln_w: WeightSpan,
    pub(crate) attn_ln_b: WeightSpan,
    pub(crate) qkv_proj: QuantLinear,
    pub(crate) qkv_bias: WeightSpan,
    pub(crate) out_proj: QuantLinear,
    pub(crate) out_bias: WeightSpan,
    pub(crate) final_ln_w: WeightSpan,
    pub(crate) final_ln_b: WeightSpan,
    pub(crate) fc1: QuantLinear,
    pub(crate) fc1_bias: WeightSpan,
    pub(crate) fc2: QuantLinear,
    pub(crate) fc2_bias: WeightSpan,
    pub(crate) q_loras: Vec<AsrLoraPair>,
    pub(crate) k_loras: Vec<AsrLoraPair>,
    pub(crate) v_loras: Vec<AsrLoraPair>,
    pub(crate) out_loras: Vec<AsrLoraPair>,
}

pub(crate) struct LoadedAsrLoras<B: Backend> {
    pub(crate) audio_arena: Option<B::Buffer>,
    pub(crate) audio_pairs: HashMap<String, Vec<AsrLoraPair>>,
    pub(crate) decoder_overlay: Option<Arc<BlueprintLoraOverlay<B>>>,
    pub(crate) names: Vec<String>,
    pub(crate) max_audio_rank: usize,
}

struct RawDecoderLora {
    a_bf16: Vec<u8>,
    b_bf16: Vec<u8>,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
}

fn parse_decoder_lora_target(prefix: &str) -> Option<(usize, BlueprintLoraTarget)> {
    let rest = prefix.strip_prefix("model.layers.")?;
    let (idx_str, proj) = rest.split_once('.')?;
    let idx = idx_str.parse::<usize>().ok()?;
    let target = match proj {
        "self_attn.q_proj" => BlueprintLoraTarget::QProj,
        "self_attn.k_proj" => BlueprintLoraTarget::KProj,
        "self_attn.v_proj" => BlueprintLoraTarget::VProj,
        "self_attn.o_proj" => BlueprintLoraTarget::OProj,
        "mlp.gate_proj" => BlueprintLoraTarget::GateProj,
        "mlp.up_proj" => BlueprintLoraTarget::UpProj,
        "mlp.down_proj" => BlueprintLoraTarget::DownProj,
        _ => return None,
    };
    Some((idx, target))
}

fn parse_lora_key(key: &str) -> Option<(String, bool)> {
    let mut k = key;
    for strip in ["base_model.model.", "thinker."] {
        if let Some(rest) = k.strip_prefix(strip) {
            k = rest;
        }
    }
    for (suffix, is_b) in [
        (".lora_A.weight", false),
        (".lora_B.weight", true),
        (".lora_a.weight", false),
        (".lora_b.weight", true),
        (".lora_A", false),
        (".lora_B", true),
        (".lora_a", false),
        (".lora_b", true),
    ] {
        if let Some(prefix) = k.strip_suffix(suffix) {
            return Some((prefix.to_owned(), is_b));
        }
    }
    None
}

fn tensor_f16_bytes(repo: &SafetensorsRepo, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
    let (meta, raw) = repo
        .read_vec(name)
        .map_err(|_| AsrError::Weights(format!("missing tensor `{name}`")))?;
    let bytes = convert_bytes_to_f16(name, meta.dtype, &raw)?;
    Ok((meta.shape.clone(), bytes))
}

struct AsrLoraAccumulator {
    builder: UnifiedArenaBuilder,
    audio_pairs: HashMap<String, Vec<AsrLoraPair>>,
    decoder_pairs: HashMap<(usize, BlueprintLoraTarget), Vec<RawDecoderLora>>,
    names: Vec<String>,
    max_audio_rank: usize,
}

impl AsrLoraAccumulator {
    fn new() -> Self {
        Self {
            builder: UnifiedArenaBuilder::new(),
            audio_pairs: HashMap::new(),
            decoder_pairs: HashMap::new(),
            names: Vec::new(),
            max_audio_rank: 0,
        }
    }

    fn ingest_adapter(
        &mut self,
        path: &Path,
        dir: &Path,
        base_quant_parity: &str,
        base_vocab_size: usize,
    ) -> Result<()> {
        let meta = read_lora_meta(path, dir);
        if let Some(ref qp) = meta.quant_parity
            && !qp.trim().is_empty()
            && !qp.trim().eq_ignore_ascii_case(base_quant_parity)
        {
            return Ok(());
        }
        if let Some(ev) = meta.vocab_size
            && ev != base_vocab_size
        {
            return Ok(());
        }

        let repo = SafetensorsRepo::open_file(path)
            .map_err(|e| AsrError::Weights(format!("invalid LoRA {}: {e}", path.display())))?;

        let mut pair_keys: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
        for name in repo.tensor_names() {
            if let Some((prefix, is_b)) = parse_lora_key(name) {
                let entry = pair_keys.entry(prefix).or_insert((None, None));
                if is_b {
                    entry.1 = Some(name.to_owned());
                } else {
                    entry.0 = Some(name.to_owned());
                }
            }
        }
        let mut attached = false;
        let mut prefixes: Vec<String> = pair_keys.keys().cloned().collect();
        prefixes.sort();
        for prefix in prefixes {
            let Some((Some(ak), Some(bk))) = pair_keys.remove(&prefix) else {
                continue;
            };
            let Some(a_meta) = repo.meta(&ak) else {
                continue;
            };
            let Some(b_meta) = repo.meta(&bk) else {
                continue;
            };
            let (a_shape, b_shape) = (&a_meta.shape, &b_meta.shape);
            if a_shape.len() != 2
                || b_shape.len() != 2
                || a_shape[0] != b_shape[1]
                || a_shape[0] == 0
            {
                continue;
            }
            let (r_usize, in_dim, out_dim) = (a_shape[0], a_shape[1], b_shape[0]);
            #[allow(clippy::cast_precision_loss)]
            let scale = meta.scale.unwrap_or_else(|| match (meta.alpha, meta.rank) {
                (Some(alpha), Some(r)) if r > 0 => alpha / (r as f32),
                (Some(alpha), None) => alpha / (r_usize as f32),
                _ => 1.0,
            });
            if let Some(dec_key) = parse_decoder_lora_target(&prefix) {
                let a_bf16 = read_bf16_bytes(&repo, &ak, r_usize.saturating_mul(in_dim))?;
                let b_bf16 = read_bf16_bytes(&repo, &bk, out_dim.saturating_mul(r_usize))?;
                self.decoder_pairs
                    .entry(dec_key)
                    .or_default()
                    .push(RawDecoderLora {
                        a_bf16,
                        b_bf16,
                        rank: r_usize,
                        in_dim,
                        out_dim,
                        scale,
                    });
            } else {
                let (_, a_bytes) = tensor_f16_bytes(&repo, &ak)?;
                let (_, b_bytes) = tensor_f16_bytes(&repo, &bk)?;
                self.max_audio_rank = self.max_audio_rank.max(r_usize);
                let a_mat = self.builder.push_owned_bytes(a_bytes)?.into();
                let b_mat = self.builder.push_owned_bytes(b_bytes)?.into();
                self.audio_pairs
                    .entry(prefix)
                    .or_default()
                    .push(AsrLoraPair {
                        a_mat,
                        b_mat,
                        rank: u32::try_from(r_usize).unwrap_or(1),
                        in_dim: u32::try_from(in_dim).unwrap_or(1),
                        out_dim: u32::try_from(out_dim).unwrap_or(1),
                        scale,
                    });
            }
            attached = true;
        }
        if attached {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("lora")
                .to_owned();
            self.names.push(stem);
        }
        Ok(())
    }
}

#[allow(clippy::disallowed_methods)]
fn discover_asr_lora_files(dir: &Path) -> Vec<PathBuf> {
    let mut adapter_files = Vec::new();
    let single = dir.join("lora.safetensors");
    if single.is_file() {
        adapter_files.push(single);
    }
    let adapters_dir = dir.join("adapters");
    if adapters_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&adapters_dir)
    {
        let mut found: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        found.sort();
        adapter_files.extend(found);
    }
    adapter_files
}

#[allow(clippy::disallowed_methods)]
fn read_lora_meta(path: &Path, dir: &Path) -> LoraMetaJson {
    let cfg_path = path.with_extension("json");
    let fallback_cfg = dir.join("lora_config.json");
    if cfg_path.is_file() {
        fs::read_to_string(&cfg_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    } else if fallback_cfg.is_file() {
        fs::read_to_string(&fallback_cfg)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    } else {
        LoraMetaJson::default()
    }
}

fn build_decoder_overlay<B: Backend>(
    dev: &B,
    num_layers: usize,
    pairs: HashMap<(usize, BlueprintLoraTarget), Vec<RawDecoderLora>>,
) -> Result<Option<Arc<BlueprintLoraOverlay<B>>>> {
    if pairs.is_empty() {
        return Ok(None);
    }
    let mut overlay = BlueprintLoraOverlay::new(num_layers);
    for ((layer_idx, target), group) in pairs {
        if layer_idx >= num_layers || group.is_empty() {
            continue;
        }
        let pair = if group.len() == 1 {
            let p = &group[0];
            RuntimeLoraOverlay::from_bf16_bytes(
                dev, &p.a_bf16, &p.b_bf16, p.out_dim, p.in_dim, p.rank, p.scale,
            )?
        } else {
            let (in_dim, out_dim) = (group[0].in_dim, group[0].out_dim);
            let total_r: usize = group.iter().map(|p| p.rank).sum();
            let mut a_cat = Vec::with_capacity(total_r * in_dim * 2);
            for p in &group {
                for &c in p.a_bf16.as_chunks::<2>().0 {
                    a_cat.extend_from_slice(
                        &bf16::from_f32(bf16::from_le_bytes(c).to_f32() * p.scale).to_le_bytes(),
                    );
                }
            }
            let mut b_cat = Vec::with_capacity(out_dim * total_r * 2);
            for row in 0..out_dim {
                for p in &group {
                    let rb = p.rank * 2;
                    b_cat.extend_from_slice(&p.b_bf16[row * rb..(row + 1) * rb]);
                }
            }
            RuntimeLoraOverlay::from_bf16_bytes(dev, &a_cat, &b_cat, out_dim, in_dim, total_r, 1.0)?
        };
        overlay.insert(layer_idx, target, pair)?;
    }
    Ok((!overlay.is_empty()).then(|| Arc::new(overlay)))
}

pub(crate) fn load_asr_loras<B: Backend>(
    dev: &B,
    dir: &Path,
    base_quant_parity: &str,
    cfg: &AsrVoiceConfig,
) -> Result<LoadedAsrLoras<B>> {
    let adapter_files = discover_asr_lora_files(dir);
    if adapter_files.is_empty() {
        return Ok(LoadedAsrLoras {
            audio_arena: None,
            audio_pairs: HashMap::new(),
            decoder_overlay: None,
            names: Vec::new(),
            max_audio_rank: 0,
        });
    }
    let mut acc = AsrLoraAccumulator::new();
    for path in &adapter_files {
        acc.ingest_adapter(path, dir, base_quant_parity, cfg.text.vocab_size)?;
    }
    let audio_arena = if acc.audio_pairs.is_empty() {
        None
    } else {
        Some(acc.builder.build(dev, None)?.0)
    };
    let decoder_overlay =
        build_decoder_overlay(dev, cfg.text.num_hidden_layers, acc.decoder_pairs)?;
    Ok(LoadedAsrLoras {
        audio_arena,
        audio_pairs: acc.audio_pairs,
        decoder_overlay,
        names: acc.names,
        max_audio_rank: acc.max_audio_rank,
    })
}

pub(crate) fn validate_asr_config(cfg: &AsrVoiceConfig) -> Result<()> {
    let (a, t) = (&cfg.audio, &cfg.text);
    if a.num_mel_bins == 0
        || a.d_model == 0
        || a.encoder_layers == 0
        || a.encoder_attention_heads == 0
        || !a.d_model.is_multiple_of(a.encoder_attention_heads)
        || a.encoder_ffn_dim == 0
        || a.downsample_hidden_size == 0
        || a.output_dim == 0
        || a.max_source_positions == 0
        || t.vocab_size == 0
        || t.hidden_size == 0
        || t.intermediate_size == 0
        || t.num_hidden_layers == 0
        || t.num_attention_heads == 0
        || t.num_key_value_heads == 0
        || t.head_dim == 0
        || !t.num_attention_heads.is_multiple_of(t.num_key_value_heads)
        || a.output_dim != t.hidden_size
    {
        return Err(AsrError::Weights(format!(
            "invalid ASR config dimensions: audio={a:?}, text={t:?}"
        )));
    }
    Ok(())
}

pub(crate) fn require_dense_dims(
    name: &str,
    lin: DenseLinear,
    expected_out: usize,
    expected_in: usize,
) -> Result<()> {
    if (lin.out_dim as usize, lin.in_dim as usize) != (expected_out, expected_in) {
        return Err(AsrError::Weights(format!(
            "dense `{name}` dims ({}x{}) != ({expected_out}x{expected_in})",
            lin.out_dim, lin.in_dim
        )));
    }
    Ok(())
}

fn require_quant_rows(repo: &SafetensorsRepo, prefix: &str, expected_rows: usize) -> Result<()> {
    let name = format!("{prefix}.weight");
    let shape = &repo
        .meta(&name)
        .ok_or_else(|| AsrError::Weights(format!("missing `{name}`")))?
        .shape;
    if shape.len() != 2 || shape[0] != expected_rows {
        return Err(AsrError::Weights(format!(
            "`{prefix}` rows {shape:?} != {expected_rows}"
        )));
    }
    Ok(())
}

fn validate_asr_lora_pairs(
    pairs: &[AsrLoraPair],
    expected_in: usize,
    expected_out: usize,
    target: &str,
) -> Result<()> {
    for p in pairs {
        if (p.in_dim as usize, p.out_dim as usize) != (expected_in, expected_out) {
            return Err(AsrError::Weights(format!(
                "LoRA `{target}` dims ({}x{}) != ({expected_in}x{expected_out})",
                p.in_dim, p.out_dim
            )));
        }
    }
    Ok(())
}

pub(crate) fn plan_audio_layers(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    cfg: &AsrVoiceConfig,
    lora_map: &mut HashMap<String, Vec<AsrLoraPair>>,
) -> Result<Vec<AudioLayerWeights>> {
    let q = cfg.quantization;
    let (d_model, ffn_dim) = (cfg.audio.d_model, cfg.audio.encoder_ffn_dim);
    let mut audio_layers = Vec::with_capacity(cfg.audio.encoder_layers);
    for i in 0..cfg.audio.encoder_layers {
        let p = format!("audio_tower.layers.{i}");
        let (qp, kp, vp, op) = (
            format!("{p}.self_attn.q_proj"),
            format!("{p}.self_attn.k_proj"),
            format!("{p}.self_attn.v_proj"),
            format!("{p}.self_attn.out_proj"),
        );
        let (fc1_name, fc2_name) = (format!("{p}.fc1"), format!("{p}.fc2"));
        for proj in [&qp, &kp, &vp] {
            require_quant_rows(repo, proj, d_model)?;
        }
        let qkv_proj = plan_quant_linear(
            builder,
            repo,
            &[qp.clone(), kp.clone(), vp.clone()],
            q.audio_bits,
            q.group_size,
        )?;
        require_quant_dims(
            &format!("{p}.self_attn.qkv_proj"),
            &qkv_proj,
            d_model * 3,
            d_model,
        )?;
        let out_proj = plan_quant_linear(
            builder,
            repo,
            std::slice::from_ref(&op),
            q.audio_bits,
            q.group_size,
        )?;
        require_quant_dims(&op, &out_proj, d_model, d_model)?;
        let fc1 = plan_quant_linear(
            builder,
            repo,
            std::slice::from_ref(&fc1_name),
            q.audio_bits,
            q.group_size,
        )?;
        require_quant_dims(&fc1_name, &fc1, ffn_dim, d_model)?;
        let fc2 = plan_quant_linear(
            builder,
            repo,
            std::slice::from_ref(&fc2_name),
            q.audio_bits,
            q.group_size,
        )?;
        require_quant_dims(&fc2_name, &fc2, d_model, ffn_dim)?;
        let take_lora =
            |map: &mut HashMap<String, Vec<AsrLoraPair>>, key: &str| -> Result<Vec<AsrLoraPair>> {
                let pairs = map.remove(key).unwrap_or_default();
                validate_asr_lora_pairs(&pairs, d_model, d_model, key)?;
                Ok(pairs)
            };
        audio_layers.push(AudioLayerWeights {
            attn_ln_w: plan_f16_norm_exact(
                builder,
                repo,
                &format!("{p}.self_attn_layer_norm.weight"),
                d_model,
            )?,
            attn_ln_b: plan_f16_norm_exact(
                builder,
                repo,
                &format!("{p}.self_attn_layer_norm.bias"),
                d_model,
            )?,
            qkv_proj,
            qkv_bias: plan_concat_f16_exact(
                builder,
                repo,
                &[
                    format!("{qp}.bias"),
                    format!("{kp}.bias"),
                    format!("{vp}.bias"),
                ],
                d_model,
            )?,
            out_proj,
            out_bias: plan_f16_norm_exact(builder, repo, &format!("{op}.bias"), d_model)?,
            final_ln_w: plan_f16_norm_exact(
                builder,
                repo,
                &format!("{p}.final_layer_norm.weight"),
                d_model,
            )?,
            final_ln_b: plan_f16_norm_exact(
                builder,
                repo,
                &format!("{p}.final_layer_norm.bias"),
                d_model,
            )?,
            fc1,
            fc1_bias: plan_f16_norm_exact(builder, repo, &format!("{p}.fc1.bias"), ffn_dim)?,
            fc2,
            fc2_bias: plan_f16_norm_exact(builder, repo, &format!("{p}.fc2.bias"), d_model)?,
            q_loras: take_lora(lora_map, &qp)?,
            k_loras: take_lora(lora_map, &kp)?,
            v_loras: take_lora(lora_map, &vp)?,
            out_loras: take_lora(lora_map, &op)?,
        });
    }
    Ok(audio_layers)
}

pub(crate) fn plan_dense_linear(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    prefix: &str,
) -> Result<DenseLinear> {
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.bias");
    let w_meta = repo
        .meta(&w_name)
        .ok_or_else(|| AsrError::Weights(format!("missing tensor `{w_name}`")))?;
    let w_shape = &w_meta.shape;
    if w_shape.len() < 2 || w_shape[0] == 0 {
        return Err(AsrError::Weights(format!(
            "invalid dense weight shape on `{w_name}`: {w_shape:?}"
        )));
    }
    let b_meta = repo
        .meta(&b_name)
        .ok_or_else(|| AsrError::Weights(format!("missing tensor `{b_name}`")))?;
    if b_meta.shape != [w_shape[0]] {
        return Err(AsrError::Weights(format!(
            "mismatched dense bias shape on `{b_name}`: {:?}, expected [{}]",
            b_meta.shape, w_shape[0]
        )));
    }
    let out_dim = u32::try_from(w_shape[0])
        .map_err(|_| AsrError::Weights(format!("out_dim overflow on `{w_name}`")))?;
    let in_dim_usize = w_shape[1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .filter(|&d| d > 0)
        .ok_or_else(|| AsrError::Weights(format!("invalid in_dim on `{w_name}`: {w_shape:?}")))?;
    let in_dim = u32::try_from(in_dim_usize)
        .map_err(|_| AsrError::Weights(format!("in_dim overflow on `{w_name}`")))?;
    let weight = plan_f16_norm(builder, repo, &w_name)?;
    let bias = plan_f16_norm(builder, repo, &b_name)?;
    Ok(DenseLinear {
        weight,
        bias,
        out_dim,
        in_dim,
    })
}

pub(crate) fn plan_concat_f16_exact(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    names: &[String],
    expected_len: usize,
) -> Result<WeightSpan> {
    for name in names {
        let meta = repo
            .meta(name)
            .ok_or_else(|| AsrError::Weights(format!("missing tensor `{name}`")))?;
        if meta.shape != [expected_len] {
            return Err(AsrError::Weights(format!(
                "tensor `{name}` shape mismatch: got {:?}, expected [{expected_len}]",
                meta.shape
            )));
        }
    }
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    Ok(builder.push_tensors_as_f16(repo, &refs)?.into())
}
