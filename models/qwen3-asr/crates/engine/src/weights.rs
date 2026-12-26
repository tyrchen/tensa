//! Weight & dual-path Audio/Decoder `LoRA` arena planners for `Qwen3-ASR` (`clade:DES-509`).

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use tensa_core::{Backend, SafetensorsRepo, UnifiedArenaBuilder};
use tensa_qwen3::{
    QuantLinear, Qwen3LayerWeights, WeightSpan, convert_bytes_to_f16, plan_f16_norm,
    plan_interleaved_gate_up, plan_quant_linear,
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

#[derive(Debug, Default)]
pub(crate) struct DecoderLoraSlot {
    pub(crate) q: Vec<AsrLoraPair>,
    pub(crate) k: Vec<AsrLoraPair>,
    pub(crate) v: Vec<AsrLoraPair>,
    pub(crate) o: Vec<AsrLoraPair>,
    pub(crate) gate: Vec<AsrLoraPair>,
    pub(crate) up: Vec<AsrLoraPair>,
    pub(crate) down: Vec<AsrLoraPair>,
}

impl DecoderLoraSlot {
    pub(crate) fn has_gate_or_up(&self) -> bool {
        !self.gate.is_empty() || !self.up.is_empty()
    }
}

pub(crate) type LoadedAsrLoras<B> = (
    Option<<B as Backend>::Buffer>,
    HashMap<String, Vec<AsrLoraPair>>,
    Vec<String>,
    usize,
);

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
    pairs: HashMap<String, Vec<AsrLoraPair>>,
    names: Vec<String>,
    max_rank: usize,
}

impl AsrLoraAccumulator {
    fn new() -> Self {
        Self {
            builder: UnifiedArenaBuilder::new(),
            pairs: HashMap::new(),
            names: Vec::new(),
            max_rank: 0,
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
            let (a_shape, a_bytes) = tensor_f16_bytes(&repo, &ak)?;
            let (b_shape, b_bytes) = tensor_f16_bytes(&repo, &bk)?;
            if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[0] != b_shape[1] {
                continue;
            }
            let r_usize = a_shape[0];
            if r_usize == 0 {
                continue;
            }
            self.max_rank = self.max_rank.max(r_usize);
            #[allow(clippy::cast_precision_loss)]
            let scale = meta.scale.unwrap_or_else(|| match (meta.alpha, meta.rank) {
                (Some(alpha), Some(r)) if r > 0 => alpha / (r as f32),
                (Some(alpha), None) => alpha / (r_usize as f32),
                _ => 1.0,
            });
            let a_mat = self.builder.push_owned_bytes(a_bytes)?.into();
            let b_mat = self.builder.push_owned_bytes(b_bytes)?.into();
            self.pairs.entry(prefix).or_default().push(AsrLoraPair {
                a_mat,
                b_mat,
                rank: u32::try_from(r_usize).unwrap_or(1),
                in_dim: u32::try_from(a_shape[1]).unwrap_or(1),
                out_dim: u32::try_from(b_shape[0]).unwrap_or(1),
                scale,
            });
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

pub(crate) fn load_asr_loras<B: Backend>(
    dev: &B,
    dir: &Path,
    base_quant_parity: &str,
    base_vocab_size: usize,
) -> Result<LoadedAsrLoras<B>> {
    let adapter_files = discover_asr_lora_files(dir);
    if adapter_files.is_empty() {
        return Ok((None, HashMap::new(), Vec::new(), 0));
    }
    let mut acc = AsrLoraAccumulator::new();
    for path in &adapter_files {
        acc.ingest_adapter(path, dir, base_quant_parity, base_vocab_size)?;
    }
    if acc.names.is_empty() {
        return Ok((None, HashMap::new(), Vec::new(), 0));
    }
    let (arena, _) = acc.builder.build(dev, None)?;
    Ok((Some(arena), acc.pairs, acc.names, acc.max_rank))
}

fn validate_asr_lora_pairs(
    pairs: &[AsrLoraPair],
    expected_in: usize,
    expected_out: usize,
    target: &str,
) -> Result<()> {
    let exp_in = u32::try_from(expected_in)
        .map_err(|_| AsrError::Weights(format!("{target} expected_in overflow")))?;
    let exp_out = u32::try_from(expected_out)
        .map_err(|_| AsrError::Weights(format!("{target} expected_out overflow")))?;
    for pair in pairs {
        if pair.in_dim != exp_in || pair.out_dim != exp_out {
            return Err(AsrError::Weights(format!(
                "LoRA projection `{target}` dimension mismatch: adapter has ({}x{}), expected \
                 ({exp_in}x{exp_out})",
                pair.in_dim, pair.out_dim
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
    let d_model = cfg.audio.d_model;
    let mut audio_layers = Vec::with_capacity(cfg.audio.encoder_layers);
    for i in 0..cfg.audio.encoder_layers {
        let p = format!("audio_tower.layers.{i}");
        let attn_ln_w = plan_f16_norm(builder, repo, &format!("{p}.self_attn_layer_norm.weight"))?;
        let attn_ln_b = plan_f16_norm(builder, repo, &format!("{p}.self_attn_layer_norm.bias"))?;
        let qp = format!("{p}.self_attn.q_proj");
        let kp = format!("{p}.self_attn.k_proj");
        let vp = format!("{p}.self_attn.v_proj");
        let op = format!("{p}.self_attn.out_proj");
        let qkv_proj = plan_quant_linear(
            builder,
            repo,
            &[qp.clone(), kp.clone(), vp.clone()],
            q.audio_bits,
            q.group_size,
        )?;
        let qkv_bias = plan_concat_f16(
            builder,
            repo,
            &[
                format!("{qp}.bias"),
                format!("{kp}.bias"),
                format!("{vp}.bias"),
            ],
        )?;
        let out_proj = plan_quant_linear(
            builder,
            repo,
            std::slice::from_ref(&op),
            q.audio_bits,
            q.group_size,
        )?;
        let out_bias = plan_f16_norm(builder, repo, &format!("{op}.bias"))?;
        let final_ln_w = plan_f16_norm(builder, repo, &format!("{p}.final_layer_norm.weight"))?;
        let final_ln_b = plan_f16_norm(builder, repo, &format!("{p}.final_layer_norm.bias"))?;
        let fc1 = plan_quant_linear(
            builder,
            repo,
            &[format!("{p}.fc1")],
            q.audio_bits,
            q.group_size,
        )?;
        let fc1_bias = plan_f16_norm(builder, repo, &format!("{p}.fc1.bias"))?;
        let fc2 = plan_quant_linear(
            builder,
            repo,
            &[format!("{p}.fc2")],
            q.audio_bits,
            q.group_size,
        )?;
        let fc2_bias = plan_f16_norm(builder, repo, &format!("{p}.fc2.bias"))?;
        let q_loras = lora_map.remove(&qp).unwrap_or_default();
        let k_loras = lora_map.remove(&kp).unwrap_or_default();
        let v_loras = lora_map.remove(&vp).unwrap_or_default();
        let out_loras = lora_map.remove(&op).unwrap_or_default();
        validate_asr_lora_pairs(&q_loras, d_model, d_model, &qp)?;
        validate_asr_lora_pairs(&k_loras, d_model, d_model, &kp)?;
        validate_asr_lora_pairs(&v_loras, d_model, d_model, &vp)?;
        validate_asr_lora_pairs(&out_loras, d_model, d_model, &op)?;
        audio_layers.push(AudioLayerWeights {
            attn_ln_w,
            attn_ln_b,
            qkv_proj,
            qkv_bias,
            out_proj,
            out_bias,
            final_ln_w,
            final_ln_b,
            fc1,
            fc1_bias,
            fc2,
            fc2_bias,
            q_loras,
            k_loras,
            v_loras,
            out_loras,
        });
    }
    Ok(audio_layers)
}

pub(crate) fn plan_decoder_layers(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    cfg: &AsrVoiceConfig,
    lora_map: &mut HashMap<String, Vec<AsrLoraPair>>,
) -> Result<(Vec<Qwen3LayerWeights>, Vec<DecoderLoraSlot>)> {
    let q = cfg.quantization;
    let h = cfg.text.hidden_size;
    let inter = cfg.text.intermediate_size;
    let q_dim = cfg.text.num_attention_heads * cfg.text.head_dim;
    let kv_dim = cfg.text.num_key_value_heads * cfg.text.head_dim;
    let mut decoder_layers = Vec::with_capacity(cfg.text.num_hidden_layers);
    let mut decoder_loras = Vec::with_capacity(cfg.text.num_hidden_layers);
    for i in 0..cfg.text.num_hidden_layers {
        let p = format!("model.layers.{i}");
        let input_norm = plan_f16_norm(builder, repo, &format!("{p}.input_layernorm.weight"))?;
        let qp = format!("{p}.self_attn.q_proj");
        let kp = format!("{p}.self_attn.k_proj");
        let vp = format!("{p}.self_attn.v_proj");
        let op = format!("{p}.self_attn.o_proj");
        let gp = format!("{p}.mlp.gate_proj");
        let up = format!("{p}.mlp.up_proj");
        let dp = format!("{p}.mlp.down_proj");
        let qkv_proj = plan_quant_linear(
            builder,
            repo,
            &[qp.clone(), kp.clone(), vp.clone()],
            q.decoder_bits,
            q.group_size,
        )?;
        let q_norm = plan_f16_norm(builder, repo, &format!("{p}.self_attn.q_norm.weight"))?;
        let k_norm = plan_f16_norm(builder, repo, &format!("{p}.self_attn.k_norm.weight"))?;
        let o_proj = plan_quant_linear(
            builder,
            repo,
            std::slice::from_ref(&op),
            q.decoder_bits,
            q.group_size,
        )?;
        let post_attn_norm = plan_f16_norm(
            builder,
            repo,
            &format!("{p}.post_attention_layernorm.weight"),
        )?;
        let gate_up_proj =
            plan_interleaved_gate_up(builder, repo, &gp, &up, q.decoder_bits, q.group_size)?;
        let down_proj = plan_quant_linear(
            builder,
            repo,
            std::slice::from_ref(&dp),
            q.decoder_bits,
            q.group_size,
        )?;
        decoder_layers.push(Qwen3LayerWeights {
            input_norm,
            qkv_proj,
            q_norm,
            k_norm,
            has_qk_norm: true,
            o_proj,
            post_attn_norm,
            gate_up_proj,
            down_proj,
        });
        let q_l = lora_map.remove(&qp).unwrap_or_default();
        let k_l = lora_map.remove(&kp).unwrap_or_default();
        let v_l = lora_map.remove(&vp).unwrap_or_default();
        let o_l = lora_map.remove(&op).unwrap_or_default();
        let g_l = lora_map.remove(&gp).unwrap_or_default();
        let u_l = lora_map.remove(&up).unwrap_or_default();
        let d_l = lora_map.remove(&dp).unwrap_or_default();
        validate_asr_lora_pairs(&q_l, h, q_dim, &qp)?;
        validate_asr_lora_pairs(&k_l, h, kv_dim, &kp)?;
        validate_asr_lora_pairs(&v_l, h, kv_dim, &vp)?;
        validate_asr_lora_pairs(&o_l, q_dim, h, &op)?;
        validate_asr_lora_pairs(&g_l, h, inter, &gp)?;
        validate_asr_lora_pairs(&u_l, h, inter, &up)?;
        validate_asr_lora_pairs(&d_l, inter, h, &dp)?;
        decoder_loras.push(DecoderLoraSlot {
            q: q_l,
            k: k_l,
            v: v_l,
            o: o_l,
            gate: g_l,
            up: u_l,
            down: d_l,
        });
    }
    Ok((decoder_layers, decoder_loras))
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

pub(crate) fn plan_concat_f16(
    builder: &mut UnifiedArenaBuilder,
    repo: &SafetensorsRepo,
    names: &[String],
) -> Result<WeightSpan> {
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    Ok(builder.push_tensors_as_f16(repo, &refs)?.into())
}
